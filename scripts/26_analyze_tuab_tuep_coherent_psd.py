#!/usr/bin/env python3
"""T4 coherent-branch PSD and coherent power share across ECMAD phase gates.

For every TUAB and TUEP recording this script:

1. applies the shared dataset preprocessing and the non-overlapping 20 s
   artifact rejection used by the component-epoch pipeline;
2. decomposes each accepted epoch into ``specific`` + ``coherent`` with the
   phase-gated ECMAD implementation at the phase thresholds used by the
   TUAB/TUEP shared ten-fold sweep (0.01, 0.05, 0.1, 0.5, 1, pi rad);
3. computes the T4 Welch PSD of raw, specific and coherent signals and the
   per-band coherent share ``P_coh / (P_spec + P_coh)``.

Results are cached per recording, aggregated to the patient level, and
summarised by class.  ``wiener.protected_band_hz`` is disabled for this
spectral characterisation: the default protection forces the coherent
component to zero over 5-20 Hz, so the alpha/beta branch shares would be
zero by construction and could not be compared across phase thresholds.
All other ECMAD settings (channel groups, coherence threshold, nperseg,
filter-magnitude limit, phase-gated mode) match the shared phase sweep.

Example::

    python scripts/26_analyze_tuab_tuep_coherent_psd.py \
        --datasets tuab tuep --workers 32 --force
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import mannwhitneyu
from tqdm import tqdm

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = [
    "Noto Sans CJK JP", "Noto Sans CJK SC", "Droid Sans Fallback", "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

from eeg_bg.config.settings import load_config
from eeg_bg.decomposition.phase_gate import phase_gate_weights
from eeg_bg.decomposition.wiener import (
    WienerSolveError,
    _max_target_ref_coherence,
    apply_wiener_filter,
    build_frequency_masks,
    compute_wiener_filter,
    estimate_cross_psd,
)
from eeg_bg.decomposition.wiener_phasegated import decompose_epoch
from eeg_bg.io.dataset import build_recording_index, get_recording_intervals
from eeg_bg.io.edf_reader import load_edf


ROOT = Path(__file__).resolve().parents[1]
TARGET = "T4"
NPERSEG_PSD = 500
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}
BAND_NAMES = tuple(BANDS)
PHASES = (
    ("0.01", 0.01),
    ("0.05", 0.05),
    ("0.1", 0.1),
    ("0.5", 0.5),
    ("1.0", 1.0),
    ("pi", np.pi),
)
PHASE_LABELS = tuple(label for label, _ in PHASES)
PHASE_VALUES = np.asarray([value for _, value in PHASES], dtype=np.float64)
DATASETS = {
    "tuab": {
        "config": "configs/tuab_phase001.yaml",
        "default_root": "~/Data/tuab/v3.0.1",
        "classes": {0: "Abnormal", 1: "Normal"},
        "title": "TUAB",
        "negative": "Abnormal",
        "positive": "Normal",
        "psd_figure": "fig1_t4_psd_abnormal_normal.png",
    },
    "tuep": {
        "config": "configs/tuep_phase001.yaml",
        "default_root": "~/Data/tuep/v3.1.0",
        "classes": {0: "Epilepsy", 1: "Control"},
        "title": "TUEP",
        "negative": "Epilepsy",
        "positive": "Control",
        "psd_figure": "fig1_t4_psd_epilepsy_control.png",
    },
}
BAND_COLORS = {
    "delta": "#1f77b4", "theta": "#ff7f0e", "alpha": "#2ca02c",
    "beta": "#d62728", "gamma": "#9467bd",
}

_LIMITER = None


# ─────────────────────────────── plumbing ──────────────────────────────────

def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True),
                              encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_npz(path: Path, **payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(temporary, **payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _init_worker() -> None:
    global _LIMITER
    import mne

    mne.set_log_level("ERROR")
    from threadpoolctl import threadpool_limits

    _LIMITER = threadpool_limits(limits=1)


def _source_identity(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"exists": False, "size": -1, "mtime_ns": -1}
    stat = path.stat()
    return {"exists": True, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _record_cache_id(dataset: str, edf_path: Path, data_root: Path) -> str:
    relative = str(Path(edf_path).resolve().relative_to(data_root.resolve()))
    return hashlib.sha256(f"{dataset}/{relative}".encode()).hexdigest()[:24]


# ───────────────────────────── configuration ───────────────────────────────

def _load_dataset_config(dataset: str, data_root: Path) -> dict:
    cfg = load_config(ROOT / DATASETS[dataset]["config"])
    cfg["paths"]["data_root"] = str(data_root)
    cfg["wiener"]["mode"] = "phasegated"
    cfg["wiener"]["coherent_gate_enabled"] = False
    cfg["wiener"]["protected_band_hz"] = None
    return cfg


def _phase_configs(cfg: dict) -> list[dict]:
    result = []
    for _, threshold in PHASES:
        current = deepcopy(cfg)
        current["wiener"]["phase_gate_threshold_rad"] = threshold
        result.append(current)
    return result


def _fingerprint(dataset: str, cfg: dict, data_root: Path) -> str:
    payload = {
        "dataset": dataset,
        "data_root": str(data_root.resolve()),
        "preprocessing": cfg["preprocessing"],
        "standard_19": cfg["channels"]["standard_19"],
        "channel_groups": cfg["channels"]["channel_groups"],
        "wiener": cfg["wiener"],
        "phases": [[label, value] for label, value in PHASES],
        "target": TARGET,
        "nperseg_psd": NPERSEG_PSD,
        "bands": {name: list(limits) for name, limits in BANDS.items()},
        "epoch_rule": "non_overlapping_accepted_epochs",
    }
    return hashlib.sha256(
        json.dumps(_jsonable(payload), sort_keys=True).encode()
    ).hexdigest()


# ───────────────────────────── epoch selection ─────────────────────────────

def _accepted_epoch_starts(
    data: np.ndarray, sfreq: float, intervals: list[tuple[float, float]], cfg: dict,
) -> tuple[list[int], int, int]:
    size = int(round(float(cfg["preprocessing"]["epoch_length_sec"]) * sfreq))
    threshold = float(cfg["preprocessing"]["artifact_threshold_uv"])
    n_times = data.shape[1]
    starts: list[int] = []
    rejected = 0
    usable_intervals = 0
    for start_sec, stop_sec in intervals:
        first = max(0, min(n_times, int(start_sec * sfreq)))
        last = max(first, min(n_times, int(stop_sec * sfreq)))
        if last - first < size:
            continue
        usable_intervals += 1
        for start in range(first, last - size + 1, size):
            chunk = data[:, start:start + size]
            if not np.isfinite(chunk).all():
                rejected += 1
                continue
            if np.max(np.abs(chunk)) > threshold:
                rejected += 1
                continue
            starts.append(start)
    return starts, rejected, usable_intervals


# ───────────────────────────── per-recording work ──────────────────────────

def _t4_coherent_all_phases(
    epoch: np.ndarray, ch_names: list[str], cfg: dict,
) -> np.ndarray:
    """Return T4 coherent waveforms for all phase thresholds in one pass.

    T4 belongs to a single channel group in the sweep configuration, so the
    cross-PSD and coherence score can be estimated once and reused for every
    phase gate.  The arithmetic is identical to calling ``decompose_epoch``
    once per threshold: the same ``compute_wiener_filter`` coefficients are
    multiplied by the same zero-referenced gate and applied with
    ``apply_wiener_filter``.  If T4 appears in several groups (a different
    channel-group definition), the function falls back to the general
    coherence-weighted fusion path.
    """
    groups = [group for group in cfg["channels"]["channel_groups"] if TARGET in group]
    target_index = ch_names.index(TARGET)
    n_times = epoch.shape[1]
    output = np.zeros((len(PHASES), n_times), dtype=np.float64)
    if len(groups) != 1 or any(channel not in ch_names for channel in groups[0]):
        for phase_index, (_, threshold) in enumerate(PHASES):
            phase_cfg = deepcopy(cfg)
            phase_cfg["wiener"]["phase_gate_threshold_rad"] = threshold
            result = decompose_epoch(
                epoch, ch_names, phase_cfg,
                subject_id="t4", epoch_idx=0,
            )
            output[phase_index] = result.coherent[target_index]
        return output

    group = groups[0]
    indices = [ch_names.index(channel) for channel in group]
    local_target = group.index(TARGET)
    group_data = epoch[indices]
    sfreq = float(cfg["preprocessing"]["target_sfreq"])
    nperseg = int(cfg["wiener"]["nperseg"])
    freqs, _ = welch(epoch[0], fs=sfreq, nperseg=nperseg, window="boxcar")
    _, frequency_mask = build_frequency_masks(
        freqs, cfg["wiener"]["freq_band"], None,
    )
    _, cross_psd = estimate_cross_psd(group_data, sfreq, nperseg)
    score = _max_target_ref_coherence(
        group_data, target_idx=local_target, sfreq=sfreq,
        nperseg=nperseg, freq_mask=frequency_mask,
    )
    if score < float(cfg["wiener"]["coherence_threshold"]):
        return output
    try:
        base_filter = compute_wiener_filter(cross_psd, target_idx=local_target)
    except WienerSolveError:
        return output
    magnitude_limit = float(cfg["wiener"].get("filter_magnitude_threshold", 50.0))
    for phase_index, (_, threshold) in enumerate(PHASES):
        filt = base_filter * phase_gate_weights(cross_psd, local_target, threshold)
        if filt.size and float(np.max(np.abs(filt))) > magnitude_limit:
            continue
        _, coherent = apply_wiener_filter(
            group_data, filt, local_target, n_times, sfreq=sfreq,
            protected_band_hz=None,
        )
        output[phase_index] = coherent
    return output


def _welch_psd(signal: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    return welch(signal, fs=sfreq, nperseg=NPERSEG_PSD, window="boxcar")


def _band_powers(
    freqs: np.ndarray, psd: np.ndarray, masks: dict[str, np.ndarray],
) -> np.ndarray:
    return np.asarray([
        np.trapezoid(psd[masks[name]], freqs[masks[name]]) for name in BAND_NAMES
    ], dtype=np.float64)


def _valid_cache(
    path: Path, source: dict[str, Any], annotation: dict[str, Any],
) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return bool(
                int(data["source_size"]) == source["size"]
                and int(data["source_mtime_ns"]) == source["mtime_ns"]
                and int(data["annotation_size"]) == annotation["size"]
                and int(data["annotation_mtime_ns"]) == annotation["mtime_ns"]
            )
    except (OSError, KeyError, ValueError):
        return False


def _empty_payload(
    sfreq: float, source: dict[str, Any], annotation: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    freqs = np.fft.rfftfreq(NPERSEG_PSD, d=1.0 / sfreq)[: NPERSEG_PSD // 2 + 1]
    return {
        "freqs": freqs.astype(np.float64),
        "band_names": np.asarray(BAND_NAMES),
        "phase_labels": np.asarray(PHASE_LABELS),
        "phase_values": PHASE_VALUES,
        "psd_raw": np.full(freqs.size, np.nan, dtype=np.float64),
        "psd_specific": np.full((len(PHASES), freqs.size), np.nan, dtype=np.float64),
        "psd_coherent": np.full((len(PHASES), freqs.size), np.nan, dtype=np.float64),
        "band_power_raw": np.full(len(BANDS), np.nan, dtype=np.float64),
        "band_power_specific": np.full((len(PHASES), len(BANDS)), np.nan),
        "band_power_coherent": np.full((len(PHASES), len(BANDS)), np.nan),
        "share_epoch_mean": np.full((len(PHASES), len(BANDS)), np.nan),
        "share_power_ratio": np.full((len(PHASES), len(BANDS)), np.nan),
        "n_epochs": np.asarray(0, dtype=np.int64),
        "artifact_rejected": np.asarray(0, dtype=np.int64),
        "usable_intervals": np.asarray(0, dtype=np.int64),
        "duration_sec": np.asarray(np.nan, dtype=np.float64),
        "sfreq": np.asarray(sfreq, dtype=np.float64),
        "source_size": np.asarray(source["size"], dtype=np.int64),
        "source_mtime_ns": np.asarray(source["mtime_ns"], dtype=np.int64),
        "annotation_size": np.asarray(annotation["size"], dtype=np.int64),
        "annotation_mtime_ns": np.asarray(annotation["mtime_ns"], dtype=np.int64),
        "skip_reason": np.asarray(reason),
    }


def _process_one(job: tuple) -> dict[str, Any]:
    row, cfg, cache_path, force = job
    edf_path = Path(row["edf_path"])
    source = _source_identity(edf_path)
    annotation = _source_identity(edf_path.with_suffix(".csv_bi"))
    base = {
        "dataset": row["dataset"],
        "record_cache_id": row["record_cache_id"],
        "patient_id": row["patient_id"],
        "recording_id": row["recording_id"],
        "evaluation_id": row["evaluation_id"],
        "class_name": row["class_name"],
        "label": int(row["label"]),
        "source_partition": row.get("source_partition", ""),
        "edf_path": str(edf_path),
    }
    if not force and _valid_cache(cache_path, source, annotation):
        with np.load(cache_path, allow_pickle=False) as data:
            return {
                **base, "status": "cached", "cache_hit": True,
                "n_epochs": int(data["n_epochs"]),
                "artifact_rejected": int(data["artifact_rejected"]),
                "usable_intervals": int(data["usable_intervals"]),
                "duration_sec": float(data["duration_sec"]),
                "skip_reason": str(data["skip_reason"]),
                "error": "",
            }
    try:
        data_uv, ch_names, sfreq = load_edf(edf_path, cfg)
        if TARGET not in ch_names:
            payload = _empty_payload(sfreq, source, annotation, f"missing {TARGET}")
            _atomic_npz(cache_path, **payload)
            return {
                **base, "status": "skipped", "cache_hit": False,
                "n_epochs": 0, "artifact_rejected": 0, "usable_intervals": 0,
                "duration_sec": float(data_uv.shape[1] / sfreq),
                "skip_reason": f"missing {TARGET}", "error": "",
            }
        duration = data_uv.shape[1] / sfreq
        intervals = get_recording_intervals(row, cfg, duration)
        starts, rejected, usable_intervals = _accepted_epoch_starts(
            data_uv, sfreq, intervals, cfg,
        )
        if not starts:
            payload = _empty_payload(sfreq, source, annotation, "no accepted epochs")
            payload.update(
                duration_sec=np.asarray(duration),
                artifact_rejected=np.asarray(rejected, dtype=np.int64),
                usable_intervals=np.asarray(usable_intervals, dtype=np.int64),
            )
            _atomic_npz(cache_path, **payload)
            return {
                **base, "status": "skipped", "cache_hit": False,
                "n_epochs": 0, "artifact_rejected": rejected,
                "usable_intervals": usable_intervals,
                "duration_sec": float(duration), "skip_reason": "no accepted epochs",
                "error": "",
            }

        size = int(round(float(cfg["preprocessing"]["epoch_length_sec"]) * sfreq))
        target_index = ch_names.index(TARGET)
        n_phases = len(PHASES)
        n_bands = len(BANDS)
        freqs = None
        masks = None
        psd_raw_sum = None
        psd_specific_sum = np.zeros((n_phases, NPERSEG_PSD // 2 + 1), dtype=np.float64)
        psd_coherent_sum = np.zeros_like(psd_specific_sum)
        band_raw_sum = np.zeros(n_bands, dtype=np.float64)
        band_specific_sum = np.zeros((n_phases, n_bands), dtype=np.float64)
        band_coherent_sum = np.zeros((n_phases, n_bands), dtype=np.float64)
        share_sum = np.zeros((n_phases, n_bands), dtype=np.float64)
        share_count = np.zeros((n_phases, n_bands), dtype=np.float64)

        for start in starts:
            epoch = data_uv[:, start:start + size]
            epoch_freqs, raw_psd = _welch_psd(epoch[target_index], sfreq)
            if freqs is None:
                freqs = epoch_freqs
                masks = {
                    name: (freqs >= low) & (freqs <= high)
                    for name, (low, high) in BANDS.items()
                }
                psd_raw_sum = np.zeros_like(raw_psd)
            psd_raw_sum += raw_psd
            band_raw_sum += _band_powers(freqs, raw_psd, masks)
            coherent_all = _t4_coherent_all_phases(epoch, ch_names, cfg)
            for phase_index, coherent in enumerate(coherent_all):
                specific = epoch[target_index] - coherent
                _, coherent_psd = _welch_psd(coherent, sfreq)
                _, specific_psd = _welch_psd(specific, sfreq)
                psd_coherent_sum[phase_index] += coherent_psd
                psd_specific_sum[phase_index] += specific_psd
                spec_band = _band_powers(freqs, specific_psd, masks)
                coh_band = _band_powers(freqs, coherent_psd, masks)
                band_specific_sum[phase_index] += spec_band
                band_coherent_sum[phase_index] += coh_band
                denominator = spec_band + coh_band
                valid = denominator > np.finfo(float).eps
                share_sum[phase_index, valid] += coh_band[valid] / denominator[valid]
                share_count[phase_index, valid] += 1.0

        n_epochs = float(len(starts))
        psd_raw = psd_raw_sum / n_epochs
        psd_specific = psd_specific_sum / n_epochs
        psd_coherent = psd_coherent_sum / n_epochs
        band_power_raw = band_raw_sum / n_epochs
        band_power_specific = band_specific_sum / n_epochs
        band_power_coherent = band_coherent_sum / n_epochs
        share_epoch_mean = np.divide(
            share_sum, share_count,
            out=np.full_like(share_sum, np.nan), where=share_count > 0,
        )
        denominator = band_power_specific + band_power_coherent
        share_power_ratio = np.divide(
            band_power_coherent, denominator,
            out=np.full_like(band_power_coherent, np.nan),
            where=denominator > np.finfo(float).eps,
        )
        payload = {
            "freqs": freqs,
            "band_names": np.asarray(BAND_NAMES),
            "phase_labels": np.asarray(PHASE_LABELS),
            "phase_values": PHASE_VALUES,
            "psd_raw": psd_raw,
            "psd_specific": psd_specific,
            "psd_coherent": psd_coherent,
            "band_power_raw": band_power_raw,
            "band_power_specific": band_power_specific,
            "band_power_coherent": band_power_coherent,
            "share_epoch_mean": share_epoch_mean,
            "share_power_ratio": share_power_ratio,
            "n_epochs": np.asarray(len(starts), dtype=np.int64),
            "artifact_rejected": np.asarray(rejected, dtype=np.int64),
            "usable_intervals": np.asarray(usable_intervals, dtype=np.int64),
            "duration_sec": np.asarray(duration, dtype=np.float64),
            "sfreq": np.asarray(sfreq, dtype=np.float64),
            "source_size": np.asarray(source["size"], dtype=np.int64),
            "source_mtime_ns": np.asarray(source["mtime_ns"], dtype=np.int64),
            "annotation_size": np.asarray(annotation["size"], dtype=np.int64),
            "annotation_mtime_ns": np.asarray(annotation["mtime_ns"], dtype=np.int64),
            "skip_reason": np.asarray(""),
        }
        _atomic_npz(cache_path, **payload)
        return {
            **base, "status": "processed", "cache_hit": False,
            "n_epochs": len(starts), "artifact_rejected": rejected,
            "usable_intervals": usable_intervals,
            "duration_sec": float(duration), "skip_reason": "", "error": "",
        }
    except Exception as error:  # keep one bad recording from stopping the sweep
        return {
            **base, "status": "failed", "cache_hit": False,
            "n_epochs": 0, "artifact_rejected": 0, "usable_intervals": 0,
            "duration_sec": np.nan, "skip_reason": "",
            "error": f"{type(error).__name__}: {error}",
        }


# ───────────────────────────── aggregation ─────────────────────────────────

def _read_cache(cache_path: Path) -> dict[str, np.ndarray]:
    with np.load(cache_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _collect_recording_tables(
    rows: list[dict], cache_root: Path,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    metadata: list[dict] = []
    long_rows: list[dict] = []
    psd_store: dict[str, dict[str, np.ndarray]] = {}
    for row in rows:
        cache_path = cache_root / f"{row['record_cache_id']}.npz"
        if not cache_path.is_file():
            continue
        data = _read_cache(cache_path)
        n_epochs = int(data["n_epochs"])
        metadata.append({
            "dataset": row["dataset"],
            "patient_id": row["patient_id"],
            "recording_id": row["recording_id"],
            "evaluation_id": row["evaluation_id"],
            "class_name": row["class_name"],
            "label": int(row["label"]),
            "source_partition": row.get("source_partition", ""),
            "edf_path": row["edf_path"],
            "record_cache_id": row["record_cache_id"],
            "n_epochs": n_epochs,
            "artifact_rejected": int(data["artifact_rejected"]),
            "usable_intervals": int(data["usable_intervals"]),
            "duration_sec": float(data["duration_sec"]),
            "skip_reason": str(data["skip_reason"]),
        })
        if n_epochs == 0:
            continue
        key = f"{row['dataset']}::{row['record_cache_id']}"
        psd_store[key] = {
            "freqs": data["freqs"],
            "psd_raw": data["psd_raw"],
            "psd_specific": data["psd_specific"],
            "psd_coherent": data["psd_coherent"],
        }
        band_power_raw = data["band_power_raw"]
        band_power_specific = data["band_power_specific"]
        band_power_coherent = data["band_power_coherent"]
        share_epoch = data["share_epoch_mean"]
        share_ratio = data["share_power_ratio"]
        for phase_index, phase_label in enumerate(PHASE_LABELS):
            for band_index, band in enumerate(BAND_NAMES):
                long_rows.append({
                    "dataset": row["dataset"],
                    "patient_id": row["patient_id"],
                    "recording_id": row["recording_id"],
                    "class_name": row["class_name"],
                    "label": int(row["label"]),
                    "record_cache_id": row["record_cache_id"],
                    "phase": phase_label,
                    "phase_rad": float(PHASE_VALUES[phase_index]),
                    "band": band,
                    "power_raw": float(band_power_raw[band_index]),
                    "power_specific": float(band_power_specific[phase_index, band_index]),
                    "power_coherent": float(band_power_coherent[phase_index, band_index]),
                    "share_epoch_mean": float(share_epoch[phase_index, band_index]),
                    "share_power_ratio": float(share_ratio[phase_index, band_index]),
                })
    return pd.DataFrame(metadata), psd_store, pd.DataFrame(long_rows)


def _patient_tables(
    metadata: pd.DataFrame, band_table: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = band_table.merge(
        metadata[["dataset", "record_cache_id", "n_epochs"]],
        on=["dataset", "record_cache_id"], how="left", validate="many_to_one",
    )
    valid = valid[valid["n_epochs"] > 0]
    keys = ["dataset", "patient_id", "label", "class_name", "phase", "phase_rad", "band"]
    patient = (
        valid.groupby(keys, sort=True, as_index=False)
        .agg(
            share_epoch_mean=("share_epoch_mean", "mean"),
            share_power_ratio=("share_power_ratio", "mean"),
            power_raw=("power_raw", "mean"),
            power_specific=("power_specific", "mean"),
            power_coherent=("power_coherent", "mean"),
            n_recordings=("recording_id", "nunique"),
            n_epochs=("n_epochs", "sum"),
        )
    )
    return patient


def _class_summary(patient: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "class_name", "label", "phase", "phase_rad", "band"]
    rows = []
    for key, group in patient.groupby(keys, sort=True):
        values = group["share_epoch_mean"].to_numpy(float)
        values = values[np.isfinite(values)]
        record = dict(zip(keys, key))
        record["class_name"] = DATASETS[record["dataset"]]["classes"][record["label"]]
        rows.append({
            **record,
            "n_patients": int(len(values)),
            "share_mean": float(values.mean()) if len(values) else np.nan,
            "share_se": float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan,
            "share_sd": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
        })
    return pd.DataFrame(rows)


def _class_tests(patient: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, phase, phase_rad, band), group in patient.groupby(
        ["dataset", "phase", "phase_rad", "band"], sort=True,
    ):
        negative = group.loc[group["label"] == 0, "share_epoch_mean"].to_numpy(float)
        positive = group.loc[group["label"] == 1, "share_epoch_mean"].to_numpy(float)
        negative = negative[np.isfinite(negative)]
        positive = positive[np.isfinite(positive)]
        if len(negative) < 2 or len(positive) < 2:
            continue
        statistic, p_value = mannwhitneyu(positive, negative, alternative="two-sided")
        pooled = np.sqrt(
            ((len(positive) - 1) * positive.var(ddof=1) +
             (len(negative) - 1) * negative.var(ddof=1)) /
            max(1, len(positive) + len(negative) - 2)
        )
        effect = ((positive.mean() - negative.mean()) / pooled) if pooled > 0 else np.nan
        rows.append({
            "dataset": dataset, "phase": phase, "phase_rad": float(phase_rad),
            "band": band, "n_positive": len(positive), "n_negative": len(negative),
            "mean_positive": float(positive.mean()),
            "mean_negative": float(negative.mean()),
            "delta_positive_minus_negative": float(positive.mean() - negative.mean()),
            "cohens_d": float(effect),
            "mannwhitney_u": float(statistic), "p_value": float(p_value),
        })
    tests = pd.DataFrame(rows)
    if tests.empty:
        return tests
    for dataset, group in tests.groupby("dataset"):
        mask = tests["dataset"] == dataset
        p = tests.loc[mask, "p_value"].to_numpy(float)
        order = np.argsort(p)
        ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        adjusted = np.empty_like(p)
        adjusted[order] = np.minimum(1.0, ranked)
        tests.loc[mask, "p_fdr"] = adjusted
    return tests


def _psd_summary(
    metadata: pd.DataFrame, psd_store: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray]:
    # patient-level mean PSD, then class mean/SE
    patient_psd: dict[tuple[str, str], list[dict[str, np.ndarray]]] = {}
    for row in metadata.itertuples():
        key = f"{row.dataset}::{row.record_cache_id}"
        if key not in psd_store:
            continue
        patient_psd.setdefault((row.dataset, row.patient_id), []).append(psd_store[key])
    summary: dict[str, dict[str, np.ndarray]] = {}
    freqs = None
    for (dataset, patient_id), records in patient_psd.items():
        raw = np.mean([record["psd_raw"] for record in records], axis=0)
        specific = np.mean([record["psd_specific"] for record in records], axis=0)
        coherent = np.mean([record["psd_coherent"] for record in records], axis=0)
        freqs = records[0]["freqs"]
        class_name = metadata.loc[
            (metadata["dataset"] == dataset) & (metadata["patient_id"] == patient_id),
            "class_name",
        ].iloc[0]
        label = int(metadata.loc[
            (metadata["dataset"] == dataset) & (metadata["patient_id"] == patient_id),
            "label",
        ].iloc[0])
        bucket = summary.setdefault(dataset, {})
        bucket.setdefault("patient_ids", []).append(patient_id)
        bucket.setdefault("class_names", []).append(class_name)
        bucket.setdefault("labels", []).append(label)
        bucket.setdefault("raw", []).append(raw)
        bucket.setdefault("specific", []).append(specific)
        bucket.setdefault("coherent", []).append(coherent)
    for dataset, bucket in summary.items():
        bucket["raw"] = np.asarray(bucket["raw"], dtype=np.float64)
        bucket["specific"] = np.asarray(bucket["specific"], dtype=np.float64)
        bucket["coherent"] = np.asarray(bucket["coherent"], dtype=np.float64)
        bucket["labels"] = np.asarray(bucket["labels"], dtype=int)
        bucket["class_names"] = np.asarray(bucket["class_names"])
        bucket["patient_ids"] = np.asarray(bucket["patient_ids"])
    return summary, freqs


# ──────────────────────────────── figures ──────────────────────────────────

def _phase_display(label: str) -> str:
    return "π" if label == "pi" else label


def _figure_psd_for_dataset(
    dataset: str,
    bucket: dict[str, np.ndarray],
    freqs: np.ndarray,
    output: Path,
) -> None:
    visible = (freqs >= 0.5) & (freqs <= 40.0)
    positive = np.concatenate([
        bucket["raw"][:, visible].ravel(),
        bucket["coherent"][:, :, visible].ravel(),
    ])
    positive = positive[np.isfinite(positive) & (positive > 0)]
    if not positive.size:
        return
    lower = max(1e-5, float(np.percentile(positive, 0.1)) / 3.0)
    upper = float(np.percentile(positive, 99.9)) * 3.0
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), sharey=True)
    phase_colors = plt.cm.plasma(np.linspace(0.05, 0.88, len(PHASES)))
    title = DATASETS[dataset]["title"]
    for ax, (label, class_name) in zip(axes, DATASETS[dataset]["classes"].items()):
        mask = bucket["labels"] == label
        if not mask.any():
            ax.set_visible(False)
            continue
        raw = bucket["raw"][mask]
        coherent = bucket["coherent"][mask]
        raw_mean = raw.mean(axis=0)
        raw_se = (
            raw.std(axis=0, ddof=1) / np.sqrt(raw.shape[0])
            if raw.shape[0] > 1 else np.zeros_like(raw_mean)
        )
        ax.fill_between(freqs, np.maximum(raw_mean - raw_se, lower),
                        raw_mean + raw_se, color="black", alpha=0.12, linewidth=0)
        ax.plot(freqs, raw_mean, color="black", linewidth=2.0, linestyle="--",
                label="Raw")
        for phase_index, (phase_label, color) in enumerate(zip(PHASE_LABELS, phase_colors)):
            values = coherent[:, phase_index, :]
            mean = values.mean(axis=0)
            se = (
                values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
                if values.shape[0] > 1 else np.zeros_like(mean)
            )
            ax.fill_between(freqs, np.maximum(mean - se, lower), mean + se,
                            color=color, alpha=0.13, linewidth=0)
            ax.plot(freqs, mean, color=color, linewidth=1.5,
                    label=f"Coherent {_phase_display(phase_label)} rad")
        ax.set_xlim(0.5, 40.0)
        ax.set_ylim(lower, upper)
        ax.set_yscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 30, 40])
        ax.set_xlabel("频率 (Hz)")
        role = "负类" if label == 0 else "正类"
        ax.set_title(f"{title} — {class_name}（{role}，T4，n={int(mask.sum())} 被试）")
        ax.grid(alpha=0.25, which="both")
    axes[0].set_ylabel("PSD (µV²/Hz)，均值 ± 标准误（被试间）")
    legend_ax = axes[1] if axes[1].get_visible() else axes[0]
    legend_ax.legend(fontsize=8, ncol=2, loc="lower left")
    fig.suptitle("T4 导联 PSD：raw 与不同相位门限下的 coherent 分支", fontsize=13)
    fig.tight_layout()
    fig.savefig(output / DATASETS[dataset]["psd_figure"], dpi=180)
    plt.close(fig)


def _figure_psd(summary: dict[str, dict[str, np.ndarray]], freqs: np.ndarray,
                output: Path) -> None:
    for dataset in DATASETS:
        if dataset in summary:
            _figure_psd_for_dataset(dataset, summary[dataset], freqs, output)


def _figure_share(summary: pd.DataFrame, output: Path) -> None:
    finite = summary["share_mean"].to_numpy(float)
    finite = finite[np.isfinite(finite)]
    upper = max(1.02, min(1.2, np.ceil(1.05 * float(finite.max()) * 20.0) / 20.0)) if finite.size else 1.02
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), sharex=True, sharey=True)
    x = np.arange(len(PHASES))
    for row_index, dataset in enumerate(("tuab", "tuep")):
        for col_index, (label, class_name) in enumerate(DATASETS[dataset]["classes"].items()):
            ax = axes[row_index, col_index]
            subset = summary[(summary["dataset"] == dataset) & (summary["label"] == label)]
            if subset.empty:
                ax.set_visible(False)
                continue
            for band in BAND_NAMES:
                values = subset[subset["band"] == band].set_index("phase").loc[
                    list(PHASE_LABELS)
                ]
                mean = values["share_mean"].to_numpy(float)
                se = values["share_se"].to_numpy(float)
                color = BAND_COLORS[band]
                ax.fill_between(x, mean - se, mean + se, color=color, alpha=0.12,
                                linewidth=0)
                ax.plot(x, mean, color=color, marker="o", markersize=3.5,
                        linewidth=1.5, label=band)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{_phase_display(label)} rad" for label in PHASE_LABELS])
            ax.set_ylim(0.0, upper)
            role = "负类" if label == 0 else "正类"
            ax.set_title(f"{DATASETS[dataset]['title']} — {class_name}（{role}，"
                         f"n={int(subset['n_patients'].iloc[0])} 被试）")
            ax.grid(alpha=0.3)
            if col_index == 0:
                ax.set_ylabel("coherent 功率占比 = P_coh/(P_spec+P_coh)")
            if row_index == 1:
                ax.set_xlabel("phase gate 阈值")
    axes[0, 1].legend(fontsize=9, ncol=2, loc="lower right")
    fig.suptitle("T4 coherent 分支功率占比随 ECMAD 相位门限的变化", fontsize=13)
    fig.tight_layout()
    fig.savefig(output / "fig2_coherent_share_tuab_tuep.png", dpi=180)
    plt.close(fig)


def _figure_share_delta(summary: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    x = np.arange(len(PHASES))
    for ax, dataset in zip(axes, ("tuab", "tuep")):
        if dataset not in set(summary["dataset"]):
            ax.set_visible(False)
            continue
        positive = DATASETS[dataset]["positive"]
        negative = DATASETS[dataset]["negative"]
        for band in BAND_NAMES:
            pos = summary[(summary["dataset"] == dataset) &
                          (summary["label"] == 1) &
                          (summary["band"] == band)].set_index("phase").loc[
                              list(PHASE_LABELS)]
            neg = summary[(summary["dataset"] == dataset) &
                          (summary["label"] == 0) &
                          (summary["band"] == band)].set_index("phase").loc[
                              list(PHASE_LABELS)]
            delta = pos["share_mean"].to_numpy(float) - neg["share_mean"].to_numpy(float)
            se = np.sqrt(pos["share_se"].to_numpy(float) ** 2 +
                         neg["share_se"].to_numpy(float) ** 2)
            color = BAND_COLORS[band]
            ax.fill_between(x, delta - 1.96 * se, delta + 1.96 * se,
                            color=color, alpha=0.12, linewidth=0)
            ax.plot(x, delta, color=color, marker="o", markersize=3.5,
                    linewidth=1.5, label=band)
        ax.axhline(0, color="#444444", linewidth=0.9, linestyle=":")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{_phase_display(label)} rad" for label in PHASE_LABELS])
        ax.set_xlabel("phase gate 阈值")
        ax.set_title(f"{DATASETS[dataset]['title']}：{positive} − {negative}"
                     "（95% CI，基于标准误）")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Δ coherent 功率占比")
    axes[1].legend(fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(output / "fig3_coherent_share_class_difference.png", dpi=180)
    plt.close(fig)


# ──────────────────────────────── driver ───────────────────────────────────

def _dataset_index(dataset: str, data_root: Path, cfg: dict) -> pd.DataFrame:
    index = build_recording_index(cfg).sort_values("edf_path").reset_index(drop=True)
    index["record_cache_id"] = index["edf_path"].map(
        lambda path: _record_cache_id(dataset, Path(path), data_root)
    )
    if not index["record_cache_id"].is_unique:
        raise ValueError(f"Duplicate recording identity for {dataset}")
    if dataset == "tuab":
        mixed = index.groupby("patient_id")["label"].transform("nunique") > 1
        if mixed.any():
            print(f"TUAB: excluding {index.loc[mixed, 'patient_id'].nunique()} patients "
                  f"with conflicting recording labels ({int(mixed.sum())} recordings)",
                  flush=True)
        index = index.loc[~mixed].reset_index(drop=True)
    return index


def _run_jobs(jobs: list[tuple], workers: int, description: str) -> list[dict]:
    if workers == 1:
        return [_process_one(job) for job in tqdm(jobs, desc=description)]
    results: list[dict] = []
    with ProcessPoolExecutor(
        max_workers=min(workers, len(jobs)), mp_context=get_context("spawn"),
        initializer=_init_worker,
    ) as executor:
        futures = [executor.submit(_process_one, job) for job in jobs]
        with tqdm(total=len(futures), desc=description) as progress:
            for future in as_completed(futures):
                results.append(future.result())
                progress.update(1)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASETS), default=["tuab", "tuep"])
    parser.add_argument("--data-root-tuab", type=Path, default=None)
    parser.add_argument("--data-root-tuep", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results" / "coherent_psd_share")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None,
                        help="debug limit: at most this many recordings per dataset")
    parser.add_argument("--force", action="store_true",
                        help="ignore existing per-recording caches and recompute")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache_root = output / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    manifests: dict[str, dict] = {}
    for dataset in args.datasets:
        data_root = Path(
            getattr(args, f"data_root_{dataset}") or DATASETS[dataset]["default_root"]
        ).expanduser()
        if not Path(data_root).exists():
            raise FileNotFoundError(f"{dataset} data root does not exist: {data_root}")
        cfg = _load_dataset_config(dataset, Path(data_root))
        fingerprint = _fingerprint(dataset, cfg, Path(data_root))
        manifest_path = output / f"manifest_{dataset}.json"
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("fingerprint") != fingerprint and not args.force:
                raise ValueError(
                    f"{dataset} configuration changed since the existing cache; "
                    "re-run with --force or choose a new --output-dir"
                )
        index = _dataset_index(dataset, Path(data_root), cfg)
        if args.limit is not None:
            index = index.groupby("label", group_keys=False).head(args.limit).reset_index(drop=True)
        reads = index.to_dict("records")
        for row in reads:
            row["dataset"] = dataset
        cache_dir = cache_root / dataset
        cache_dir.mkdir(parents=True, exist_ok=True)
        jobs = [
            (row, cfg, cache_dir / f"{row['record_cache_id']}.npz", args.force)
            for row in reads
        ]
        print(f"{dataset}: {len(jobs)} recordings, {cfg['channels']['channel_groups']}",
              flush=True)
        results = _run_jobs(jobs, args.workers, f"{dataset} ECMAD T4 PSD")
        result_frame = pd.DataFrame(results)
        _atomic_csv(result_frame, output / f"recordings_{dataset}.csv")
        errors = result_frame[result_frame["status"] == "failed"]
        if not errors.empty:
            print(f"{dataset}: {len(errors)} failed recordings; see recordings_{dataset}.csv",
                  flush=True)
        manifest = {
            "dataset": dataset,
            "data_root": str(Path(data_root).resolve()),
            "fingerprint": fingerprint,
            "config": cfg,
            "phases": [[label, value] for label, value in PHASES],
            "target": TARGET,
            "n_recordings": len(reads),
            "n_patients": int(index["patient_id"].nunique()),
            "n_classes": index.groupby("label")["patient_id"].nunique().to_dict(),
            "protected_band_hz": cfg["wiener"].get("protected_band_hz"),
            "coherent_gate_enabled": cfg["wiener"].get("coherent_gate_enabled"),
        }
        _atomic_json(manifest, manifest_path)
        manifests[dataset] = manifest
        all_rows.extend(results)

    metadata_frames = []
    band_frames = []
    psd_store: dict[str, dict[str, np.ndarray]] = {}
    for dataset in args.datasets:
        cache_dir = cache_root / dataset
        dataset_rows = [row for row in all_rows if row.get("dataset") == dataset]
        meta, store, band = _collect_recording_tables(dataset_rows, cache_dir)
        metadata_frames.append(meta)
        band_frames.append(band)
        psd_store.update(store)
        _atomic_csv(meta, output / f"metadata_{dataset}.csv")
        _atomic_csv(band, output / f"band_share_by_recording_{dataset}.csv")
    metadata = pd.concat(metadata_frames, ignore_index=True) if metadata_frames else pd.DataFrame()
    band = pd.concat(band_frames, ignore_index=True) if band_frames else pd.DataFrame()
    if band.empty:
        print("No accepted epochs; nothing to aggregate", flush=True)
        return 1
    patient = _patient_tables(metadata, band)
    summary = _class_summary(patient)
    tests = _class_tests(patient)
    _atomic_csv(patient, output / "band_share_by_patient.csv")
    _atomic_csv(summary, output / "band_share_summary.csv")
    _atomic_csv(tests, output / "share_class_tests.csv")

    psd_summary, freqs = _psd_summary(metadata, psd_store)
    if freqs is not None:
        np.savez_compressed(
            output / "psd_summary.npz",
            freqs=freqs,
            phase_labels=np.asarray(PHASE_LABELS),
            **{
                f"{dataset}_{key}": np.asarray(value)
                for dataset, bucket in psd_summary.items()
                for key, value in bucket.items()
            },
        )
        # long class-level PSD table for downstream plotting/statistics
        psd_rows = []
        for dataset, bucket in psd_summary.items():
            for label, class_name in DATASETS[dataset]["classes"].items():
                mask = bucket["labels"] == label
                raw = bucket["raw"][mask]
                coherent = bucket["coherent"][mask]
                for signal_index, signal_name in enumerate(["raw"] + [
                    f"coherent_{label}" for label in PHASE_LABELS
                ]):
                    values = raw if signal_name == "raw" else coherent[:, signal_index - 1, :]
                    mean = values.mean(axis=0)
                    se = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
                    for frequency, mean_value, se_value in zip(freqs, mean, se):
                        psd_rows.append({
                            "dataset": dataset, "class_name": class_name,
                            "label": label, "signal": signal_name,
                            "frequency_hz": float(frequency),
                            "psd_mean": float(mean_value),
                            "psd_se": float(se_value),
                            "n_patients": int(mask.sum()),
                        })
        _atomic_csv(pd.DataFrame(psd_rows), output / "psd_summary.csv")

    if not args.no_plots and freqs is not None:
        _figure_psd(psd_summary, freqs, output)
        _figure_share(summary, output)
        _figure_share_delta(summary, output)

    _atomic_json({
        "datasets": args.datasets,
        "manifests": manifests,
        "phases": [[label, value] for label, value in PHASES],
        "bands": {name: list(limits) for name, limits in BANDS.items()},
        "target": TARGET,
        "epoch_rule": "non-overlapping artifact-rejected 20 s epochs",
        "protected_band_hz": None,
        "note": (
            "protected_band_hz disabled so the coherent branch is not forced to "
            "zero over 5-20 Hz; all other ECMAD settings match the shared phase sweep"
        ),
    }, output / "analysis_manifest.json")
    print(f"Wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
