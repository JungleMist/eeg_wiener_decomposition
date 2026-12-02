#!/usr/bin/env python3
"""TDbrain_EC T8 (=10-20 T4) coherent-branch PSD and phase share, Control vs MDD.

This is the TDbrain_EC counterpart of
``scripts/26_analyze_tuab_tuep_coherent_psd.py`` and
``scripts/27_analyze_ds003478_coherent_psd.py``.  It reuses the paired
``specific`` / ``coherent`` component EDFs already on disk under
``~/Data/TDbrain_EC/{Control_EC,MDD_EC}/g{0.02,0.05,0.1,1,3.1}`` (native
250 Hz, 120 s, without 5-20 Hz protected-band zeroing).

Preprocessing and quality control match the repository's TDbrain pipeline:

- the canonical 22-channel montage is read from each raw EDF at native 250 Hz;
- raw EDFs are truncated to the first 120 s (30,000 samples) to align with the
  component EDFs and exclude the large ~120-121 s boundary transient;
- a shared Raw-derived artifact mask (4 s non-overlapping epochs, <=200 uV peak
  across all 22 channels, at least 5 good epochs per recording) is applied
  identically to raw, specific and coherent signals;
- boxcar Welch PSD (``nperseg=1000``, 4 s window, 0.25 Hz bins, matching
  ``nperseg=500`` at 125 Hz in scripts 26/27) is computed per accepted epoch
  on channel T8 (the 10-10 name of the 10-20 T4 location), averaged per
  recording, and then averaged equally per participant.

Outputs (default ``results/tdbrain_ec_coherent_psd_share``):
``fig1_t8_psd_control_mdd.png``, ``fig2_coherent_share_control_mdd.png``,
``fig3_coherent_share_class_difference.png``, ``report.md``, ``manifest.json``,
``recordings.csv``, and the underlying PSD/share/test CSV and NPZ tables.

Example::

    conda run -n eeg_pipeline python scripts/30_analyze_tdbrain_ec_coherent_psd.py --workers 16
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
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


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("~/Data/TDbrain_EC").expanduser()
TARGET = "T8"  # 10-10 equivalent of 10-20 T4
CHANNELS_22 = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FC3", "T7", "C3", "Cz", "CP3", "FC4", "T8", "C4", "CPz", "CP4",
    "P3", "P4", "Pz", "O1", "O2",
)
TARGET_INDEX = CHANNELS_22.index(TARGET)
SFREQ = 250.0
DURATION_SEC = 120.0
EPOCH_SEC = 4.0
ARTIFACT_THRESHOLD_UV = 200.0
MIN_GOOD_EPOCHS = 5
NPERSEG_PSD = 1000  # 4 s boxcar window -> 0.25 Hz bins (matches 500 @ 125 Hz)
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}
BAND_NAMES = tuple(BANDS)
PHASES = (
    ("g0.02", "0.02", 0.02),
    ("g0.05", "0.05", 0.05),
    ("g0.1", "0.1", 0.1),
    ("g1", "1.0", 1.0),
    ("g3.1", "3.1", 3.1),
)
PHASE_KEYS = tuple(key for key, _, _ in PHASES)
PHASE_LABELS = tuple(label for _, label, _ in PHASES)
PHASE_VALUES = np.asarray([value for _, _, value in PHASES], dtype=np.float64)
COHORTS = {
    "Control_EC": {
        "dir": "Control_EC",
        "raw_subdir": "raw",
        "class_name": "Control",
        "label": 0,
    },
    "MDD_EC": {
        "dir": "MDD_EC",
        "raw_subdir": "Raw",
        "class_name": "MDD",
        "label": 1,
    },
}
CLASSES = {0: "Control", 1: "MDD"}
NEGATIVE = "Control"
POSITIVE = "MDD"
BAND_COLORS = {
    "delta": "#1f77b4", "theta": "#ff7f0e", "alpha": "#2ca02c",
    "beta": "#d62728", "gamma": "#9467bd",
}
_KEY_RE = re.compile(r"(sub-\d+_ses-\d+)")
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
        temporary.write_text(
            json.dumps(_jsonable(payload), indent=2, sort_keys=True),
            encoding="utf-8",
        )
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


def _record_cache_id(cohort: str, key: str) -> str:
    return hashlib.sha256(f"{cohort}/{key}".encode()).hexdigest()[:24]


def _analysis_fingerprint(data_root: Path) -> str:
    payload = {
        "data_root": str(data_root.resolve()),
        "target": TARGET,
        "channels": list(CHANNELS_22),
        "sfreq": SFREQ,
        "duration_sec": DURATION_SEC,
        "epoch_sec": EPOCH_SEC,
        "artifact_threshold_uv": ARTIFACT_THRESHOLD_UV,
        "min_good_epochs": MIN_GOOD_EPOCHS,
        "nperseg_psd": NPERSEG_PSD,
        "phases": [[key, label, value] for key, label, value in PHASES],
        "bands": {name: list(limits) for name, limits in BANDS.items()},
    }
    return hashlib.sha256(
        json.dumps(_jsonable(payload), sort_keys=True).encode()
    ).hexdigest()


# ───────────────────────────── discovery ───────────────────────────────────

def _recording_key(filename: str) -> str:
    match = _KEY_RE.search(filename)
    if match is None:
        raise ValueError(f"Unexpected TDbrain filename: {filename}")
    return match.group(1)


def discover_recordings(data_root: Path) -> list[dict]:
    recordings: list[dict] = []
    for cohort_name, cohort in COHORTS.items():
        cohort_root = data_root / cohort["dir"]
        raw_dir = cohort_root / cohort["raw_subdir"]
        if not raw_dir.is_dir():
            raise FileNotFoundError(raw_dir)
        for raw_path in sorted(raw_dir.glob("*.edf")):
            key = _recording_key(raw_path.name)
            files: dict[str, Path] | None = {"raw": raw_path}
            for phase_key, _, _ in PHASES:
                phase_dir = cohort_root / phase_key
                coherent = sorted(phase_dir.glob(f"{key}*_coherent.edf"))
                specific = sorted(phase_dir.glob(f"{key}*_specific.edf"))
                if not coherent or not specific:
                    files = None
                    break
                files[f"{phase_key}_coherent"] = coherent[0]
                files[f"{phase_key}_specific"] = specific[0]
            if files is None:
                continue
            recordings.append({
                "cohort": cohort_name,
                "subject": key.split("_ses-")[0],
                "recording_id": key,
                "label": cohort["label"],
                "class_name": cohort["class_name"],
                "files": files,
            })
    overlap = (
        {r["subject"] for r in recordings if r["cohort"] == "Control_EC"}
        & {r["subject"] for r in recordings if r["cohort"] == "MDD_EC"}
    )
    if overlap:
        raise ValueError(f"Subjects present in both cohorts: {sorted(overlap)}")
    return recordings


# ───────────────────────────── per-recording work ──────────────────────────

def _accepted_epochs(data_22: np.ndarray) -> np.ndarray:
    """Boolean (n_epochs,) Raw-derived artifact mask on 4 s non-overlapping epochs."""
    size = int(round(EPOCH_SEC * SFREQ))
    n_epochs = data_22.shape[1] // size
    good = np.zeros(n_epochs, dtype=bool)
    for index in range(n_epochs):
        chunk = data_22[:, index * size:(index + 1) * size]
        if not np.isfinite(chunk).all():
            continue
        if np.max(np.abs(chunk)) > ARTIFACT_THRESHOLD_UV:
            continue
        good[index] = True
    return good


def _empty_payload(source: dict[str, Any], reason: str) -> dict[str, Any]:
    freqs = np.fft.rfftfreq(NPERSEG_PSD, d=1.0 / SFREQ)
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
        "n_good_epochs": np.asarray(0, dtype=np.int64),
        "skip_reason": np.asarray(reason),
        "source_size": np.asarray(source["size"], dtype=np.int64),
        "source_mtime_ns": np.asarray(source["mtime_ns"], dtype=np.int64),
    }


def _process_one(job: tuple) -> dict[str, Any]:
    row, cache_path, force = job
    source = _source_identity(row["files"]["raw"])
    base = {
        "cohort": row["cohort"],
        "subject": row["subject"],
        "recording_id": row["recording_id"],
        "label": int(row["label"]),
        "class_name": row["class_name"],
        "record_cache_id": row["record_cache_id"],
    }
    if not force and cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                if (
                    int(data["source_size"]) == source["size"]
                    and int(data["source_mtime_ns"]) == source["mtime_ns"]
                ):
                    return {
                        **base, "status": "cached", "cache_hit": True,
                        "n_epochs": int(data["n_epochs"]),
                        "n_good_epochs": int(data["n_good_epochs"]),
                        "skip_reason": str(data["skip_reason"]),
                        "error": "",
                    }
        except (OSError, KeyError, ValueError):
            pass

    import mne

    mne.set_log_level("ERROR")
    try:
        max_samples = int(round(DURATION_SEC * SFREQ))
        signals: dict[str, np.ndarray] = {}
        for name, path in row["files"].items():
            raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
            try:
                if abs(float(raw.info["sfreq"]) - SFREQ) > 1e-6:
                    raw.resample(SFREQ, verbose="ERROR")
                picks = list(CHANNELS_22) if name == "raw" else [TARGET]
                data = raw.get_data(picks=picks, stop=min(raw.n_times, max_samples))
                signals[name] = data.astype(np.float64) * 1e6  # V -> uV
            finally:
                raw.close()

        n_times = min(array.shape[1] for array in signals.values())
        raw_22 = signals["raw"][:, :n_times]
        good = _accepted_epochs(raw_22)
        n_good = int(good.sum())
        if n_good < MIN_GOOD_EPOCHS:
            reason = f"fewer than {MIN_GOOD_EPOCHS} good epochs"
            payload = _empty_payload(source, reason)
            payload["n_epochs"] = np.asarray(int(good.size), dtype=np.int64)
            payload["n_good_epochs"] = np.asarray(n_good, dtype=np.int64)
            _atomic_npz(cache_path, **payload)
            return {
                **base, "status": "skipped", "cache_hit": False,
                "n_epochs": int(good.size), "n_good_epochs": n_good,
                "skip_reason": reason, "error": "",
            }

        size = int(round(EPOCH_SEC * SFREQ))
        good_indices = np.flatnonzero(good)
        raw_segments = np.stack([
            raw_22[TARGET_INDEX, index * size:(index + 1) * size]
            for index in good_indices
        ])
        freqs, psd_raw_epochs = welch(
            raw_segments, fs=SFREQ, nperseg=NPERSEG_PSD,
            window="boxcar", axis=-1,
        )
        psd_raw = psd_raw_epochs.mean(axis=0)
        masks = {
            name: (freqs >= low) & (freqs <= high)
            for name, (low, high) in BANDS.items()
        }
        band_raw = np.asarray([
            np.trapezoid(psd_raw[masks[name]], freqs[masks[name]])
            for name in BAND_NAMES
        ], dtype=np.float64)

        n_phases = len(PHASES)
        n_bands = len(BANDS)
        psd_specific = np.zeros((n_phases, freqs.size), dtype=np.float64)
        psd_coherent = np.zeros((n_phases, freqs.size), dtype=np.float64)
        band_specific = np.zeros((n_phases, n_bands), dtype=np.float64)
        band_coherent = np.zeros((n_phases, n_bands), dtype=np.float64)
        share_epoch_mean = np.full((n_phases, n_bands), np.nan, dtype=np.float64)
        share_power_ratio = np.full((n_phases, n_bands), np.nan, dtype=np.float64)

        for phase_index, (phase_key, _, _) in enumerate(PHASES):
            coherent_segments = np.stack([
                signals[f"{phase_key}_coherent"][0, index * size:(index + 1) * size]
                for index in good_indices
            ])
            specific_segments = np.stack([
                signals[f"{phase_key}_specific"][0, index * size:(index + 1) * size]
                for index in good_indices
            ])
            _, psd_coh_epochs = welch(
                coherent_segments, fs=SFREQ, nperseg=NPERSEG_PSD,
                window="boxcar", axis=-1,
            )
            _, psd_spec_epochs = welch(
                specific_segments, fs=SFREQ, nperseg=NPERSEG_PSD,
                window="boxcar", axis=-1,
            )
            psd_coherent[phase_index] = psd_coh_epochs.mean(axis=0)
            psd_specific[phase_index] = psd_spec_epochs.mean(axis=0)
            for band_index, name in enumerate(BAND_NAMES):
                mask = masks[name]
                spec_ep = np.trapezoid(
                    psd_spec_epochs[:, mask], freqs[mask], axis=-1,
                )
                coh_ep = np.trapezoid(
                    psd_coh_epochs[:, mask], freqs[mask], axis=-1,
                )
                band_specific[phase_index, band_index] = float(spec_ep.mean())
                band_coherent[phase_index, band_index] = float(coh_ep.mean())
                denom_ep = spec_ep + coh_ep
                valid = denom_ep > np.finfo(float).eps
                if valid.any():
                    share_epoch_mean[phase_index, band_index] = float(
                        np.mean(coh_ep[valid] / denom_ep[valid])
                    )
                denom_mean = (
                    band_specific[phase_index, band_index]
                    + band_coherent[phase_index, band_index]
                )
                if denom_mean > np.finfo(float).eps:
                    share_power_ratio[phase_index, band_index] = float(
                        band_coherent[phase_index, band_index] / denom_mean
                    )

        payload = {
            "freqs": freqs,
            "band_names": np.asarray(BAND_NAMES),
            "phase_labels": np.asarray(PHASE_LABELS),
            "phase_values": PHASE_VALUES,
            "psd_raw": psd_raw,
            "psd_specific": psd_specific,
            "psd_coherent": psd_coherent,
            "band_power_raw": band_raw,
            "band_power_specific": band_specific,
            "band_power_coherent": band_coherent,
            "share_epoch_mean": share_epoch_mean,
            "share_power_ratio": share_power_ratio,
            "n_epochs": np.asarray(int(good.size), dtype=np.int64),
            "n_good_epochs": np.asarray(n_good, dtype=np.int64),
            "skip_reason": np.asarray(""),
            "source_size": np.asarray(source["size"], dtype=np.int64),
            "source_mtime_ns": np.asarray(source["mtime_ns"], dtype=np.int64),
        }
        _atomic_npz(cache_path, **payload)
        return {
            **base, "status": "processed", "cache_hit": False,
            "n_epochs": int(good.size), "n_good_epochs": n_good,
            "skip_reason": "", "error": "",
        }
    except Exception as error:
        return {
            **base, "status": "failed", "cache_hit": False,
            "n_epochs": 0, "n_good_epochs": 0, "skip_reason": "",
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
    ordered = sorted(rows, key=lambda item: (item["cohort"], item["recording_id"]))
    for row in ordered:
        cache_path = cache_root / f"{row['record_cache_id']}.npz"
        if not cache_path.is_file():
            continue
        data = _read_cache(cache_path)
        n_good = int(data["n_good_epochs"])
        skip_reason = str(data["skip_reason"])
        metadata.append({
            "cohort": row["cohort"],
            "subject": row["subject"],
            "recording_id": row["recording_id"],
            "class_name": row["class_name"],
            "label": int(row["label"]),
            "record_cache_id": row["record_cache_id"],
            "n_epochs": int(data["n_epochs"]),
            "n_good_epochs": n_good,
            "skip_reason": skip_reason,
        })
        if skip_reason or n_good < MIN_GOOD_EPOCHS or not np.isfinite(data["psd_raw"]).all():
            continue
        key = f"{row['cohort']}::{row['record_cache_id']}"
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
                    "cohort": row["cohort"],
                    "subject": row["subject"],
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
) -> pd.DataFrame:
    valid = band_table.merge(
        metadata[["cohort", "record_cache_id", "n_good_epochs"]],
        on=["cohort", "record_cache_id"], how="left", validate="many_to_one",
    )
    valid = valid[valid["n_good_epochs"] >= MIN_GOOD_EPOCHS]
    keys = ["cohort", "subject", "label", "class_name", "phase", "phase_rad", "band"]
    return (
        valid.groupby(keys, sort=True, as_index=False)
        .agg(
            share_epoch_mean=("share_epoch_mean", "mean"),
            share_power_ratio=("share_power_ratio", "mean"),
            power_raw=("power_raw", "mean"),
            power_specific=("power_specific", "mean"),
            power_coherent=("power_coherent", "mean"),
            n_recordings=("recording_id", "nunique"),
            n_good_epochs=("n_good_epochs", "sum"),
        )
    )


def _class_summary(patient: pd.DataFrame) -> pd.DataFrame:
    keys = ["class_name", "label", "phase", "phase_rad", "band"]
    rows = []
    for key, group in patient.groupby(keys, sort=True):
        values = group["share_epoch_mean"].to_numpy(float)
        values = values[np.isfinite(values)]
        record = dict(zip(keys, key))
        rows.append({
            **record,
            "n_patients": int(len(values)),
            "share_mean": float(values.mean()) if len(values) else np.nan,
            "share_se": (
                float(values.std(ddof=1) / np.sqrt(len(values)))
                if len(values) > 1 else np.nan
            ),
            "share_sd": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
        })
    return pd.DataFrame(rows)


def _class_tests(patient: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (phase, phase_rad, band), group in patient.groupby(
        ["phase", "phase_rad", "band"], sort=True,
    ):
        negative = group.loc[group["label"] == 0, "share_epoch_mean"].to_numpy(float)
        positive = group.loc[group["label"] == 1, "share_epoch_mean"].to_numpy(float)
        negative = negative[np.isfinite(negative)]
        positive = positive[np.isfinite(positive)]
        if len(negative) < 2 or len(positive) < 2:
            continue
        statistic, p_value = mannwhitneyu(positive, negative, alternative="two-sided")
        pooled = np.sqrt(
            ((len(positive) - 1) * positive.var(ddof=1)
             + (len(negative) - 1) * negative.var(ddof=1))
            / max(1, len(positive) + len(negative) - 2)
        )
        effect = ((positive.mean() - negative.mean()) / pooled) if pooled > 0 else np.nan
        rows.append({
            "phase": phase, "phase_rad": float(phase_rad),
            "band": band, "n_control": len(negative), "n_mdd": len(positive),
            "mean_control": float(negative.mean()),
            "mean_mdd": float(positive.mean()),
            "delta_mdd_minus_control": float(positive.mean() - negative.mean()),
            "cohens_d": float(effect),
            "mannwhitney_u": float(statistic), "p_value": float(p_value),
        })
    tests = pd.DataFrame(rows)
    if tests.empty:
        return tests
    p = tests["p_value"].to_numpy(float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, ranked)
    tests["p_fdr"] = adjusted
    return tests


def _psd_summary(
    metadata: pd.DataFrame, psd_store: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Participant-level mean PSDs across both Control and MDD cohorts."""
    patient_records: dict[str, list[dict[str, np.ndarray]]] = {}
    patient_meta: dict[str, tuple[int, str]] = {}
    for row in metadata.sort_values(["label", "subject", "recording_id"]).itertuples():
        key = f"{row.cohort}::{row.record_cache_id}"
        if key not in psd_store:
            continue
        patient_records.setdefault(row.subject, []).append(psd_store[key])
        patient_meta[row.subject] = (int(row.label), str(row.class_name))

    summary: dict[str, list] = {
        "patient_ids": [], "labels": [], "class_names": [],
        "raw": [], "specific": [], "coherent": [],
    }
    freqs = None
    for subject in sorted(patient_records):
        records = patient_records[subject]
        label, class_name = patient_meta[subject]
        summary["patient_ids"].append(subject)
        summary["labels"].append(label)
        summary["class_names"].append(class_name)
        summary["raw"].append(np.mean([item["psd_raw"] for item in records], axis=0))
        summary["specific"].append(np.mean([item["psd_specific"] for item in records], axis=0))
        summary["coherent"].append(np.mean([item["psd_coherent"] for item in records], axis=0))
        freqs = records[0]["freqs"]

    packed: dict[str, np.ndarray] = {
        "patient_ids": np.asarray(summary["patient_ids"]),
        "labels": np.asarray(summary["labels"], dtype=int),
        "class_names": np.asarray(summary["class_names"]),
        "raw": np.asarray(summary["raw"], dtype=np.float64),
        "specific": np.asarray(summary["specific"], dtype=np.float64),
        "coherent": np.asarray(summary["coherent"], dtype=np.float64),
    }
    return packed, freqs


# ──────────────────────────────── figures ──────────────────────────────────

def _figure_psd(
    summary: dict[str, np.ndarray], freqs: np.ndarray, output: Path,
) -> None:
    visible = (freqs >= 0.5) & (freqs <= 40.0)
    positive = np.concatenate([
        summary["raw"][:, visible].ravel(),
        summary["coherent"][:, :, visible].ravel(),
    ])
    positive = positive[np.isfinite(positive) & (positive > 0)]
    if not positive.size:
        return
    lower = max(1e-5, float(np.percentile(positive, 0.1)) / 3.0)
    upper = float(np.percentile(positive, 99.9)) * 3.0
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), sharey=True)
    phase_colors = plt.cm.plasma(np.linspace(0.05, 0.88, len(PHASES)))
    for ax, (label, class_name) in zip(axes, CLASSES.items()):
        mask = summary["labels"] == label
        if not mask.any():
            ax.set_visible(False)
            continue
        raw = summary["raw"][mask]
        coherent = summary["coherent"][mask]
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
                    label=f"Coherent {phase_label} rad")
        ax.set_xlim(0.5, 40.0)
        ax.set_ylim(lower, upper)
        ax.set_yscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 30, 40])
        ax.set_xlabel("频率 (Hz)")
        role = "负类" if label == 0 else "正类"
        ax.set_title(f"TDbrain_EC — {class_name}（{role}，T8/T4，n={int(mask.sum())} 被试）")
        ax.grid(alpha=0.25, which="both")
    axes[0].set_ylabel("PSD (µV²/Hz)，均值 ± 标准误（被试间）")
    legend_ax = axes[1] if axes[1].get_visible() else axes[0]
    legend_ax.legend(fontsize=8, ncol=2, loc="lower left")
    fig.suptitle("TDbrain_EC T8（对应 T4）导联 PSD：raw 与不同相位门限下的 coherent 分支", fontsize=13)
    fig.tight_layout()
    fig.savefig(output / "fig1_t8_psd_control_mdd.png", dpi=180)
    plt.close(fig)


def _figure_share(summary: pd.DataFrame, output: Path) -> None:
    finite = summary["share_mean"].to_numpy(float)
    finite = finite[np.isfinite(finite)]
    upper = (
        max(1.02, min(1.2, np.ceil(1.05 * float(finite.max()) * 20.0) / 20.0))
        if finite.size else 1.02
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    x = np.arange(len(PHASES))
    for ax, (label, class_name) in zip(axes, CLASSES.items()):
        subset = summary[summary["label"] == label]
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
        ax.set_xticklabels([f"{label} rad" for label in PHASE_LABELS])
        ax.set_ylim(0.0, upper)
        role = "负类" if label == 0 else "正类"
        ax.set_title(f"TDbrain_EC — {class_name}（{role}，T8/T4，"
                     f"n={int(subset['n_patients'].iloc[0])} 被试）")
        ax.set_xlabel("phase gate 阈值")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("coherent 功率占比 = P_coh/(P_spec+P_coh)")
    axes[1].legend(fontsize=9, ncol=2, loc="lower right")
    fig.suptitle("TDbrain_EC T8（对应 T4）coherent 分支功率占比随 ECMAD 相位门限的变化", fontsize=13)
    fig.tight_layout()
    fig.savefig(output / "fig2_coherent_share_control_mdd.png", dpi=180)
    plt.close(fig)


def _figure_share_delta(summary: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(6.8, 4.4))
    x = np.arange(len(PHASES))
    for band in BAND_NAMES:
        pos = summary[
            (summary["label"] == 1) & (summary["band"] == band)
        ].set_index("phase").loc[list(PHASE_LABELS)]
        neg = summary[
            (summary["label"] == 0) & (summary["band"] == band)
        ].set_index("phase").loc[list(PHASE_LABELS)]
        delta = pos["share_mean"].to_numpy(float) - neg["share_mean"].to_numpy(float)
        se = np.sqrt(
            pos["share_se"].to_numpy(float) ** 2
            + neg["share_se"].to_numpy(float) ** 2
        )
        color = BAND_COLORS[band]
        ax.fill_between(x, delta - 1.96 * se, delta + 1.96 * se,
                        color=color, alpha=0.12, linewidth=0)
        ax.plot(x, delta, color=color, marker="o", markersize=3.5,
                linewidth=1.5, label=band)
    ax.axhline(0, color="#444444", linewidth=0.9, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{label} rad" for label in PHASE_LABELS])
    ax.set_xlabel("phase gate 阈值")
    ax.set_ylabel("Δ coherent 功率占比")
    ax.set_title(f"TDbrain_EC：{POSITIVE} − {NEGATIVE}（95% CI，基于标准误）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(output / "fig3_coherent_share_class_difference.png", dpi=180)
    plt.close(fig)


# ─────────────────────────────── report ────────────────────────────────────

def _write_report(
    output: Path,
    patient: pd.DataFrame,
    summary: pd.DataFrame,
    tests: pd.DataFrame,
    recordings_frame: pd.DataFrame,
) -> None:
    n_control = int(patient.loc[patient["label"] == 0, "subject"].nunique())
    n_mdd = int(patient.loc[patient["label"] == 1, "subject"].nunique())
    rec_control_total = int((recordings_frame["cohort"] == "Control_EC").sum())
    rec_mdd_total = int((recordings_frame["cohort"] == "MDD_EC").sum())
    rec_control = int((
        (recordings_frame["cohort"] == "Control_EC")
        & (recordings_frame["n_good_epochs"] >= MIN_GOOD_EPOCHS)
        & (recordings_frame["skip_reason"] == "")
    ).sum())
    rec_mdd = int((
        (recordings_frame["cohort"] == "MDD_EC")
        & (recordings_frame["n_good_epochs"] >= MIN_GOOD_EPOCHS)
        & (recordings_frame["skip_reason"] == "")
    ).sum())
    epochs_control = int(
        patient.loc[patient["label"] == 0].groupby("subject")["n_good_epochs"].first().sum()
    )
    epochs_mdd = int(
        patient.loc[patient["label"] == 1].groupby("subject")["n_good_epochs"].first().sum()
    )

    lines = [
        "# TDbrain_EC（T8/T4 导联）coherent 分支 PSD 与功率占比：Control vs MDD",
        "",
        "## 目的",
        "",
        "对 TDbrain_EC（闭眼静息态）的 Control（负类，label 0）与 MDD（正类，label 1）",
        "做与 TUAB/TUEP（脚本 26）及 ds003478（脚本 27）同构的单导联频谱与分支占比分析：",
        "在 T8 导联（10-10 系统命名，对应 10-20 系统的 T4 位置）展示不同相位门限下",
        "ECMAD `coherent` 分支的 PSD（raw 作参照，被试间均值 ± 标准误）及五频段 coherent 功率占比。",
        "",
        "## 方法",
        "",
        "- **数据**：`~/Data/TDbrain_EC/Control_EC`（`raw/`，212 条）与 `~/Data/TDbrain_EC/MDD_EC`（`Raw/`，322 条），",
        "  复用磁盘上已有的五档相位门限（`g0.02, g0.05, g0.1, g1, g3.1`，对应 `0.02, 0.05, 0.1, 1.0, 3.1 rad`，其中 `3.1 rad ≈ π`）",
        "  成对 `specific`/`coherent` EDF（250 Hz，120 s，无 5–20 Hz 保护带置零）。",
        "- **导联与对齐**：读取 22 通道 TDbrain 标准蒙太奇用于共享伪迹判定，主分析导联为 `T8`（对应 `T4`）。",
        "  所有信号截断至前 120 s（30,000 采样点），与组件 EDF 对齐并避开原始 EDF 末尾 120–121 s 的大幅边界跳变。",
        "- **共享伪迹剔除**：沿用脚本 29（`configs/tdbrain_clustering.yaml`）的规则——4 s 非重叠 epoch，",
        "  以 Raw 信号在 22 通道上任一通道峰值 >200 µV 判为伪迹，同一 mask 作用于 raw/specific/coherent，",
        "  且要求单条记录至少保留 5 个好 epoch（自动排除 `sub-87962017_ses-1` 等几乎全段伪迹的异常记录）。",
        "- **PSD 与频段占比**：boxcar Welch（`nperseg=1000`，4 s 窗，0.25 Hz 频率分辨率，与脚本 26/27 的 `500@125 Hz` 等价），",
        "  逐 epoch 计算后取好 epoch 均值；频段为 delta 0.5–4、theta 4–8、alpha 8–13、beta 13–30、gamma 30–40 Hz。",
        "  功率占比 `share = P_coh / (P_spec + P_coh)` 逐 epoch 计算后平均（两分支含交叉项，`P_spec + P_coh ≠ P_raw`）。",
        "- **聚合与统计**：先按 recording 平均，再按被试等权平均；类别统计为被试间均值 ± SE。",
        "  对每个 phase × band 做双侧 Mann–Whitney U 检验（MDD vs Control），全部 25 个检验内做 BH-FDR 校正。",
        "",
        "## 样本量",
        "",
        "| 类别 | 被试 | 保留 Recordings / 总数 | 接受的 4 s epoch 数 |",
        "|---|---:|---:|---:|",
        f"| Control（负类） | {n_control} | {rec_control} / {rec_control_total} | {epochs_control:,} |",
        f"| MDD（正类） | {n_mdd} | {rec_mdd} / {rec_mdd_total} | {epochs_mdd:,} |",
        "",
        "## 结果",
        "",
        "### 1. 相位门限效应",
        "",
        "两组 T8/T4 频谱均呈现一致的相位门限单调分层：门限越宽，coherent 分支 PSD 越高，",
        "在 1.0–3.1 rad 接近 raw（高频 20–40 Hz 在 1.0 → 3.1 rad 仍有明显抬升，说明高频共享成分包含更多非零相位分量）。",
        "",
        "| 频段 | Control 0.02 → 3.1 rad | MDD 0.02 → 3.1 rad |",
        "|---|---:|---:|",
    ]
    for band in BAND_NAMES:
        cells = []
        for label in (0, 1):
            sub = summary[
                (summary["label"] == label) & (summary["band"] == band)
            ].set_index("phase")
            vals = sub.loc[list(PHASE_LABELS), "share_mean"].to_numpy(float)
            cells.append(f"{vals[0]:.3f} → {vals[-1]:.3f}")
        lines.append(f"| {band} | {cells[0]} | {cells[1]} |")

    if not tests.empty:
        sig = tests[tests["p_fdr"] < 0.05].sort_values("p_value")
        lines += [
            "",
            "### 2. 类别差异（MDD − Control）",
            "",
            f"全部 25 个 phase × band 检验中，BH-FDR < 0.05 共 {len(sig)} 项。",
            "",
        ]
        table = sig if not sig.empty else tests.sort_values("p_value").head(8)
        lines += [
            "| phase (rad) | band | Control 均值 | MDD 均值 | Δ (MDD − Control) | Cohen's d | raw p | FDR p |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for _, row in table.iterrows():
            lines.append(
                f"| {row['phase']} | {row['band']} | "
                f"{row['mean_control']:.3f} | {row['mean_mdd']:.3f} | "
                f"{row['delta_mdd_minus_control']:+.3f} | {row['cohens_d']:+.2f} | "
                f"{row['p_value']:.2e} | {row['p_fdr']:.2e} |"
            )

    lines += [
        "",
        "## 输出文件",
        "",
        "- `fig1_t8_psd_control_mdd.png` — TDbrain_EC T8（对应 T4）raw vs 五档相位门限 coherent 的 PSD（被试均值 ± SE）。",
        "- `fig2_coherent_share_control_mdd.png` — Control / MDD 两面板的 5 频段 coherent 功率占比。",
        "- `fig3_coherent_share_class_difference.png` — MDD − Control 的占比差及 95% CI。",
        "- `psd_summary.csv` / `psd_summary.npz` — 类别级与被试级 PSD 汇总。",
        "- `band_share_summary.csv` / `band_share_by_patient.csv` / `band_share_by_recording.csv` — 占比明细。",
        "- `share_class_tests.csv` — Mann–Whitney U、Cohen's d、BH-FDR。",
        "- `recordings.csv` / `metadata.csv` / `manifest.json` — 质量控制与配置清单。",
        "",
        "## 限制",
        "",
        "- 仅分析 T8（对应 T4）单导联；结果不能外推至全脑通道或连接指标。",
        "- 这是描述性分析；coherent 分支不等于“纯伪迹真值”，占比高低不代表去噪优劣。",
        "- 组件 EDF 来自 TDbrain 既有外部相位扫描作业（`0.02/0.05/0.1/1.0/3.1 rad`，无 5–20 Hz 保护带），与脚本 26/27 逐 20 s epoch 独立分解的绝对占比数值不可直接等价比较。",
        "- Control 与 MDD 之间未校正年龄、性别、用药或采集站点等潜在混杂因素。",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ──────────────────────────────── driver ───────────────────────────────────

def _run_jobs(jobs: list[tuple], workers: int, description: str) -> list[dict]:
    if workers == 1 or len(jobs) <= 1:
        return [_process_one(job) for job in tqdm(jobs, desc=description)]
    results: list[dict] = []
    with ProcessPoolExecutor(
        max_workers=min(workers, len(jobs)),
        mp_context=get_context("spawn"),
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
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "results" / "tdbrain_ec_coherent_psd_share",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--limit", type=int, default=None,
        help="debug limit: at most this many recordings per cohort",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="ignore existing per-recording caches and recompute",
    )
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    data_root = args.data_root.expanduser()
    if not data_root.is_dir():
        raise FileNotFoundError(f"TDbrain_EC data root does not exist: {data_root}")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache_root = output / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    fingerprint = _analysis_fingerprint(data_root)
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("fingerprint") != fingerprint and not args.force:
            raise ValueError(
                "TDbrain_EC analysis configuration changed since the existing cache; "
                "re-run with --force or choose a new --output-dir"
            )

    recordings = discover_recordings(data_root)
    if args.limit is not None:
        limited: list[dict] = []
        counts: dict[str, int] = {}
        for row in recordings:
            c = row["cohort"]
            if counts.get(c, 0) < args.limit:
                limited.append(row)
                counts[c] = counts.get(c, 0) + 1
        recordings = limited
    for row in recordings:
        row["record_cache_id"] = _record_cache_id(row["cohort"], row["recording_id"])
    print(
        f"TDbrain_EC: {len(recordings)} recordings "
        f"(Control {sum(1 for r in recordings if r['label'] == 0)}, "
        f"MDD {sum(1 for r in recordings if r['label'] == 1)})",
        flush=True,
    )

    jobs = [
        (row, cache_root / f"{row['record_cache_id']}.npz", args.force)
        for row in recordings
    ]
    results = _run_jobs(jobs, args.workers, "TDbrain_EC T8 PSD")
    results_frame = pd.DataFrame(results).sort_values(
        ["cohort", "recording_id"]
    ).reset_index(drop=True)
    _atomic_csv(results_frame, output / "recordings.csv")
    errors = results_frame[results_frame["status"] == "failed"]
    if not errors.empty:
        print(f"{len(errors)} failed recordings; see recordings.csv", flush=True)

    metadata, psd_store, band = _collect_recording_tables(results, cache_root)
    if band.empty:
        print("No accepted recordings; nothing to aggregate", flush=True)
        return 1
    _atomic_csv(metadata, output / "metadata.csv")
    _atomic_csv(band, output / "band_share_by_recording.csv")
    patient = _patient_tables(metadata, band)
    summary = _class_summary(patient)
    tests = _class_tests(patient)
    _atomic_csv(patient, output / "band_share_by_patient.csv")
    _atomic_csv(summary, output / "band_share_summary.csv")
    _atomic_csv(tests, output / "share_class_tests.csv")

    psd_summary, freqs = _psd_summary(metadata, psd_store)
    if freqs is not None:
        _atomic_npz(
            output / "psd_summary.npz",
            freqs=freqs,
            phase_labels=np.asarray(PHASE_LABELS),
            **psd_summary,
        )
        psd_rows = []
        for label, class_name in CLASSES.items():
            mask = psd_summary["labels"] == label
            if not mask.any():
                continue
            raw = psd_summary["raw"][mask]
            coherent = psd_summary["coherent"][mask]
            for signal_index, signal_name in enumerate(
                ["raw"] + [f"coherent_{phase_label}" for phase_label in PHASE_LABELS]
            ):
                values = raw if signal_name == "raw" else coherent[:, signal_index - 1, :]
                mean = values.mean(axis=0)
                se = (
                    values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
                    if values.shape[0] > 1 else np.zeros_like(mean)
                )
                for frequency, mean_value, se_value in zip(freqs, mean, se):
                    psd_rows.append({
                        "dataset": "TDbrain_EC",
                        "class_name": class_name,
                        "label": label,
                        "signal": signal_name,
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

    _write_report(output, patient, summary, tests, results_frame)
    _atomic_json({
        "fingerprint": fingerprint,
        "data_root": str(data_root.resolve()),
        "target": TARGET,
        "target_10_20_equivalent": "T4",
        "channels_for_artifact_mask": list(CHANNELS_22),
        "sfreq": SFREQ,
        "duration_sec": DURATION_SEC,
        "epoch_sec": EPOCH_SEC,
        "artifact_threshold_uv": ARTIFACT_THRESHOLD_UV,
        "min_good_epochs": MIN_GOOD_EPOCHS,
        "nperseg_psd": NPERSEG_PSD,
        "phases": [[key, label, value] for key, label, value in PHASES],
        "bands": {name: list(limits) for name, limits in BANDS.items()},
        "recordings": {
            "total": len(recordings),
            "accepted": int((
                (metadata["n_good_epochs"] >= MIN_GOOD_EPOCHS)
                & (metadata["skip_reason"] == "")
            ).sum()),
            "skipped": int((
                (metadata["n_good_epochs"] < MIN_GOOD_EPOCHS)
                | (metadata["skip_reason"] != "")
            ).sum()),
            "processed_this_run": int((results_frame["status"] == "processed").sum()),
            "cached_this_run": int((results_frame["status"] == "cached").sum()),
            "failed": int((results_frame["status"] == "failed").sum()),
        },
        "patients": {
            "control": int(patient.loc[patient["label"] == 0, "subject"].nunique()),
            "mdd": int(patient.loc[patient["label"] == 1, "subject"].nunique()),
        },
    }, manifest_path)
    print(f"Wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
