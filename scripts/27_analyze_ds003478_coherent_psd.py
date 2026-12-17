#!/usr/bin/env python3
"""T4 coherent-branch PSD and phase share for ds003478 (subclinical depression).

This is the ds003478 counterpart of
``scripts/26_analyze_tuab_tuep_coherent_psd.py``.  It reuses the existing
artifact-rejected 20 s raw-epoch cache under ``cache/ecmad_cache/epochs``
(produced by ``scripts/ds003478_ecmad.py``), recomputes the T4 specific/coherent
branches for the ds003478 phase grid plus pi with the same ECMAD settings,
and writes an independent result bundle.

Classes come from ``cache/ecmad_cache/recordings.csv``: label 0 = healthy
(negative) and label 1 = depressing (positive); subjects with BDI between
the configured healthy/depressing thresholds are excluded by that cache.
``wiener.protected_band_hz`` is disabled so alpha/beta coherent shares are
not structurally zero, matching the TUAB/TUEP script-26 analysis.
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
    ("0.02", 0.02),
    ("0.05", 0.05),
    ("0.1", 0.1),
    ("1.0", 1.0),
    ("pi", np.pi),
)
PHASE_LABELS = tuple(label for label, _ in PHASES)
PHASE_VALUES = np.asarray([value for _, value in PHASES], dtype=np.float64)
CLASSES = {0: "Healthy", 1: "Depressing"}
NEGATIVE = "Healthy"
POSITIVE = "Depressing"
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
    from threadpoolctl import threadpool_limits

    _LIMITER = threadpool_limits(limits=1)


# ───────────────────────────── decomposition ───────────────────────────────

def _t4_all_phases(
    epoch: np.ndarray, ch_names: list[str], cfg: dict, phases: tuple[tuple[str, float], ...],
) -> np.ndarray:
    """Return T4 coherent waveforms for every phase threshold in one pass.

    T4 occurs in exactly one ds003478 channel group, so one cross-PSD and one
    coherence score are sufficient; each phase gate then reuses the base
    Wiener coefficients.  Arithmetic matches one ``decompose_epoch`` call per
    threshold.
    """
    groups = [group for group in cfg["channels"]["channel_groups"] if TARGET in group]
    target_index = ch_names.index(TARGET)
    n_times = epoch.shape[1]
    output = np.zeros((len(phases), n_times), dtype=np.float64)
    if len(groups) != 1 or any(channel not in ch_names for channel in groups[0]):
        return output
    group = groups[0]
    indices = [ch_names.index(channel) for channel in group]
    local_target = group.index(TARGET)
    group_data = epoch[indices]
    sfreq = float(cfg["preprocessing"]["target_sfreq"])
    nperseg = int(cfg["wiener"]["nperseg"])
    freqs, _ = welch(epoch[0], fs=sfreq, nperseg=nperseg, window="boxcar")
    _, frequency_mask = build_frequency_masks(freqs, cfg["wiener"]["freq_band"], None)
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
    for phase_index, (_, threshold) in enumerate(phases):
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


def _band_powers(freqs: np.ndarray, psd: np.ndarray,
                 masks: dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray([
        np.trapezoid(psd[masks[name]], freqs[masks[name]]) for name in BAND_NAMES
    ], dtype=np.float64)


# ───────────────────────────── per recording ───────────────────────────────

def _process_one(job: tuple) -> dict[str, Any]:
    row, cfg, cache_path, phase_tuple, force = job
    base = {
        "recording_id": row["recording_id"],
        "participant_id": row["participant_id"],
        "class_name": row["class_name"],
        "label": int(row["label"]),
        "split": row.get("split", ""),
        "n_epochs_expected": int(row["n_epochs"]),
    }
    if not force and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as data:
            if int(data["n_epochs"]) == int(row["n_epochs"]):
                return {**base, "status": "cached", "n_epochs": int(data["n_epochs"])}
    source = Path(row["epoch_path"])
    try:
        with np.load(source, allow_pickle=False) as data:
            raw = np.asarray(data["raw"], dtype=np.float64)
            starts = np.asarray(data["starts"], dtype=np.int64)
        if raw.shape[0] != int(row["n_epochs"]):
            raise ValueError(
                f"Epoch count mismatch in {source}: {raw.shape[0]} != {row['n_epochs']}"
            )
        ch_names = [str(name) for name in cfg["channels"]["standard_19"]]
        if TARGET not in ch_names or any(name not in ch_names for name in _target_group(cfg)):
            raise ValueError(f"Missing T4 group channel in {source}")
        target_index = ch_names.index(TARGET)
        sfreq = float(cfg["preprocessing"]["target_sfreq"])
        n_epochs = raw.shape[0]
        freqs = None
        masks = None
        psd_raw_sum = None
        psd_specific_sum = np.zeros((len(phase_tuple), NPERSEG_PSD // 2 + 1))
        psd_coherent_sum = np.zeros_like(psd_specific_sum)
        band_raw_sum = np.zeros(len(BANDS))
        band_specific_sum = np.zeros((len(phase_tuple), len(BANDS)))
        band_coherent_sum = np.zeros((len(phase_tuple), len(BANDS)))
        share_sum = np.zeros((len(phase_tuple), len(BANDS)))
        share_count = np.zeros((len(phase_tuple), len(BANDS)))
        for epoch in raw:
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
            coherent_all = _t4_all_phases(epoch, ch_names, cfg, phase_tuple)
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
        _atomic_npz(
            cache_path,
            freqs=freqs,
            phase_labels=np.asarray(PHASE_LABELS),
            phase_values=PHASE_VALUES,
            band_names=np.asarray(BAND_NAMES),
            psd_raw=psd_raw,
            psd_specific=psd_specific,
            psd_coherent=psd_coherent,
            band_power_raw=band_power_raw,
            band_power_specific=band_power_specific,
            band_power_coherent=band_power_coherent,
            share_epoch_mean=share_epoch_mean,
            share_power_ratio=share_power_ratio,
            n_epochs=np.asarray(n_epochs, dtype=np.int64),
            starts=starts,
        )
        return {**base, "status": "processed", "n_epochs": n_epochs}
    except Exception as error:  # noqa: BLE001 - keep one bad recording from stopping the run
        return {**base, "status": "failed", "n_epochs": 0,
                "error": f"{type(error).__name__}: {error}"}


def _target_group(cfg: dict) -> list[str]:
    return next(group for group in cfg["channels"]["channel_groups"] if TARGET in group)


# ───────────────────────────── aggregation ─────────────────────────────────

def _load_table(path: Path, columns: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, usecols=columns)


def _recording_tables(rows: pd.DataFrame, cache_root: Path) -> tuple[pd.DataFrame, dict]:
    metadata = []
    long_rows = []
    psd_store = {}
    for row in rows.itertuples():
        path = cache_root / f"{row.recording_id}.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            n_epochs = int(data["n_epochs"])
            metadata.append({
                "recording_id": row.recording_id,
                "participant_id": row.participant_id,
                "class_name": row.class_name,
                "label": int(row.label),
                "split": row.split,
                "n_epochs": n_epochs,
            })
            psd_store[row.recording_id] = {
                "freqs": data["freqs"],
                "psd_raw": data["psd_raw"],
                "psd_specific": data["psd_specific"],
                "psd_coherent": data["psd_coherent"],
            }
            band_raw = data["band_power_raw"]
            band_spec = data["band_power_specific"]
            band_coh = data["band_power_coherent"]
            share_epoch = data["share_epoch_mean"]
            share_ratio = data["share_power_ratio"]
            for phase_index, phase_label in enumerate(PHASE_LABELS):
                for band_index, band in enumerate(BAND_NAMES):
                    long_rows.append({
                        "recording_id": row.recording_id,
                        "participant_id": row.participant_id,
                        "class_name": row.class_name,
                        "label": int(row.label),
                        "split": row.split,
                        "phase": phase_label,
                        "phase_rad": float(PHASE_VALUES[phase_index]),
                        "band": band,
                        "power_raw": float(band_raw[band_index]),
                        "power_specific": float(band_spec[phase_index, band_index]),
                        "power_coherent": float(band_coh[phase_index, band_index]),
                        "share_epoch_mean": float(share_epoch[phase_index, band_index]),
                        "share_power_ratio": float(share_ratio[phase_index, band_index]),
                    })
    return pd.DataFrame(metadata), pd.DataFrame(long_rows), psd_store


def _patient_tables(band: pd.DataFrame) -> pd.DataFrame:
    keys = ["participant_id", "label", "class_name", "phase", "phase_rad", "band"]
    return band.groupby(keys, sort=True, as_index=False).agg(
        share_epoch_mean=("share_epoch_mean", "mean"),
        share_power_ratio=("share_power_ratio", "mean"),
        power_raw=("power_raw", "mean"),
        power_specific=("power_specific", "mean"),
        power_coherent=("power_coherent", "mean"),
        n_recordings=("recording_id", "nunique"),
    )


def _class_summary(patient: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (label, phase, phase_rad, band), group in patient.groupby(
        ["label", "phase", "phase_rad", "band"], sort=True,
    ):
        values = group["share_epoch_mean"].to_numpy(float)
        values = values[np.isfinite(values)]
        rows.append({
            "label": int(label), "class_name": CLASSES[int(label)],
            "phase": phase, "phase_rad": float(phase_rad), "band": band,
            "n_patients": int(len(values)),
            "share_mean": float(values.mean()) if len(values) else np.nan,
            "share_se": float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan,
            "share_sd": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
        })
    return pd.DataFrame(rows)


def _class_tests(patient: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (phase, phase_rad, band), group in patient.groupby(
        ["phase", "phase_rad", "band"], sort=True,
    ):
        neg = group.loc[group["label"] == 0, "share_epoch_mean"].to_numpy(float)
        pos = group.loc[group["label"] == 1, "share_epoch_mean"].to_numpy(float)
        neg = neg[np.isfinite(neg)]
        pos = pos[np.isfinite(pos)]
        if len(neg) < 2 or len(pos) < 2:
            continue
        statistic, p_value = mannwhitneyu(pos, neg, alternative="two-sided")
        pooled = np.sqrt(
            ((len(pos) - 1) * pos.var(ddof=1) + (len(neg) - 1) * neg.var(ddof=1)) /
            max(1, len(pos) + len(neg) - 2)
        )
        rows.append({
            "phase": phase, "phase_rad": float(phase_rad), "band": band,
            "n_positive": len(pos), "n_negative": len(neg),
            "mean_positive": float(pos.mean()), "mean_negative": float(neg.mean()),
            "delta_positive_minus_negative": float(pos.mean() - neg.mean()),
            "cohens_d": float((pos.mean() - neg.mean()) / pooled) if pooled > 0 else np.nan,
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


def _psd_summary(records: pd.DataFrame, psd_store: dict) -> tuple[dict, np.ndarray]:
    patient_psd = {}
    for row in records.itertuples():
        if row.recording_id not in psd_store:
            continue
        patient_psd.setdefault(row.participant_id, []).append(psd_store[row.recording_id])
    labels = records.drop_duplicates("participant_id").set_index("participant_id")["label"]
    summary = {"patient_ids": [], "labels": [], "raw": [], "specific": [], "coherent": []}
    freqs = None
    for participant_id, items in patient_psd.items():
        summary["patient_ids"].append(participant_id)
        summary["labels"].append(int(labels.loc[participant_id]))
        summary["raw"].append(np.mean([item["psd_raw"] for item in items], axis=0))
        summary["specific"].append(np.mean([item["psd_specific"] for item in items], axis=0))
        summary["coherent"].append(np.mean([item["psd_coherent"] for item in items], axis=0))
        freqs = items[0]["freqs"]
    for key in ("raw", "specific", "coherent"):
        summary[key] = np.asarray(summary[key], dtype=np.float64)
    summary["labels"] = np.asarray(summary["labels"], dtype=int)
    summary["patient_ids"] = np.asarray(summary["patient_ids"])
    return summary, freqs


# ──────────────────────────────── figures ──────────────────────────────────

def _phase_display(label: str) -> str:
    return "π" if label == "pi" else label


def _figure_psd(summary: dict, freqs: np.ndarray, output: Path) -> None:
    visible = (freqs >= 0.5) & (freqs <= 40.0)
    positive = np.concatenate([
        summary["raw"][:, visible].ravel(),
        summary["coherent"][:, :, visible].ravel(),
    ])
    positive = positive[np.isfinite(positive) & (positive > 0)]
    lower = max(1e-5, float(np.percentile(positive, 0.1)) / 3.0)
    upper = float(np.percentile(positive, 99.9)) * 3.0
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), sharey=True)
    phase_colors = plt.cm.plasma(np.linspace(0.05, 0.88, len(PHASES)))
    for ax, (label, class_name) in zip(axes, CLASSES.items()):
        mask = summary["labels"] == label
        raw = summary["raw"][mask]
        coherent = summary["coherent"][mask]
        raw_mean = raw.mean(axis=0)
        raw_se = raw.std(axis=0, ddof=1) / np.sqrt(raw.shape[0])
        ax.fill_between(freqs, np.maximum(raw_mean - raw_se, lower), raw_mean + raw_se,
                        color="black", alpha=0.12, linewidth=0)
        ax.plot(freqs, raw_mean, color="black", linewidth=2.0, linestyle="--", label="Raw")
        for phase_index, (phase_label, color) in enumerate(zip(PHASE_LABELS, phase_colors)):
            values = coherent[:, phase_index, :]
            mean = values.mean(axis=0)
            se = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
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
        ax.set_title(f"ds003478 — {class_name}（{role}，T4，n={int(mask.sum())} 被试）")
        ax.grid(alpha=0.25, which="both")
    axes[0].set_ylabel("PSD (µV²/Hz)，均值 ± 标准误（被试间）")
    axes[1].legend(fontsize=8, ncol=2, loc="lower left")
    fig.suptitle("ds003478 T4 导联 PSD：raw 与不同相位门限下的 coherent 分支", fontsize=13)
    fig.tight_layout()
    fig.savefig(output / "fig1_t4_psd_healthy_depressing.png", dpi=180)
    plt.close(fig)


def _figure_share(summary: pd.DataFrame, output: Path) -> None:
    finite = summary["share_mean"].to_numpy(float)
    finite = finite[np.isfinite(finite)]
    upper = max(1.02, min(1.2, np.ceil(1.05 * float(finite.max()) * 20.0) / 20.0)) if finite.size else 1.02
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    x = np.arange(len(PHASES))
    for ax, (label, class_name) in zip(axes, CLASSES.items()):
        subset = summary[summary["label"] == label]
        for band in BAND_NAMES:
            values = subset[subset["band"] == band].set_index("phase").loc[list(PHASE_LABELS)]
            mean = values["share_mean"].to_numpy(float)
            se = values["share_se"].to_numpy(float)
            color = BAND_COLORS[band]
            ax.fill_between(x, mean - se, mean + se, color=color, alpha=0.12, linewidth=0)
            ax.plot(x, mean, color=color, marker="o", markersize=3.5,
                    linewidth=1.5, label=band)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{_phase_display(label)} rad" for label in PHASE_LABELS])
        ax.set_ylim(0.0, upper)
        role = "负类" if label == 0 else "正类"
        ax.set_title(f"ds003478 — {class_name}（{role}，n={int(subset['n_patients'].iloc[0])} 被试）")
        ax.set_xlabel("phase gate 阈值")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("coherent 功率占比 = P_coh/(P_spec+P_coh)")
    axes[1].legend(fontsize=9, ncol=2, loc="lower right")
    fig.suptitle("ds003478 T4 coherent 分支功率占比随相位门限的变化", fontsize=13)
    fig.tight_layout()
    fig.savefig(output / "fig2_coherent_share_healthy_depressing.png", dpi=180)
    plt.close(fig)


def _figure_share_delta(summary: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = np.arange(len(PHASES))
    for band in BAND_NAMES:
        pos = summary[(summary["label"] == 1) & (summary["band"] == band)].set_index("phase").loc[list(PHASE_LABELS)]
        neg = summary[(summary["label"] == 0) & (summary["band"] == band)].set_index("phase").loc[list(PHASE_LABELS)]
        delta = pos["share_mean"].to_numpy(float) - neg["share_mean"].to_numpy(float)
        se = np.sqrt(pos["share_se"].to_numpy(float) ** 2 + neg["share_se"].to_numpy(float) ** 2)
        color = BAND_COLORS[band]
        ax.fill_between(x, delta - 1.96 * se, delta + 1.96 * se, color=color, alpha=0.12, linewidth=0)
        ax.plot(x, delta, color=color, marker="o", markersize=3.5, linewidth=1.5, label=band)
    ax.axhline(0, color="#444444", linewidth=0.9, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{_phase_display(label)} rad" for label in PHASE_LABELS])
    ax.set_xlabel("phase gate 阈值")
    ax.set_ylabel("Δ coherent 功率占比")
    ax.set_title(f"ds003478：{POSITIVE} − {NEGATIVE}（95% CI，基于标准误）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(output / "fig3_coherent_share_class_difference.png", dpi=180)
    plt.close(fig)


# ──────────────────────────────── driver ───────────────────────────────────

def _run_jobs(jobs: list[tuple], workers: int, description: str) -> list[dict]:
    if workers == 1:
        return [_process_one(job) for job in tqdm(jobs, desc=description)]
    results = []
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
    parser.add_argument("--cache-dir", type=Path,
                        default=ROOT / "cache" / "ecmad_cache")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results" / "ds003478_coherent_psd_share")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cache_dir = args.cache_dir.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    epoch_root = cache_dir / "epochs"
    recordings = pd.read_csv(cache_dir / "recordings.csv")
    recordings = recordings[recordings["label"].isin([0, 1])].reset_index(drop=True)
    recordings["epoch_path"] = recordings["recording_id"].map(
        lambda recording: str(epoch_root / f"{recording}.npz")
    )
    missing = [path for path in recordings["epoch_path"] if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing raw epoch caches: {missing[:3]} ... ({len(missing)})")
    if args.limit is not None:
        recordings = recordings.groupby("label", group_keys=False).head(args.limit)

    cfg = load_config(ROOT / "configs" / "ds003478_ecmad.yaml")
    cfg["wiener"]["mode"] = "phasegated"
    cfg["wiener"]["coherent_gate_enabled"] = False
    cfg["wiener"]["protected_band_hz"] = None
    manifest_payload = {
        "dataset": "ds003478",
        "cache_dir": str(cache_dir),
        "phases": [[label, value] for label, value in PHASES],
        "target": TARGET,
        "channel_groups": cfg["channels"]["channel_groups"],
        "standard_19": cfg["channels"]["standard_19"],
        "wiener": cfg["wiener"],
        "classes": CLASSES,
        "note": "protected_band_hz disabled for full-alpha/beta branch characterization",
    }
    fingerprint = hashlib.sha256(
        json.dumps(_jsonable(manifest_payload), sort_keys=True).encode()
    ).hexdigest()
    manifest_path = output / "manifest.json"
    if manifest_path.is_file() and not args.force:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("fingerprint") != fingerprint:
            raise ValueError("Configuration changed; use --force or a new --output-dir")

    print(f"ds003478: {len(recordings)} recordings, "
          f"{recordings.participant_id.nunique()} subjects, phases={PHASE_LABELS}",
          flush=True)
    cache_root = output / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    phase_tuple = tuple(PHASES)
    jobs = [
        (row._asdict(), cfg, cache_root / f"{row.recording_id}.npz", phase_tuple, args.force)
        for row in recordings.itertuples()
    ]
    results = _run_jobs(jobs, args.workers, "ds003478 ECMAD T4 PSD")
    result_frame = pd.DataFrame(results)
    _atomic_csv(result_frame, output / "recordings.csv")
    failures = result_frame[result_frame["status"] == "failed"]
    if not failures.empty:
        print(f"{len(failures)} recordings failed; see recordings.csv", flush=True)

    metadata, band, psd_store = _recording_tables(recordings.assign(
        split=recordings.get("split", ""),
    ), cache_root)
    if band.empty:
        raise ValueError("No valid ds003478 recordings")
    patient = _patient_tables(band)
    summary = _class_summary(patient)
    tests = _class_tests(patient)
    _atomic_csv(band, output / "band_share_by_recording.csv")
    _atomic_csv(patient, output / "band_share_by_patient.csv")
    _atomic_csv(summary, output / "band_share_summary.csv")
    _atomic_csv(tests, output / "share_class_tests.csv")

    psd_summary, freqs = _psd_summary(metadata, psd_store)
    np.savez_compressed(
        output / "psd_summary.npz",
        freqs=freqs,
        phase_labels=np.asarray(PHASE_LABELS),
        **psd_summary,
    )
    psd_rows = []
    for label, class_name in CLASSES.items():
        mask = psd_summary["labels"] == label
        raw = psd_summary["raw"][mask]
        coherent = psd_summary["coherent"][mask]
        for signal_index, signal_name in enumerate(["raw"] + [f"coherent_{label}" for label in PHASE_LABELS]):
            values = raw if signal_name == "raw" else coherent[:, signal_index - 1, :]
            mean = values.mean(axis=0)
            se = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
            for frequency, mean_value, se_value in zip(freqs, mean, se):
                psd_rows.append({
                    "class_name": class_name, "label": label, "signal": signal_name,
                    "frequency_hz": float(frequency),
                    "psd_mean": float(mean_value), "psd_se": float(se_value),
                    "n_patients": int(mask.sum()),
                })
    _atomic_csv(pd.DataFrame(psd_rows), output / "psd_summary.csv")

    _figure_psd(psd_summary, freqs, output)
    _figure_share(summary, output)
    _figure_share_delta(summary, output)

    manifest = {
        **manifest_payload,
        "fingerprint": fingerprint,
        "n_recordings": int(len(recordings)),
        "n_subjects": int(recordings.participant_id.nunique()),
        "n_classes": recordings.groupby("label").participant_id.nunique().to_dict(),
        "n_epochs": int(recordings.n_epochs.sum()),
        "status_counts": result_frame.status.value_counts().to_dict(),
    }
    _atomic_json(manifest, manifest_path)
    print(f"Wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
