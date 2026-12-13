#!/usr/bin/env python3
"""ds004584 Parkinson's-disease resting-state ECMAD classifier with four XGBoost baselines.

Protocol
--------
* Subject-level stratified 20% locked test set; the remaining development set
  is split into five stratified folds (4/5 train, 1/5 validation per fold).
  Each subject is validated exactly once and the test set is identical in all
  folds, following the earlier dataset-specific ECMAD classifiers.
* Two independent feature lines, ``power`` and ``connectivity``.  Every line
  is modelled by its own XGBoost. The report retains both lines and adds
  a separate probability fusion using development-only weights.
* ECMAD classifier: per line, the phase/branch candidate is selected among
  ``coherent`` and ``specific`` for seven phase gates by pooled out-of-fold
  validation AUROC.  ``raw`` and ``combo`` are not part of the search.
* Baselines: Raw, conventional ICA (frontal-proxy component removal),
  conventional MWF (one all-channel frequency-mode Wiener group) and xDAWN
  fitted per ECMAD channel group on the training windows.  All models use the
  same default XGBoost parameters and subject-equal sample weights.
* The recordings are short (2-6 min) eyes-open rests with frequent blinks, so
  features come from 4-s windows passing one Raw-derived +/-200 uV artifact
  mask shared by every method.  The Wiener-based methods (ECMAD, MWF) are
  estimated on 20-s windows with 50% weighted overlap-add on the continuous
  recording, exactly as ``eeg_bg.preprocessing.continuous`` does.

Usage
-----
    conda run -n eeg_pipeline python scripts/run_ds004584_ecmad_classifier.py \
        --stage all --workers 32

Stages: ``check``, ``prepare``, ``train``, ``report``, ``all``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time

# Forked workers must stay single-threaded; XGBoost uses its own ``n_jobs``.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from eeg_bg.decomposition.ica import apply_ica, fit_ica
from eeg_bg.decomposition.phase_gate import phase_gate_weights
from eeg_bg.decomposition.wiener import (
    WienerSolveError,
    _max_target_ref_coherence,
    apply_wiener_filter,
    build_frequency_masks,
    estimate_cross_psd,
    filter_magnitude_threshold_from_config,
    protected_band_from_config,
    zero_protected_filter_bins,
)
from eeg_bg.input_selection.model import PARAMS
from eeg_bg.input_selection.regions import regional_channel_groups
from eeg_bg.input_selection.signals import extract_features

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Frozen experiment definition
# ---------------------------------------------------------------------------
# The 60 scalp EEG channels present in every recording, in dataset order.  The
# three remaining channels differ between subjects (FT9/PO3/PO4 in ten,
# I1/I2/Iz in the rest) and Resp/X/Y/Z are not EEG; Pz is the recording
# reference and is therefore not a channel.
CORE60 = (
    "FP1", "FZ", "F3", "F7", "FC5", "FC1", "C3", "T7", "TP9", "CP5", "CP1",
    "P3", "P7", "O1", "OZ", "O2", "P4", "P8", "TP10", "CP6", "CP2", "CZ", "C4",
    "T8", "FT10", "FC6", "FC2", "F4", "F8", "FP2", "AF7", "AF3", "AFZ", "F1",
    "F5", "FT7", "FC3", "C1", "C5", "TP7", "CP3", "P1", "P5", "PO7", "POZ",
    "PO8", "P6", "P2", "CPZ", "CP4", "TP8", "C6", "C2", "FC4", "FT8", "F6",
    "AF8", "AF4", "F2", "FCZ",
)
PAIRS60 = (
    ("FP1", "FP2"), ("AF7", "AF8"), ("AF3", "AF4"), ("F7", "F8"),
    ("F5", "F6"), ("F3", "F4"), ("F1", "F2"), ("FC5", "FC6"),
    ("FC3", "FC4"), ("FC1", "FC2"), ("FT7", "FT8"), ("T7", "T8"),
    ("C5", "C6"), ("C3", "C4"), ("C1", "C2"), ("CP5", "CP6"),
    ("CP3", "CP4"), ("CP1", "CP2"), ("TP7", "TP8"), ("TP9", "TP10"),
    ("P7", "P8"), ("P5", "P6"), ("P3", "P4"), ("P1", "P2"),
    ("PO7", "PO8"), ("O1", "O2"),
)
# The 19-channel layout of the TUAB/TUEP classifiers; Pz is missing here.
STD18 = (
    "FP1", "FP2", "F3", "F4", "F7", "F8", "C3", "C4", "T3", "T4", "T5",
    "T6", "P3", "P4", "O1", "O2", "FZ", "CZ",
)
GROUPS18 = (
    ("FP1", "FP2", "F7", "F3", "FZ", "F4", "F8"),
    ("F3", "T3", "C3", "CZ", "T5", "P3"),
    ("F4", "T4", "C4", "T6", "P4"),
    ("P3", "P4", "O1", "O2"),
)
PAIRS18 = (
    ("FP1", "FP2"), ("F3", "F4"), ("F7", "F8"), ("C3", "C4"),
    ("T3", "T4"), ("T5", "T6"), ("P3", "P4"), ("O1", "O2"),
)
CHANNEL_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
LAYOUTS = ("auto", "std18")

PHASES = ((0.02, "0.02"), (0.05, "0.05"), (0.1, "0.1"), (0.3, "0.3"),
          (0.5, "0.5"), (1.0, "1.0"), (float(np.pi), "pi"))
BRANCHES = ("specific", "coherent")
ECMAD_CANDIDATES = tuple(
    f"ecmad_{tag}_{branch}" for _, tag in PHASES for branch in BRANCHES)
FAMILIES = ("power", "connectivity")
BASELINES = ("raw", "ica", "mwf", "xdawn")
METHODS = (*BASELINES, "ecmad")

SFREQ = 125.0
BANDPASS = (0.5, 40.0)
WINDOW_SEC = 4.0
WINDOW_SAMPLES = int(round(SFREQ * WINDOW_SEC))
WIENER_WINDOW_SEC = 20.0
WIENER_NPERSEG = 500
POWER_NPERSEG = 500
CONN_NPERSEG = 250
ARTIFACT_UV = 200.0
MIN_WINDOWS = 5
SEED = 42
TEST_FRACTION = 0.2
FOLDS = 5
ICA_CORR_THRESHOLD = 0.5
ICA_MAX_ITER = 1000
XDAWN_COMPONENTS_PER_CLASS = 1
XDAWN_REG = 1e-6
DATASET_NAME = "ds004584"
RECORDING_GLOB = "sub-*/eeg/*_task-Rest_eeg.set"


def cache_version(layout: str) -> str:
    """Current feature-cache key.

    v4 removed the protected band and the filter-magnitude cap, so the Wiener
    banks of every earlier cache are stale and are rebuilt from scratch.  ICA
    is fitted on the kept windows.
    """
    return f"ds004584-ecmad-classifier-v4-{layout}"


def xgboost_params(threads: int, smoke: bool = False) -> dict:
    """Default classifier XGBoost parameters; no hyperparameter is tuned."""
    params = dict(PARAMS)
    params.update(n_jobs=threads, device="cpu", tree_method="hist")
    if smoke:
        params["n_estimators"] = min(int(params["n_estimators"]), 50)
    return params


def library_xgboost_params(threads: int) -> dict:
    """XGBoost library defaults, used only for the sensitivity analysis."""
    return dict(objective="binary:logistic", n_estimators=100, max_depth=6,
                learning_rate=0.3, subsample=1.0, colsample_bytree=1.0,
                reg_lambda=1.0, tree_method="hist", random_state=SEED,
                n_jobs=threads, device="cpu")


def resolve_layout(layout: str):
    """Return (channels, channel groups, homotopic pairs) for a layout name."""
    if layout == "auto":
        channels = list(CORE60)
        groups = [list(group) for group in regional_channel_groups(channels).values()]
        pairs = list(PAIRS60)
    elif layout == "std18":
        channels, groups, pairs = list(STD18), [list(g) for g in GROUPS18], list(PAIRS18)
    else:
        raise ValueError(f"Unknown layout: {layout}")
    covered = {name for group in groups for name in group}
    if not set(channels) <= covered:
        raise ValueError(f"Channels outside every group: {sorted(set(channels) - covered)}")
    return channels, groups, pairs


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
@contextmanager
def atomic(path: Path, mode: str = "wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def save_json(path: Path, value: dict) -> None:
    with atomic(path, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)


def save_npz(path: Path, **arrays) -> None:
    with atomic(path) as handle:
        np.savez_compressed(handle, **arrays)


def _save_array(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    try:
        np.save(temporary, values)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Data discovery and splits
# ---------------------------------------------------------------------------
def discover(data_root: Path) -> pd.DataFrame:
    """Return one row per recording with the subject label and metadata."""
    data_root = data_root.expanduser().resolve()
    participants = pd.read_csv(data_root / "participants.tsv", sep="\t", dtype=str)
    if participants.participant_id.duplicated().any():
        raise ValueError("Duplicate BIDS participant IDs")
    rows = []
    for raw_path in sorted(data_root.glob(RECORDING_GLOB)):
        participant_id = raw_path.parents[1].name
        sidecar = raw_path.with_suffix(".fdt")
        stat, side_stat = raw_path.stat(), sidecar.stat()
        rows.append({
            "participant_id": participant_id,
            "recording_id": raw_path.stem,
            "raw_path": str(raw_path),
            "raw_mtime_ns": stat.st_mtime_ns,
            "raw_size": stat.st_size,
            "sidecar_size": side_stat.st_size,
        })
    records = pd.DataFrame(rows)
    if records.empty:
        raise FileNotFoundError(f"No {RECORDING_GLOB} recordings below {data_root}")
    if set(records.participant_id) != set(participants.participant_id):
        raise ValueError("Recordings and participants.tsv disagree")
    records = records.merge(participants, on="participant_id", validate="one_to_one")
    labels = records.GROUP.map({"Control": 0, "PD": 1})
    if labels.isna().any():
        raise ValueError(f"Unexpected GROUP values: {sorted(set(records.GROUP) - {'Control', 'PD'})}")
    records["label"] = labels.astype(int)
    for column in ("AGE", "MOCA", "UPDRS"):
        records[column] = pd.to_numeric(records[column], errors="coerce")
    records["male"] = records.GENDER.eq("M").astype(int)
    return records.sort_values("participant_id").reset_index(drop=True)


def make_splits(records: pd.DataFrame):
    """Locked stratified 20% test set; five stratified folds on the rest."""
    participants = records[["participant_id", "label"]].drop_duplicates()
    if participants.participant_id.duplicated().any():
        raise ValueError("Conflicting participant labels")
    development, test = train_test_split(
        participants, test_size=TEST_FRACTION, stratify=participants.label,
        random_state=SEED)
    development = development.sort_values("participant_id").reset_index(drop=True)
    test = test.sort_values("participant_id").reset_index(drop=True)
    if development.label.value_counts().min() < FOLDS or test.label.nunique() != 2:
        raise ValueError("Insufficient participants for stratified five-fold CV")
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds, split_rows = [], []
    for index, (train_idx, validation_idx) in enumerate(
            cv.split(development, development.label), start=1):
        train_ids = sorted(development.iloc[train_idx].participant_id)
        validation_ids = sorted(development.iloc[validation_idx].participant_id)
        test_ids = sorted(test.participant_id)
        folds.append({"fold": index, "train": train_ids,
                      "validation": validation_ids, "test": test_ids})
        for role, identifiers in (("train", train_ids), ("validation", validation_ids),
                                  ("test", test_ids)):
            split_rows.extend({"fold": index, "participant_id": participant,
                               "split": role} for participant in identifiers)
    splits = pd.DataFrame(split_rows).merge(participants, on="participant_id",
                                            validate="many_to_one")
    return folds, splits


def montage_inventory(data_root: Path, output: Path) -> dict:
    """Montage facts of every recording, read from headers and JSON sidecars.

    Only the ``.set`` headers are opened; no signal is loaded.  The result is
    cached under ``analysis/montage_inventory.json`` and feeds the report.
    """
    path = output / "analysis" / "montage_inventory.json"
    if path.is_file():
        return json.loads(path.read_text())
    import mne

    montages: dict[tuple[str, ...], int] = {}
    sfreqs: dict[float, int] = {}
    references: dict[str, int] = {}
    for raw_path in sorted(data_root.glob(RECORDING_GLOB)):
        raw = mne.io.read_raw_eeglab(raw_path, preload=False, verbose="ERROR")
        names = tuple(name.strip().upper() for name in raw.ch_names)
        montages[names] = montages.get(names, 0) + 1
        sfreq = float(raw.info["sfreq"])
        sfreqs[sfreq] = sfreqs.get(sfreq, 0) + 1
        sidecar = raw_path.with_suffix(".json")
        reference = "unknown"
        if sidecar.is_file():
            metadata = json.loads(sidecar.read_text())
            reference = str(metadata.get("EEGReference", reference))
        references[reference] = references.get(reference, 0) + 1
    common = [name for name in next(iter(montages))
              if all(name in names for names in montages)]
    variants = [{"extra_channels": [name for name in names if name not in common],
                 "n_recordings": count}
                for names, count in sorted(montages.items(), key=lambda item: -item[1])]
    summary = {
        "n_recordings": int(sum(montages.values())),
        "channel_counts": {str(len(names)): count for names, count in montages.items()},
        "sfreq_hz": {str(key): value for key, value in sorted(sfreqs.items())},
        "reference": references,
        "common_channels": common,
        "montage_variants": variants,
    }
    save_json(path, summary)
    return summary


# ---------------------------------------------------------------------------
# Signal loading
# ---------------------------------------------------------------------------
def read_recording(path: str, channels: list[str]) -> np.ndarray:
    """Return layout-ordered EEG in volts at SFREQ.

    Average reference over the layout channels, 0.5-40 Hz IIR bandpass and
    resampling follow ``eeg_bg.io.edf_reader.load_edf``.  Non-EEG channels
    (Resp, X, Y, Z) and channels missing from other recordings are dropped by
    picking exactly the layout.
    """
    import mne

    raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
    present: dict[str, list[str]] = {}
    for name in raw.ch_names:
        present.setdefault(name.strip().upper(), []).append(name)
    picks = []
    for name in channels:
        source = name.strip().upper()
        matches = present.get(source) or present.get(CHANNEL_ALIASES.get(source, ""))
        if not matches or len(matches) != 1:
            raise ValueError(f"Channel {name} missing or duplicated in {path}")
        picks.append(matches[0])
    raw.pick(picks)
    raw.rename_channels(dict(zip(picks, channels)))
    raw.reorder_channels(list(channels))
    raw.set_eeg_reference(ref_channels=list(channels), projection=False, verbose="ERROR")
    raw.filter(*BANDPASS, method="iir", iir_params=dict(order=5, ftype="butter"),
               verbose="ERROR")
    if raw.info["sfreq"] != SFREQ:
        raw.resample(SFREQ, verbose="ERROR")
    data = raw.get_data()
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite EEG samples: {path}")
    return data


def kept_windows(data: np.ndarray) -> np.ndarray:
    """Starts of 4-s windows whose Raw peak stays within +/-ARTIFACT_UV."""
    starts = np.arange(0, data.shape[1] - WINDOW_SAMPLES + 1, WINDOW_SAMPLES)
    peaks = np.array([np.max(np.abs(data[:, s:s + WINDOW_SAMPLES]))
                      for s in starts])
    return starts[peaks <= ARTIFACT_UV]


def select_windows(data: np.ndarray, starts: np.ndarray) -> np.ndarray:
    return np.stack([data[:, s:s + WINDOW_SAMPLES] for s in starts]).astype(np.float32)


# ---------------------------------------------------------------------------
# Wiener decomposition with work shared across phase gates
# ---------------------------------------------------------------------------
def wiener_config(groups, *, phasegated: bool) -> dict:
    """Wiener settings shared by ECMAD and the MWF baseline.

    Neither uses a protected band, a coherent power gate or a
    filter-magnitude cap; candidates are admitted by the coherence threshold
    alone.
    """
    mode = "phasegated" if phasegated else "frequency"
    return {
        "preprocessing": {"target_sfreq": SFREQ,
                          "epoch_length_sec": WIENER_WINDOW_SEC},
        "channels": {"channel_groups": [list(group) for group in groups],
                     "passthrough": []},
        "wiener": {
            "mode": mode, "nperseg": WIENER_NPERSEG, "freq_band": list(BANDPASS),
            "coherence_threshold": 0.15, "coherent_gate_enabled": False,
            "protected_band_hz": None, "filter_magnitude_threshold": None,
            "overlap_policy": "coherence_weighted",
        },
    }


def _wiener_filter(S: np.ndarray, target_idx: int,
                   reg_factor: float = 1e-4) -> np.ndarray:
    """Per-frequency Wiener coefficients of one target.

    Numerically identical to ``wiener.compute_wiener_filter``; the reference
    block of the cross-PSD matrix is extracted once instead of once per
    frequency bin, which matters for large groups.
    """
    n_channels, _, n_freqs = S.shape
    ref_indices = [i for i in range(n_channels) if i != target_idx]
    n_ref = len(ref_indices)
    block = S[np.ix_(ref_indices, ref_indices)]
    cross = S[ref_indices, target_idx, :]
    h = np.zeros((n_ref, n_freqs), dtype=complex)
    for f in range(n_freqs):
        s_ref = block[:, :, f]
        s_cross = cross[:, f]
        # Diagonal loading: eps = reg_factor x mean(diag(S_ref)), floored at
        # 1e-30 to avoid zero-regularisation on silent channels.
        eps = reg_factor * max(float(np.real(np.diag(s_ref)).mean()), 1e-30)
        try:
            solution = np.linalg.solve(s_ref + eps * np.eye(n_ref, dtype=complex), s_cross)
        except np.linalg.LinAlgError as exc:
            raise WienerSolveError(f"Wiener solve failed at frequency bin {f}") from exc
        if not np.all(np.isfinite(solution)):
            raise WienerSolveError(
                f"Wiener solve produced non-finite values at frequency bin {f}")
        h[:, f] = solution
    return h


def decompose_multi(epoch: np.ndarray, ch_names: list[str], cfg: dict,
                    gates: dict) -> dict:
    """Channel-group Wiener decomposition of one window for several gates.

    ``gates`` maps a label to a phase-gate threshold in radians (``None`` for
    the ungated frequency mode).  The result for every label is exactly what
    ``wiener.decompose_epoch`` / ``wiener_phasegated.decompose_epoch`` return
    as ``(specific, coherent)``; only the phase-independent work (cross-PSD,
    coherence scores and Wiener solves) is shared between gates.
    """
    if cfg["wiener"].get("coherent_gate_enabled", True):
        raise ValueError("decompose_multi requires coherent_gate_enabled=False")
    if cfg["wiener"].get("overlap_policy", "coherence_weighted") != "coherence_weighted":
        raise ValueError("Only overlap_policy='coherence_weighted' is supported")
    sfreq = float(cfg["preprocessing"]["target_sfreq"])
    nperseg = cfg["wiener"]["nperseg"]
    coh_threshold = cfg["wiener"]["coherence_threshold"]
    mag_threshold = filter_magnitude_threshold_from_config(cfg)
    protected_band_hz = protected_band_from_config(cfg)
    n_times = epoch.shape[1]
    freqs, _ = welch(epoch[0], fs=sfreq, nperseg=nperseg, window="boxcar")
    _, freq_mask = build_frequency_masks(freqs, cfg["wiener"]["freq_band"],
                                         protected_band_hz)
    accepted: dict[str, list] = {label: [] for label in gates}
    for group in cfg["channels"]["channel_groups"]:
        try:
            indices = [ch_names.index(ch) for ch in group]
        except ValueError:
            continue
        if len(indices) < 2:
            continue
        group_data = epoch[indices]
        _, S = estimate_cross_psd(group_data, sfreq, nperseg)
        for local_idx, global_idx in enumerate(indices):
            score = _max_target_ref_coherence(group_data, local_idx, sfreq,
                                              nperseg, freq_mask)
            if score < coh_threshold:
                continue
            try:
                base = _wiener_filter(S, local_idx)
            except WienerSolveError:
                continue
            for label, phase in gates.items():
                h = base if phase is None else base * phase_gate_weights(
                    S, local_idx, phase)
                h = zero_protected_filter_bins(h, sfreq, protected_band_hz)
                if (mag_threshold is not None and h.size
                        and float(np.max(np.abs(h))) > mag_threshold):
                    continue
                _, coherent = apply_wiener_filter(
                    group_data, h, local_idx, n_times, sfreq=sfreq,
                    protected_band_hz=protected_band_hz)
                accepted[label].append(("-".join(group), global_idx, score, coherent))
    output = {}
    for label in gates:
        specific = epoch.copy()
        coherent = np.zeros_like(epoch)
        by_channel: dict[int, list] = {}
        for pair_key, global_idx, score, candidate in accepted[label]:
            by_channel.setdefault(global_idx, []).append((pair_key, score, candidate))
        for global_idx, candidates in by_channel.items():
            ordered = sorted(candidates, key=lambda item: item[0])
            scores_ = np.array([item[1] for item in ordered], dtype=float)
            weights = (scores_ / scores_.sum() if scores_.sum() > 0
                       else np.full(len(ordered), 1.0 / len(ordered)))
            fused = np.zeros(n_times)
            for weight, (_, _, candidate) in zip(weights, ordered):
                fused = fused + weight * candidate
            coherent[global_idx] = fused
            specific[global_idx] = epoch[global_idx] - fused
        output[label] = (specific, coherent)
    return output


def wiener_continuous_multi(data_v: np.ndarray, ch_names: list[str], cfg: dict,
                            gates: dict) -> dict:
    """Continuous decomposition with 50% Hann-weighted overlap-add.

    ``data_v`` is one recording in volts, as MNE returns it.  The arithmetic
    mirrors ``eeg_bg.preprocessing.continuous.wiener_continuous_raw`` exactly
    (20-s windows, reflect padding, per-window volt conversion, protected-band
    restoration), so each gate reproduces that function bit for bit while the
    phase-independent work is shared.  Returns ``{label: specific}`` in volts;
    the coherent component is ``data_v - specific``.
    """
    local = deepcopy(cfg)
    n_all = data_v.shape[1]
    if n_all < 2:
        raise ValueError("Recording is too short for Wiener processing")
    n_times = min(n_all, max(2, int(round(
        local["preprocessing"]["epoch_length_sec"] * SFREQ))))
    local["wiener"]["nperseg"] = min(int(local["wiener"]["nperseg"]), n_times)
    hop = max(1, n_times // 2)
    pad = hop
    padded = np.pad(data_v, ((0, 0), (pad, pad)), mode="reflect")
    starts = list(range(0, padded.shape[1] - n_times + 1, hop))
    last = padded.shape[1] - n_times
    if not starts or starts[-1] != last:
        starts.append(last)
    taper = np.hanning(n_times + 2)[1:-1]
    numerators = {label: np.zeros_like(padded) for label in gates}
    denominator = np.zeros(padded.shape[1], dtype=float)
    for start in starts:
        parts = decompose_multi(padded[:, start:start + n_times] * 1e6, ch_names,
                                local, gates)
        for label, (specific, _) in parts.items():
            numerators[label][:, start:start + n_times] += specific * 1e-6 * taper
        denominator[start:start + n_times] += taper
    protected_band_hz = protected_band_from_config(local)
    protected_mask = None
    if protected_band_hz is not None:
        frequencies = np.fft.rfftfreq(n_all, d=1.0 / SFREQ)
        protected_mask = ((frequencies >= protected_band_hz[0])
                          & (frequencies <= protected_band_hz[1]))
    denominator = np.maximum(denominator, np.finfo(float).eps)[pad:pad + n_all]
    output = {}
    for label, numerator in numerators.items():
        specific = numerator[:, pad:pad + n_all] / denominator[None, :]
        if protected_mask is not None:
            coherent_fft = np.fft.rfft(data_v - specific, axis=-1)
            coherent_fft[:, protected_mask] = 0.0
            specific = data_v - np.fft.irfft(coherent_fft, n=n_all, axis=-1)
        output[label] = specific
    return output


# ---------------------------------------------------------------------------
# Baselines: ICA, MWF, xDAWN
# ---------------------------------------------------------------------------
def ica_clean(windows_uv: np.ndarray, channels: list[str]):
    """Conventional FastICA; drop components correlated with the FP1/FP2 proxy.

    ``windows_uv`` is the ``(n_windows, n_channels, n_times)`` stack of kept
    windows, which is what ``fit_ica`` receives in scripts 01-07 as well.
    Fitting on the whole recording instead let a single large artifact burst
    (one ds004584 recording reaches 168 mV) dominate the covariance, so that
    the smallest whitened components came back with power far above the Raw
    signal inside the clean windows.

    Average-referenced data have rank ``n_channels - 1``, so that many
    components are fitted; a full-rank fit gave mixing matrices with
    condition numbers above 1e13 on this dataset.
    Returns ``(clean windows, n_removed, n_iter, converged)``.
    """
    cfg = {
        "preprocessing": {"target_sfreq": SFREQ},
        "ica": {"n_components": len(channels) - 1, "method": "fastica",
                "artifact_corr_threshold": ICA_CORR_THRESHOLD,
                "random_state": SEED, "max_iter": ICA_MAX_ITER},
    }
    epochs = windows_uv.astype(np.float64)
    ica, excluded = fit_ica(epochs, list(channels), cfg)
    clean = apply_ica(epochs, ica, excluded, list(channels), cfg)
    iterations = int(ica.n_iter_)
    return clean, len(excluded), iterations, iterations < ICA_MAX_ITER


def xdawn_names(groups) -> list[str]:
    return [f"G{group + 1}c{component + 1}" for group in range(len(groups))
            for component in range(2 * XDAWN_COMPONENTS_PER_CLASS)]


def xdawn_pairs(groups) -> list[tuple[str, str]]:
    names = xdawn_names(groups)
    return [(names[left], names[right])
            for left in range(len(names)) for right in range(left + 1, len(names))]


def _xdawn_shrink(covariance: np.ndarray, reg: float = XDAWN_REG) -> np.ndarray:
    """Regularised covariance with the same shrinkage convention as MNE."""
    n_channels = covariance.shape[0]
    mu = np.trace(covariance) / n_channels
    return (1.0 - reg) * covariance + reg * mu * np.eye(n_channels)


def _xdawn_cov(data: np.ndarray, reg: float = XDAWN_REG) -> np.ndarray:
    covariance = data @ data.T / max(data.shape[1], 1)
    return _xdawn_shrink(covariance, reg)


def fit_xdawn(epochs: np.ndarray, labels: np.ndarray, channels: list[str],
              groups, subjects: np.ndarray) -> list[tuple[np.ndarray, list[int]]]:
    """Fit xDAWN per ECMAD channel group on training windows.

    The generalised eigendecomposition follows MNE's Xdawn algorithm: the
    signal covariance comes from the training windows and the prototype
    covariance from each class-average window.  Every training subject has
    the same weight in both, however many clean windows they contribute, so
    the estimate matches the subject-equal sample weights of the classifier.
    Each group yields one component per class.
    """
    from scipy.linalg import eigh

    epochs = np.asarray(epochs, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    names, member = np.unique(np.asarray(subjects), return_inverse=True)
    if len(names) < 2:
        raise ValueError("xDAWN needs at least two training subjects")
    subject_labels = np.array([labels[member == index][0] for index in range(len(names))])
    covariance = np.zeros((len(channels), len(channels)))
    prototypes = np.zeros((2, len(channels), epochs.shape[2]))
    for index in range(len(names)):
        part = epochs[member == index]
        flat = part.transpose(1, 0, 2).reshape(len(channels), -1)
        covariance += flat @ flat.T / flat.shape[1]
        prototypes[subject_labels[index]] += part.mean(axis=0)
    signal_cov = _xdawn_shrink(covariance / len(names))
    filters = []
    for group in groups:
        indices = [channels.index(name) for name in group]
        n_components = min(XDAWN_COMPONENTS_PER_CLASS, len(indices) - 1)
        group_signal_cov = signal_cov[np.ix_(indices, indices)]
        matrices = []
        for target in (0, 1):
            if not (subject_labels == target).any():
                raise ValueError(f"No class-{target} subjects available for xDAWN")
            prototype_cov = _xdawn_cov(prototypes[target][indices]
                                       / (subject_labels == target).sum())
            try:
                eigenvalues, eigenvectors = eigh(prototype_cov, group_signal_cov)
            except np.linalg.LinAlgError:
                left, _, _ = np.linalg.svd(
                    class_epochs.transpose(1, 0, 2).reshape(len(indices), -1),
                    full_matrices=False)
                matrices.append(left[:, :n_components].T)
                continue
            order = np.argsort(eigenvalues)[::-1]
            eigenvectors = eigenvectors[:, order]
            eigenvectors /= np.maximum(
                np.linalg.norm(eigenvectors, axis=0, keepdims=True), 1e-12)
            matrices.append(eigenvectors[:, :n_components].T)
        filters.append((np.vstack(matrices).astype(np.float64), indices))
    return filters


def apply_xdawn(epochs: np.ndarray, filters) -> np.ndarray:
    parts = [np.einsum("fc,nct->nft", matrix, epochs[:, indices, :])
             for matrix, indices in filters]
    return np.concatenate(parts, axis=1)


# ---------------------------------------------------------------------------
# Feature extraction: two independent lines
# ---------------------------------------------------------------------------
def _feature_config(channels, pairs, nperseg: int) -> dict:
    return {
        "preprocessing": {"target_sfreq": SFREQ},
        "channels": {"standard_19": list(channels)},
        "selection": {"pairs": [list(pair) for pair in pairs],
                      "feature_nperseg": int(nperseg)},
    }


def line_features(windows: np.ndarray, names, pairs) -> dict:
    """Return the ``power`` and ``connectivity`` matrices of one epoch batch.

    ``power``: per channel x 5 bands x {relative, log10} band power.
    ``connectivity``: per homotopic pair x 5 bands x {coherence, PLV}.
    The two matrices are separate feature lines and are never concatenated.
    """
    names = list(names)
    output = {}
    for family, nperseg in (("power", POWER_NPERSEG), ("connectivity", CONN_NPERSEG)):
        cfg = _feature_config(names, pairs, nperseg)
        output[family] = np.asarray(
            extract_features(np.asarray(windows, dtype=np.float64), names, cfg,
                             (family,))[family], dtype=np.float32)
    return output


def feature_names(family: str, channels, pairs) -> list[str]:
    from eeg_bg.features.band_power import BANDS

    if family == "power":
        return [f"{channel}_{band}_{kind}" for channel in channels
                for band in BANDS for kind in ("relative", "log10_uv2")]
    return [f"{metric}_{left}_{right}_{band}" for left, right in pairs
            for band in BANDS for metric in ("coh", "plv")]


# ---------------------------------------------------------------------------
# Feature preparation cache
# ---------------------------------------------------------------------------
def cache_path(output: Path, participant_id: str) -> Path:
    return output / "features" / f"{participant_id}.npz"


def epoch_path(output: Path, participant_id: str) -> Path:
    return output / "epochs" / f"{participant_id}.npy"


def _power_ratio(windows: np.ndarray, raw_power: float) -> float:
    return float(np.sum(np.square(windows, dtype=np.float64)) / max(raw_power, 1e-30))


def _inputs_unchanged(cache, record) -> bool:
    return (int(cache["raw_mtime_ns"]) == int(record["raw_mtime_ns"])
            and int(cache["raw_size"]) == int(record["raw_size"])
            and int(cache["sidecar_size"]) == int(record["sidecar_size"]))


def prepare_record(job) -> dict:
    record, layout, output, force = job
    participant = record["participant_id"]
    channels, groups, pairs = resolve_layout(layout)
    version = cache_version(layout)
    features_path = cache_path(output, participant)
    if not force and features_path.is_file() and epoch_path(output, participant).is_file():
        try:
            with np.load(features_path) as cache:
                if str(cache["cache_key"]) == version and _inputs_unchanged(cache, record):
                    return {"participant_id": participant, "status": "cached",
                            "n_windows": int(cache["n_windows"]),
                            "n_ica": int(cache["n_ica_removed"]),
                            "ica_iterations": int(cache["ica_iterations"]),
                            "ica_converged": int(cache["ica_converged"]), "seconds": 0.0,
                            **{key: float(cache[key]) for key in QC_KEYS}}
        except Exception:
            pass

    started = time.time()
    data_uv = read_recording(record["raw_path"], channels) * 1e6
    starts = kept_windows(data_uv)
    if len(starts) < MIN_WINDOWS:
        raise ValueError(f"Only {len(starts)} artifact-free windows "
                         f"(minimum {MIN_WINDOWS})")
    raw_windows = select_windows(data_uv, starts)
    raw_power = float(np.sum(np.square(raw_windows, dtype=np.float64)))

    windows = {"raw": raw_windows}
    # ECMAD: seven phase gates with shared estimation work; MWF: one
    # all-channel frequency-mode group.  Neither uses a protected band or a
    # filter-magnitude cap.  The Wiener path takes volts so it reproduces
    # wiener_continuous_raw exactly.
    ecmad_cfg = wiener_config(groups, phasegated=True)
    specific = wiener_continuous_multi(data_uv / 1e6, channels, ecmad_cfg,
                                       {tag: phase for phase, tag in PHASES})
    mwf_cfg = wiener_config([list(channels)], phasegated=False)
    specific.update(wiener_continuous_multi(data_uv / 1e6, channels, mwf_cfg,
                                            {"mwf": None}))
    banks = {"mwf": specific["mwf"] * 1e6}
    # Quality control: share of the Raw window power each method assigns
    # to its coherent component, identical for both branches.
    removed = {"mwf": data_uv - banks["mwf"]}
    for _, tag in PHASES:
        banks[f"specific_{tag}"] = specific[tag] * 1e6
        banks[f"coherent_{tag}"] = data_uv - banks[f"specific_{tag}"]
        removed[tag] = banks[f"coherent_{tag}"]
    for bank, continuous in banks.items():
        windows[bank] = select_windows(continuous, starts)
    qc = {f"removed_frac_{name}": _power_ratio(select_windows(signal, starts), raw_power)
          for name, signal in removed.items()}
    ica_windows, n_ica, ica_iterations, ica_converged = ica_clean(raw_windows, channels)
    windows["ica"] = ica_windows.astype(np.float32)
    qc["removed_frac_ica"] = _power_ratio(raw_windows - windows["ica"], raw_power)

    features = {}
    for bank, stack in windows.items():
        for family, matrix in line_features(stack, channels, pairs).items():
            if not np.isfinite(matrix).all():
                raise ValueError(f"Non-finite {family} features in {bank}")
            features[f"{bank}/{family}"] = matrix
    payload = {
        "cache_key": np.array(version),
        "raw_mtime_ns": np.int64(record["raw_mtime_ns"]),
        "raw_size": np.int64(record["raw_size"]),
        "sidecar_size": np.int64(record["sidecar_size"]),
        "starts": starts.astype(np.int32),
        "n_windows": np.int32(len(starts)),
        "n_ica_removed": np.int32(n_ica),
        "ica_iterations": np.int32(ica_iterations),
        "ica_converged": np.int8(ica_converged),
        **{key: np.float64(value) for key, value in qc.items()},
    }
    payload.update(features)
    save_npz(features_path, **payload)
    _save_array(epoch_path(output, participant), raw_windows)
    return {"participant_id": participant, "status": "done",
            "n_windows": int(len(starts)), "n_ica": int(n_ica),
            "ica_iterations": int(ica_iterations), "ica_converged": int(ica_converged),
            "seconds": round(time.time() - started, 1),
            **{key: float(value) for key, value in qc.items()}}


QC_KEYS = tuple(f"removed_frac_{name}" for name in
                ("mwf", "ica", *(tag for _, tag in PHASES)))


def _worker_init() -> None:
    import warnings

    import mne
    from sklearn.exceptions import ConvergenceWarning

    mne.set_log_level("ERROR")
    warnings.simplefilter("ignore", ConvergenceWarning)


def prepare(records: pd.DataFrame, layout: str, output: Path, workers: int,
            force: bool = False) -> pd.DataFrame:
    (output / "features").mkdir(parents=True, exist_ok=True)
    (output / "epochs").mkdir(parents=True, exist_ok=True)
    jobs = [(record, layout, output, force) for record in records.to_dict("records")]
    results, failures = [], []
    started = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
        futures = {pool.submit(prepare_record, job): job[0]["participant_id"]
                   for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            participant = futures[future]
            try:
                results.append(future.result())
            except Exception as error:  # keep a per-recording audit trail
                failures.append({"participant_id": participant,
                                 "error": f"{type(error).__name__}: {error}"})
            if index % 5 == 0 or index == len(futures):
                print(f"Prepared/cached {index}/{len(futures)} recordings "
                      f"({time.time() - started:.0f}s, {len(failures)} failures)",
                      flush=True)
    status = pd.DataFrame(results)
    if not status.empty:
        status.to_csv(output / "prepare_status.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(output / "prepare_failures.csv", index=False)
    else:
        (output / "prepare_failures.csv").unlink(missing_ok=True)
    if failures:
        if len(failures) == len(records):
            raise RuntimeError("All recordings failed during preparation")
        print(f"WARNING: {len(failures)} recordings failed; see prepare_failures.csv",
              flush=True)
    return pd.DataFrame(failures)


def window_rule_qc_record(job) -> dict:
    """Window yield of one recording under the 20-s and the 4-s artifact rule."""
    record, layout = job
    channels, _, _ = resolve_layout(layout)
    data = read_recording(record["raw_path"], channels) * 1e6
    length = int(round(WIENER_WINDOW_SEC * SFREQ))
    starts = np.arange(0, data.shape[1] - length + 1, length)
    peaks = np.array([np.max(np.abs(data[:, s:s + length])) for s in starts])
    return {"participant_id": record["participant_id"], "label": int(record["label"]),
            "n_windows_20s": int(len(starts)), "kept_20s": int((peaks <= ARTIFACT_UV).sum()),
            "n_windows_4s": int(data.shape[1] // WINDOW_SAMPLES),
            "kept_4s": int(len(kept_windows(data)))}


def window_rule_qc(records: pd.DataFrame, layout: str, output: Path,
                   workers: int) -> pd.DataFrame:
    """Cache how many subjects each window rule would exclude (QC evidence)."""
    path = output / "analysis" / "window_rule_qc.csv"
    if path.is_file():
        return pd.read_csv(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(record, layout) for record in records.to_dict("records")]
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
        table = pd.DataFrame(list(pool.map(window_rule_qc_record, jobs)))
    table["pass_20s_rule"] = table.kept_20s >= 3          # TUAB/TUEP classifier rule
    table["pass_4s_rule"] = table.kept_4s >= MIN_WINDOWS  # rule used here
    table.to_csv(path, index=False)
    return table


def cache_is_current(output: Path, participant: str, layout: str) -> bool:
    try:
        with np.load(cache_path(output, participant)) as cache:
            return (str(cache["cache_key"]) == cache_version(layout)
                    and int(cache["n_windows"]) >= MIN_WINDOWS)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------
def candidate_bank(candidate: str) -> str:
    """Map a model candidate to its cached signal bank."""
    if candidate in ("raw", "ica", "mwf"):
        return candidate
    _, tag, branch = candidate.split("_", 2)
    return f"{branch}_{tag}"


def candidate_meta(candidate: str) -> dict:
    if candidate in ("raw", "ica", "mwf", "xdawn"):
        return {"branch": candidate, "phase_rad": float("nan"), "phase_tag": ""}
    _, tag, branch = candidate.split("_", 2)
    phase = next(value for value, name in PHASES if name == tag)
    return {"branch": branch, "phase_rad": float(phase), "phase_tag": tag}


def load_dataset(records: pd.DataFrame, output: Path, layout: str):
    """Return window rows, per-line candidate matrices and raw windows."""
    frames, banks, epochs = [], {}, []
    if records.empty:
        raise ValueError("No cached recordings")
    for record in records.itertuples():
        participant = record.participant_id
        with np.load(cache_path(output, participant)) as cache:
            if str(cache["cache_key"]) != cache_version(layout):
                raise ValueError(f"Stale feature cache for {participant}")
            starts = cache["starts"]
            frames.append(pd.DataFrame({
                "participant_id": participant, "label": int(record.label),
                "window": np.arange(len(starts)),
                "epoch_start_sample": starts}))
            for key in cache.files:
                if "/" in key:
                    banks.setdefault(key, []).append(cache[key])
        epochs.append(np.load(epoch_path(output, participant), mmap_mode="r"))
    rows = pd.concat(frames, ignore_index=True)
    data = {key: np.concatenate(parts) for key, parts in banks.items()}
    if any(len(matrix) != len(rows) for matrix in data.values()):
        raise ValueError("Feature cache rows do not align")
    per_subject = rows.groupby("participant_id").size()
    weights = 1.0 / rows.participant_id.map(per_subject).to_numpy()
    rows["weight"] = weights / weights.mean()
    return rows, data, epochs


def fit_model(features: np.ndarray, labels: np.ndarray, weights: np.ndarray,
              params: dict) -> XGBClassifier:
    model = XGBClassifier(**params)
    model.fit(features, labels, sample_weight=weights)
    return model


def subject_predictions(model: XGBClassifier, features: np.ndarray,
                        rows: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame({
        "participant_id": rows.participant_id.to_numpy(),
        "label": rows.label.to_numpy(),
        "pred_proba": model.predict_proba(features)[:, 1].astype(float),
    })
    return frame.groupby("participant_id", as_index=False).agg(
        label=("label", "first"), pred_proba=("pred_proba", "mean"))


def _pooled_auroc(frame: pd.DataFrame) -> float:
    """AUROC of subject-mean probabilities pooled over every fold."""
    subject = frame.groupby("participant_id", as_index=False).agg(
        label=("label", "first"), pred_proba=("pred_proba", "mean"))
    return float(roc_auc_score(subject.label, subject.pred_proba))


def _pooled_auprc(frame: pd.DataFrame) -> float:
    subject = frame.groupby("participant_id", as_index=False).agg(
        label=("label", "first"), pred_proba=("pred_proba", "mean"))
    return float(average_precision_score(subject.label, subject.pred_proba))


def _blocks(epochs, rows) -> list[tuple]:
    """Return (window array, first row, last row) per recording, in row order."""
    blocks, offset = [], 0
    for block in epochs:
        length = len(block)
        blocks.append((block, offset, offset + length))
        offset += length
    if offset != len(rows):
        raise ValueError("Epoch cache rows do not align")
    return blocks


def run_training(records: pd.DataFrame, output: Path, folds: list[dict],
                 layout: str, threads: int, *, params: dict, prefix: str = "") -> dict:
    """Fold-local fits for both lines, ECMAD selection and test ensembles."""
    channels, groups, pairs = resolve_layout(layout)
    rows, data, epochs = load_dataset(records, output, layout)
    blocks = _blocks(epochs, rows)
    candidates = ("raw", "ica", "mwf", *ECMAD_CANDIDATES)
    matrices = {(family, candidate): data[f"{candidate_bank(candidate)}/{family}"]
                for family in FAMILIES for candidate in candidates}
    n_features = {family: {candidate: int(matrices[family, candidate].shape[1])
                           for candidate in candidates} for family in FAMILIES}
    print(f"Windows: {len(rows)}; subjects: {rows.participant_id.nunique()}; "
          f"power {n_features['power']['raw']} / connectivity "
          f"{n_features['connectivity']['raw']} Raw features", flush=True)

    validation_rows, test_rows = [], []
    started = time.time()
    for fold in folds:
        index = fold["fold"]
        train = rows.participant_id.isin(fold["train"]).to_numpy()
        validation = rows.participant_id.isin(fold["validation"]).to_numpy()
        test = rows.participant_id.isin(fold["test"]).to_numpy()
        train_ids, validation_ids = set(fold["train"]), set(fold["validation"])
        if train_ids & validation_ids or (train_ids | validation_ids) & set(fold["test"]):
            raise ValueError("Training, validation and test subjects must be disjoint")
        weights = rows.weight.to_numpy()[train]
        weights = weights / weights.mean()
        labels = rows.label.to_numpy()[train]
        for family in FAMILIES:
            for candidate in candidates:
                features = matrices[family, candidate]
                model = fit_model(features[train], labels, weights, params)
                for mask, sink in ((validation, validation_rows), (test, test_rows)):
                    sink.append(subject_predictions(model, features[mask], rows[mask])
                                .assign(family=family, candidate=candidate, fold=index))
        # xDAWN: filters are fold-specific and fit on training windows only.
        training_windows = np.concatenate([
            np.asarray(block[train[first:last]], dtype=np.float32)
            for block, first, last in blocks if train[first:last].any()])
        if len(training_windows) != int(train.sum()):
            raise ValueError("xDAWN training windows do not align")
        filters = fit_xdawn(training_windows, labels, channels, groups,
                            rows.participant_id.to_numpy()[train])
        del training_windows
        components = np.concatenate([
            apply_xdawn(np.asarray(block, dtype=np.float32), filters)
            for block, _, _ in blocks])
        if len(components) != len(rows):
            raise ValueError("xDAWN rows do not align")
        xdawn_dim = {}
        for family, features in line_features(components, xdawn_names(groups),
                                              xdawn_pairs(groups)).items():
            xdawn_dim[family] = int(features.shape[1])
            model = fit_model(features[train], labels, weights, params)
            for mask, sink in ((validation, validation_rows), (test, test_rows)):
                sink.append(subject_predictions(model, features[mask], rows[mask])
                            .assign(family=family, candidate="xdawn", fold=index))
        print(f"Fold {index}/{len(folds)} complete ({time.time() - started:.0f}s)",
              flush=True)

    validation = pd.concat(validation_rows, ignore_index=True)
    testing = pd.concat(test_rows, ignore_index=True)
    (output / "predictions" / prefix).mkdir(parents=True, exist_ok=True)
    validation.to_csv(output / "predictions" / prefix / "validation_oof.csv", index=False)
    testing.to_csv(output / "predictions" / prefix / "test_folds.csv", index=False)

    selection_rows, selected = [], {}
    for family in FAMILIES:
        rows_family = []
        for candidate in ECMAD_CANDIDATES:
            oof = validation[validation.family.eq(family)
                             & validation.candidate.eq(candidate)]
            test = testing[testing.family.eq(family)
                           & testing.candidate.eq(candidate)]
            row = {"family": family, "candidate": candidate,
                   "n_features": n_features[family][candidate],
                   **candidate_meta(candidate),
                   "oof_auroc": _pooled_auroc(oof),
                   "oof_auprc": _pooled_auprc(oof),
                   "test_ensemble_auroc": _pooled_auroc(test)}
            for fold, group in oof.groupby("fold"):
                row[f"oof_fold{int(fold)}_auroc"] = _pooled_auroc(group)
            rows_family.append(row)
        # First configured candidate within 1e-6 of the best pooled OOF AUROC,
        # the tie rule of the packaged ECMAD classifier.
        best = max(row["oof_auroc"] for row in rows_family)
        selected[family] = next(row["candidate"] for row in rows_family
                                if best - row["oof_auroc"] <= 1e-6)
        for row in rows_family:
            row["selected"] = row["candidate"] == selected[family]
        selection_rows.extend(rows_family)
    selection_table = pd.DataFrame(selection_rows)
    (output / "summary" / prefix).mkdir(parents=True, exist_ok=True)
    selection_table.to_csv(output / "summary" / prefix / "ecmad_candidates_by_line.csv",
                           index=False)
    ensemble_rows = []
    for family in FAMILIES:
        for method in METHODS:
            candidate = selected[family] if method == "ecmad" else method
            frame = testing[testing.family.eq(family) & testing.candidate.eq(candidate)]
            ensemble_rows.append(frame.groupby("participant_id", as_index=False)
                                 .agg(label=("label", "first"),
                                      pred_proba=("pred_proba", "mean"))
                                 .assign(family=family, method=method))
    pd.concat(ensemble_rows, ignore_index=True).to_csv(
        output / "predictions" / prefix / "test_ensemble.csv", index=False)
    print(f"Selected ECMAD candidate per line: {selected}", flush=True)
    return {"selected": selected, "n_windows": int(len(rows)),
            "n_subjects": int(rows.participant_id.nunique()),
            "n_features": {family: {"raw": n_features[family]["raw"],
                                    "ica": n_features[family]["ica"],
                                    "mwf": n_features[family]["mwf"],
                                    "xdawn": xdawn_dim[family],
                                    "ecmad": n_features[family][selected[family]]}
                           for family in FAMILIES}}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path("~/Data/ds004584"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--layout", choices=LAYOUTS, default="auto")
    parser.add_argument("--workers", type=int, default=32,
                        help="recording-level preprocessing worker processes")
    parser.add_argument("--train-threads", type=int, default=8,
                        help="XGBoost threads per model fit")
    parser.add_argument("--stage", choices=("check", "prepare", "train", "report", "all"),
                        default="all")
    parser.add_argument("--smoke", action="store_true",
                        help="Use a small stratified subset and 50 trees")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild feature caches")
    parser.add_argument("--no-sensitivity", action="store_true",
                        help="Skip the XGBoost library-default sensitivity fits")
    args = parser.parse_args()
    if args.workers < 1 or args.train_threads < 1:
        parser.error("--workers and --train-threads must be positive")

    data_root = args.data_root.expanduser().resolve()
    suffix = "_std18" if args.layout == "std18" else ""
    output = (args.output or ROOT / "results" / f"ds004584_ecmad_classifier{suffix}")
    output = output.expanduser().resolve()
    if args.smoke:
        output = output.with_name(output.name + "_smoke")
    output.mkdir(parents=True, exist_ok=True)

    records = discover(data_root)
    if args.smoke:
        keep = records.groupby("label", group_keys=False).head(12)
        records = records[records.participant_id.isin(keep.participant_id)] \
            .reset_index(drop=True)
    channels, groups, pairs = resolve_layout(args.layout)
    print(f"Recordings: {len(records)}; layout {args.layout}: {len(channels)} channels, "
          f"groups {[len(group) for group in groups]}", flush=True)

    if args.stage == "check":
        folds, _ = make_splits(records)
        print(f"Test subjects: {len(folds[0]['test'])}; folds: {FOLDS}; validation sizes: "
              f"{[len(fold['validation']) for fold in folds]}", flush=True)
        return

    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        montage_inventory(data_root, output)
        if args.stage in ("prepare", "all"):
            rule_qc = window_rule_qc(records, args.layout, output, args.workers)
            print(f"Window rule QC: {int((~rule_qc.pass_20s_rule).sum())} subjects fail the "
                  f"20-s rule, {int((~rule_qc.pass_4s_rule).sum())} fail the 4-s rule", flush=True)
            prepare(records, args.layout, output, args.workers, args.force)
        if args.stage == "prepare":
            return

        usable = records[[cache_is_current(output, participant, args.layout)
                          for participant in records.participant_id]] \
            .reset_index(drop=True)
        if usable.empty:
            raise FileNotFoundError(f"No prepared feature caches in {output}; "
                                    f"run --stage prepare")
        folds, splits = make_splits(usable)
        splits.to_csv(output / "splits.csv", index=False)
        records.to_csv(output / "recordings.csv", index=False)
        params = xgboost_params(args.train_threads, args.smoke)
        save_json(output / "run_config.json", {
            "version": 1,
            "dataset": DATASET_NAME,
            "data_root": str(data_root),
            "classes": {"Control": 0, "PD": 1},
            "layout": args.layout,
            "channels": list(channels),
            "channel_groups": [list(group) for group in groups],
            "homotopic_pairs": [list(pair) for pair in pairs],
            "phases": [{"rad": phase, "tag": tag} for phase, tag in PHASES],
            "branches": list(BRANCHES),
            "feature_lines": list(FAMILIES),
            "preprocessing": {
                "sfreq": SFREQ, "bandpass": list(BANDPASS), "reference": "average (layout)",
                "window_sec": WINDOW_SEC, "artifact_uv": ARTIFACT_UV,
                "min_windows": MIN_WINDOWS, "wiener_window_sec": WIENER_WINDOW_SEC,
                "wiener_overlap": "50% Hann-weighted overlap-add",
                "power_nperseg": POWER_NPERSEG, "connectivity_nperseg": CONN_NPERSEG,
            },
            "wiener_ecmad": wiener_config(groups, phasegated=True)["wiener"],
            "wiener_mwf": wiener_config([list(channels)], phasegated=False)["wiener"],
            "ica": {"method": "fastica", "n_components": len(channels) - 1,
                    "n_components_rule": "rank of the average-referenced data",
                    "fit_on": "kept artifact-free windows",
                    "corr_threshold": ICA_CORR_THRESHOLD, "max_iter": ICA_MAX_ITER},
            "xdawn": {"components_per_class_per_group": XDAWN_COMPONENTS_PER_CLASS,
                      "reg": XDAWN_REG, "weighting": "subject-equal",
                      "fit_on": "training windows of the fold"},
            "xgboost": params,
            "split": {"seed": SEED, "test_fraction": TEST_FRACTION, "folds": FOLDS},
            "cache_version": cache_version(args.layout),
            "versions": {package: importlib.metadata.version(package)
                         for package in ("numpy", "scipy", "pandas", "mne", "xgboost",
                                         "scikit-learn")},
        })
        state = {"n_subjects": int(usable.participant_id.nunique()), "folds": FOLDS,
                 "n_test": len(folds[0]["test"]),
                 "n_development": len(folds[0]["train"]) + len(folds[0]["validation"])}
        if args.stage in ("train", "all"):
            result = run_training(usable, output, folds, args.layout,
                                  args.train_threads, params=params)
            state.update(result, data_root=str(data_root), layout=args.layout)
            save_json(output / "summary" / "state.json", state)
            if not args.no_sensitivity:
                run_training(usable, output, folds, args.layout, args.train_threads,
                             params=library_xgboost_params(args.train_threads),
                             prefix="xgb_library_default")
        if args.stage in ("report", "all"):
            spec = importlib.util.spec_from_file_location(
                "_ds004584_report", ROOT / "scripts" / "build_ds004584_ecmad_report.py")
            report = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = report
            spec.loader.exec_module(report)
            report.main(output)


if __name__ == "__main__":
    main()
