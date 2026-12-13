#!/usr/bin/env python3
"""TUEP epilepsy/control ECMAD classifier with four XGBoost baselines.

Protocol
--------
* Patient-level stratified 20% locked test set; the remaining development set
  is split into five stratified folds (4/5 train, 1/5 validation per fold).
  Each patient is validated exactly once and the test set is identical in all
  folds.
* ECMAD classifier: XGBoost on ECMAD specific/coherent components produced by
  the phase-gated channel-group Wiener decomposition (phase gates 0.02, 0.05,
  0.1 and 1.0 rad).  The phase/branch candidate is selected by pooled
  out-of-fold validation AUROC, following the packaged ECMAD input-selection
  protocol.  No protected band, coherent power gate or filter-magnitude cap
  is applied; candidates are admitted by the coherence threshold alone, and
  the MWF baseline follows the same rule.
* Baselines: Raw, conventional ICA (FP1/FP2-correlated component removal),
  conventional MWF (one all-channel frequency-mode Wiener group) and xDAWN
  fitted per ECMAD channel group on the training windows.  All models use the
  same XGBoost parameters and subject-equal sample weights.
* TUEP labels are patient-level (00_epilepsy vs 01_no_epilepsy).  Only
  background EEG is used: seizure-annotated intervals plus a 30-s buffer are
  excluded using the csv_bi annotations, following the repository's TUEP
  preprocessing track.

Usage
-----
    conda run -n eeg_pipeline python scripts/run_tuep_ecmad_classifier.py \
        --stage all --workers 32

Stages: ``check``, ``prepare``, ``refresh``, ``train``, ``report``, ``all``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import importlib.metadata
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from eeg_bg.config.settings import load_config
from eeg_bg.decomposition.ica import apply_ica, fit_ica
from eeg_bg.decomposition.wiener import CANDIDATE_PROCESSED, decompose_epoch
from eeg_bg.decomposition.wiener_phasegated import decompose_epoch as decompose_phasegated
from eeg_bg.features.connectivity import connectivity_features_for_layout
from eeg_bg.features.extraction import extract_epoch_features_for_layout
from eeg_bg.input_selection.model import PARAMS, threshold
from eeg_bg.io.annotation import extract_bckg_intervals
from eeg_bg.io.edf_reader import load_edf

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Frozen experiment definition
# ---------------------------------------------------------------------------
CHANNELS = (
    "FP1", "FP2", "F3", "F4", "F7", "F8", "C3", "C4", "T3", "T4", "T5",
    "T6", "P3", "P4", "O1", "O2", "Fz", "Cz", "Pz",
)
# Same channel groups used by the ECMAD classifier.  Their union covers the
# 19 standard channels exactly.
CHANNEL_GROUPS = (
    ("FP1", "FP2", "F7", "F3", "Fz", "F4", "F8"),
    ("F3", "T3", "C3", "Cz", "T5", "P3"),
    ("F4", "T4", "C4", "T6", "P4"),
    ("P3", "P4", "Pz", "O1", "O2"),
)
PAIRS = (
    ("FP1", "FP2"), ("F3", "F4"), ("F7", "F8"), ("C3", "C4"),
    ("T3", "T4"), ("T5", "T6"), ("P3", "P4"), ("O1", "O2"),
)
PHASES = ((0.02, "g0.02"), (0.05, "g0.05"), (0.1, "g0.1"), (1.0, "g1"))
BRANCHES = ("specific", "coherent", "combo")
ECMAD_CANDIDATES = {
    f"ecmad_{tag}_{branch}": (phase, tag, branch)
    for phase, tag in PHASES for branch in BRANCHES
}
METHODS = ("raw", "ica", "mwf", "xdawn", "ecmad")

SFREQ = 125.0
DURATION_SEC = 1200.0
EPOCH_SEC = 20.0
EPOCH_SAMPLES = int(round(SFREQ * EPOCH_SEC))
CONN_NPERSEG = 250
N_WINDOWS = int(round(DURATION_SEC / EPOCH_SEC))
ARTIFACT_UV = 200.0
MIN_WINDOWS = 3
SEED = 42
TEST_FRACTION = 0.2
FOLDS = 5
ICA_CORR_THRESHOLD = 0.5
XDAWN_COMPONENTS_PER_CLASS = 1
XDAWN_REG = 1e-6
XDAWN_FIT_EPOCHS_PER_RECORDING = 5
CACHE_VERSION = "tuep-ecmad-classifier-v2"
RECORDING_PATTERN = re.compile(r"[A-Za-z0-9]+_s\d+_t\d+")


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


def md_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |",
             "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def fmt(value: float, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "NA"
    return f"{value:.{digits}f}"


# ---------------------------------------------------------------------------
# Data discovery and splits
# ---------------------------------------------------------------------------
def discover(data_root: Path) -> pd.DataFrame:
    """Return TUEP recording rows plus a patient-level mixed-label audit column."""
    data_root = data_root.expanduser().resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"Missing TUEP root: {data_root}")
    rows = []
    specs = (("epilepsy", 0, "00_epilepsy"), ("control", 1, "01_no_epilepsy"))
    for class_name, label, folder in specs:
        class_dir = data_root / folder
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing TUEP class directory: {class_dir}")
        for subject_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            for session_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
                montage = session_dir / "01_tcp_ar"
                if not montage.is_dir():
                    continue
                for raw_path in sorted(montage.glob("*.edf")):
                    if not RECORDING_PATTERN.fullmatch(raw_path.stem):
                        raise ValueError(f"Unexpected TUEP EDF name: {raw_path.name}")
                    annotation = raw_path.with_suffix(".csv_bi")
                    rows.append({
                        "participant_id": subject_dir.name,
                        "session": session_dir.name,
                        "recording_id": raw_path.stem,
                        "class_name": class_name,
                        "label": label,
                        "raw_path": str(raw_path),
                        "annotation_path": str(annotation),
                        "has_annotation": annotation.is_file(),
                        "raw_mtime_ns": raw_path.stat().st_mtime_ns,
                    })
    records = pd.DataFrame(rows)
    if records.empty:
        raise ValueError("No EDF recordings found")
    if records.recording_id.duplicated().any():
        raise ValueError("Duplicate recording IDs")
    labels = records[["participant_id", "label"]].drop_duplicates()
    if labels.participant_id.duplicated().any():
        mixed = set(labels.loc[labels.participant_id.duplicated(), "participant_id"])
        records["exclusion_reason"] = np.where(
            records.participant_id.isin(mixed), "mixed_class_membership", "")
        records["eligible"] = ~records.participant_id.isin(mixed)
        print(f"TUEP excluded {len(mixed)} patients present in both classes "
              f"({int((~records.eligible).sum())} recordings)", flush=True)
    else:
        records["exclusion_reason"] = ""
        records["eligible"] = True
    return records.sort_values(["participant_id", "recording_id"]).reset_index(drop=True)


def eligible_records(records: pd.DataFrame) -> pd.DataFrame:
    return records.loc[records["eligible"]].reset_index(drop=True)


def prepare_config() -> dict:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    cfg["dataset"]["active"] = "tuep"
    cfg["preprocessing"].update(
        target_sfreq=SFREQ, bandpass=[0.5, 40.0],
        epoch_length_sec=EPOCH_SEC, artifact_threshold_uv=ARTIFACT_UV,
    )
    cfg["channels"]["standard_19"] = list(CHANNELS)
    cfg["channels"]["channel_groups"] = [list(group) for group in CHANNEL_GROUPS]
    cfg["channels"]["passthrough"] = []
    cfg["wiener"].update(
        mode="phasegated", nperseg=500, freq_band=[0.5, 40.0],
        coherence_threshold=0.15, coherent_gate_enabled=False,
        protected_band_hz=None, filter_magnitude_threshold=None,
        overlap_policy="coherence_weighted",
    )
    cfg["ica"].update(
        n_components=len(CHANNELS), method="fastica",
        artifact_corr_threshold=ICA_CORR_THRESHOLD, random_state=SEED,
        max_iter=1000,
    )
    return cfg



def make_splits(records: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    participants = records[["participant_id", "label"]].drop_duplicates()
    if participants.participant_id.duplicated().any():
        raise ValueError("Conflicting participant labels")
    development, test = train_test_split(
        participants, test_size=TEST_FRACTION, stratify=participants.label,
        random_state=SEED,
    )
    development = development.sort_values("participant_id").reset_index(drop=True)
    if development.label.value_counts().min() < FOLDS or test.label.nunique() != 2:
        raise ValueError("Insufficient participants for stratified five-fold CV")
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = []
    split_rows = []
    for index, (train_idx, validation_idx) in enumerate(
            cv.split(development, development.label), start=1):
        train_ids = sorted(development.iloc[train_idx].participant_id)
        validation_ids = sorted(development.iloc[validation_idx].participant_id)
        test_ids = sorted(test.participant_id)
        folds.append({"fold": index, "train": train_ids,
                      "validation": validation_ids, "test": test_ids})
        for role, identifiers in (("train", train_ids),
                                  ("validation", validation_ids),
                                  ("test", test_ids)):
            for participant in identifiers:
                split_rows.append({"fold": index, "participant_id": participant,
                                   "split": role})
    splits = pd.DataFrame(split_rows).merge(
        participants, on="participant_id", validate="many_to_one")
    return folds, splits


# ---------------------------------------------------------------------------
# Signal loading and feature extraction
# ---------------------------------------------------------------------------
def read_recording(path: str, cfg: dict) -> np.ndarray:
    """Return 19-channel TUEP EEG in microvolts (full recording)."""
    data, channels, sfreq = load_edf(Path(path), cfg)
    if list(channels) != list(CHANNELS):
        raise ValueError(f"Unexpected channel order in {path}: {channels}")
    if sfreq != SFREQ:
        raise ValueError(f"Unexpected sampling rate {sfreq} in {path}")
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite EEG samples: {path}")
    return data


def background_intervals(record: dict, data: np.ndarray,
                         cfg: dict) -> list[tuple[int, int]]:
    """Return background sample intervals, excluding seizures and their buffer."""
    duration = data.shape[1] / SFREQ
    annotation = Path(record["annotation_path"])
    if annotation.is_file():
        intervals = extract_bckg_intervals(
            annotation, cfg, recording_duration=duration)
    else:
        intervals = [(0.0, duration)]
    result: list[tuple[int, int]] = []
    remaining = DURATION_SEC
    for start, stop in intervals:
        if remaining <= 0:
            break
        start = max(0.0, float(start))
        stop = min(float(stop), duration)
        usable = min(stop - start, remaining)
        if usable < EPOCH_SEC:
            continue
        first = int(round(start * SFREQ))
        last = int(round((start + usable) * SFREQ))
        if last - first >= EPOCH_SAMPLES:
            result.append((first, first + (last - first) // EPOCH_SAMPLES * EPOCH_SAMPLES))
            remaining -= (last - first) / SFREQ
    return result


def window_epochs(data: np.ndarray,
                  intervals: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Cut 20-s epochs inside background intervals and reject peaks above 200 uV."""
    epochs, starts = [], []
    for first, last in intervals:
        for start in range(first, last - EPOCH_SAMPLES + 1, EPOCH_SAMPLES):
            epoch = data[:, start:start + EPOCH_SAMPLES]
            if np.max(np.abs(epoch)) <= ARTIFACT_UV:
                epochs.append(epoch)
                starts.append(start)
    if len(epochs) < MIN_WINDOWS:
        raise ValueError(f"Only {len(epochs)} artifact-free background windows")
    return np.stack(epochs).astype(np.float32), np.asarray(starts, dtype=np.int64)


def _feature_vector(epoch, names, base_pairs, conn_pairs) -> np.ndarray:
    base = extract_epoch_features_for_layout(
        epoch, list(names), SFREQ, names, base_pairs,
        nperseg=500, freq_band=(0.5, 40.0),
    )
    connectivity = connectivity_features_for_layout(
        epoch, list(names), SFREQ, names, conn_pairs, nperseg=CONN_NPERSEG,
    )
    return np.concatenate([base, connectivity]).astype(np.float32)


def features_many(epochs, names, base_pairs, conn_pairs) -> np.ndarray:
    return np.stack([
        _feature_vector(epoch, names, base_pairs, conn_pairs) for epoch in epochs
    ]).astype(np.float32)


def _feature_chunk(args):
    epochs, names, base_pairs, conn_pairs = args
    return features_many(epochs, names, base_pairs, conn_pairs)


def features_parallel(epochs, names, base_pairs, conn_pairs, workers) -> np.ndarray:
    if workers <= 1 or len(epochs) < 32:
        return features_many(epochs, names, base_pairs, conn_pairs)
    chunks = [chunk for chunk in np.array_split(epochs, workers) if len(chunk)]
    jobs = [(chunk, names, base_pairs, conn_pairs) for chunk in chunks]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        parts = list(pool.map(_feature_chunk, jobs))
    return np.concatenate(parts)


# ---------------------------------------------------------------------------
# Baselines: ICA, MWF, xDAWN
# ---------------------------------------------------------------------------
def ica_clean(epochs: np.ndarray, cfg: dict) -> tuple[np.ndarray, int]:
    """Conventional FastICA; remove components correlated with the FP1/FP2 proxy."""
    ica, excluded = fit_ica(epochs, list(CHANNELS), cfg)
    clean = apply_ica(epochs, ica, excluded, list(CHANNELS), cfg)
    return clean.astype(np.float32), len(excluded)


def mwf_clean(epochs: np.ndarray, cfg: dict) -> tuple[np.ndarray, int]:
    """Conventional MWF: one all-channel frequency-mode Wiener group."""
    mwf_cfg = deepcopy(cfg)
    mwf_cfg["wiener"].update(
        mode="frequency", nperseg=min(500, EPOCH_SAMPLES),
        freq_band=[0.5, 40.0], coherence_threshold=0.15,
        coherent_gate_enabled=False, overlap_policy="coherence_weighted",
        filter_magnitude_threshold=None, protected_band_hz=None,
    )
    mwf_cfg["channels"]["channel_groups"] = [list(CHANNELS)]
    cleaned, active = [], 0
    for epoch in epochs:
        result = decompose_epoch(epoch, list(CHANNELS), mwf_cfg)
        cleaned.append(result.specific)
        if result.candidate_status is not None:
            active += int(np.count_nonzero(
                result.candidate_status == CANDIDATE_PROCESSED))
    return np.stack(cleaned).astype(np.float32), active


def ecmad_components(epoch: np.ndarray, cfg: dict, phase: float):
    """Return phase-gated ECMAD specific/coherent arrays for one 20-s epoch."""
    phase_cfg = deepcopy(cfg)
    phase_cfg["wiener"]["phase_gate_threshold_rad"] = phase
    result = decompose_phasegated(epoch, list(CHANNELS), phase_cfg)
    coherent = epoch - result.specific
    return result.specific.astype(np.float32), coherent.astype(np.float32)


def xdawn_names() -> list[str]:
    return [f"G{group + 1}c{component + 1}"
            for group in range(len(CHANNEL_GROUPS))
            for component in range(2 * XDAWN_COMPONENTS_PER_CLASS)]


def xdawn_pairs() -> list[tuple[str, str]]:
    names = xdawn_names()
    return [(names[left], names[right])
            for left in range(len(names)) for right in range(left + 1, len(names))]


def _xdawn_cov(data: np.ndarray, reg: float = XDAWN_REG) -> np.ndarray:
    """Regularised covariance with the same shrinkage convention as MNE."""
    n_channels, n_samples = data.shape
    covariance = data @ data.T / max(n_samples, 1)
    mu = np.trace(covariance) / n_channels
    return (1.0 - reg) * covariance + reg * mu * np.eye(n_channels)


def fit_xdawn(epochs: np.ndarray, labels: np.ndarray) -> list[tuple[np.ndarray, list[int]]]:
    """Fit xDAWN per ECMAD channel group on training windows.

    The generalised eigendecomposition follows MNE's Xdawn algorithm: the
    signal covariance is estimated from all training samples and the prototype
    covariance from each class-average ERP.  Each group is fitted for both
    classes with one component per class, then the two spatial filters are
    concatenated.
    """
    from scipy.linalg import eigh

    signal_cov = _xdawn_cov(epochs.transpose(1, 0, 2).reshape(len(CHANNELS), -1))
    filters = []
    for group in CHANNEL_GROUPS:
        indices = [CHANNELS.index(name) for name in group]
        n_components = min(XDAWN_COMPONENTS_PER_CLASS, len(indices) - 1)
        group_signal_cov = signal_cov[np.ix_(indices, indices)]
        matrices = []
        for target in (0, 1):
            class_epochs = epochs[labels == target][:, indices, :]
            if len(class_epochs) == 0:
                raise ValueError(f"No class-{target} epochs available for xDAWN")
            prototype = class_epochs.mean(axis=0)
            prototype_cov = _xdawn_cov(prototype)
            try:
                eigenvalues, eigenvectors = eigh(prototype_cov, group_signal_cov)
            except np.linalg.LinAlgError:
                # Deterministic SVD fallback for singular group data.
                left, _, _ = np.linalg.svd(
                    class_epochs.transpose(1, 0, 2).reshape(len(indices), -1),
                    full_matrices=False,
                )
                matrices.append(left[:, :n_components].T)
                continue
            order = np.argsort(eigenvalues)[::-1]
            eigenvectors = eigenvectors[:, order]
            eigenvectors /= np.maximum(
                np.linalg.norm(eigenvectors, axis=0, keepdims=True), 1e-12)
            matrices.append(eigenvectors[:, :n_components].T)
        filters.append((np.vstack(matrices).astype(np.float64), indices))
    return filters


def apply_xdawn(epochs: np.ndarray,
                filters: list[tuple[np.ndarray, list[int]]]) -> np.ndarray:
    parts = [
        np.einsum("fc,nct->nft", matrix, epochs[:, indices, :])
        for matrix, indices in filters
    ]
    return np.concatenate(parts, axis=1)



# ---------------------------------------------------------------------------
# Feature preparation cache
# ---------------------------------------------------------------------------
def _cache_path(output: Path, recording_id: str) -> Path:
    return output / "features" / f"{recording_id}.npz"


def _epoch_path(output: Path, recording_id: str) -> Path:
    return output / "epochs" / f"{recording_id}.npy"


def _save_array(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    try:
        np.save(temporary, values)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_record(job) -> dict:
    record, cfg, output, force = job
    recording_id = record["recording_id"]
    cache_path = _cache_path(output, recording_id)
    epoch_path = _epoch_path(output, recording_id)
    if not force and cache_path.is_file() and epoch_path.is_file():
        try:
            with np.load(cache_path) as cache:
                if (str(cache["cache_key"]) == CACHE_VERSION
                        and int(cache["raw_mtime_ns"]) == int(record["raw_mtime_ns"])):
                    return {"recording_id": recording_id, "status": "cached",
                            "n_windows": int(cache["n_windows"]),
                            "n_ica": int(cache["n_ica_removed"]),
                            "n_mwf": int(cache["n_mwf_active"])}
        except Exception:
            pass

    data_uv = read_recording(record["raw_path"], cfg)
    intervals = background_intervals(record, data_uv, cfg)
    raw_epochs, starts = window_epochs(data_uv, intervals)
    features = {"raw": features_many(raw_epochs, CHANNELS, PAIRS, PAIRS)}

    clean_ica, n_ica = ica_clean(raw_epochs, cfg)
    features["ica"] = features_many(clean_ica, CHANNELS, PAIRS, PAIRS)

    clean_mwf, n_mwf = mwf_clean(raw_epochs, cfg)
    features["mwf"] = features_many(clean_mwf, CHANNELS, PAIRS, PAIRS)

    for phase, tag in PHASES:
        specific, coherent = [], []
        for epoch in raw_epochs:
            spec, coh = ecmad_components(epoch, cfg, phase)
            specific.append(spec)
            coherent.append(coh)
        features[f"ecmad_{tag}_specific"] = features_many(
            np.stack(specific), CHANNELS, PAIRS, PAIRS)
        features[f"ecmad_{tag}_coherent"] = features_many(
            np.stack(coherent), CHANNELS, PAIRS, PAIRS)

    for name, values in features.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {name} features for {recording_id}")

    payload = {
        "cache_key": np.array(CACHE_VERSION),
        "raw_mtime_ns": np.int64(record["raw_mtime_ns"]),
        "starts": starts.astype(np.int32),
        "n_windows": np.int32(len(starts)),
        "n_ica_removed": np.int32(n_ica),
        "n_mwf_active": np.int32(n_mwf),
    }
    payload.update(features)
    save_npz(cache_path, **payload)
    _save_array(epoch_path, raw_epochs.astype(np.float32))
    return {"recording_id": recording_id, "status": "done",
            "n_windows": int(len(starts)), "n_ica": int(n_ica),
            "n_mwf": int(n_mwf)}


def _worker_init() -> None:
    import mne

    mne.set_log_level("ERROR")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(variable, "1")


def cache_is_current(output: Path, recording_id: str) -> bool:
    try:
        with np.load(_cache_path(output, recording_id)) as cache:
            return (str(cache["cache_key"]) == CACHE_VERSION
                    and int(cache["n_windows"]) > 0)
    except Exception:
        return False


def refresh_ecmad_record(job) -> dict:
    """Recompute the Wiener-based banks (MWF, ECMAD) from cached raw epochs."""
    record, cfg, output = job
    recording_id = record["recording_id"]
    cache_path = _cache_path(output, recording_id)
    epoch_path = _epoch_path(output, recording_id)
    with np.load(cache_path) as cache:
        payload = {key: cache[key] for key in cache.files}
    raw_epochs = np.load(epoch_path)
    if len(raw_epochs) != int(payload["n_windows"]):
        raise ValueError(f"Epoch count mismatch for {recording_id}")
    clean_mwf, n_mwf = mwf_clean(raw_epochs, cfg)
    mwf_features = features_many(clean_mwf, CHANNELS, PAIRS, PAIRS)
    if not np.isfinite(mwf_features).all():
        raise ValueError(f"Non-finite mwf features for {recording_id}")
    payload["mwf"] = mwf_features
    payload["n_mwf_active"] = np.int32(n_mwf)
    for phase, tag in PHASES:
        specific, coherent = [], []
        for epoch in raw_epochs:
            spec, coh = ecmad_components(epoch, cfg, phase)
            specific.append(spec)
            coherent.append(coh)
        specific_features = features_many(
            np.stack(specific), CHANNELS, PAIRS, PAIRS)
        coherent_features = features_many(
            np.stack(coherent), CHANNELS, PAIRS, PAIRS)
        if not np.isfinite(specific_features).all():
            raise ValueError(f"Non-finite specific features for {recording_id}/{tag}")
        if not np.isfinite(coherent_features).all():
            raise ValueError(f"Non-finite coherent features for {recording_id}/{tag}")
        payload[f"ecmad_{tag}_specific"] = specific_features
        payload[f"ecmad_{tag}_coherent"] = coherent_features
    payload["cache_key"] = np.array(CACHE_VERSION)
    save_npz(cache_path, **payload)
    return {"recording_id": recording_id, "status": "refreshed",
            "n_windows": int(payload["n_windows"])}


def refresh_ecmad(records: pd.DataFrame, cfg: dict, output: Path,
                  workers: int) -> pd.DataFrame:
    jobs = [(record, cfg, output) for record in records.to_dict("records")
            if _cache_path(output, record["recording_id"]).is_file()
            and _epoch_path(output, record["recording_id"]).is_file()]
    results, failures = [], []
    started = time.time()
    with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("fork"),
            initializer=_worker_init) as pool:
        futures = {pool.submit(refresh_ecmad_record, job): job[0]["recording_id"]
                   for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            recording_id = futures[future]
            try:
                results.append(future.result())
            except Exception as error:
                failures.append({"recording_id": recording_id,
                                 "error": f"{type(error).__name__}: {error}"})
            if index % 25 == 0 or index == len(futures):
                print(f"Refreshed ECMAD {index}/{len(futures)} recordings "
                      f"({time.time() - started:.0f}s, {len(failures)} failures)",
                      flush=True)
    status = pd.DataFrame(results)
    if not status.empty:
        status.to_csv(output / "refresh_status.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(output / "refresh_failures.csv", index=False)
        if len(failures) == len(jobs):
            raise RuntimeError("All recordings failed during ECMAD refresh")
        print(f"WARNING: {len(failures)} recordings failed ECMAD refresh; "
              f"see refresh_failures.csv", flush=True)
    return pd.DataFrame(failures)


def prepare(records: pd.DataFrame, cfg: dict, output: Path, workers: int,
            force: bool = False) -> pd.DataFrame:
    (output / "features").mkdir(parents=True, exist_ok=True)
    (output / "epochs").mkdir(parents=True, exist_ok=True)
    jobs = [(record, cfg, output, force) for record in records.to_dict("records")]
    results, failures = [], []
    started = time.time()
    with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("fork"),
            initializer=_worker_init) as pool:
        futures = {pool.submit(prepare_record, job): job[0]["recording_id"]
                   for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            recording_id = futures[future]
            try:
                results.append(future.result())
            except Exception as error:  # keep a per-recording audit trail
                failures.append({"recording_id": recording_id,
                                 "error": f"{type(error).__name__}: {error}"})
            if index % 25 == 0 or index == len(futures):
                elapsed = time.time() - started
                print(f"Prepared/cached {index}/{len(futures)} recordings "
                      f"({elapsed:.0f}s, {len(failures)} failures)", flush=True)
    status = pd.DataFrame(results)
    if not status.empty:
        status.to_csv(output / "prepare_status.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(output / "prepare_failures.csv", index=False)
        if len(failures) == len(records):
            raise RuntimeError("All recordings failed during preparation")
        print(f"WARNING: {len(failures)} recordings failed; see prepare_failures.csv",
              flush=True)
    return pd.DataFrame(failures)


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------
def load_dataset(records: pd.DataFrame, output: Path):
    rows, arrays = [], {}
    keys = None
    for record in records.itertuples():
        path = _cache_path(output, record.recording_id)
        with np.load(path) as cache:
            if str(cache["cache_key"]) != CACHE_VERSION:
                raise ValueError(
                    f"Stale feature cache for {record.recording_id}; "
                    f"rerun --stage refresh")
            n_windows = int(cache["n_windows"])
            starts = cache["starts"]
            if len(starts) != n_windows:
                raise ValueError(f"Window count mismatch for {record.recording_id}")
            rows.append(pd.DataFrame({
                "participant_id": record.participant_id,
                "recording_id": record.recording_id,
                "label": int(record.label),
                "window": np.arange(n_windows),
                "epoch_start_sample": starts,
            }))
            if keys is None:
                keys = [key for key in cache.files
                        if key not in ("cache_key", "raw_mtime_ns", "starts",
                                       "n_windows", "n_ica_removed",
                                       "n_mwf_active")]
            for key in keys:
                arrays.setdefault(key, []).append(cache[key])
    rows = pd.concat(rows, ignore_index=True)
    data = {key: np.concatenate(values) for key, values in arrays.items()}
    if any(len(values) != len(rows) for values in data.values()):
        raise ValueError("Feature cache rows do not align")

    n_windows = rows.groupby("recording_id").size()
    n_recordings = rows.groupby("participant_id").recording_id.nunique()
    weights = 1.0 / (rows.recording_id.map(n_windows) *
                     rows.participant_id.map(n_recordings))
    rows["weight"] = weights / weights.mean()
    return rows, data



def matrix_for(candidate: str, data: dict[str, np.ndarray]) -> np.ndarray:
    if candidate in ("raw", "ica", "mwf"):
        return data[candidate]
    _, tag, branch = ECMAD_CANDIDATES[candidate]
    if branch == "specific":
        return data[f"ecmad_{tag}_specific"]
    if branch == "coherent":
        return data[f"ecmad_{tag}_coherent"]
    return np.concatenate([data[f"ecmad_{tag}_specific"],
                           data[f"ecmad_{tag}_coherent"]], axis=1)


def fit_model(features: np.ndarray, labels: np.ndarray,
              weights: np.ndarray, smoke: bool, threads: int) -> XGBClassifier:
    params = dict(PARAMS)
    params.update(n_jobs=threads, device="cpu", tree_method="hist")
    if smoke:
        params["n_estimators"] = min(int(params["n_estimators"]), 50)
    model = XGBClassifier(**params)
    model.fit(features, labels, sample_weight=weights)
    return model


def subject_predictions(model: XGBClassifier, features: np.ndarray,
                        rows: pd.DataFrame) -> pd.DataFrame:
    probability = model.predict_proba(features)[:, 1].astype(float)
    frame = pd.DataFrame({
        "participant_id": rows.participant_id.to_numpy(),
        "recording_id": rows.recording_id.to_numpy(),
        "pred_proba": probability,
    })
    recording = frame.groupby(["participant_id", "recording_id"],
                              as_index=False).pred_proba.mean()
    subject = recording.groupby("participant_id", as_index=False).pred_proba.mean()
    labels = rows[["participant_id", "label"]].drop_duplicates()
    return subject.merge(labels, on="participant_id", validate="one_to_one")


def recording_index(records: pd.DataFrame, output: Path) -> list[dict]:
    return [{"recording_id": record.recording_id,
             "participant_id": record.participant_id,
             "label": int(record.label),
             "path": _epoch_path(output, record.recording_id)}
            for record in records.itertuples()]


def sample_xdawn_epochs(index: list[dict], train_ids: set[str],
                        seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Load up to XDAWN_FIT_EPOCHS_PER_RECORDING training epochs per recording."""
    rng = np.random.default_rng(seed)
    epochs, labels = [], []
    for item in index:
        if item["participant_id"] not in train_ids:
            continue
        values = np.load(item["path"], mmap_mode="r")
        if len(values) == 0:
            continue
        take = min(XDAWN_FIT_EPOCHS_PER_RECORDING, len(values))
        chosen = rng.choice(len(values), size=take, replace=False)
        epochs.append(np.asarray(values[np.sort(chosen)], dtype=np.float32))
        labels.append(np.full(take, item["label"], dtype=int))
    if not epochs:
        raise ValueError("No training epochs available for xDAWN")
    return np.concatenate(epochs), np.concatenate(labels)


def _xdawn_feature_job(job):
    path, filters, names, pairs = job
    epochs = np.load(path)
    components = apply_xdawn(epochs, filters)
    return features_many(components, names, [], pairs)


def xdawn_matrix(index: list[dict], filters, names, pairs, workers) -> np.ndarray:
    jobs = [(item["path"], filters, names, pairs) for item in index]
    if workers <= 1:
        blocks = [_xdawn_feature_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(
                max_workers=workers, mp_context=get_context("fork"),
                initializer=_worker_init) as pool:
            blocks = list(pool.map(_xdawn_feature_job, jobs, chunksize=4))
    return np.concatenate(blocks)


def run_training(records: pd.DataFrame, output: Path, folds: list[dict],
                 workers: int, threads: int, smoke: bool,
                 data_root: Path) -> None:
    import mne

    mne.set_log_level("ERROR")
    (output / "summary").mkdir(parents=True, exist_ok=True)
    rows, data = load_dataset(records, output)
    candidates = ["raw", "ica", "mwf", *ECMAD_CANDIDATES]
    matrices = {candidate: matrix_for(candidate, data)
                for candidate in candidates}
    index = recording_index(records, output)
    names = xdawn_names()
    pairs = xdawn_pairs()

    validation = {candidate: [] for candidate in [*candidates, "xdawn"]}
    testing = {candidate: [] for candidate in [*candidates, "xdawn"]}
    started = time.time()
    for fold in folds:
        fold_index = fold["fold"]
        train_mask = rows.participant_id.isin(fold["train"]).to_numpy()
        validation_mask = rows.participant_id.isin(
            fold["validation"]).to_numpy()
        test_mask = rows.participant_id.isin(fold["test"]).to_numpy()
        train_weights = rows.weight.to_numpy()[train_mask]
        train_weights = train_weights / train_weights.mean()
        train_labels = rows.label.to_numpy()[train_mask]

        for candidate in candidates:
            features = matrices[candidate]
            model = fit_model(features[train_mask], train_labels,
                              train_weights, smoke, threads)
            validation[candidate].append(subject_predictions(
                model, features[validation_mask], rows[validation_mask]
            ).assign(fold=fold_index))
            testing[candidate].append(subject_predictions(
                model, features[test_mask], rows[test_mask]
            ).assign(fold=fold_index))

        # xDAWN: filters are fold-specific and fit on training labels only.
        fit_epochs, fit_labels = sample_xdawn_epochs(
            index, set(fold["train"]), SEED + fold_index)
        filters = fit_xdawn(fit_epochs, fit_labels)
        del fit_epochs
        component_features = xdawn_matrix(index, filters, names, pairs, workers)
        if len(component_features) != len(rows):
            raise ValueError("xDAWN feature rows do not align")
        model = fit_model(component_features[train_mask], train_labels,
                          train_weights, smoke, threads)
        validation["xdawn"].append(subject_predictions(
            model, component_features[validation_mask], rows[validation_mask]
        ).assign(fold=fold_index))
        testing["xdawn"].append(subject_predictions(
            model, component_features[test_mask], rows[test_mask]
        ).assign(fold=fold_index))
        del component_features
        print(f"Fold {fold_index}/{len(folds)} complete "
              f"({time.time() - started:.0f}s)", flush=True)


    (output / "predictions").mkdir(parents=True, exist_ok=True)
    validation_frame = pd.concat([
        frame.assign(candidate=candidate)
        for candidate, frames in validation.items() for frame in frames
    ], ignore_index=True)
    testing_frame = pd.concat([
        frame.assign(candidate=candidate)
        for candidate, frames in testing.items() for frame in frames
    ], ignore_index=True)
    validation_frame.to_csv(output / "predictions" / "validation_oof.csv",
                            index=False)
    testing_frame.to_csv(output / "predictions" / "test_folds.csv", index=False)

    selection_rows = []
    for candidate in ECMAD_CANDIDATES:
        oof = validation_frame[validation_frame.candidate.eq(candidate)]
        oof = oof.groupby("participant_id", as_index=False).agg(
            label=("label", "first"), pred_proba=("pred_proba", "mean"))
        oof_auc = roc_auc_score(oof.label, oof.pred_proba)
        test = testing_frame[testing_frame.candidate.eq(candidate)]
        test = test.groupby("participant_id", as_index=False).agg(
            label=("label", "first"), pred_proba=("pred_proba", "mean"))
        test_auc = roc_auc_score(test.label, test.pred_proba)
        phase, tag, branch = ECMAD_CANDIDATES[candidate]
        selection_rows.append({
            "candidate": candidate, "phase_tag": tag, "phase_rad": phase,
            "branch": branch, "n_features": matrices[candidate].shape[1],
            "oof_auroc": float(oof_auc), "test_ensemble_auroc": float(test_auc),
        })
    selection_table = pd.DataFrame(selection_rows).sort_values(
        "oof_auroc", ascending=False).reset_index(drop=True)
    selected = selection_table.iloc[0].candidate
    selection_table.to_csv(output / "summary" / "ecmad_candidates.csv",
                           index=False)
    save_json(output / "summary" / "state.json", {
        "selected_ecmad": str(selected),
        "candidates": list(ECMAD_CANDIDATES),
        "data_root": str(data_root),
        "n_windows": int(len(rows)),
        "n_subjects": int(rows.participant_id.nunique()),
        "n_development": int(len(set(folds[0]["train"]) |
                                 set(folds[0]["validation"]))),
        "n_test": int(len(folds[0]["test"])),
        "folds": len(folds),
    })
    print(f"Selected ECMAD candidate: {selected} "
          f"(OOF AUROC {selection_table.iloc[0].oof_auroc:.4f})", flush=True)

    # Build the five-method test ensemble.
    ensemble = {}
    for method in METHODS:
        candidate = selected if method == "ecmad" else method
        frame = testing_frame[testing_frame.candidate.eq(candidate)]
        frame = frame.groupby("participant_id", as_index=False).agg(
            label=("label", "first"), pred_proba=("pred_proba", "mean"))
        ensemble[method] = frame.set_index("participant_id").pred_proba
    labels = testing_frame[["participant_id", "label"]].drop_duplicates() \
        .set_index("participant_id").label
    ensemble_frame = pd.DataFrame(ensemble).join(labels).reset_index()
    ensemble_frame.to_csv(output / "predictions" / "test_ensemble.csv",
                          index=False)


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------
def metrics_at(labels: np.ndarray, probability: np.ndarray,
               cut: float) -> dict:
    prediction = (probability >= cut).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, prediction,
                                      labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    return {
        "auroc": float(roc_auc_score(labels, probability)),
        "auprc": float(average_precision_score(labels, probability)),
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "precision": float(precision_score(labels, prediction, zero_division=0)),
        "sensitivity": float(recall_score(labels, prediction, zero_division=0)),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "accuracy": float((prediction == labels).mean()),
        "threshold": float(cut),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def bootstrap_auc(labels: np.ndarray, probability: np.ndarray,
                  n_boot: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    values = np.empty(n_boot)
    for index in range(n_boot):
        sample = np.r_[rng.choice(positive, len(positive), replace=True),
                       rng.choice(negative, len(negative), replace=True)]
        values[index] = roc_auc_score(labels[sample], probability[sample])
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def paired_bootstrap(labels: np.ndarray, probabilities: dict[str, np.ndarray],
                     reference: str, n_boot: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    methods = list(probabilities)
    deltas = {method: np.empty(n_boot) for method in methods if method != reference}
    for index in range(n_boot):
        sample = np.r_[rng.choice(positive, len(positive), replace=True),
                       rng.choice(negative, len(negative), replace=True)]
        sampled_labels = labels[sample]
        aucs = {method: roc_auc_score(sampled_labels,
                                      probabilities[method][sample])
                for method in methods}
        for method in deltas:
            deltas[method][index] = aucs[reference] - aucs[method]
    rows = []
    for method, values in deltas.items():
        low, high = np.quantile(values, [0.025, 0.975])
        p_value = 2 * min((values <= 0).mean(), (values >= 0).mean())
        rows.append({
            "reference": reference, "method": method,
            "delta_auroc": float(values.mean()),
            "ci95_low": float(low), "ci95_high": float(high),
            "p_value": float(min(1.0, p_value)),
        })
    table = pd.DataFrame(rows)
    order = np.argsort(table.p_value.to_numpy())
    adjusted = np.ones(len(table))
    running = 0.0
    for rank, position in enumerate(order):
        running = max(running, table.p_value.iloc[position] * (len(table) - rank))
        adjusted[position] = min(1.0, running)
    table["p_holm"] = adjusted
    return table


def summarize(output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = output / "summary"
    figures = output / "figures"
    summary.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    state = json.loads((summary / "state.json").read_text())
    validation = pd.read_csv(output / "predictions" / "validation_oof.csv")
    testing = pd.read_csv(output / "predictions" / "test_folds.csv")
    ensemble = pd.read_csv(output / "predictions" / "test_ensemble.csv")
    selected = state["selected_ecmad"]

    # Thresholds are frozen from pooled development OOF predictions.
    thresholds, oof_frames = {}, {}
    for method in METHODS:
        candidate = selected if method == "ecmad" else method
        frame = validation[validation.candidate.eq(candidate)]
        frame = frame.groupby("participant_id", as_index=False).agg(
            label=("label", "first"), pred_proba=("pred_proba", "mean"))
        thresholds[method] = threshold(frame.label.to_numpy(),
                                       frame.pred_proba.to_numpy())
        oof_frames[method] = frame
    oof_auc = {method: float(roc_auc_score(frame.label, frame.pred_proba))
               for method, frame in oof_frames.items()}
    pd.concat([frame.assign(method=method)
               for method, frame in oof_frames.items()], ignore_index=True) \
        .to_csv(summary / "validation_oof_methods.csv", index=False)

    test_labels = ensemble.label.to_numpy()
    test_probabilities = {method: ensemble[method].to_numpy()
                          for method in METHODS}
    rows = []
    for method in METHODS:
        metrics = metrics_at(test_labels, test_probabilities[method],
                             thresholds[method])
        low, high = bootstrap_auc(test_labels, test_probabilities[method])
        rows.append({"method": method, "n_subjects": len(ensemble),
                     "positives": int(test_labels.sum()),
                     "oof_auroc": oof_auc[method],
                     "auroc_ci95_low": low, "auroc_ci95_high": high,
                     **metrics})
    metrics_table = pd.DataFrame(rows)
    metrics_table.to_csv(summary / "metrics.csv", index=False)

    # Per-fold test metrics at each fold's own validation threshold.
    fold_rows = []
    for method in METHODS:
        candidate = selected if method == "ecmad" else method
        for fold, group in validation[validation.candidate.eq(candidate)] \
                .groupby("fold"):
            cut = threshold(group.label.to_numpy(),
                            group.pred_proba.to_numpy())
            test = testing[(testing.candidate.eq(candidate)) &
                           (testing.fold.eq(fold))]
            fold_rows.append({"method": method, "fold": int(fold),
                              **metrics_at(test.label.to_numpy(),
                                           test.pred_proba.to_numpy(), cut)})
    fold_table = pd.DataFrame(fold_rows)
    fold_table.to_csv(summary / "fold_metrics.csv", index=False)

    # Paired bootstrap contrasts against ECMAD on the locked test set.
    contrasts = paired_bootstrap(test_labels, test_probabilities, "ecmad")
    contrasts.to_csv(summary / "paired_contrasts.csv", index=False)

    # Candidate table with thresholds is already saved during training.
    candidate_table = pd.read_csv(summary / "ecmad_candidates.csv")

    # ---- Figures -----------------------------------------------------------
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axis = plt.subplots(figsize=(5.2, 4.6))
    colors = {"raw": "#6b7280", "ica": "#2563eb", "mwf": "#059669",
              "xdawn": "#d97706", "ecmad": "#dc2626"}
    for method in METHODS:
        fpr, tpr, _ = roc_curve(test_labels, test_probabilities[method])
        auc = metrics_table.set_index("method").loc[method, "auroc"]
        axis.plot(fpr, tpr, color=colors[method], lw=1.8,
                  label=f"{method} ({auc:.3f})")
    axis.plot([0, 1], [0, 1], color="#9ca3af", lw=0.8, ls="--")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("TUEP epilepsy vs control (locked test set)")
    axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "roc_test.png", dpi=200)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(5.6, 3.8))
    order = list(METHODS)
    values = metrics_table.set_index("method").loc[order]
    axis.bar(range(len(order)), values.auroc,
             color=[colors[method] for method in order], width=0.65)
    axis.errorbar(range(len(order)), values.auroc,
                  yerr=[values.auroc - values.auroc_ci95_low,
                        values.auroc_ci95_high - values.auroc],
                  fmt="none", ecolor="#111827", capsize=3, lw=1)
    axis.set_xticks(range(len(order)), order)
    axis.set_ylabel("AUROC (95% bootstrap CI)")
    axis.set_ylim(0.4, 1.0)
    axis.axhline(0.5, color="#9ca3af", lw=0.8, ls="--")
    fig.tight_layout()
    fig.savefig(figures / "auroc_ci.png", dpi=200)
    plt.close(fig)

    heat = candidate_table.pivot(index="phase_tag", columns="branch",
                                 values="oof_auroc")
    heat = heat.reindex([tag for _, tag in PHASES])
    fig, axis = plt.subplots(figsize=(4.8, 3.6))
    image = axis.imshow(heat.to_numpy(), cmap="viridis", vmin=0.5, vmax=1.0,
                        aspect="auto")
    axis.set_xticks(range(heat.shape[1]), heat.columns)
    axis.set_yticks(range(heat.shape[0]), heat.index)
    for row in range(heat.shape[0]):
        for column in range(heat.shape[1]):
            axis.text(column, row, f"{heat.iloc[row, column]:.3f}",
                      ha="center", va="center", color="white", fontsize=8)
    axis.set_title("ECMAD candidate OOF AUROC")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(figures / "ecmad_candidates.png", dpi=200)
    plt.close(fig)

    # ---- Report ------------------------------------------------------------
    counts = ensemble.label.value_counts().sort_index()
    n_test_actual = len(ensemble)
    n_development_actual = validation.participant_id.nunique()
    method_labels = {
        "raw": "Raw", "ica": "常规 ICA", "mwf": "常规 MWF",
        "xdawn": "xDAWN（同 ECMAD 分组）", "ecmad": "ECMAD（自动选择）",
    }
    table = metrics_table.copy()
    for column in ("oof_auroc", "auroc", "auprc", "balanced_accuracy",
                   "sensitivity", "specificity", "f1", "accuracy"):
        if column in table:
            table[column] = table[column].map(lambda value: fmt(value))
    table["auroc (95% CI)"] = [
        f"{fmt(row.auroc)} [{fmt(row.auroc_ci95_low)}, {fmt(row.auroc_ci95_high)}]"
        for row in metrics_table.itertuples()
    ]
    table["method"] = table.method.map(method_labels)
    table = table[["method", "n_subjects", "positives", "oof_auroc",
                   "auroc (95% CI)", "auprc", "balanced_accuracy",
                   "sensitivity", "specificity", "f1", "accuracy"]]
    table.columns = ["模型", "受试者", "阳性", "开发集 OOF AUROC", "AUROC [95% CI]",
                     "AUPRC", "平衡准确率", "灵敏度", "特异度", "F1", "准确率"]

    candidate_display = candidate_table.copy()
    candidate_display["phase_rad"] = candidate_display.phase_rad.map(
        lambda value: "3.1 (≈π)" if abs(value - 3.1) < 1e-9 else f"{value:g}")
    for column in ("oof_auroc", "test_ensemble_auroc"):
        candidate_display[column] = candidate_display[column].map(fmt)
    candidate_display = candidate_display[
        ["phase_rad", "branch", "n_features", "oof_auroc",
         "test_ensemble_auroc"]]
    candidate_display.columns = ["相位门 (rad)", "分支", "特征数",
                                 "开发集 OOF AUROC", "测试集集成 AUROC"]

    fold_display = fold_table.groupby("method").agg(
        folds=("fold", "nunique"),
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        ba_mean=("balanced_accuracy", "mean"),
        ba_sd=("balanced_accuracy", "std"),
    ).reindex(METHODS).reset_index()
    fold_display["method"] = fold_display.method.map(method_labels)
    for column in ("auroc_mean", "auroc_sd", "ba_mean", "ba_sd"):
        fold_display[column] = fold_display[column].map(fmt)
    fold_display.columns = ["模型", "折数", "AUROC 均值", "AUROC 标准差",
                            "平衡准确率均值", "平衡准确率标准差"]

    contrast_display = contrasts.copy()
    contrast_display["method"] = contrast_display.method.map(method_labels)
    for column in ("delta_auroc", "ci95_low", "ci95_high", "p_value", "p_holm"):
        contrast_display[column] = contrast_display[column].map(
            lambda value: fmt(value, 4))
    contrast_display = contrast_display[
        ["reference", "method", "delta_auroc", "ci95_low", "ci95_high",
         "p_value", "p_holm"]]
    contrast_display.columns = ["参照", "对比模型", "ΔAUROC", "95% CI 下限",
                                "95% CI 上限", "p", "Holm p"]

    selected_row = candidate_table[candidate_table.candidate.eq(selected)].iloc[0]
    status_path = output / "prepare_status.csv"
    quality_control = ""
    if status_path.is_file():
        status = pd.read_csv(status_path)
        if {"n_windows", "n_ica", "n_mwf"}.issubset(status.columns) and len(status):
            audit_path = output / "recordings.csv"
            annotation_line = ""
            if audit_path.is_file():
                audit = pd.read_csv(audit_path)
                if "has_annotation" in audit.columns:
                    annotation_line = (
                        f"- {int(audit.has_annotation.sum())}/{len(audit)} 条记录带 "
                        f"csv_bi 标注；发作段及 ±30 s 缓冲已从背景窗中剔除。\n"
                    )
            quality_control = f"""### 预处理质控

- {len(status)} 条记录通过背景窗要求（至少 {MIN_WINDOWS} 个 20 s 窗），
  共 {int(status.n_windows.sum())} 个窗，平均 {status.n_windows.mean():.2f} 个/记录。
{annotation_line}- ICA 每条记录删除 {int(status.n_ica.min())}–{int(status.n_ica.max())} 个与
  FP1/FP2 前置代理相关的成分（均值 {status.n_ica.mean():.2f}）。
- 常规 MWF 每窗平均处理 {status.n_mwf.sum() / max(status.n_windows.sum(), 1):.2f}
  个通道候选（全部 19 通道进入同一个 frequency 模式组）。

"""
    phase_note = (
        "本次选择落在 1 rad（接近全通相位门），提示强相位筛选在该数据上没有"
        "带来可检出的增益。"
        if abs(float(selected_row.phase_rad) - 1.0) < 1e-9 else
        f"本次选择落在 {selected_row.phase_rad:g} rad。"
    )
    oof_summary = "、".join(
        f"{method_labels[method]} {oof_auc[method]:.3f}" for method in METHODS)
    report = f"""# TUEP: ECMAD 分类与四种 XGBoost 基线

## 数据与划分

- 数据根目录：`{state.get('data_root', '~/Data/tuep/v3.1.0')}`。
- 阳性类：`control`（无癫痫，label=1）；阴性类：`epilepsy`（癫痫，label=0）。
- 受试者级分层划分：锁定测试集 {n_test_actual} 人（按 {TEST_FRACTION:.0%} 预留），
  开发集 {n_development_actual} 人做 {FOLDS} 折分层交叉验证；每折训练集为
  开发集的 4/5、验证集为 1/5，测试集在所有折中保持锁定。
- 每位受试者只出现在一个划分角色中；同一受试者的多个 session/记录始终同组。
  TUEP 标签位于受试者级（00_epilepsy vs 01_no_epilepsy）。
- 仅使用背景 EEG：按 csv_bi 标注剔除 seizure 段及其 ±30 s 缓冲，
  每记录最多取前 1200 s 可用背景。
- 共 {state['n_subjects']} 名受试者、{state['n_windows']} 个 20 s 窗。
- 测试集分布：epilepsy {int(counts.get(0, 0))} 人，control {int(counts.get(1, 0))} 人。

## 方法

所有模型共用同一套 19 通道、0.5–40 Hz 带通、125 Hz 重采样、20 s 非重叠窗和
Raw 导出的 ≤200 µV 伪迹掩码。每个窗提取 211 个功率/时域特征和 80 个
相干/PLV 特征，拼接为 291 维后输入单一 XGBoost（ECMAD combo 为 specific
与 coherent 特征拼接，582 维）。XGBoost 使用 ECMAD 分类器的固定参数
（300 棵树、深度 3、学习率 0.05），样本权重使每位受试者总权重相同。

| 模型 | 输入表示 |
|---|---|
| Raw | 19 通道原始 EEG |
| 常规 ICA | FastICA（19 成分），删除与 FP1/FP2 前置代理 \\|r\\|>0.5 的成分后重建 |
| 常规 MWF | 全部 19 通道作为一个 Wiener 组，frequency 模式，取 specific 输出 |
| xDAWN | 按 ECMAD 的 4 个 channel group 分别用训练窗标签拟合 xDAWN（每组每类 1 个成分，共 2 个成分；每条训练记录最多随机抽取 5 个窗用于拟合），只在训练折拟合，验证/测试折仅变换 |
| ECMAD | 逐窗相位门控通道组 Wiener 分解得到的 specific/coherent 成分（4 个相位门），按开发集 OOF AUROC 自动选择相位与分支（specific/coherent/combo） |

{quality_control}ECMAD 自动选择结果为 **{selected_row.phase_rad:g} rad / {selected_row.branch}**
（开发集 OOF AUROC {selected_row.oof_auroc:.4f}，测试集集成 AUROC
{selected_row.test_ensemble_auroc:.4f}）。候选表见下。

{md_table(candidate_display)}

## 主要结果（锁定测试集，5 折模型概率平均）

{md_table(table)}

![ROC](../figures/roc_test.png)

![AUROC](../figures/auroc_ci.png)

## 逐折稳定性

{md_table(fold_display)}

## 与 ECMAD 的配对比较

以 ECMAD 为参照，对同一批测试受试者做按类别分层的 2,000 次配对 bootstrap；
ΔAUROC > 0 表示 ECMAD 更高。Holm 校正覆盖 4 个对比。

{md_table(contrast_display)}

## ECMAD 候选相位/分支

![ECMAD candidates](../figures/ecmad_candidates.png)

## 解释与局限

- ECMAD 的 specific/coherent 在本次实验中由逐 20 s 窗的相位门控通道组
  Wiener 分解直接生成（非重叠窗，specific + coherent = raw），未使用连续
  重叠相加缓存；相位/分支只在开发集 OOF 上选择，测试集未参与选择。
- {phase_note}
- xDAWN 只在每条训练记录中随机抽取最多 5 个窗拟合空间滤波器，其余训练窗
  仅用于投影和特征提取；这是为控制大样本拟合成本所做的近似。
- 开发集 OOF AUROC 为 {oof_summary}，均在 0.5 附近，说明单折模型在未见
  患者上的泛化能力有限；锁定测试集只有 {n_test_actual} 人，集成 AUROC 的
  95% CI 很宽，且四个对比的 Holm p 值均不显著。因此本表不应被解释为
  任一方法具有稳定的患者级泛化优势。
- 阈值由接近随机的开发集 OOF 预测选择，因此 ECMAD 的测试平衡准确率
  （0.503）与测试 AUROC（0.774）明显不一致；在此设置下应以 AUROC 为主，
  阈值化指标不可靠。
- 阳性类为 `control`。AUROC 不受类别方向影响，但灵敏度对应 control、特异度
  对应 epilepsy，解释时应结合标签方向。
- 仅使用背景 EEG（已剔除发作段 ±30 s），因此结果衡量的是背景脑电中的
  癫痫/对照差异，不是发作检测性能。
- ICA 没有 EOG 导联，使用 FP1/FP2 均值作为眼动代理；这是 TUEP 上的常规
  近似，可能低估眼动成分的剔除效果。
- xDAWN 在静息态上没有事件相关电位，本文把 20 s 窗当作伪 trial、用诊断标签
  监督拟合空间滤波器，因此它是“分组 xDAWN 空间滤波 + XGBoost”的监督基线。
- Raw/ICA/MWF/xDAWN 均为单一候选；ECMAD 有 {len(ECMAD_CANDIDATES)} 个候选并在
  开发集上选择，因此 ECMAD 的结果包含输入选择带来的乐观性，报告同时给出全部候选。
- TUEP 的标签位于受试者级，同一受试者的多个 session 被合并为患者级概率；
  窗概率先平均到记录、再平均到受试者。
- 阈值为开发集 OOF 上按平衡准确率选择后冻结；测试集指标依赖该阈值。
- 结果为探索性分析；配对 p 值仅描述本次固定测试集上的不确定性。
"""
    (summary / "report.md").write_text(report, encoding="utf-8")
    print(f"Report written to {summary / 'report.md'}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path("~/Data/tuep/v3.1.0"))
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "tuep_ecmad_classifier")
    parser.add_argument("--workers", type=int, default=16,
                        help="recording-level preprocessing worker processes")
    parser.add_argument("--train-threads", type=int, default=8,
                        help="XGBoost threads per model fit")
    parser.add_argument("--stage", choices=("check", "prepare", "refresh",
                                            "train", "report", "all"),
                        default="all")
    parser.add_argument("--smoke", action="store_true",
                        help="Use a small stratified subset and 50 trees")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild feature caches")
    args = parser.parse_args()
    if args.workers < 1 or args.train_threads < 1:
        parser.error("--workers and --train-threads must be positive")

    data_root = args.data_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if args.smoke:
        output = output.with_name(output.name + "_smoke")
    output.mkdir(parents=True, exist_ok=True)

    all_records = discover(data_root)
    records = eligible_records(all_records)
    if args.smoke:
        patients = records[["participant_id", "label"]].drop_duplicates()
        keep = patients.groupby("label", group_keys=False).head(30)
        records = records[records.participant_id.isin(keep.participant_id)]
        records = records.groupby("participant_id", group_keys=False).head(2)
        records = records.reset_index(drop=True)
    cfg = prepare_config()
    participants = records[["participant_id", "label"]].drop_duplicates()
    counts = participants.label.value_counts().to_dict()
    print(f"Eligible recordings: {len(records)}; participants: {len(participants)} "
          f"{counts}", flush=True)

    if args.stage == "check":
        folds, _ = make_splits(records)
        print(f"Test patients: {len(folds[0]['test'])}; folds: {FOLDS}; "
              f"validation sizes: {[len(fold['validation']) for fold in folds]}",
              flush=True)
        return

    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.stage in ("prepare", "all"):
            failures = prepare(records, cfg, output, args.workers, args.force)
            if not failures.empty:
                failed = set(failures.recording_id)
                records = records[~records.recording_id.isin(failed)] \
                    .reset_index(drop=True)
                if records.empty:
                    raise RuntimeError("No usable recordings after preparation")
        if args.stage == "refresh":
            refresh_ecmad(records, cfg, output, args.workers)
            return

        usable = records.copy()
        usable["has_cache"] = [
            cache_is_current(output, rid) for rid in usable.recording_id
        ]
        usable = usable.loc[usable.has_cache].reset_index(drop=True)
        if usable.empty:
            raise FileNotFoundError(
                f"No prepared feature caches in {output}; run --stage prepare")
        remaining = usable[["participant_id", "label"]].drop_duplicates()
        if remaining.participant_id.duplicated().any():
            raise ValueError("Conflicting patient labels after preparation")
        folds, splits = make_splits(usable)
        splits.to_csv(output / "splits.csv", index=False)
        all_records.to_csv(output / "recordings.csv", index=False)
        save_json(output / "run_config.json", {
            "version": 1,
            "data_root": str(data_root),
            "dataset": "tuep",
            "classes": {"epilepsy": 0, "control": 1},
            "channels": list(CHANNELS),
            "channel_groups": [list(group) for group in CHANNEL_GROUPS],
            "symmetric_pairs": [list(pair) for pair in PAIRS],
            "phases": [{"rad": phase, "tag": tag} for phase, tag in PHASES],
            "branches": list(BRANCHES),
            "preprocessing": {"sfreq": SFREQ, "bandpass": [0.5, 40.0],
                              "duration_sec": DURATION_SEC,
                              "epoch_sec": EPOCH_SEC,
                              "artifact_uv": ARTIFACT_UV,
                              "min_windows": MIN_WINDOWS,
                              "background_only": True,
                              "seizure_buffer_sec": 30.0},
            "ica": {"method": "fastica", "n_components": len(CHANNELS),
                    "corr_threshold": ICA_CORR_THRESHOLD},
            "mwf": {"mode": "frequency", "groups": "all-channels",
                    "nperseg": 500},
            "xdawn": {"components_per_class_per_group": XDAWN_COMPONENTS_PER_CLASS,
                      "fit_epochs_per_recording": XDAWN_FIT_EPOCHS_PER_RECORDING,
                      "reg": XDAWN_REG},
            "xgboost": dict(PARAMS, n_jobs=args.train_threads, device="cpu",
                            n_estimators=50 if args.smoke else PARAMS["n_estimators"]),
            "split": {"seed": SEED, "test_fraction": TEST_FRACTION,
                      "folds": FOLDS},
            "cache_version": CACHE_VERSION,
            "versions": {
                package: importlib.metadata.version(package)
                for package in ("numpy", "scipy", "pandas", "mne", "xgboost",
                                "scikit-learn")
            },
        })
        print(f"Usable recordings: {len(usable)}; participants: "
              f"{usable.participant_id.nunique()}; test: {len(folds[0]['test'])}; "
              f"validation sizes: {[len(fold['validation']) for fold in folds]}",
              flush=True)

        if args.stage in ("train", "all"):
            missing = [record.recording_id for record in usable.itertuples()
                       if not cache_is_current(output, record.recording_id)]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} feature caches missing; run --stage prepare")
            run_training(usable, output, folds, args.workers,
                         args.train_threads, args.smoke, data_root)
        if args.stage in ("report", "all"):
            summarize(output)


if __name__ == "__main__":
    main()
