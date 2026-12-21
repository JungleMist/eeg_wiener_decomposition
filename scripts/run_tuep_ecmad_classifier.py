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
  0.1, 0.3, 0.5, 1.0 and pi rad).  The phase/branch candidate is selected per
  feature line by pooled out-of-fold validation AUROC, following the packaged
  ECMAD input-selection protocol.  No protected band, coherent power gate or filter-magnitude cap
  is applied; candidates are admitted by the coherence threshold alone, and
  the MWF baseline follows the same rule.
* Channels follow the MDD (ds003478) four-group scheme; channels outside the
  groups never enter a model, and the baselines use the same channels.
* Two independent feature lines, ``power`` and ``connectivity``, are trained
  and reported separately and fused with a configurable strategy: fixed equal
  weights or development-frozen adaptive weights.
* Baselines: Raw, conventional ICA (FP1/FP2-correlated component removal),
  conventional MWF (one all-channel frequency-mode Wiener group) and xDAWN
  fitted per ECMAD channel group (one component per class and group on at
  most five sampled training windows per recording).  All models use the same
  XGBoost parameters and subject-equal sample weights.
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
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eeg_bg.classifier_protocol import (
    BRANCHES as MDD_BRANCHES,
    FUSION_STRATEGIES,
    MDD_CHANNELS,
    MDD_GROUPS,
    MDD_PAIRS,
    METHODS as MDD_METHODS,
    PHASES as MDD_PHASES,
    apply_xdawn,
    fit_xdawn,
    line_features,
    resolve_fusion_config,
    xdawn_names,
    xdawn_pairs,
)
from eeg_bg.config.settings import load_config
from eeg_bg.decomposition.ica import apply_ica, fit_ica
from eeg_bg.decomposition.multi_phase import ecmad_overlap_save_epoch_runs, ecmad_overlap_save_multi, mwf_epoch
from eeg_bg.decomposition.wiener_phasegated import decompose_epoch as decompose_phasegated
from eeg_bg.input_selection.model import PARAMS
from eeg_bg.io.annotation import extract_bckg_intervals
from eeg_bg.io.edf_reader import load_edf

# ---------------------------------------------------------------------------
# Frozen experiment definition
# ---------------------------------------------------------------------------
# MDD (ds003478) four-group scheme: the same 19 channels and groups as the
# ds003478 input-selection experiment.  Only channels in a group enter a model.
CHANNELS = MDD_CHANNELS
CHANNEL_GROUPS = MDD_GROUPS
PAIRS = MDD_PAIRS
PHASES = MDD_PHASES
BRANCHES = MDD_BRANCHES
ECMAD_CANDIDATES = {
    f"ecmad_{tag}_{branch}": (phase, tag, branch)
    for phase, tag in PHASES for branch in BRANCHES
}
METHODS = MDD_METHODS
FAMILIES = ("power", "connectivity")

SFREQ = 125.0
DURATION_SEC = 1200.0
EPOCH_SEC = 20.0
EPOCH_SAMPLES = int(round(SFREQ * EPOCH_SEC))
ECMAD_EPOCH_SEC = 12.0
ECMAD_NPERSEG_SEC = 3.0
ECMAD_NPERSEG = int(round(ECMAD_NPERSEG_SEC * SFREQ))
ECMAD_FILTER_MAG_THRESHOLD = 50.0
POWER_NPERSEG = 500
CONN_NPERSEG = 250
N_WINDOWS = int(round(DURATION_SEC / EPOCH_SEC))
ARTIFACT_UV = 200.0
MIN_WINDOWS = 3
SEED = 42
TEST_FRACTION = 0.2
FOLDS = 5
ICA_CORR_THRESHOLD = 0.5
XDAWN_FIT_EPOCHS_PER_RECORDING = 5
CACHE_VERSION = "tuep-ecmad-branch-v1"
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
        mode="phasegated", nperseg=ECMAD_NPERSEG,
        nperseg_sec=ECMAD_NPERSEG_SEC, freq_band=[0.5, 40.0],
        coherence_threshold=0.15, coherent_gate_enabled=False,
        protected_band_hz=None,
        filter_magnitude_threshold=ECMAD_FILTER_MAG_THRESHOLD,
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


def features_many(epochs: np.ndarray) -> dict[str, np.ndarray]:
    """Return the two independent feature lines of one epoch batch."""
    lines = line_features(np.asarray(epochs, dtype=np.float64), CHANNELS, PAIRS,
                          SFREQ, POWER_NPERSEG, CONN_NPERSEG)
    for family, matrix in lines.items():
        if not np.isfinite(matrix).all():
            raise ValueError(f"Non-finite {family} features")
    return lines


def add_epoch_features(store: dict, bank: str, epochs: np.ndarray) -> None:
    for family, matrix in features_many(epochs).items():
        store[f"{family}_{bank}"] = matrix


# ---------------------------------------------------------------------------
# Baselines: ICA, MWF
# ---------------------------------------------------------------------------
def ica_clean(epochs: np.ndarray, cfg: dict) -> tuple[np.ndarray, int]:
    """Conventional FastICA; remove components correlated with the FP1/FP2 proxy."""
    ica, excluded = fit_ica(epochs, list(CHANNELS), cfg)
    clean = apply_ica(epochs, ica, excluded, list(CHANNELS), cfg)
    return clean.astype(np.float32), len(excluded)


def ecmad_wiener_config(cfg: dict) -> dict:
    """Return a config copy configured with ECMAD's 12-s overlap-save epoch."""
    local = deepcopy(cfg)
    local["preprocessing"]["epoch_length_sec"] = ECMAD_EPOCH_SEC
    return local


def mwf_clean(epochs: np.ndarray, cfg: dict) -> tuple[np.ndarray, int]:
    """Conventional MWF: one all-channel frequency-mode Wiener group.

    The per-target leave-one-out systems are solved in one batched LAPACK call;
    the result matches ``wiener.decompose_epoch`` to machine precision.
    """
    mwf_cfg = deepcopy(cfg)
    mwf_cfg["wiener"].pop("nperseg_sec", None)
    mwf_cfg["wiener"].update(
        mode="frequency", nperseg=min(500, EPOCH_SAMPLES),
        freq_band=[0.5, 40.0], coherence_threshold=0.15,
        coherent_gate_enabled=False, overlap_policy="coherence_weighted",
        filter_magnitude_threshold=None, protected_band_hz=None,
    )
    mwf_cfg["channels"]["channel_groups"] = [list(CHANNELS)]
    cleaned, active = [], 0
    for epoch in epochs:
        specific, count = mwf_epoch(epoch, mwf_cfg)
        cleaned.append(specific)
        active += count
    return np.stack(cleaned).astype(np.float32), active


def ecmad_components(epoch: np.ndarray, cfg: dict, phase: float):
    """Return phase-gated ECMAD specific/coherent arrays for one 20-s epoch."""
    spec, coh = ecmad_overlap_save_multi(
        epoch, list(CHANNELS), ecmad_wiener_config(cfg), {"p": phase}
    )["p"]
    return spec.astype(np.float32), coh.astype(np.float32)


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
    features = {}
    add_epoch_features(features, "raw", raw_epochs)

    clean_ica, n_ica = ica_clean(raw_epochs, cfg)
    add_epoch_features(features, "ica", clean_ica)

    clean_mwf, n_mwf = mwf_clean(raw_epochs, cfg)
    add_epoch_features(features, "mwf", clean_mwf)

    gates = {tag: phase for phase, tag in PHASES}
    ecmad_parts = ecmad_overlap_save_epoch_runs(
        raw_epochs, starts, EPOCH_SAMPLES, list(CHANNELS), ecmad_wiener_config(cfg), gates
    )
    for tag in gates:
        add_epoch_features(features, f"ecmad_{tag}_specific", ecmad_parts[tag][0])
        add_epoch_features(features, f"ecmad_{tag}_coherent", ecmad_parts[tag][1])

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
    from threadpoolctl import threadpool_limits

    mne.set_log_level("ERROR")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                     "MNE_NUM_THREADS"):
        os.environ[variable] = "1"
    threadpool_limits(limits=1)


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
    mwf_features = features_many(clean_mwf)
    payload["power_mwf"] = mwf_features["power"]
    payload["connectivity_mwf"] = mwf_features["connectivity"]
    payload["n_mwf_active"] = np.int32(n_mwf)
    starts = payload["starts"]
    gates = {tag: phase for phase, tag in PHASES}
    ecmad_parts = ecmad_overlap_save_epoch_runs(
        raw_epochs, starts, EPOCH_SAMPLES, list(CHANNELS), ecmad_wiener_config(cfg), gates
    )
    for tag in gates:
        specific_features = features_many(ecmad_parts[tag][0])
        coherent_features = features_many(ecmad_parts[tag][1])
        for family in FAMILIES:
            payload[f"{family}_ecmad_{tag}_specific"] = specific_features[family]
            payload[f"{family}_ecmad_{tag}_coherent"] = coherent_features[family]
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



def matrix_for(candidate: str, data: dict[str, np.ndarray],
               family: str) -> np.ndarray:
    if candidate in ("raw", "ica", "mwf"):
        return data[f"{family}_{candidate}"]
    _, tag, branch = ECMAD_CANDIDATES[candidate]
    return data[f"{family}_ecmad_{tag}_{branch}"]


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


# ---------------------------------------------------------------------------
# xDAWN baseline (per ECMAD channel group)
# ---------------------------------------------------------------------------
def recording_index(records: pd.DataFrame, output: Path) -> list[dict]:
    """One entry per recording with the path of its cached raw windows."""
    return [{"recording_id": record.recording_id,
             "participant_id": record.participant_id,
             "label": int(record.label),
             "path": _epoch_path(output, record.recording_id)}
            for record in records.itertuples()]


def sample_xdawn_epochs(index: list[dict], train_ids: set[str],
                        seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Load up to XDAWN_FIT_EPOCHS_PER_RECORDING training windows per recording."""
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
    features = line_features(components, names, pairs, SFREQ, POWER_NPERSEG,
                             CONN_NPERSEG)
    return features["power"], features["connectivity"]


def xdawn_matrices(index: list[dict], filters, names, pairs,
                   workers: int) -> dict[str, np.ndarray]:
    """Extract both feature lines of every window under fold-specific filters."""
    jobs = [(item["path"], filters, names, pairs) for item in index]
    if workers <= 1:
        blocks = [_xdawn_feature_job(job) for job in jobs]
    else:
        # Spawn keeps each worker's heap small: the parent already holds every
        # feature matrix, and a fork would copy that heap once per worker
        # (the TUAB parent is ~6 GB, so 32 forked workers exhaust memory).
        with ProcessPoolExecutor(
                max_workers=workers, mp_context=get_context("spawn"),
                initializer=_worker_init) as pool:
            blocks = list(pool.map(_xdawn_feature_job, jobs, chunksize=4))
    return {"power": np.concatenate([block[0] for block in blocks]),
            "connectivity": np.concatenate([block[1] for block in blocks])}


def run_training(records: pd.DataFrame, output: Path, folds: list[dict],
                 workers: int, threads: int, smoke: bool,
                 data_root: Path) -> None:
    import mne

    mne.set_log_level("ERROR")
    (output / "summary").mkdir(parents=True, exist_ok=True)
    rows, data = load_dataset(records, output)
    families = list(FAMILIES)
    cached = [method for method in METHODS[:-1] if method != "xdawn"]
    candidates = [*cached, *ECMAD_CANDIDATES]
    matrices = {(family, candidate): matrix_for(candidate, data, family)
                for family in families for candidate in candidates}
    n_features = {(family, candidate): int(matrices[family, candidate].shape[1])
                  for family in families for candidate in candidates}
    index = recording_index(records, output)
    print(f"Windows: {len(rows)}; subjects: {rows.participant_id.nunique()}; "
          f"power {n_features['power', 'raw']} / connectivity "
          f"{n_features['connectivity', 'raw']} Raw features", flush=True)

    validation_rows, test_rows = [], []
    started = time.time()
    for fold in folds:
        fold_index = fold["fold"]
        train = rows.participant_id.isin(fold["train"]).to_numpy()
        validation = rows.participant_id.isin(fold["validation"]).to_numpy()
        test = rows.participant_id.isin(fold["test"]).to_numpy()
        train_ids, validation_ids = set(fold["train"]), set(fold["validation"])
        if train_ids & validation_ids or (train_ids | validation_ids) & set(fold["test"]):
            raise ValueError("Training, validation and test subjects must be disjoint")
        weights = rows.weight.to_numpy()[train]
        weights = weights / weights.mean()
        labels = rows.label.to_numpy()[train]
        for family in families:
            for candidate in candidates:
                features = matrices[family, candidate]
                model = fit_model(features[train], labels, weights, smoke, threads)
                for mask, sink in ((validation, validation_rows), (test, test_rows)):
                    sink.append(subject_predictions(model, features[mask], rows[mask])
                                .assign(family=family, candidate=candidate,
                                        fold=fold_index))
        # xDAWN: filters are fold-specific and fitted on training windows only.
        fit_epochs, fit_labels = sample_xdawn_epochs(
            index, set(fold["train"]), SEED + fold_index)
        filters = fit_xdawn(fit_epochs, fit_labels, list(CHANNELS),
                            list(CHANNEL_GROUPS))
        del fit_epochs
        components = xdawn_matrices(index, filters, xdawn_names(CHANNEL_GROUPS),
                                    xdawn_pairs(CHANNEL_GROUPS), workers)
        for family in families:
            features = components[family]
            if len(features) != len(rows):
                raise ValueError("xDAWN feature rows do not align")
            n_features[family, "xdawn"] = int(features.shape[1])
            model = fit_model(features[train], labels, weights, smoke, threads)
            for mask, sink in ((validation, validation_rows), (test, test_rows)):
                sink.append(subject_predictions(model, features[mask], rows[mask])
                            .assign(family=family, candidate="xdawn",
                                    fold=fold_index))
        del components
        print(f"Fold {fold_index}/{len(folds)} complete "
              f"({time.time() - started:.0f}s)", flush=True)

    validation_frame = pd.concat(validation_rows, ignore_index=True)
    testing_frame = pd.concat(test_rows, ignore_index=True)
    (output / "predictions").mkdir(parents=True, exist_ok=True)
    validation_frame.to_csv(output / "predictions" / "validation_oof.csv",
                            index=False)
    testing_frame.to_csv(output / "predictions" / "test_folds.csv", index=False)

    selection_rows, selected = [], {}
    for family in families:
        scores = {}
        for candidate in ECMAD_CANDIDATES:
            oof = validation_frame[(validation_frame.family.eq(family))
                                   & (validation_frame.candidate.eq(candidate))]
            oof = oof.groupby("participant_id", as_index=False).agg(
                label=("label", "first"), pred_proba=("pred_proba", "mean"))
            scores[candidate] = float(roc_auc_score(oof.label, oof.pred_proba))
        best = max(scores.values())
        winner = next(name for name in ECMAD_CANDIDATES
                      if best - scores[name] <= 1e-6)
        selected[family] = winner
        for candidate in ECMAD_CANDIDATES:
            phase, tag, branch = ECMAD_CANDIDATES[candidate]
            test = testing_frame[(testing_frame.family.eq(family))
                                 & (testing_frame.candidate.eq(candidate))]
            test = test.groupby("participant_id", as_index=False).agg(
                label=("label", "first"), pred_proba=("pred_proba", "mean"))
            selection_rows.append({
                "family": family, "candidate": candidate,
                "phase_rad": float(phase), "phase_tag": tag, "branch": branch,
                "n_features": n_features[family, candidate],
                "oof_auroc": scores[candidate],
                "test_ensemble_auroc": float(roc_auc_score(test.label, test.pred_proba)),
                "selected": candidate == winner,
            })
    selection_table = pd.DataFrame(selection_rows).sort_values(
        ["family", "oof_auroc"], ascending=[True, False]).reset_index(drop=True)
    selection_table.to_csv(output / "summary" / "ecmad_candidates_by_line.csv",
                           index=False)
    state = {
        "selected": selected,
        "candidates": list(ECMAD_CANDIDATES),
        "data_root": str(data_root),
        "n_windows": int(len(rows)),
        "n_subjects": int(rows.participant_id.nunique()),
        "n_development": int(len(set(folds[0]["train"]) |
                                 set(folds[0]["validation"]))),
        "n_test": int(len(folds[0]["test"])),
        "folds": len(folds),
        "n_features": {
            family: {**{method: n_features[family, method]
                        for method in METHODS[:-1]},
                     "ecmad": n_features[family, selected[family]]}
            for family in families},
    }
    save_json(output / "summary" / "state.json", state)
    print(f"Selected ECMAD candidates: {selected}", flush=True)


def bootstrap_auc(labels, probability, n_boot: int = 2000):
    """Class-stratified bootstrap 95% interval of AUROC."""
    rng = np.random.default_rng(SEED)
    labels = np.asarray(labels, dtype=int)
    probability = np.asarray(probability, dtype=float)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    values = np.empty(n_boot)
    for index in range(n_boot):
        sample = np.r_[rng.choice(positive, len(positive), replace=True),
                       rng.choice(negative, len(negative), replace=True)]
        values[index] = roc_auc_score(labels[sample], probability[sample])
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def summarize(output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    from eeg_bg import classifier_analysis as ca

    summary = output / "summary"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    state = json.loads((summary / "state.json").read_text())
    config = json.loads((output / "run_config.json").read_text())
    fusion_config = config.get("fusion") or {
        "strategy": "gated_power_law", "tau": 0.1, "gamma": 2.0}
    results, metrics = ca.analyse_run(output)
    fusion, fusion_predictions = ca.analyse_fusion(
        results, strategy=fusion_config["strategy"],
        tau=float(fusion_config.get("tau", 0.1)),
        gamma=float(fusion_config.get("gamma", 2.0)))
    reference_labels = results[ca.FAMILIES[0]]["labels"]
    fusion_ci = {}
    for method in ca.METHODS:
        fusion_ci[method] = bootstrap_auc(
            reference_labels, fusion_predictions[method].to_numpy())
    fusion["auroc_ci95_low"] = fusion.method.map(lambda name: fusion_ci[name][0])
    fusion["auroc_ci95_high"] = fusion.method.map(lambda name: fusion_ci[name][1])
    ca.write_core_tables(output, results, metrics, fusion, fusion_predictions)
    candidates = pd.read_csv(summary / "ecmad_candidates_by_line.csv")

    colors = {"raw": "#6b7280", "ica": "#2563eb", "mwf": "#059669",
              "xdawn": "#d97706", "ecmad": "#dc2626"}
    display = {"raw": "Raw", "ica": "ICA", "mwf": "MWF", "xdawn": "xDAWN",
               "ecmad": "ECMAD"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})

    for family in ca.FAMILIES:
        result = results[family]
        fig, axis = plt.subplots(figsize=(5.2, 4.6))
        for method in ca.METHODS:
            fpr, tpr, _ = roc_curve(result["labels"],
                                    result["probabilities"][method])
            auc = result["test"].set_index("method").loc[method, "auroc"]
            axis.plot(fpr, tpr, color=colors[method], lw=1.8,
                      label=f"{display[method]} ({auc:.3f})")
        axis.plot([0, 1], [0, 1], color="#9ca3af", lw=0.8, ls="--")
        axis.set_xlabel("False positive rate")
        axis.set_ylabel("True positive rate")
        axis.set_title(f"TUEP {family} line (locked test set)")
        axis.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / f"roc_{family}.png", dpi=200)
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(5.2, 4.6))
    reference = results[ca.FAMILIES[0]]
    for method in ca.METHODS:
        fpr, tpr, _ = roc_curve(reference["labels"],
                                fusion_predictions[method])
        auc = fusion.set_index("method").loc[method, "auroc"]
        axis.plot(fpr, tpr, color=colors[method], lw=1.8,
                  label=f"{display[method]} ({auc:.3f})")
    axis.plot([0, 1], [0, 1], color="#9ca3af", lw=0.8, ls="--")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("TUEP fused lines (locked test set)")
    axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "roc_fusion.png", dpi=200)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.4, 3.8))
    positions = np.arange(len(ca.METHODS))
    width = 0.26
    for offset, family in enumerate(ca.FAMILIES):
        values = results[family]["test"].set_index("method").loc[list(ca.METHODS)]
        axis.bar(positions + (offset - 1) * width, values.auroc, width=width,
                 color=[colors[method] for method in ca.METHODS],
                 edgecolor="white", alpha=0.95 if offset else 0.65,
                 label=f"{family} line")
    fusion_values = fusion.set_index("method").loc[list(ca.METHODS)]
    axis.bar(positions + width, fusion_values.auroc, width=width,
             color=[colors[method] for method in ca.METHODS], hatch="//",
             edgecolor="white", label="fusion")
    axis.axhline(0.5, color="#9ca3af", lw=0.8, ls="--")
    axis.set_xticks(positions, [display[method] for method in ca.METHODS])
    axis.set_ylabel("AUROC")
    axis.set_ylim(0.4, 1.0)
    axis.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figures / "auroc_by_line.png", dpi=200)
    plt.close(fig)

    for family in ca.FAMILIES:
        pivot = candidates[candidates.family.eq(family)].pivot(
            index="phase_tag", columns="branch", values="oof_auroc")
        pivot = pivot.reindex(index=[tag for _, tag in PHASES],
                              columns=list(BRANCHES))
        fig, axis = plt.subplots(figsize=(4.2, 4.2))
        image = axis.imshow(pivot.to_numpy(dtype=float), cmap="viridis",
                            aspect="auto")
        axis.set_xticks(np.arange(pivot.shape[1]), pivot.columns)
        axis.set_yticks(np.arange(pivot.shape[0]), pivot.index)
        axis.set_title(f"{family} line: OOF AUROC")
        for row in range(pivot.shape[0]):
            for column in range(pivot.shape[1]):
                axis.text(column, row, fmt(pivot.iat[row, column], 3),
                          ha="center", va="center", color="white", fontsize=8)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(figures / f"ecmad_candidates_{family}.png", dpi=200)
        plt.close(fig)

    # ---- Report ------------------------------------------------------------
    ensemble = results[ca.FAMILIES[0]]
    n_test = len(ensemble["test_ids"])
    n_dev = len(ensemble["dev_ids"])
    counts = pd.Series(ensemble["labels"]).value_counts().sort_index()
    metric_labels = {
        "raw": "Raw", "ica": "常规 ICA", "mwf": "常规 MWF",
        "xdawn": "xDAWN（同 ECMAD 分组）",
        "ecmad": "ECMAD（自动选择）",
    }
    method_table = metrics.copy()
    method_table["method"] = method_table.method.map(metric_labels)
    method_table["line"] = method_table.line.map(
        {"power": "power", "connectivity": "connectivity"})
    method_table["auroc [95% CI]"] = method_table.apply(
        lambda row: f"{fmt(row.test_auroc)} [{fmt(row.test_auroc_ci95_low)}, "
                    f"{fmt(row.test_auroc_ci95_high)}]", axis=1)
    method_table = method_table[
        ["line", "method", "n_features", "dev_oof_auroc", "auroc [95% CI]",
         "test_auprc", "test_balanced_accuracy", "test_sensitivity",
         "test_specificity", "test_f1", "test_accuracy"]]
    method_table.columns = ["特征线", "模型", "特征数", "开发集 OOF AUROC",
                            "测试 AUROC [95% CI]", "AUPRC", "平衡准确率",
                            "灵敏度", "特异度", "F1", "准确率"]
    for column in ("开发集 OOF AUROC", "AUPRC", "平衡准确率", "灵敏度",
                   "特异度", "F1", "准确率"):
        method_table[column] = method_table[column].map(fmt)

    fusion_table = fusion.copy()
    fusion_table["method"] = fusion_table.method.map(metric_labels)
    fusion_table["weights"] = fusion_table.apply(
        lambda row: f"{row.power:.2f} / {row.connectivity:.2f}", axis=1)
    fusion_table["auroc [95% CI]"] = fusion_table.apply(
        lambda row: f"{fmt(row.auroc)} [{fmt(row.auroc_ci95_low)}, "
                    f"{fmt(row.auroc_ci95_high)}]", axis=1)
    fusion_table = fusion_table[
        ["method", "weights", "equal_test_auroc", "auroc [95% CI]",
         "auprc", "balanced_accuracy", "sensitivity", "specificity", "f1",
         "accuracy"]]
    fusion_table.columns = ["模型", "power/conn 权重", "等权 AUROC",
                            "AUROC [95% CI]", "AUPRC", "平衡准确率",
                            "灵敏度", "特异度", "F1", "准确率"]
    for column in ("等权 AUROC", "AUPRC", "平衡准确率", "灵敏度", "特异度",
                   "F1", "准确率"):
        fusion_table[column] = fusion_table[column].map(fmt)

    contrasts = pd.read_csv(summary / "paired_contrasts_by_line.csv")
    contrasts_display = contrasts[contrasts.metric.eq("auroc")].copy()
    contrasts_display["line"] = contrasts_display.line.map(
        {"power": "power", "connectivity": "connectivity"})
    contrasts_display["method"] = contrasts_display.method.map(metric_labels)
    for column in ("delta", "ci95_low", "ci95_high", "p", "p_holm"):
        contrasts_display[column] = contrasts_display[column].map(fmt)
    contrasts_display = contrasts_display[
        ["line", "method", "delta", "ci95_low", "ci95_high", "p", "p_holm"]]
    contrasts_display.columns = ["特征线", "对比基线", "ΔAUROC", "95% CI 下限",
                                 "95% CI 上限", "p", "Holm p"]

    fusion_contrasts = pd.read_csv(summary / "analysis" / "fusion_contrasts.csv") \
        if (summary / "analysis" / "fusion_contrasts.csv").is_file() else None
    if fusion_contrasts is None:
        from eeg_bg.input_selection.statistics import paired_subject_bootstrap
        rows = []
        labels = reference["labels"]
        for baseline in ca.BASELINES:
            paired = paired_subject_bootstrap(
                labels, fusion_predictions["ecmad"].to_numpy(),
                fusion_predictions[baseline].to_numpy(),
                np.arange(len(labels)), n_boot=2000, seed=SEED, strata=labels)
            rows.append({"baseline": baseline,
                         "delta": paired.delta, "ci95_low": paired.ci_low,
                         "ci95_high": paired.ci_high, "p": paired.p_value})
        fusion_contrasts = pd.DataFrame(rows)
        fusion_contrasts["p_holm"] = ca.holm(fusion_contrasts.p.to_numpy())
        (summary / "analysis").mkdir(parents=True, exist_ok=True)
        fusion_contrasts.to_csv(summary / "analysis" / "fusion_contrasts.csv",
                                index=False)
    if "p_holm" not in fusion_contrasts:
        fusion_contrasts["p_holm"] = ca.holm(fusion_contrasts.p.to_numpy())
    fusion_contrasts["baseline"] = fusion_contrasts.baseline.map(metric_labels)
    for column in ("delta", "ci95_low", "ci95_high", "p", "p_holm"):
        fusion_contrasts[column] = fusion_contrasts[column].map(fmt)
    fusion_contrast_table = md_table(fusion_contrasts.rename(columns={
        "baseline": "对比基线", "delta": "ΔAUROC", "ci95_low": "95% CI 下限",
        "ci95_high": "95% CI 上限", "p": "p", "p_holm": "Holm p"}))

    candidate_display = candidates.copy()
    candidate_display["phase_rad"] = candidate_display.phase_rad.map(
        lambda value: f"{value:g}")
    candidate_display = candidate_display[
        ["family", "phase_rad", "branch", "n_features", "oof_auroc",
         "test_ensemble_auroc", "selected"]]
    for column in ("oof_auroc", "test_ensemble_auroc"):
        candidate_display[column] = candidate_display[column].map(fmt)
    candidate_display.columns = ["特征线", "相位门 (rad)", "分支", "特征数",
                                 "开发集 OOF AUROC", "测试集集成 AUROC",
                                 "选中"]

    fold_stability = pd.read_csv(summary / "fold_metrics_by_line.csv")
    fold_stability = fold_stability.dropna(subset=["auroc"]).groupby(
        ["line", "method"]).agg(
        folds=("fold", "nunique"), auroc_mean=("auroc", "mean"),
        auroc_sd=("auroc", "std"), ba_mean=("balanced_accuracy", "mean"),
        ba_sd=("balanced_accuracy", "std")).reset_index()
    fold_stability["method"] = fold_stability.method.map(metric_labels)
    for column in ("auroc_mean", "auroc_sd", "ba_mean", "ba_sd"):
        fold_stability[column] = fold_stability[column].map(fmt)
    fold_stability.columns = ["特征线", "模型", "折数", "AUROC 均值",
                              "AUROC 标准差", "平衡准确率均值",
                              "平衡准确率标准差"]

    if fusion_config["strategy"] == "equal":
        fusion_note = "策略为 `equal`：power 与 connectivity 固定等权 0.5:0.5。"
    else:
        fusion_note = (f"策略为 `gated_power_law`（τ={float(fusion_config.get('tau', 0.1)):g}，"
                       f"γ={float(fusion_config.get('gamma', 2.0)):g}）。")

    report = f"""# TUEP：ECMAD 分类器与四种 XGBoost 基线

## 数据与划分

- 数据根目录：`{state.get('data_root', '~/Data/tuep/v3.1.0')}`。
- 阳性类：`control`（无癫痫，label=1）；阴性类：`epilepsy`（癫痫，label=0）。
- 受试者级分层划分：锁定测试集 {n_test} 人（按 {TEST_FRACTION:.0%} 预留），
  开发集 {n_dev} 人做 {FOLDS} 折分层交叉验证；每折训练集为开发集的 4/5、
  验证集为 1/5，测试集在所有折中保持锁定。
- 每位受试者只出现在一个划分角色中；同一受试者的多个 session/记录始终同组。
- 仅使用背景 EEG：按 csv_bi 标注剔除 seizure 段及其 ±30 s 缓冲，
  每记录最多取前 {DURATION_SEC:g} s 可用背景。
- 共 {state['n_subjects']} 名受试者、{state['n_windows']} 个 {EPOCH_SEC:g} s 窗。
- 测试集分布：epilepsy {int(counts.get(0, 0))} 人，control {int(counts.get(1, 0))} 人。

## 方法

- 导联：MDD（ds003478）四组方案，{len(CHANNELS)} 导；分组为 {[list(g) for g in CHANNEL_GROUPS]}。
  不在任何分组中的导联不进入任何模型，基线也使用完全相同的 {len(CHANNELS)} 导。
- 预处理：0.5–40 Hz 带通、125 Hz 重采样、20 s 非重叠窗、Raw 导出的 ≤200 µV 伪迹掩码。
- 两条独立特征线：power 线为每导联 5 个频带的相对功率与 log10 功率
  （{state['n_features']['power']['raw']} 维）；connectivity 线为 {len(PAIRS)} 对同源电极 ×
  5 频带 × {{相干, PLV}}（{state['n_features']['connectivity']['raw']} 维）。两条线分别训练、
  分别报告，并给出开发集冻结权重的融合结果。
- XGBoost 使用分类器固定参数（300 棵树、深度 3、学习率 0.05），样本权重使每位受试者总权重相同。

| 模型 | 输入表示 |
|---|---|
| Raw | {len(CHANNELS)} 通道原始 EEG |
| 常规 ICA | FastICA（{config['ica']['n_components']} 成分），删除与 FP1/FP2 前置代理 \\|r\\|>0.5 的成分后重建 |
| 常规 MWF | 全部 {len(CHANNELS)} 导作为一个 Wiener 组，frequency 模式，取 specific 输出 |
| xDAWN | 按 ECMAD 的 {len(CHANNEL_GROUPS)} 个 channel group 分别用训练窗标签拟合 xDAWN（每组每类 1 个成分，共 {2 * len(CHANNEL_GROUPS)} 个成分；每条训练记录最多随机抽取 {XDAWN_FIT_EPOCHS_PER_RECORDING} 个窗用于拟合），只在训练折拟合，验证/测试折仅变换；在成分上提取两条特征线 |
| ECMAD | 逐窗相位门控通道组 Wiener 分解得到的 specific/coherent 成分（{len(PHASES)} 个相位门），按开发集 OOF AUROC 每条线独立选择相位与分支（specific/coherent；不含 raw 与 combo） |

ECMAD 自动选择：{state['selected']}。候选表见下。

{md_table(candidate_display)}

## 主要结果（锁定测试集，5 折模型概率平均）

{md_table(method_table)}

![ROC power](../figures/roc_power.png)

![ROC connectivity](../figures/roc_connectivity.png)

![AUROC](../figures/auroc_by_line.png)

## 两线融合结果

融合权重和阈值只在开发集 OOF 预测上冻结；测试集不参与。
{fusion_note}

{md_table(fusion_table)}

![ROC fusion](../figures/roc_fusion.png)

## 与 ECMAD 的配对比较

以 ECMAD 为参照，对同一批测试受试者做按类别分层的 2,000 次配对 bootstrap；
ΔAUROC > 0 表示 ECMAD 更高。Holm 校正覆盖每个特征线的 4 个对比。

{md_table(contrasts_display)}

融合概率的配对比较：

{fusion_contrast_table}

## 逐折稳定性

{md_table(fold_stability)}

## 解释与局限

- ECMAD 的 specific/coherent 由逐 20 s 窗的相位门控通道组 Wiener 分解生成
  （非重叠窗，specific + coherent = raw）；相位/分支只在开发集 OOF 上选择，
  测试集未参与选择。
- 开发集 OOF AUROC 为各方法在开发集上的折外表现；ECMAD 一列含候选选择偏乐观，
  报告同时给出留一折选择后的数值。
- 锁定测试集只有 {n_test} 人，AUROC 的 95% CI 很宽；“差异不显著”不等于“没有差异”。
- 阳性类为 `control`；AUROC 不受类别方向影响，但灵敏度对应 control、特异度对应 epilepsy。
- 仅使用背景 EEG（已剔除发作段 ±30 s），结果衡量背景脑电中的癫痫/对照差异，
  不是发作检测性能。
- ICA 没有 EOG 导联，使用 FP1/FP2 均值作为眼动代理；这是 TUEP 上的常规近似。
- 下游分类性能是间接指标，不能单独证明生理去噪的正确性。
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
                        default=ROOT / "results" / "tuep_ecmad_classifier_mdd")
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
    parser.add_argument("--fusion-strategy", choices=FUSION_STRATEGIES, default=None,
                        help="Two-line fusion: gated_power_law (development-frozen "
                             "adaptive weights) or equal (fixed 0.5:0.5); default "
                             "reuses run_config.json")
    args = parser.parse_args()
    if args.workers < 1 or args.train_threads < 1:
        parser.error("--workers and --train-threads must be positive")

    data_root = args.data_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if args.smoke:
        output = output.with_name(output.name + "_smoke")
    output.mkdir(parents=True, exist_ok=True)
    fusion = resolve_fusion_config(output, args.fusion_strategy)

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
            "methods": list(METHODS),
            "wiener": {"mode": "phasegated",
                       "nperseg": ECMAD_NPERSEG,
                       "nperseg_sec": ECMAD_NPERSEG_SEC,
                       "ecmad_epoch_sec": ECMAD_EPOCH_SEC,
                       "overlap": "origin/ecmad overlap-save + Hann cross-fade",
                       "freq_band": [0.5, 40.0],
                       "coherence_threshold": 0.15,
                       "coherent_gate_enabled": False,
                       "protected_band_hz": None,
                       "filter_magnitude_threshold": ECMAD_FILTER_MAG_THRESHOLD,
                       "overlap_policy": "coherence_weighted"},
            "feature_lines": list(FAMILIES),
            "fusion": fusion,
            "preprocessing": {"sfreq": SFREQ, "bandpass": [0.5, 40.0],
                              "duration_sec": DURATION_SEC,
                              "epoch_sec": EPOCH_SEC,
                              "artifact_uv": ARTIFACT_UV,
                              "min_windows": MIN_WINDOWS,
                              "background_only": True,
                              "seizure_buffer_sec": 30.0,
                              "power_nperseg": POWER_NPERSEG,
                              "connectivity_nperseg": CONN_NPERSEG},
            "ica": {"method": "fastica", "n_components": len(CHANNELS),
                    "corr_threshold": ICA_CORR_THRESHOLD},
            "xdawn": {"components_per_class_per_group": 1,
                      "fit_epochs_per_recording": XDAWN_FIT_EPOCHS_PER_RECORDING,
                      "reg": 1e-6, "fitted_on": "training windows only"},
            "mwf": {"mode": "frequency", "groups": "all-channels",
                    "nperseg": 500, "filter_magnitude_threshold": None,
                    "protected_band_hz": None, "coherent_gate_enabled": False},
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
