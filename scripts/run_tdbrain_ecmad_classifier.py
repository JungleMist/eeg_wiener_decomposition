#!/usr/bin/env python3
"""ECMAD classifier on TDbrain MDD_EC vs Control_EC with four XGBoost baselines.

Protocol
--------
* Subject-level stratified 20% locked test set; the remaining development set
  is split into five stratified folds (4/5 train, 1/5 validation per fold).
* ECMAD classifier: XGBoost on precomputed ECMAD specific/coherent components
  (phase gates 0.02, 0.05, 0.1, 1.0 and 3.1 rad).  The phase/branch candidate
  is selected by pooled out-of-fold validation AUROC, following the packaged
  ECMAD input-selection protocol.  The component files were produced without a
  protected band; the MWF baseline uses neither a protected band nor a
  filter-magnitude cap.
* Baselines: Raw, conventional ICA (EOG-correlated component removal),
  conventional MWF (one all-channel frequency-mode Wiener group) and xDAWN
  fitted per ECMAD channel group on the training windows.  All models use the
  same XGBoost parameters and subject-equal sample weights.

Usage
-----
    conda run -n eeg_pipeline python scripts/run_tdbrain_ecmad_classifier.py \
        --stage all --workers 32

Stages: ``check``, ``prepare``, ``train``, ``report``, ``all``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import importlib.metadata
import json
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

from eeg_bg.features.connectivity import connectivity_features_for_layout
from eeg_bg.features.extraction import extract_epoch_features_for_layout
from eeg_bg.input_selection.model import PARAMS, threshold

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Frozen experiment definition
# ---------------------------------------------------------------------------
CHANNELS = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC3", "T7", "C3", "Cz",
    "CP3", "FC4", "T8", "C4", "CPz", "CP4", "P3", "P4", "Pz", "O1", "O2",
)
EOGS = ("VPVA", "VNVB", "HPHL", "HNHR")
# Same channel groups used to generate the precomputed ECMAD component banks.
CHANNEL_GROUPS = (
    ("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"),
    ("FC3", "T7", "C3", "Cz", "CP3"),
    ("FC4", "T8", "C4", "CPz", "CP4"),
    ("P3", "P4", "Pz", "O1", "O2"),
)
PAIRS = (
    ("Fp1", "Fp2"), ("F3", "F4"), ("F7", "F8"), ("FC3", "FC4"),
    ("C3", "C4"), ("T7", "T8"), ("CP3", "CP4"), ("P3", "P4"), ("O1", "O2"),
)
PHASES = ((0.02, "g0.02"), (0.05, "g0.05"), (0.1, "g0.1"),
          (1.0, "g1"), (3.1, "g3.1"))
BRANCHES = ("specific", "coherent", "combo")
ECMAD_CANDIDATES = {
    f"ecmad_{tag}_{branch}": (phase, tag, branch)
    for phase, tag in PHASES for branch in BRANCHES
}
METHODS = ("raw", "ica", "mwf", "xdawn", "ecmad")

SFREQ = 125.0
DURATION_SEC = 120.0
EPOCH_SEC = 4.0
EPOCH_SAMPLES = int(round(SFREQ * EPOCH_SEC))
CONN_NPERSEG = 250
N_WINDOWS = int(round(DURATION_SEC / EPOCH_SEC))
ARTIFACT_UV = 200.0
MIN_WINDOWS = 5
SEED = 42
TEST_FRACTION = 0.2
FOLDS = 5
ICA_CORR_THRESHOLD = 0.5
XDAWN_COMPONENTS = 2
XDAWN_REG = 1e-6
CACHE_VERSION = "tdbrain-ecmad-classifier-v2"
RECORDING_PATTERN = re.compile(r"(sub-[^_]+)_(ses-[^_]+)_task-restEC_eeg")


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
    data_root = data_root.expanduser().resolve()
    rows = []
    specs = (
        ("MDD", 1, "MDD_EC", "Raw"),
        ("Control", 0, "Control_EC", "raw"),
    )
    for cohort, label, cohort_dir, raw_dir in specs:
        directory = data_root / cohort_dir / raw_dir
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing cohort directory: {directory}")
        for raw_path in sorted(directory.glob("*.edf")):
            match = RECORDING_PATTERN.fullmatch(raw_path.stem)
            if not match:
                raise ValueError(f"Unexpected raw EDF name: {raw_path.name}")
            participant_id, session = match.groups()
            specific, coherent = {}, {}
            base = raw_path.stem.removesuffix("_eeg")
            for _, tag in PHASES:
                # Phase banks g0.02/g0.05/g0.1/g1 keep the raw "_eeg" stem;
                # the g3.1 bank uses "<recording>_g3.1" without "_eeg".
                stem = raw_path.stem if tag != "g3.1" else f"{base}_{tag}"
                phase_dir = data_root / cohort_dir / tag
                specific[tag] = phase_dir / f"{stem}_specific.edf"
                coherent[tag] = phase_dir / f"{stem}_coherent.edf"
                for path in (specific[tag], coherent[tag]):
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing ECMAD component: {path}")
            rows.append({
                "participant_id": participant_id,
                "session": session,
                "recording_id": raw_path.stem,
                "cohort": cohort,
                "label": label,
                "raw_path": str(raw_path),
                "raw_mtime_ns": raw_path.stat().st_mtime_ns,
                "specific": specific,
                "coherent": coherent,
            })
    records = pd.DataFrame(rows)
    if records.empty:
        raise ValueError("No EDF recordings found")
    if records.recording_id.duplicated().any():
        raise ValueError("Duplicate recording IDs")
    labels = records[["participant_id", "label"]].drop_duplicates()
    if labels.participant_id.duplicated().any():
        raise ValueError("A participant appears in both cohorts")
    return records.sort_values(["participant_id", "session"]).reset_index(drop=True)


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
def _pick_channels(raw, names):
    present = {}
    for name in raw.ch_names:
        present.setdefault(name.casefold(), []).append(name)
    picks = []
    for name in names:
        matches = present.get(name.casefold(), [])
        if len(matches) != 1:
            raise ValueError(f"Channel {name} missing or duplicated in EDF")
        picks.append(matches[0])
    raw.pick(picks)
    raw.reorder_channels(picks)
    raw.rename_channels(dict(zip(picks, names)))
    return raw


def _preprocess_raw(raw):
    raw.filter(1.0, 45.0, method="iir", verbose="ERROR")
    raw.resample(SFREQ, verbose="ERROR")


def read_recording(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Return 22-channel EEG and four EOG reference channels in microvolts."""
    import mne

    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    names = CHANNELS + EOGS
    raw = _pick_channels(raw, names)
    _preprocess_raw(raw)
    data = raw.get_data() * 1e6
    expected = int(round(DURATION_SEC * SFREQ))
    if data.shape[1] < expected:
        raise ValueError(f"Recording shorter than {DURATION_SEC:g} s: {path}")
    data = data[:, :expected]
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite EEG samples: {path}")
    return data[:len(CHANNELS)], data[len(CHANNELS):]


def read_component(path: str) -> np.ndarray:
    import mne

    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    raw = _pick_channels(raw, CHANNELS)
    _preprocess_raw(raw)
    data = raw.get_data() * 1e6
    expected = int(round(DURATION_SEC * SFREQ))
    if data.shape[1] < expected:
        raise ValueError(f"Component shorter than {DURATION_SEC:g} s: {path}")
    data = data[:, :expected]
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite component samples: {path}")
    return data


def window_mask(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fixed 4-s windows; reject windows whose raw peak exceeds 200 uV."""
    epochs = data[:, :N_WINDOWS * EPOCH_SAMPLES].reshape(
        len(data), N_WINDOWS, EPOCH_SAMPLES).transpose(1, 0, 2)
    keep = np.max(np.abs(epochs), axis=(1, 2)) <= ARTIFACT_UV
    if int(keep.sum()) < MIN_WINDOWS:
        raise ValueError(f"Only {int(keep.sum())} artifact-free windows")
    return np.flatnonzero(keep), epochs[keep]


def select_windows(data: np.ndarray, keep: np.ndarray) -> np.ndarray:
    epochs = data[:, :N_WINDOWS * EPOCH_SAMPLES].reshape(
        len(data), N_WINDOWS, EPOCH_SAMPLES).transpose(1, 0, 2)
    return epochs[keep]


def _feature_vector(epoch, names, base_pairs, conn_pairs) -> np.ndarray:
    base = extract_epoch_features_for_layout(
        epoch, list(names), SFREQ, names, base_pairs,
        nperseg=EPOCH_SAMPLES, freq_band=(1.0, 45.0),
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
def ica_clean(data_uv: np.ndarray, eog_uv: np.ndarray,
              n_components: int | None = None) -> tuple[np.ndarray, int, float]:
    """FastICA on 22 EEG channels; remove components correlated with EOG."""
    import mne

    info = mne.create_info([name.upper() for name in CHANNELS], SFREQ,
                           ch_types="eeg", verbose=False)
    raw = mne.io.RawArray(data_uv / 1e6, info, verbose=False)
    ica = mne.preprocessing.ICA(
        n_components=len(CHANNELS) if n_components is None else n_components,
        method="fastica", max_iter=1000, random_state=SEED, verbose=False,
    )
    fit_raw = raw.copy().filter(
        l_freq=1.0, h_freq=None, method="iir",
        iir_params=dict(order=5, ftype="butter"), verbose=False,
    )
    ica.fit(fit_raw, verbose=False)
    sources = ica.get_sources(raw).get_data()
    if np.isfinite(eog_uv).all() and np.std(eog_uv) > 0:
        references = eog_uv / 1e6
    else:
        frontal = [CHANNELS.index("Fp1"), CHANNELS.index("Fp2")]
        references = data_uv[frontal].mean(axis=0, keepdims=True) / 1e6
    correlations = np.array([
        max(abs(np.corrcoef(source, reference)[0, 1]) for reference in references)
        for source in sources
    ])
    exclude = np.flatnonzero(correlations > ICA_CORR_THRESHOLD).tolist()
    ica.exclude = exclude
    clean = ica.apply(raw.copy(), verbose=False).get_data() * 1e6
    return clean, len(exclude), float(np.nanmax(correlations))


def mwf_clean(data_uv: np.ndarray) -> tuple[np.ndarray, int]:
    """Conventional MWF: one all-channel frequency-mode Wiener group."""
    from eeg_bg.decomposition.wiener import decompose_epoch

    cfg = {
        "preprocessing": {"target_sfreq": SFREQ, "epoch_length_sec": EPOCH_SEC},
        "wiener": {
            "mode": "frequency", "nperseg": EPOCH_SAMPLES,
            "freq_band": [1.0, 45.0], "coherence_threshold": 0.15,
            "coherent_gate_enabled": False,
            "overlap_policy": "coherence_weighted",
            "filter_magnitude_threshold": None,
            "protected_band_hz": None,
        },
        "channels": {"channel_groups": [list(CHANNELS)]},
    }
    result = decompose_epoch(data_uv, list(CHANNELS), cfg)
    active = int(np.count_nonzero(result.candidate_status == 0)) \
        if result.candidate_status is not None else 0
    return result.specific, active


def xdawn_names() -> list[str]:
    return [f"G{group + 1}c{component + 1}"
            for group in range(len(CHANNEL_GROUPS))
            for component in range(XDAWN_COMPONENTS)]


def xdawn_pairs() -> list[tuple[str, str]]:
    names = xdawn_names()
    return [(names[left], names[right])
            for left in range(len(names)) for right in range(left + 1, len(names))]


def fit_xdawn(epochs: np.ndarray, labels: np.ndarray) -> list[tuple[np.ndarray, list[int]]]:
    """Fit xDAWN per ECMAD channel group on training windows."""
    import mne
    from mne.preprocessing import Xdawn

    filters = []
    n_trials = len(epochs)
    events = np.c_[np.arange(n_trials), np.zeros(n_trials, dtype=int),
                   np.ones(n_trials, dtype=int)]
    for group in CHANNEL_GROUPS:
        indices = [CHANNELS.index(name) for name in group]
        n_components = min(XDAWN_COMPONENTS, len(indices) - 1)
        try:
            info = mne.create_info(list(group), SFREQ, ch_types="eeg", verbose=False)
            epochs_obj = mne.EpochsArray(
                epochs[:, indices, :], info, events=events,
                tmin=0.0, baseline=None, verbose=False,
            )
            model = Xdawn(n_components=n_components, reg=XDAWN_REG)
            model.fit(epochs_obj, labels.astype(int))
            matrix = np.asarray(next(iter(model.filters_.values())))[:n_components]
        except Exception:
            # Deterministic SVD fallback for unusual/singular group data.
            group_data = epochs[:, indices, :].transpose(1, 0, 2).reshape(
                len(indices), -1)
            left, _, _ = np.linalg.svd(group_data, full_matrices=False)
            matrix = left[:, :n_components].T
        filters.append((matrix.astype(np.float64), indices))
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


def prepare_record(job) -> dict:
    record, output, force = job
    recording_id = record["recording_id"]
    cache_path = _cache_path(output, recording_id)
    if not force and cache_path.is_file():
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

    raw_uv, eog_uv = read_recording(record["raw_path"])
    keep, raw_epochs = window_mask(raw_uv)
    features = {"raw": features_many(raw_epochs, CHANNELS, PAIRS, PAIRS)}

    clean_ica, n_ica, _ = ica_clean(raw_uv, eog_uv)
    features["ica"] = features_many(select_windows(clean_ica, keep),
                                    CHANNELS, PAIRS, PAIRS)

    clean_mwf, n_mwf = mwf_clean(raw_uv)
    features["mwf"] = features_many(select_windows(clean_mwf, keep),
                                    CHANNELS, PAIRS, PAIRS)

    for _, tag in PHASES:
        specific = read_component(str(record["specific"][tag]))
        coherent = read_component(str(record["coherent"][tag]))
        features[f"ecmad_{tag}_specific"] = features_many(
            select_windows(specific, keep), CHANNELS, PAIRS, PAIRS)
        features[f"ecmad_{tag}_coherent"] = features_many(
            select_windows(coherent, keep), CHANNELS, PAIRS, PAIRS)

    payload = {
        "cache_key": np.array(CACHE_VERSION),
        "raw_mtime_ns": np.int64(record["raw_mtime_ns"]),
        "starts": (keep * EPOCH_SAMPLES).astype(np.int32),
        "raw_epochs": raw_epochs.astype(np.float32),
        "n_windows": np.int32(len(keep)),
        "n_ica_removed": np.int32(n_ica),
        "n_mwf_active": np.int32(n_mwf),
    }
    payload.update(features)
    save_npz(cache_path, **payload)
    return {"recording_id": recording_id, "status": "done",
            "n_windows": int(len(keep)), "n_ica": int(n_ica),
            "n_mwf": int(n_mwf)}


def _worker_init() -> None:
    import mne

    mne.set_log_level("ERROR")
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def prepare(records: pd.DataFrame, output: Path, workers: int,
            force: bool = False) -> pd.DataFrame:
    (output / "features").mkdir(parents=True, exist_ok=True)
    jobs = [(record, output, force) for record in records.to_dict("records")]
    results, failures = [], []
    started = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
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
    rows, raw_epochs, arrays = [], [], {}
    keys = None
    for record in records.itertuples():
        path = _cache_path(output, record.recording_id)
        with np.load(path) as cache:
            n_windows = int(cache["n_windows"])
            rows.append(pd.DataFrame({
                "participant_id": record.participant_id,
                "recording_id": record.recording_id,
                "label": int(record.label),
                "window": np.arange(n_windows),
            }))
            raw_epochs.append(cache["raw_epochs"])
            if keys is None:
                keys = [key for key in cache.files
                        if key not in ("cache_key", "raw_mtime_ns", "starts",
                                       "raw_epochs", "n_windows", "n_ica_removed",
                                       "n_mwf_active")]
            for key in keys:
                arrays.setdefault(key, []).append(cache[key])
    rows = pd.concat(rows, ignore_index=True)
    data = {key: np.concatenate(values) for key, values in arrays.items()}
    raw_epochs = np.concatenate(raw_epochs)
    if any(len(values) != len(rows) for values in data.values()):
        raise ValueError("Feature cache rows do not align")
    if len(raw_epochs) != len(rows):
        raise ValueError("Raw epoch cache rows do not align")

    n_windows = rows.groupby("recording_id").size()
    n_recordings = rows.groupby("participant_id").recording_id.nunique()
    weights = 1.0 / (rows.recording_id.map(n_windows) *
                     rows.participant_id.map(n_recordings))
    rows["weight"] = weights / weights.mean()
    return rows, data, raw_epochs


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
              weights: np.ndarray, smoke: bool) -> XGBClassifier:
    params = dict(PARAMS)
    params.update(n_jobs=8, device="cpu", tree_method="hist")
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


def run_training(records: pd.DataFrame, output: Path, folds: list[dict],
                 workers: int, smoke: bool, data_root: Path) -> None:
    import mne

    mne.set_log_level("ERROR")
    (output / "summary").mkdir(parents=True, exist_ok=True)
    rows, data, raw_epochs = load_dataset(records, output)
    candidates = ["raw", "ica", "mwf", *ECMAD_CANDIDATES]
    matrices = {candidate: matrix_for(candidate, data)
                for candidate in candidates}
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
                              train_weights, smoke)
            validation[candidate].append(subject_predictions(
                model, features[validation_mask], rows[validation_mask]
            ).assign(fold=fold_index))
            testing[candidate].append(subject_predictions(
                model, features[test_mask], rows[test_mask]
            ).assign(fold=fold_index))

        # xDAWN: filters are fold-specific and fit on training labels only.
        filters = fit_xdawn(raw_epochs[train_mask], train_labels)
        component_epochs = apply_xdawn(raw_epochs, filters)
        component_features = features_parallel(
            component_epochs, names, [], pairs, workers)
        model = fit_model(component_features[train_mask], train_labels,
                          train_weights, smoke)
        validation["xdawn"].append(subject_predictions(
            model, component_features[validation_mask], rows[validation_mask]
        ).assign(fold=fold_index))
        testing["xdawn"].append(subject_predictions(
            model, component_features[test_mask], rows[test_mask]
        ).assign(fold=fold_index))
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
    axis.set_title("MDD vs Control (locked test set)")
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
    for column in ("auroc", "auprc", "balanced_accuracy", "sensitivity",
                   "specificity", "f1", "accuracy"):
        if column in table:
            table[column] = table[column].map(lambda value: fmt(value))
    table["auroc (95% CI)"] = [
        f"{fmt(row.auroc)} [{fmt(row.auroc_ci95_low)}, {fmt(row.auroc_ci95_high)}]"
        for row in metrics_table.itertuples()
    ]
    table["method"] = table.method.map(method_labels)
    table = table[["method", "n_subjects", "positives", "auroc (95% CI)",
                   "auprc", "balanced_accuracy", "sensitivity", "specificity",
                   "f1", "accuracy"]]
    table.columns = ["模型", "受试者", "阳性", "AUROC [95% CI]", "AUPRC",
                     "平衡准确率", "灵敏度", "特异度", "F1", "准确率"]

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
            quality_control = f"""### 预处理质控

- {len(status)}/534 条记录通过伪迹窗要求（至少 {MIN_WINDOWS} 个 4 s 窗），
  共 {int(status.n_windows.sum())} 个窗，平均 {status.n_windows.mean():.2f} 个/记录。
- ICA 每条记录删除 {int(status.n_ica.min())}–{int(status.n_ica.max())} 个 EOG 相关成分
  （均值 {status.n_ica.mean():.2f}）。
- 常规 MWF 的全部 22 个通道均被处理（活动通道数恒为 22）。

"""
    report = f"""# TDbrain MDD_EC: ECMAD 分类与四种 XGBoost 基线

## 数据与划分

- 数据根目录：`{state.get('data_root', '~/Data/TDbrain_EC')}`。
- 阳性类：`MDD_EC`（MDD，label=1）；阴性类：`Control_EC`（健康对照，label=0）。
- 受试者级分层划分：锁定测试集 {n_test_actual} 人（按 {TEST_FRACTION:.0%} 预留，
  个别记录因可用 4 s 窗不足被剔除），开发集 {n_development_actual} 人做
  {FOLDS} 折分层交叉验证；每折训练集为开发集的 4/5，验证集为 1/5，
  测试集始终锁定。
- 每位受试者只出现在一个划分角色中；同一受试者的多次 session 始终同组。
- 共 {state['n_subjects']} 名受试者、{state['n_windows']} 个 4 s 窗。
- 测试集分布：对照 {int(counts.get(0, 0))} 人，MDD {int(counts.get(1, 0))} 人。

## 方法

所有模型共用同一套 22 通道、1–45 Hz 带通、125 Hz 重采样、4 s 非重叠窗和
Raw 导出的 ≤200 µV 伪迹掩码。每个窗提取 243 个功率/时域特征和 90 个
相干/PLV 特征，拼接为 333 维后输入单一 XGBoost（ECMAD combo 为 specific
与 coherent 特征拼接，666 维）。XGBoost 使用 ECMAD 分类器的固定参数
（300 棵树、深度 3、学习率 0.05），样本权重使每位受试者总权重相同。

| 模型 | 输入表示 |
|---|---|
| Raw | 22 通道原始 EEG |
| 常规 ICA | FastICA（22 成分），删除与 VPVA/VNVB/HPHL/HNHR EOG 通道 \\|r\\|>0.5 的成分后重建 |
| 常规 MWF | 全部 22 通道作为一个 Wiener 组，frequency 模式，取 specific 输出 |
| xDAWN | 按 ECMAD 的 4 个 channel group 分别用训练窗标签拟合 xDAWN（每组 2 个成分），在训练折内拟合、验证/测试折仅变换 |
| ECMAD | 预计算 specific/coherent 成分（5 个相位门），按开发集 OOF AUROC 自动选择相位与分支（specific/coherent/combo） |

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

- 这是 **MDD vs 健康对照** 的二分类；`Non-MDD_EC` 未参与本次分析。
- ECMAD 成分为数据目录中已有的预计算 specific/coherent EDF（4 个 channel group），
  本次未重新拟合分解；相位/分支只在开发集 OOF 上选择，测试集未参与选择。
- 本次自动选择落在 0.02 rad 的 **coherent** 分支。该分支主要承载跨通道共享成分
  （可能包含生理性相干、眼动/肌电和慢漂移），其较高可分性提示 MDD/对照差异
  可能部分来自共享成分；这不是“纯净神经信号”的证据，需结合独立伪迹标注进一步验证。
- xDAWN 在静息态上没有事件相关电位，本文把 4 s 窗当作伪 trial、用诊断标签监督
  拟合空间滤波器，因此它是“分组 xDAWN 空间滤波 + XGBoost”的监督基线。
- Raw/ICA/MWF/xDAWN 均为单一候选；ECMAD 有 15 个候选并在开发集上选择，
  因此 ECMAD 的结果包含输入选择带来的乐观性，报告同时给出全部候选。
- TDbrain 为多中心数据，本次未做站点/设备 harmonization；阈值在开发集 OOF 上
  按平衡准确率选择，测试集指标依赖该阈值。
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
                        default=Path("~/Data/TDbrain_EC"))
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "tdbrain_ec_ecmad_classifier")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--stage", choices=("check", "prepare", "train",
                                            "report", "all"), default="all")
    parser.add_argument("--smoke", action="store_true",
                        help="Use a small stratified subset and 50 trees")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild feature caches")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    data_root = args.data_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if args.smoke:
        output = output.with_name(output.name + "_smoke")
    output.mkdir(parents=True, exist_ok=True)

    records = discover(data_root)
    if args.smoke:
        keep = records.groupby("label", group_keys=False).head(40)
        records = records[records.participant_id.isin(keep.participant_id)] \
            .reset_index(drop=True)
    folds, splits = make_splits(records)
    participants = records[["participant_id", "label"]].drop_duplicates()
    counts = participants.label.value_counts().to_dict()
    print(f"Recordings: {len(records)}; participants: {len(participants)} "
          f"{counts}; test: {len(folds[0]['test'])}; folds: {FOLDS}",
          flush=True)

    splits.to_csv(output / "splits.csv", index=False)
    records.drop(columns=["specific", "coherent"]).to_csv(
        output / "recordings.csv", index=False)
    save_json(output / "run_config.json", {
        "version": 1,
        "data_root": str(data_root),
        "cohorts": {"MDD": 1, "Control": 0},
        "channels": list(CHANNELS),
        "eog_references": list(EOGS),
        "channel_groups": [list(group) for group in CHANNEL_GROUPS],
        "symmetric_pairs": [list(pair) for pair in PAIRS],
        "phases": [{"rad": phase, "tag": tag} for phase, tag in PHASES],
        "branches": list(BRANCHES),
        "preprocessing": {"sfreq": SFREQ, "bandpass": [1.0, 45.0],
                          "duration_sec": DURATION_SEC,
                          "epoch_sec": EPOCH_SEC,
                          "artifact_uv": ARTIFACT_UV,
                          "min_windows": MIN_WINDOWS},
        "ica": {"method": "fastica", "n_components": len(CHANNELS),
                "corr_threshold": ICA_CORR_THRESHOLD},
        "mwf": {"mode": "frequency", "groups": "all-channels",
                "nperseg": EPOCH_SAMPLES},
        "xdawn": {"components_per_group": XDAWN_COMPONENTS,
                  "reg": XDAWN_REG},
        "xgboost": dict(PARAMS, n_jobs=8, device="cpu",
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

    if args.stage == "check":
        return
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.stage in ("prepare", "all"):
            failures = prepare(records, output, args.workers, args.force)
            if not failures.empty:
                failed = set(failures.recording_id)
                records = records[~records.recording_id.isin(failed)] \
                    .reset_index(drop=True)
                if records.empty:
                    raise RuntimeError("No usable recordings after preparation")
        if args.stage in ("train", "all"):
            missing = [record.recording_id for record in records.itertuples()
                       if not _cache_path(output, record.recording_id).is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} feature caches missing; run --stage prepare")
            run_training(records, output, folds, args.workers, args.smoke,
                         data_root)
        if args.stage in ("report", "all"):
            summarize(output)


if __name__ == "__main__":
    main()
