#!/usr/bin/env python3
"""ds004584 Parkinson's-disease resting-state ECMAD classifier with four XGBoost baselines.

Protocol
--------
* Subject-level stratified 20% locked test set; the remaining development set
  is split into five stratified folds (4/5 train, 1/5 validation per fold).
  Each subject is validated exactly once and the test set is identical in all
  folds.
* Channels follow the MDD (ds003478) four-group scheme: only channels that
  appear in an ECMAD group enter any model.  Pz is the recording reference in
  ds004584, so the layout is the MDD 19-channel scheme minus Pz (18 channels).
* Two independent feature lines, ``power`` and ``connectivity``.  Every line
  is modelled by its own XGBoost and the report adds a separate probability
  fusion using a configurable strategy: fixed equal weights or
  development-only adaptive weights.
* ECMAD classifier: per line, the phase/branch candidate is selected among
  ``coherent`` and ``specific`` for seven phase gates by pooled out-of-fold
  validation AUROC.  ``raw`` and ``combo`` are not part of the search.
* Baselines: Raw, conventional ICA (frontal-proxy component removal),
  conventional MWF (one all-channel frequency-mode Wiener group) and xDAWN
  fitted per ECMAD channel group (one supervised component per class and
  group, training windows only, subject-equal).  All models use exactly the
  same 18 channels, the same default XGBoost parameters and subject-equal
  sample weights.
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
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eeg_bg.classifier_protocol import (
    FUSION_STRATEGIES,
    apply_xdawn,
    fit_xdawn,
    resolve_fusion_config,
    xdawn_names,
    xdawn_pairs,
)
from eeg_bg.decomposition.ica import apply_ica, fit_ica
from eeg_bg.decomposition.multi_phase import (
    _wiener_filter,
    decompose_multi,
    ecmad_overlap_save_multi,
    wiener_continuous_multi,
    wiener_config as shared_wiener_config,
)
from eeg_bg.input_selection.model import PARAMS
from eeg_bg.input_selection.regions import regional_channel_groups
from eeg_bg.input_selection.signals import extract_features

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
LAYOUTS = ("std18", "auto")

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
ECMAD_EPOCH_SEC = 12.0
ECMAD_NPERSEG_SEC = 3.0
ECMAD_NPERSEG = int(round(ECMAD_NPERSEG_SEC * SFREQ))
ECMAD_FILTER_MAG_THRESHOLD = 50.0
POWER_NPERSEG = 500
CONN_NPERSEG = 250
ARTIFACT_UV = 200.0
MIN_WINDOWS = 5
SEED = 42
TEST_FRACTION = 0.2
FOLDS = 5
ICA_CORR_THRESHOLD = 0.5
ICA_MAX_ITER = 1000
DATASET_NAME = "ds004584"
RECORDING_GLOB = "sub-*/eeg/*_task-Rest_eeg.set"


def cache_version(layout: str) -> str:
    """Current feature-cache key.

    v5 uses the shared batched multi-phase solve; v4 removed the protected band, so the Wiener
    banks of every earlier cache are stale and are rebuilt from scratch.  ICA
    is fitted on the kept windows.
    """
    return f"ds004584-ecmad-branch-v1-{layout}"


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
    """Wiener settings for ECMAD (origin/ecmad scheme) and MWF baseline (master)."""
    if phasegated:
        return shared_wiener_config(
            groups, phasegated=True, sfreq=SFREQ,
            epoch_length_sec=ECMAD_EPOCH_SEC, nperseg=ECMAD_NPERSEG,
            nperseg_sec=ECMAD_NPERSEG_SEC, freq_band=BANDPASS,
            filter_magnitude_threshold=ECMAD_FILTER_MAG_THRESHOLD,
        )
    return shared_wiener_config(
        groups, phasegated=False, sfreq=SFREQ,
        epoch_length_sec=WIENER_WINDOW_SEC, nperseg=WIENER_NPERSEG,
        freq_band=BANDPASS, filter_magnitude_threshold=None,
    )


# ---------------------------------------------------------------------------
# Baselines: ICA, MWF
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
    Non-finite connectivity entries from zero-energy (fully rejected) coherent
    channels are mapped to zero, matching ``classifier_protocol.line_features``.
    """
    names = list(names)
    output = {}
    for family, nperseg in (("power", POWER_NPERSEG), ("connectivity", CONN_NPERSEG)):
        cfg = _feature_config(names, pairs, nperseg)
        output[family] = np.nan_to_num(
            np.asarray(
                extract_features(np.asarray(windows, dtype=np.float64), names, cfg,
                                 (family,))[family], dtype=np.float32),
            nan=0.0, posinf=0.0, neginf=0.0)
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
    ecmad_parts = ecmad_overlap_save_multi(
        data_uv, channels, ecmad_cfg, {tag: phase for phase, tag in PHASES}
    )
    mwf_cfg = wiener_config([list(channels)], phasegated=False)
    specific_mwf = wiener_continuous_multi(data_uv / 1e6, channels, mwf_cfg,
                                           {"mwf": None})
    banks = {"mwf": specific_mwf["mwf"] * 1e6}
    # Quality control: share of the Raw window power each method assigns
    # to its coherent component, identical for both branches.
    removed = {"mwf": data_uv - banks["mwf"]}
    for _, tag in PHASES:
        banks[f"specific_{tag}"] = ecmad_parts[tag][0]
        banks[f"coherent_{tag}"] = ecmad_parts[tag][1]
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
    if candidate == "xdawn":
        raise ValueError("xDAWN filters are fold-specific and have no bank")
    _, tag, branch = candidate.split("_", 2)
    return f"{branch}_{tag}"


def candidate_meta(candidate: str) -> dict:
    if candidate in BASELINES:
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
        # xDAWN: per-group filters are fold-specific and fitted on the
        # training windows only, with every training subject weighted equally.
        training_windows = np.concatenate([
            np.asarray(block[train[first:last]], dtype=np.float32)
            for block, first, last in blocks if train[first:last].any()])
        if len(training_windows) != int(train.sum()):
            raise ValueError("xDAWN training windows do not align")
        filters = fit_xdawn(
            training_windows, labels, channels, groups,
            subjects=rows.participant_id.to_numpy()[train])
        del training_windows
        components = apply_xdawn(
            np.concatenate([np.asarray(block, dtype=np.float32)
                            for block, _, _ in blocks]), filters)
        if len(components) != len(rows):
            raise ValueError("xDAWN rows do not align")
        for family, features in line_features(
                components, xdawn_names(groups), xdawn_pairs(groups)).items():
            n_features[family]["xdawn"] = int(features.shape[1])
            model = fit_model(features[train], labels, weights, params)
            for mask, sink in ((validation, validation_rows), (test, test_rows)):
                sink.append(subject_predictions(model, features[mask], rows[mask])
                            .assign(family=family, candidate="xdawn", fold=index))
        del components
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
            "n_features": {family: {method: n_features[family][method]
                                    for method in BASELINES} |
                           {"ecmad": n_features[family][selected[family]]}
                           for family in FAMILIES}}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path("~/Data/ds004584"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--layout", choices=LAYOUTS, default="std18")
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
    parser.add_argument("--fusion-strategy", choices=FUSION_STRATEGIES, default=None,
                        help="Two-line fusion: gated_power_law (development-frozen "
                             "adaptive weights) or equal (fixed 0.5:0.5); default "
                             "reuses run_config.json")
    args = parser.parse_args()
    if args.workers < 1 or args.train_threads < 1:
        parser.error("--workers and --train-threads must be positive")

    data_root = args.data_root.expanduser().resolve()
    suffix = "_mdd18" if args.layout == "std18" else ""
    output = (args.output or ROOT / "results" / f"ds004584_ecmad_classifier{suffix}")
    output = output.expanduser().resolve()
    if args.smoke:
        output = output.with_name(output.name + "_smoke")
    output.mkdir(parents=True, exist_ok=True)
    fusion = resolve_fusion_config(output, args.fusion_strategy)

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
            "fusion": fusion,
            "preprocessing": {
                "sfreq": SFREQ, "bandpass": list(BANDPASS), "reference": "average (layout)",
                "window_sec": WINDOW_SEC, "artifact_uv": ARTIFACT_UV,
                "min_windows": MIN_WINDOWS, "wiener_window_sec": WIENER_WINDOW_SEC,
                "wiener_overlap": "50% Hann-weighted overlap-add",
                "ecmad_epoch_sec": ECMAD_EPOCH_SEC,
                "ecmad_nperseg_sec": ECMAD_NPERSEG_SEC,
                "ecmad_overlap": "origin/ecmad overlap-save (half=nperseg//2) + Hann cross-fade",
                "power_nperseg": POWER_NPERSEG, "connectivity_nperseg": CONN_NPERSEG,
            },
            "wiener_ecmad": wiener_config(groups, phasegated=True)["wiener"],
            "wiener_mwf": wiener_config([list(channels)], phasegated=False)["wiener"],
            "xdawn": {"components_per_class_per_group": 1,
                      "fit_windows": "all training windows, subject-equal",
                      "reg": 1e-6, "fitted_on": "training windows only"},
            "ica": {"method": "fastica", "n_components": len(channels) - 1,
                    "n_components_rule": "rank of the average-referenced data",
                    "fit_on": "kept artifact-free windows",
                    "corr_threshold": ICA_CORR_THRESHOLD, "max_iter": ICA_MAX_ITER},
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
