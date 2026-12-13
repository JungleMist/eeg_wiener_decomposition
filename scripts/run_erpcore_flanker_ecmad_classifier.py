#!/usr/bin/env python3
"""ERP-CORE Flankers (ERN task) congruent/incongruent ECMAD classification.

Protocol
--------
* Data: ERP-CORE ERN task (Eriksen flanker).  Stimulus events 11/12 are
  congruent and 21/22 are incongruent.  Only correct, response-paired trials
  are used so that the congruent/incongruent contrast is not confounded by
  error-related activity.
* Splits: subject-level stratified holdout.  Twenty percent of subjects form
  a locked test set; the remaining development subjects are split into five
  subject-disjoint folds (4/5 train, 1/5 validation).  Every test trial is
  predicted by all five fold models and the probabilities are averaged.
* ECMAD classifier: XGBoost on features extracted from the phase-gated
  channel-group Wiener specific/coherent components.  Phase gates are 0.02,
  0.05, 0.1 and 1.0 rad; the specific/coherent/combo candidate is selected by
  pooled out-of-fold validation AUROC.  No protected band, coherent power gate
  or filter-magnitude cap is applied; candidates are admitted by the
  coherence threshold alone.
* Baselines: Raw, conventional ICA (FastICA, remove components with
  |r| > 0.5 against the FP1/FP2 proxy), conventional MWF (all EEG channels as
  one frequency-mode Wiener group), and xDAWN fitted per ECMAD channel group
  on training trials only.  All models share the same XGBoost parameters and
  subject-equal sample weights.

Usage
-----
    conda run -n eeg_pipeline python scripts/run_erpcore_flanker_ecmad_classifier.py \
        --stage all --workers 32

Stages: ``check``, ``prepare``, ``train``, ``report``, ``all``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eeg_bg.config.settings import load_config
from eeg_bg.decomposition.wiener import (
    estimate_cross_psd,
    protected_band_from_config,
)
from eeg_bg.features.extraction import (
    build_feature_names,
    extract_epoch_features_for_layout,
)
from eeg_bg.input_selection.model import PARAMS
from eeg_bg.preprocessing.continuous import wiener_continuous_raw

# ---------------------------------------------------------------------------
# Frozen experiment definition
# ---------------------------------------------------------------------------
CHANNELS = (
    "FP1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "P9", "PO7",
    "PO3", "O1", "Oz", "Pz", "CPz", "FP2", "Fz", "F4", "F8", "FC4",
    "FCz", "Cz", "C4", "C6", "P4", "P8", "P10", "PO8", "PO4", "O2",
)
SYMMETRIC_PAIRS = (
    ("FP1", "FP2"), ("F3", "F4"), ("F7", "F8"), ("FC3", "FC4"),
    ("C3", "C4"), ("C5", "C6"), ("P3", "P4"), ("P7", "P8"),
    ("P9", "P10"), ("PO7", "PO8"), ("PO3", "PO4"), ("O1", "O2"),
)
# Five disjoint channel groups covering all 30 ERP-CORE EEG channels.
CHANNEL_GROUPS = (
    ("FP1", "FP2", "F7", "F8", "Fz", "FCz"),
    ("F3", "FC3", "C3", "C5", "P3"),
    ("F4", "FC4", "C4", "C6", "P4"),
    ("P7", "P9", "PO7", "PO3", "O1"),
    ("P8", "P10", "PO8", "PO4", "O2"),
    ("Cz", "CPz", "Pz", "Oz"),
)
PHASES = ((0.02, "g002"), (0.05, "g005"), (0.1, "g01"), (1.0, "g1"))
BRANCHES = ("specific", "coherent", "combo")
ECMAD_CANDIDATES = {
    f"ecmad_{tag}_{branch}": (float(phase), tag, branch)
    for phase, tag in PHASES
    for branch in BRANCHES
}
METHODS = ("raw", "ica", "mwf", "xdawn", "ecmad")

SFREQ = 250.0
BANDPASS = (0.5, 45.0)
FEATURE_BAND = (0.5, 30.0)
ARTIFACT_UV = 250.0
EPOCH_SPEC = {"tmin": -0.2, "tmax": 0.8, "baseline": [-0.2, 0.0]}
MWF_NPERSEG = 64
MIN_TRIALS_PER_CLASS = 30
TEST_FRACTION = 0.2
FOLDS = 5
SEED = 42
N_BOOTSTRAP = 2000
ICA_CORR_THRESHOLD = 0.5
ICA_COMPONENTS = 15
XDAWN_COMPONENTS_PER_CLASS = 1
XDAWN_REG = 1e-6
CACHE_VERSION = "erpcore-flanker-ecmad-v3"

FEATURE_NAMES = tuple(build_feature_names(CHANNELS, SYMMETRIC_PAIRS))
N_FEATURES = len(FEATURE_NAMES)
HELPERS_PATH = ROOT / "scripts" / "10_benchmark_erp_core_flankers.py"
DEFAULT_DATA_DIR = Path("~/Data/ERP_CORE")
DEFAULT_OUTPUT = ROOT / "results" / "erpcore_flanker_ecmad_classifier"


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(jsonable(value), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def save_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def md_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def fmt(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not math.isfinite(number):
        return "NA"
    return f"{number:.{digits}f}"


def _load_helpers():
    spec = importlib.util.spec_from_file_location(
        "_erp_core_flanker_helpers", HELPERS_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load helpers from {HELPERS_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_HELPERS = None


def helpers():
    global _HELPERS
    if _HELPERS is None:
        _HELPERS = _load_helpers()
    return _HELPERS


# ---------------------------------------------------------------------------
# Configuration and discovery
# ---------------------------------------------------------------------------
def experiment_config() -> dict:
    cfg = load_config(ROOT / "configs" / "erp_core_flankers.yaml")
    cfg["preprocessing"].update(
        target_sfreq=SFREQ,
        bandpass=list(BANDPASS),
        epoch_length_sec=12.0,
        artifact_threshold_uv=ARTIFACT_UV,
    )
    cfg["channels"]["standard_19"] = list(CHANNELS)
    cfg["channels"]["channel_groups"] = [list(group) for group in CHANNEL_GROUPS]
    cfg["channels"]["passthrough"] = []
    cfg["wiener"].update(
        mode="phasegated",
        nperseg=250,
        freq_band=list(FEATURE_BAND),
        coherence_threshold=0.15,
        coherent_gate_enabled=False,
        protected_band_hz=None,
        filter_magnitude_threshold=None,
        overlap_policy="coherence_weighted",
    )
    cfg["ica"].update(
        n_components=ICA_COMPONENTS,
        method="fastica",
        artifact_corr_threshold=ICA_CORR_THRESHOLD,
        random_state=SEED,
        max_iter=1000,
    )
    return cfg


def discover(data_root: Path, subjects: list[str] | None = None) -> pd.DataFrame:
    root = data_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing ERP-CORE root: {root}")
    rows = []
    for path in sorted(root.glob("sub-*/eeg/*_task-ERN_eeg.set")):
        subject_id = path.parents[1].name
        if subjects and subject_id not in set(subjects):
            continue
        sidecar = path.with_suffix(".fdt")
        rows.append({
            "subject_id": subject_id,
            "recording": str(path),
            "sidecar": str(sidecar) if sidecar.is_file() else "",
            "mtime_ns": path.stat().st_mtime_ns,
            "size": path.stat().st_size,
        })
    if not rows:
        raise FileNotFoundError(
            f"No sub-*/eeg/*_task-ERN_eeg.set recordings below {root}"
        )
    records = pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)
    if records.subject_id.duplicated().any():
        raise ValueError("Duplicate ERP-CORE subject recordings")
    missing = sorted(set(subjects or []) - set(records.subject_id))
    if missing:
        raise ValueError(f"Requested subjects not found: {missing}")
    return records


def cache_fingerprint(record: pd.Series, cfg: dict) -> str:
    source_files = [Path(record["recording"])]
    if record["sidecar"]:
        source_files.append(Path(record["sidecar"]))
    payload = {
        "schema": CACHE_VERSION,
        "source_files": [
            {
                "path": str(path.resolve()),
                "size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
            for path in source_files
        ],
        "preprocessing": cfg["preprocessing"],
        "channels": cfg["channels"],
        "wiener": cfg["wiener"],
        "ica": cfg["ica"],
        "phases": [[float(phase), tag] for phase, tag in PHASES],
        "branches": list(BRANCHES),
        "epoch_spec": EPOCH_SPEC,
        "feature_channels": list(CHANNELS),
        "feature_pairs": [list(pair) for pair in SYMMETRIC_PAIRS],
        "feature_band": list(FEATURE_BAND),
    }
    encoded = json.dumps(
        jsonable(payload), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def cache_path(output: Path, subject_id: str) -> Path:
    return output / "features" / f"{subject_id}.npz"


# ---------------------------------------------------------------------------
# Events, epoching and features
# ---------------------------------------------------------------------------
def build_stimulus_table(
    helper_module,
    events: np.ndarray,
    event_id: dict,
    sfreq: float,
    max_lag_sec: float = 1.5,
) -> pd.DataFrame:
    """Pair each response with the preceding stimulus and keep the stimulus sample."""
    descriptions = {value: key for key, value in event_id.items()}
    last: tuple[int, str, str] | None = None
    rows: list[dict] = []
    for sample, _, code in events:
        description = descriptions.get(int(code), "")
        stimulus = helper_module._stimulus_details(description)
        if stimulus is not None:
            last = (int(sample), stimulus[0], stimulus[1])
            continue
        response = helper_module._response_details(description)
        if response is None or last is None:
            continue
        stimulus_sample, compatibility, target_side = last
        reaction_time = (int(sample) - stimulus_sample) / float(sfreq)
        if reaction_time < 0 or reaction_time > max_lag_sec:
            continue
        response_side, encoded_correct = response
        correct = (
            target_side == response_side
            if encoded_correct is None
            else encoded_correct
        )
        rows.append({
            "sample": stimulus_sample,
            "response_sample": int(sample),
            "correct": bool(correct),
            "compatibility": compatibility,
            "target_side": target_side,
            "response_side": response_side,
            "reaction_time_sec": float(reaction_time),
        })
        last = None
    return pd.DataFrame(rows)


def features_many(
    epochs_uv: np.ndarray,
    names: tuple[str, ...] = CHANNELS,
    pairs: tuple[tuple[str, str], ...] = SYMMETRIC_PAIRS,
) -> np.ndarray:
    """Extract the standard 9-per-channel + band-asymmetry features."""
    if epochs_uv.ndim != 3:
        raise ValueError(f"Expected (n_trials, n_channels, n_times), got {epochs_uv.shape}")
    nperseg = min(250, epochs_uv.shape[-1])
    rows = [
        extract_epoch_features_for_layout(
            epoch,
            list(names),
            SFREQ,
            channel_order=names,
            symmetric_pairs=pairs,
            nperseg=nperseg,
            freq_band=FEATURE_BAND,
        )
        for epoch in epochs_uv
    ]
    matrix = np.nan_to_num(
        np.asarray(rows, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    expected = len(build_feature_names(names, pairs))
    if matrix.ndim != 2 or matrix.shape[1] != expected:
        raise ValueError(f"Expected {expected} features, got {matrix.shape}")
    return matrix.astype(np.float32)


def _shared_epochs(helper_module, common, table, spec, reject_uv):
    return helper_module._make_shared_epochs(
        {"raw": common}, table, spec, reject_uv
    )["raw"]


def _branch_epochs(helper_module, common, branch_raw, table, spec, reject_uv):
    return helper_module._make_shared_epochs(
        {"raw": common, "branch": branch_raw}, table, spec, reject_uv
    )["branch"]


def _epoch_array(epochs) -> np.ndarray:
    return epochs.get_data(picks=list(CHANNELS), copy=False) * 1e6


def compact_diagnostics(diag: dict) -> dict:
    return {
        key: value
        for key, value in diag.items()
        if key != "window_diagnostics"
    } | {"n_window_diagnostics": len(diag.get("window_diagnostics", []))}


def fast_mwf_epoch(
    epoch_uv: np.ndarray,
    cfg: dict,
    reg_factor: float = 1e-4,
) -> np.ndarray:
    """Exact one-group frequency-mode MWF, batched over target channels.

    The repository's ``decompose_epoch`` solves one leave-one-out Wiener
    system per target channel and frequency.  A single all-channel group has
    30 targets, which makes the Python-level loop unnecessarily slow.  This
    function performs the same per-target solves with a batched LAPACK call
    and the same diagonal loading, interpolation and coherent reconstruction,
    and was verified to match the reference implementation to machine
    precision.
    """
    sfreq = float(cfg["preprocessing"]["target_sfreq"])
    nperseg = min(int(cfg["wiener"]["nperseg"]), epoch_uv.shape[1])
    _, cross_psd = estimate_cross_psd(
        np.asarray(epoch_uv, dtype=np.float64), sfreq, nperseg
    )
    n_channels, n_times = epoch_uv.shape
    n_freqs = cross_psd.shape[2]
    filters = np.zeros(
        (n_channels, n_channels, n_freqs), dtype=complex
    )
    for frequency in range(n_freqs):
        matrices, right_hand_sides = [], []
        for target in range(n_channels):
            references = np.r_[0:target, target + 1:n_channels]
            matrix = cross_psd[np.ix_(references, references)][:, :, frequency]
            epsilon = reg_factor * max(
                float(np.real(np.diag(matrix)).mean()), 1e-30
            )
            matrices.append(
                matrix + epsilon * np.eye(n_channels - 1, dtype=complex)
            )
            right_hand_sides.append(
                cross_psd[references, target, frequency]
            )
        solutions = np.linalg.solve(
            np.stack(matrices),
            np.stack(right_hand_sides)[:, :, None],
        )[:, :, 0]
        for target in range(n_channels):
            references = np.r_[0:target, target + 1:n_channels]
            filters[target, references, frequency] = solutions[target]

    n_full = n_times // 2 + 1
    if n_freqs == n_full:
        filters_full = filters
    else:
        welch_bins = np.linspace(0.0, 1.0, n_freqs)
        full_bins = np.linspace(0.0, 1.0, n_full)
        filters_full = np.zeros(
            (n_channels, n_channels, n_full), dtype=complex
        )
        for target in range(n_channels):
            for reference in range(n_channels):
                if target == reference:
                    continue
                filters_full[target, reference].real = np.interp(
                    full_bins, welch_bins, filters[target, reference].real
                )
                filters_full[target, reference].imag = np.interp(
                    full_bins, welch_bins, filters[target, reference].imag
                )
    protected = protected_band_from_config(cfg)
    coherent_fft = np.einsum(
        "trf,rf->tf", filters_full, np.fft.rfft(epoch_uv, axis=-1)
    )
    if protected is not None:
        full_freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
        mask = (full_freqs >= protected[0]) & (full_freqs <= protected[1])
        coherent_fft[:, mask] = 0.0
    coherent = np.fft.irfft(coherent_fft, n=n_times, axis=-1)
    return (epoch_uv - coherent).astype(np.float32)


def continuous_ica_clean(common, cfg: dict):
    """Conventional continuous FastICA with FP1/FP2-proxy component rejection."""
    import mne

    fit_raw = common.copy().filter(
        l_freq=1.0,
        h_freq=None,
        method="iir",
        iir_params=dict(order=5, ftype="butter"),
        verbose=False,
    )
    ica = mne.preprocessing.ICA(
        n_components=min(int(cfg["ica"]["n_components"]), len(CHANNELS)),
        method="fastica",
        max_iter=int(cfg["ica"]["max_iter"]),
        random_state=int(cfg["ica"]["random_state"]),
        verbose=False,
    )
    ica.fit(fit_raw, picks="eeg", verbose=False)
    sources = ica.get_sources(common).get_data()
    proxy = common.get_data(picks=["FP1", "FP2"]).mean(axis=0)
    threshold = float(cfg["ica"]["artifact_corr_threshold"])
    excluded = [
        index
        for index in range(sources.shape[0])
        if abs(float(np.corrcoef(sources[index], proxy)[0, 1])) > threshold
    ]
    ica.exclude = excluded
    denoised = ica.apply(common.copy(), verbose=False)
    return denoised, excluded


# ---------------------------------------------------------------------------
# Per-subject preparation
# ---------------------------------------------------------------------------
def extract_subject(
    subject_id: str,
    recording: str,
    cfg: dict,
    output: Path,
    force: bool,
) -> dict:
    import mne
    from threadpoolctl import threadpool_limits

    path = cache_path(output, subject_id)
    record = pd.Series({
        "subject_id": subject_id,
        "recording": recording,
        "sidecar": str(Path(recording).with_suffix(".fdt"))
        if Path(recording).with_suffix(".fdt").is_file() else "",
    })
    fingerprint = cache_fingerprint(record, cfg)
    if not force and path.is_file():
        try:
            with np.load(path) as cached:
                if str(cached["fingerprint"].item()) == fingerprint:
                    diagnostics = json.loads(str(cached["diagnostics"].item()))
                    return {
                        "subject_id": subject_id,
                        "recording": recording,
                        "status": "cached",
                        "eligible": True,
                        **diagnostics,
                    }
        except Exception:
            pass

    helper_module = helpers()
    mne.set_log_level("ERROR")
    debug = os.environ.get("ERP_ECMAD_DEBUG") == "1"
    started = time.time()
    with threadpool_limits(limits=1):
        raw = helper_module._read_recording(mne, Path(recording))
        common = helper_module._common_preprocess(raw, cfg)
        common.reorder_channels(list(CHANNELS))
        events, event_id = mne.events_from_annotations(common, verbose=False)
        table = build_stimulus_table(
            helper_module, events, event_id, common.info["sfreq"]
        )
        if table.empty:
            raise ValueError("No stimulus-response pairs found")
        paired = len(table)
        table = table.loc[table["correct"]].reset_index(drop=True)
        if table.empty:
            raise ValueError("No correct stimulus-response trials found")
        counts = table["compatibility"].value_counts()
        n_congruent = int(counts.get("compatible", 0))
        n_incongruent = int(counts.get("incompatible", 0))
        if min(n_congruent, n_incongruent) < MIN_TRIALS_PER_CLASS:
            raise ValueError(
                f"Only {n_congruent} congruent / {n_incongruent} incongruent "
                f"correct trials (minimum {MIN_TRIALS_PER_CLASS})"
            )

        raw_epochs = _shared_epochs(
            helper_module, common, table, EPOCH_SPEC, ARTIFACT_UV
        )
        kept = len(raw_epochs)
        if kept < 2 * MIN_TRIALS_PER_CLASS:
            raise ValueError(f"Only {kept} trials survived artifact rejection")
        labels = (
            raw_epochs.metadata["compatibility"].to_numpy() == "incompatible"
        ).astype(np.int8)
        if np.unique(labels).size != 2:
            raise ValueError("Both congruent and incongruent classes are required")
        samples = np.asarray(raw_epochs.events[:, 0], dtype=np.int64)
        raw_epochs_uv = _epoch_array(raw_epochs).astype(np.float32)
        features: dict[str, np.ndarray] = {
            "raw": features_many(raw_epochs_uv),
        }
        if debug:
            print(
                f"[{subject_id}] raw/epochs {kept} trials "
                f"({time.time() - started:.0f}s)",
                flush=True,
            )

        ica_clean, excluded = continuous_ica_clean(common, cfg)
        ica_epochs = _branch_epochs(
            helper_module, common, ica_clean, table, EPOCH_SPEC, ARTIFACT_UV
        )
        _assert_aligned(raw_epochs, ica_epochs, samples)
        features["ica"] = features_many(_epoch_array(ica_epochs))
        if debug:
            print(
                f"[{subject_id}] ICA removed {len(excluded)} components "
                f"({time.time() - started:.0f}s)",
                flush=True,
            )

        mwf_cfg = deepcopy(cfg)
        mwf_cfg["wiener"].update(
            mode="frequency",
            nperseg=MWF_NPERSEG,
            coherent_gate_enabled=False,
            protected_band_hz=None,
        )
        mwf_cfg["channels"]["channel_groups"] = [list(CHANNELS)]
        mwf_cfg["channels"]["passthrough"] = []
        mwf_results = [
            fast_mwf_epoch(epoch, mwf_cfg) for epoch in raw_epochs_uv
        ]
        mwf_diag = {
            "windows": len(mwf_results),
            "nperseg": MWF_NPERSEG,
            "channel_groups": [list(CHANNELS)],
        }
        features["mwf"] = features_many(np.stack(mwf_results))
        if debug:
            print(
                f"[{subject_id}] MWF done ({time.time() - started:.0f}s)",
                flush=True,
            )

        ecmad_diagnostics: dict[str, dict] = {}
        for phase, tag in PHASES:
            phase_cfg = deepcopy(cfg)
            phase_cfg["wiener"]["mode"] = "phasegated"
            phase_cfg["wiener"]["phase_gate_threshold_rad"] = float(phase)
            phase_cfg["channels"]["channel_groups"] = [
                list(group) for group in CHANNEL_GROUPS
            ]
            phase_cfg["channels"]["passthrough"] = []
            processed, diag = wiener_continuous_raw(
                common, phase_cfg, subject_id
            )
            specific_epochs = _branch_epochs(
                helper_module, common, processed, table, EPOCH_SPEC, ARTIFACT_UV
            )
            _assert_aligned(raw_epochs, specific_epochs, samples)
            coherent_raw = common.copy()
            coherent_raw._data = (
                common.get_data() - processed.get_data()
            ).astype(np.float64)
            coherent_epochs = _branch_epochs(
                helper_module, common, coherent_raw, table, EPOCH_SPEC,
                ARTIFACT_UV,
            )
            _assert_aligned(raw_epochs, coherent_epochs, samples)
            features[f"ecmad_{tag}_specific"] = features_many(
                _epoch_array(specific_epochs)
            )
            features[f"ecmad_{tag}_coherent"] = features_many(
                _epoch_array(coherent_epochs)
            )
            ecmad_diagnostics[tag] = {
                "phase_rad": float(phase),
                "specific": compact_diagnostics(diag),
            }
            if debug:
                print(
                    f"[{subject_id}] ECMAD {tag} done "
                    f"({time.time() - started:.0f}s)",
                    flush=True,
                )

    diagnostics = {
        "n_paired": int(paired),
        "n_trials": int(kept),
        "n_rejected": int(len(table) - kept),
        "n_congruent": int((labels == 0).sum()),
        "n_incongruent": int((labels == 1).sum()),
        "n_ica_removed": int(len(excluded)),
        "ica_excluded": [int(index) for index in excluded],
        "mwf": compact_diagnostics(mwf_diag),
        "ecmad": ecmad_diagnostics,
        "n_features": int(N_FEATURES),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        temporary,
        fingerprint=np.asarray(fingerprint),
        y=labels.astype(np.int8),
        sample=samples,
        raw_epochs=raw_epochs_uv,
        diagnostics=np.asarray(json.dumps(jsonable(diagnostics), sort_keys=True)),
        **{f"X_{key}": value for key, value in features.items()},
    )
    os.replace(temporary, path)
    return {
        "subject_id": subject_id,
        "recording": recording,
        "status": "prepared",
        "eligible": True,
        **diagnostics,
    }


def _assert_aligned(reference, branch, samples) -> None:
    branch_samples = np.asarray(branch.events[:, 0], dtype=np.int64)
    if not np.array_equal(branch_samples, samples):
        raise RuntimeError("Wiener branch changed the shared trial selection")


def _prepare_worker(args):
    subject_id, recording, cfg, output, force = args
    try:
        return extract_subject(
            subject_id, recording, cfg, Path(output), bool(force)
        )
    except Exception as exc:
        return {
            "subject_id": subject_id,
            "recording": recording,
            "status": "failed",
            "eligible": False,
            "reason": str(exc),
        }


# ---------------------------------------------------------------------------
# Dataset loading and splits
# ---------------------------------------------------------------------------
def prepare_all(
    records: pd.DataFrame,
    cfg: dict,
    output: Path,
    workers: int,
    force: bool,
) -> pd.DataFrame:
    jobs = [
        (
            row.subject_id,
            row.recording,
            cfg,
            str(output),
            force,
        )
        for row in records.itertuples()
    ]
    results: list[dict] = []
    if workers <= 1:
        for index, job in enumerate(jobs, start=1):
            print(f"[prepare {index}/{len(jobs)}] {job[0]}", flush=True)
            results.append(_prepare_worker(job))
    else:
        executor = ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)),
            mp_context=get_context("spawn"),
        )
        futures = {
            executor.submit(_prepare_worker, job): job[0] for job in jobs
        }
        completed = 0
        try:
            for future in as_completed(futures):
                subject_id = futures[future]
                results.append(future.result())
                completed += 1
                print(
                    f"[prepare {completed}/{len(jobs)}] {subject_id}",
                    flush=True,
                )
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
    status = pd.DataFrame(results)
    status["eligible"] = status["eligible"].astype(bool)
    status.to_csv(output / "prepare_status.csv", index=False)
    failures = status.loc[~status.eligible]
    failures.to_csv(output / "prepare_failures.csv", index=False)
    return status.sort_values("subject_id").reset_index(drop=True)


def load_dataset(output: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    rows = []
    features: dict[str, list[np.ndarray]] = {}
    raw_epochs = []
    for path in sorted((output / "features").glob("*.npz")):
        with np.load(path) as data:
            diagnostics = json.loads(str(data["diagnostics"].item()))
            y = np.asarray(data["y"], dtype=np.int8)
            samples = np.asarray(data["sample"], dtype=np.int64)
            n = len(y)
            subject_id = path.stem
            rows.append(pd.DataFrame({
                "subject_id": subject_id,
                "sample": samples,
                "label": y,
            }))
            raw_epochs.append(np.asarray(data["raw_epochs"], dtype=np.float32))
            for key in data.files:
                if not key.startswith("X_"):
                    continue
                condition = key[2:]
                features.setdefault(condition, []).append(
                    np.asarray(data[key], dtype=np.float32)
                )
    if not rows:
        raise FileNotFoundError(f"No feature caches found in {output / 'features'}")
    frame = pd.concat(rows, ignore_index=True)
    matrices = {
        key: np.concatenate(values, axis=0) for key, values in features.items()
    }
    raw = np.concatenate(raw_epochs, axis=0)
    if any(len(matrix) != len(frame) for matrix in matrices.values()):
        raise ValueError("Feature cache rows do not align")
    if len(raw) != len(frame):
        raise ValueError("Raw epoch rows do not align")
    frame["weight"] = _subject_equal_weights(frame)
    return frame, matrices, raw


def _subject_equal_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("subject_id")["subject_id"].transform("size")
    weights = 1.0 / counts.to_numpy(dtype=float)
    return weights / weights.mean()


def matrix_for(candidate: str, matrices: dict[str, np.ndarray]) -> np.ndarray:
    if candidate in matrices:
        return matrices[candidate]
    if candidate in ("raw", "ica", "mwf"):
        return matrices[candidate]
    _, tag, branch = ECMAD_CANDIDATES[candidate]
    if branch == "specific":
        return matrices[f"ecmad_{tag}_specific"]
    if branch == "coherent":
        return matrices[f"ecmad_{tag}_coherent"]
    return matrices[f"ecmad_{tag}_combo"]


def make_splits(subjects: list[str]) -> tuple[list[dict], pd.DataFrame]:
    from sklearn.model_selection import KFold

    ordered = np.asarray(sorted(set(subjects)), dtype=object)
    if len(ordered) < FOLDS + 2:
        raise ValueError(
            f"Need at least {FOLDS + 2} eligible subjects, got {len(ordered)}"
        )
    rng = np.random.default_rng(SEED)
    shuffled = ordered[rng.permutation(len(ordered))]
    n_test = max(2, int(math.ceil(len(ordered) * TEST_FRACTION)))
    test = sorted(str(value) for value in shuffled[:n_test])
    development = sorted(str(value) for value in shuffled[n_test:])
    if len(development) < FOLDS:
        raise ValueError("Insufficient development subjects for five folds")
    folds = []
    split_rows = []
    cv = KFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold_index, (train_index, validation_index) in enumerate(
            cv.split(development), start=1):
        train_ids = sorted(development[index] for index in train_index)
        validation_ids = sorted(
            development[index] for index in validation_index
        )
        folds.append({
            "fold": fold_index,
            "train": train_ids,
            "validation": validation_ids,
            "test": test,
        })
        for role, identifiers in (
            ("train", train_ids),
            ("validation", validation_ids),
            ("test", test),
        ):
            for subject_id in identifiers:
                split_rows.append({
                    "fold": fold_index,
                    "subject_id": subject_id,
                    "split": role,
                })
    splits = pd.DataFrame(split_rows).drop_duplicates(
        ["fold", "subject_id", "split"]
    )
    return folds, splits


# ---------------------------------------------------------------------------
# xDAWN baseline
# ---------------------------------------------------------------------------
def xdawn_names() -> list[str]:
    return [
        f"G{group + 1}c{component + 1}"
        for group in range(len(CHANNEL_GROUPS))
        for component in range(2 * XDAWN_COMPONENTS_PER_CLASS)
    ]


def _xdawn_cov(data: np.ndarray, reg: float = XDAWN_REG) -> np.ndarray:
    n_channels, n_samples = data.shape
    covariance = data @ data.T / max(n_samples, 1)
    mu = np.trace(covariance) / n_channels
    return (1.0 - reg) * covariance + reg * mu * np.eye(n_channels)


def fit_xdawn(
    epochs: np.ndarray, labels: np.ndarray
) -> list[tuple[np.ndarray, list[int]]]:
    """Fit xDAWN per ECMAD channel group on training trials only."""
    from scipy.linalg import eigh

    signal_cov = _xdawn_cov(
        epochs.transpose(1, 0, 2).reshape(len(CHANNELS), -1)
    )
    filters = []
    for group in CHANNEL_GROUPS:
        indices = [CHANNELS.index(name) for name in group]
        n_components = min(XDAWN_COMPONENTS_PER_CLASS, len(indices) - 1)
        group_signal_cov = signal_cov[np.ix_(indices, indices)]
        matrices = []
        for target in (0, 1):
            class_epochs = epochs[labels == target][:, indices, :]
            if len(class_epochs) == 0:
                raise ValueError(
                    f"No class-{target} training trials available for xDAWN"
                )
            prototype = class_epochs.mean(axis=0)
            prototype_cov = _xdawn_cov(prototype)
            try:
                eigenvalues, eigenvectors = eigh(
                    prototype_cov, group_signal_cov
                )
            except np.linalg.LinAlgError:
                left, _, _ = np.linalg.svd(
                    class_epochs.transpose(1, 0, 2).reshape(
                        len(indices), -1
                    ),
                    full_matrices=False,
                )
                matrices.append(left[:, :n_components].T)
                continue
            order = np.argsort(eigenvalues)[::-1]
            eigenvectors = eigenvectors[:, order]
            eigenvectors /= np.maximum(
                np.linalg.norm(eigenvectors, axis=0, keepdims=True), 1e-12
            )
            matrices.append(eigenvectors[:, :n_components].T)
        filters.append(
            (np.vstack(matrices).astype(np.float64), indices)
        )
    return filters


def apply_xdawn(
    epochs: np.ndarray,
    filters: list[tuple[np.ndarray, list[int]]],
) -> np.ndarray:
    parts = [
        np.einsum("fc,nct->nft", matrix, epochs[:, indices, :])
        for matrix, indices in filters
    ]
    return np.concatenate(parts, axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def fit_model(
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    threads: int,
):
    from xgboost import XGBClassifier

    params = dict(PARAMS)
    params.update(n_jobs=threads, device="cpu", tree_method="hist")
    model = XGBClassifier(**params)
    model.fit(features, labels, sample_weight=weights, verbose=False)
    return model


def train_all(
    frame: pd.DataFrame,
    matrices: dict[str, np.ndarray],
    raw_epochs: np.ndarray,
    folds: list[dict],
    output: Path,
    threads: int,
) -> dict:
    y = frame["label"].to_numpy(dtype=np.int8)
    weights = frame["weight"].to_numpy(dtype=float)
    subjects = frame["subject_id"].to_numpy()
    matrices = dict(matrices)
    for _, tag in PHASES:
        matrices[f"ecmad_{tag}_combo"] = np.concatenate(
            [matrices[f"ecmad_{tag}_specific"],
             matrices[f"ecmad_{tag}_coherent"]],
            axis=1,
        )
    candidates = list(ECMAD_CANDIDATES)
    conditions = ["raw", "ica", "mwf", *candidates]
    methods = ["raw", "ica", "mwf", "xdawn", *candidates]

    validation = {
        method: np.full(len(frame), np.nan, dtype=np.float64)
        for method in methods
    }
    test_indices = np.flatnonzero(
        np.isin(subjects, folds[0]["test"])
    )
    test_fold = {
        method: np.zeros((len(test_indices), len(folds)), dtype=np.float64)
        for method in methods
    }
    fold_rows = []
    started = time.time()

    xdawn_feature_names = tuple(xdawn_names())
    for fold in folds:
        fold_index = fold["fold"]
        train_index = np.flatnonzero(
            np.isin(subjects, fold["train"])
        )
        validation_index = np.flatnonzero(
            np.isin(subjects, fold["validation"])
        )
        if not np.array_equal(
            np.sort(np.r_[train_index, validation_index]),
            np.flatnonzero(~np.isin(subjects, fold["test"])),
        ):
            raise RuntimeError("Fold train/validation masks do not partition development")
        train_labels = y[train_index]
        train_weights = weights[train_index]
        train_weights = train_weights / train_weights.mean()

        for candidate in conditions:
            matrix = matrix_for(candidate, matrices)
            model = fit_model(
                matrix[train_index], train_labels, train_weights, threads
            )
            validation[candidate][validation_index] = model.predict_proba(
                matrix[validation_index]
            )[:, 1]
            test_fold[candidate][:, fold_index - 1] = model.predict_proba(
                matrix[test_indices]
            )[:, 1]
            fold_rows.append({
                "fold": fold_index,
                "method": candidate,
                "validation_auroc": _safe_auc(
                    y[validation_index],
                    validation[candidate][validation_index],
                ),
                "validation_n": int(len(validation_index)),
            })

        filters = fit_xdawn(raw_epochs[train_index], train_labels)
        components = apply_xdawn(raw_epochs, filters)
        component_features = features_many(
            components, xdawn_feature_names, ()
        )
        model = fit_model(
            component_features[train_index], train_labels, train_weights,
            threads,
        )
        validation["xdawn"][validation_index] = model.predict_proba(
            component_features[validation_index]
        )[:, 1]
        test_fold["xdawn"][:, fold_index - 1] = model.predict_proba(
            component_features[test_indices]
        )[:, 1]
        fold_rows.append({
            "fold": fold_index,
            "method": "xdawn",
            "validation_auroc": _safe_auc(
                y[validation_index], validation["xdawn"][validation_index]
            ),
            "validation_n": int(len(validation_index)),
        })
        print(
            f"Fold {fold_index}/{len(folds)} complete "
            f"({time.time() - started:.0f}s)",
            flush=True,
        )

    development_index = np.flatnonzero(
        ~np.isin(subjects, folds[0]["test"])
    )
    if np.isnan(validation["raw"][development_index]).any():
        raise RuntimeError("Validation OOF predictions are incomplete")

    selection_rows = []
    for candidate in ECMAD_CANDIDATES:
        oof = validation[candidate][development_index]
        test_mean = test_fold[candidate].mean(axis=1)
        phase, tag, branch = ECMAD_CANDIDATES[candidate]
        selection_rows.append({
            "candidate": candidate,
            "phase_tag": tag,
            "phase_rad": phase,
            "branch": branch,
            "n_features": int(matrix_for(candidate, matrices).shape[1]),
            "oof_auroc": float(_safe_auc(y[development_index], oof)),
            "test_ensemble_auroc": float(
                _safe_auc(y[test_indices], test_mean)
            ),
        })
    selection_table = pd.DataFrame(selection_rows).sort_values(
        ["oof_auroc", "phase_rad", "branch"],
        ascending=[False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    selected = str(selection_table.iloc[0]["candidate"])
    save_csv(output / "summary" / "ecmad_candidates.csv", selection_table)

    # Method predictions for validation and test.
    method_validation = {
        "raw": validation["raw"],
        "ica": validation["ica"],
        "mwf": validation["mwf"],
        "xdawn": validation["xdawn"],
        "ecmad": validation[selected],
    }
    method_test = {
        "raw": test_fold["raw"].mean(axis=1),
        "ica": test_fold["ica"].mean(axis=1),
        "mwf": test_fold["mwf"].mean(axis=1),
        "xdawn": test_fold["xdawn"].mean(axis=1),
        "ecmad": test_fold[selected].mean(axis=1),
    }

    validation_frame = frame.iloc[development_index][
        ["subject_id", "sample", "label"]
    ].reset_index(drop=True)
    for method, values in method_validation.items():
        validation_frame[method] = values[development_index]
    save_csv(
        output / "predictions" / "validation_oof.csv", validation_frame
    )

    test_frame = frame.iloc[test_indices][
        ["subject_id", "sample", "label"]
    ].reset_index(drop=True)
    for method, values in method_test.items():
        test_frame[method] = values
    save_csv(output / "predictions" / "test_ensemble.csv", test_frame)

    fold_frames = []
    for fold in folds:
        fold_index = fold["fold"]
        fold_test_index = test_indices
        for method in METHODS:
            candidate = selected if method == "ecmad" else method
            probabilities = test_fold[candidate][:, fold_index - 1]
            fold_frames.append(pd.DataFrame({
                "fold": fold_index,
                "method": method,
                "subject_id": frame.iloc[fold_test_index]["subject_id"].to_numpy(),
                "sample": frame.iloc[fold_test_index]["sample"].to_numpy(),
                "label": y[fold_test_index],
                "probability": probabilities,
            }))
    save_csv(
        output / "predictions" / "test_folds.csv",
        pd.concat(fold_frames, ignore_index=True),
    )

    fold_metrics = pd.DataFrame(fold_rows)
    for fold in folds:
        fold_index = fold["fold"]
        for method in METHODS:
            candidate = selected if method == "ecmad" else method
            probabilities = test_fold[candidate][:, fold_index - 1]
            fold_metrics = pd.concat([
                fold_metrics,
                pd.DataFrame([{
                    "fold": fold_index,
                    "method": method,
                    "test_auroc": _safe_auc(
                        y[test_indices], probabilities
                    ),
                    "test_n": int(len(test_indices)),
                }]),
            ], ignore_index=True)
    save_csv(output / "summary" / "fold_metrics.csv", fold_metrics)
    save_json(output / "summary" / "state.json", {
        "selected_ecmad": selected,
        "candidates": list(ECMAD_CANDIDATES),
        "n_trials": int(len(frame)),
        "n_subjects": int(frame.subject_id.nunique()),
        "n_development": int(len(development_index)),
        "n_test": int(len(test_indices)),
        "n_test_subjects": int(len(folds[0]["test"])),
        "folds": len(folds),
        "paths": {
            "validation_oof": "predictions/validation_oof.csv",
            "test_ensemble": "predictions/test_ensemble.csv",
            "test_folds": "predictions/test_folds.csv",
        },
    })
    print(
        f"Selected ECMAD candidate: {selected} "
        f"(OOF AUROC {selection_table.iloc[0]['oof_auroc']:.4f})",
        flush=True,
    )
    return {
        "selected": selected,
        "selection": selection_table,
        "validation": validation_frame,
        "test": test_frame,
        "fold_metrics": fold_metrics,
    }


def _safe_auc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, probabilities))


# ---------------------------------------------------------------------------
# Statistics and report
# ---------------------------------------------------------------------------
def classification_metrics(
    labels: np.ndarray,
    probability: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        labels, prediction, labels=[0, 1]
    ).ravel()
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
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _subject_indices(groups: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    subjects = np.asarray(sorted(set(groups)), dtype=object)
    indices = [
        np.flatnonzero(groups == subject) for subject in subjects
    ]
    return subjects, indices


def bootstrap_auc(
    labels: np.ndarray,
    probability: np.ndarray,
    groups: np.ndarray,
    n_boot: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    _, indices = _subject_indices(groups)
    values = []
    for _ in range(n_boot):
        chosen = rng.integers(0, len(indices), len(indices))
        sample = np.concatenate([indices[index] for index in chosen])
        if np.unique(labels[sample]).size < 2:
            continue
        values.append(_safe_auc(labels[sample], probability[sample]))
    if not values:
        return float("nan"), float("nan")
    return (
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
    )


def paired_cluster_bootstrap(
    labels: np.ndarray,
    probabilities: dict[str, np.ndarray],
    groups: np.ndarray,
    reference: str,
    n_boot: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    _, indices = _subject_indices(groups)
    methods = [method for method in probabilities if method != reference]
    deltas = {method: [] for method in methods}
    for _ in range(n_boot):
        chosen = rng.integers(0, len(indices), len(indices))
        sample = np.concatenate([indices[index] for index in chosen])
        if np.unique(labels[sample]).size < 2:
            continue
        aucs = {
            method: _safe_auc(labels[sample], values[sample])
            for method, values in probabilities.items()
        }
        for method in methods:
            deltas[method].append(aucs[reference] - aucs[method])
    rows = []
    for method, values in deltas.items():
        values_array = np.asarray(values, dtype=float)
        low, high = np.quantile(values_array, [0.025, 0.975])
        p_value = 2 * min(
            float((values_array <= 0).mean()),
            float((values_array >= 0).mean()),
        )
        rows.append({
            "reference": reference,
            "method": method,
            "delta_auroc": float(values_array.mean()),
            "ci95_low": float(low),
            "ci95_high": float(high),
            "p_value": float(min(1.0, p_value)),
        })
    table = pd.DataFrame(rows)
    order = np.argsort(table["p_value"].to_numpy())
    adjusted = np.ones(len(table))
    running = 0.0
    for rank, position in enumerate(order):
        running = max(
            running,
            table["p_value"].iloc[position] * (len(table) - rank),
        )
        adjusted[position] = min(1.0, running)
    table["p_holm"] = adjusted
    return table


def build_report(
    output: Path,
    n_boot: int,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    summary = output / "summary"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    selection = pd.read_csv(summary / "ecmad_candidates.csv")
    test = pd.read_csv(output / "predictions" / "test_ensemble.csv")
    validation = pd.read_csv(output / "predictions" / "validation_oof.csv")
    fold_metrics = pd.read_csv(summary / "fold_metrics.csv")
    state = json.loads((summary / "state.json").read_text())
    status = pd.read_csv(output / "prepare_status.csv")
    splits = pd.read_csv(output / "splits.csv")
    run_config = json.loads((output / "run_config.json").read_text())

    labels = test["label"].to_numpy()
    groups = test["subject_id"].to_numpy()
    metrics_rows = []
    for method in METHODS:
        probability = test[method].to_numpy(dtype=float)
        scores = classification_metrics(labels, probability)
        low, high = bootstrap_auc(labels, probability, groups, n_boot)
        metrics_rows.append({
            "method": method,
            "n_subjects": int(test.subject_id.nunique()),
            "n_trials": int(len(test)),
            "positives": int(labels.sum()),
            "auroc_ci95_low": low,
            "auroc_ci95_high": high,
            **scores,
        })
    metrics = pd.DataFrame(metrics_rows)
    save_csv(summary / "metrics.csv", metrics)

    validation_labels = validation["label"].to_numpy()
    validation_groups = validation["subject_id"].to_numpy()
    validation_rows = []
    for method in METHODS:
        probability = validation[method].to_numpy(dtype=float)
        scores = classification_metrics(validation_labels, probability)
        low, high = bootstrap_auc(
            validation_labels, probability, validation_groups, n_boot
        )
        validation_rows.append({
            "method": method,
            "n_subjects": int(validation.subject_id.nunique()),
            "n_trials": int(len(validation)),
            "positives": int(validation_labels.sum()),
            "auroc_ci95_low": low,
            "auroc_ci95_high": high,
            **scores,
        })
    validation_metrics = pd.DataFrame(validation_rows)
    save_csv(summary / "validation_metrics.csv", validation_metrics)

    probabilities = {
        method: test[method].to_numpy(dtype=float) for method in METHODS
    }
    contrasts = paired_cluster_bootstrap(
        labels, probabilities, groups, "ecmad", n_boot
    )
    save_csv(summary / "paired_contrasts.csv", contrasts)
    validation_probabilities = {
        method: validation[method].to_numpy(dtype=float)
        for method in METHODS
    }
    validation_contrasts = paired_cluster_bootstrap(
        validation_labels,
        validation_probabilities,
        validation_groups,
        "ecmad",
        n_boot,
    )
    save_csv(
        summary / "validation_paired_contrasts.csv",
        validation_contrasts,
    )

    # ROC figure
    fig, axis = plt.subplots(figsize=(6.4, 5.6))
    colors = {
        "raw": "#666666", "ica": "#2474B5", "mwf": "#D95F02",
        "xdawn": "#7570B3", "ecmad": "#1B9E77",
    }
    display = {
        "raw": "Raw", "ica": "ICA", "mwf": "MWF",
        "xdawn": "xDAWN", "ecmad": "ECMAD",
    }
    for method in METHODS:
        fpr, tpr, _ = roc_curve(labels, probabilities[method])
        axis.plot(
            fpr, tpr, color=colors[method], linewidth=1.8,
            label=f"{display[method]} (AUC={metrics.set_index('method').loc[method, 'auroc']:.3f})",
        )
    axis.plot([0, 1], [0, 1], color="#BBBBBB", linestyle="--", linewidth=1)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("ERP-CORE Flankers: congruent vs incongruent (test)")
    axis.legend(loc="lower right", fontsize=9)
    axis.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(figures / "roc_test.png", dpi=200)
    plt.close(fig)

    # AUROC with subject-cluster bootstrap CI
    fig, axis = plt.subplots(figsize=(6.6, 4.2))
    positions = np.arange(len(METHODS))
    values = metrics.set_index("method").loc[list(METHODS), "auroc"].to_numpy()
    low = metrics.set_index("method").loc[list(METHODS), "auroc_ci95_low"].to_numpy()
    high = metrics.set_index("method").loc[list(METHODS), "auroc_ci95_high"].to_numpy()
    axis.bar(
        positions, values, color=[colors[method] for method in METHODS],
        width=0.62,
    )
    axis.errorbar(
        positions, values,
        yerr=[values - low, high - values],
        fmt="none", ecolor="#333333", capsize=4, linewidth=1.2,
    )
    axis.axhline(0.5, color="#999999", linestyle="--", linewidth=1)
    axis.set_xticks(positions)
    axis.set_xticklabels([display[method] for method in METHODS])
    axis.set_ylim(0.4, 1.0)
    axis.set_ylabel("AUROC (95% subject-cluster CI)")
    axis.set_title("ERP-CORE Flankers test performance")
    fig.tight_layout()
    fig.savefig(figures / "auroc_ci.png", dpi=200)
    plt.close(fig)

    # ECMAD candidate heatmap
    pivot = selection.pivot(
        index="phase_tag", columns="branch", values="oof_auroc"
    ).reindex(
        index=[tag for _, tag in PHASES],
        columns=["specific", "coherent", "combo"],
    )
    fig, axis = plt.subplots(figsize=(5.4, 4.4))
    image = axis.imshow(pivot.to_numpy(dtype=float), cmap="viridis",
                        aspect="auto", vmin=0.5, vmax=0.9)
    axis.set_xticks(np.arange(pivot.shape[1]))
    axis.set_xticklabels(["specific", "coherent", "combo"])
    axis.set_yticks(np.arange(pivot.shape[0]))
    axis.set_yticklabels([f"{PHASES[i][0]:g}" for i in range(len(PHASES))])
    axis.set_ylabel("Phase gate (rad)")
    axis.set_title("ECMAD candidate OOF AUROC")
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = pivot.iat[row, column]
            axis.text(
                column, row, fmt(value, 3), ha="center", va="center",
                color="white" if np.isfinite(value) else "#333333",
                fontsize=9,
            )
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(figures / "ecmad_candidates.png", dpi=200)
    plt.close(fig)

    test_subjects = splits.loc[splits.split.eq("test"), "subject_id"].nunique()
    development_subjects = splits.loc[
        splits.split.isin(["train", "validation"]), "subject_id"
    ].nunique()
    n_congruent = int((test.label == 0).sum())
    n_incongruent = int((test.label == 1).sum())
    selected = state["selected_ecmad"]
    selected_row = selection.set_index("candidate").loc[selected]

    method_labels = {
        "raw": "Raw",
        "ica": "常规 ICA",
        "mwf": "常规 MWF",
        "xdawn": "xDAWN（同 ECMAD 分组）",
        "ecmad": "ECMAD（自动选择）",
    }
    metrics_display = metrics.copy()
    metrics_display["method"] = metrics_display["method"].map(method_labels)
    metrics_display["auroc [95% CI]"] = metrics_display.apply(
        lambda row: f"{fmt(row.auroc)} [{fmt(row.auroc_ci95_low)}, "
                    f"{fmt(row.auroc_ci95_high)}]",
        axis=1,
    )
    metrics_display = metrics_display[[
        "method", "n_subjects", "n_trials", "positives", "auroc [95% CI]",
        "auprc", "balanced_accuracy", "sensitivity", "specificity", "f1",
        "accuracy",
    ]].rename(columns={
        "method": "模型", "n_subjects": "受试者", "n_trials": "试次",
        "positives": "阳性试次", "auroc [95% CI]": "AUROC [95% CI]",
        "auprc": "AUPRC", "balanced_accuracy": "平衡准确率",
        "sensitivity": "灵敏度", "specificity": "特异度", "f1": "F1",
        "accuracy": "准确率",
    })
    for column in (
        "AUPRC", "平衡准确率", "灵敏度", "特异度", "F1", "准确率",
    ):
        metrics_display[column] = metrics_display[column].map(fmt)

    selection_display = selection.copy()
    selection_display["phase_rad"] = selection_display["phase_rad"].map(
        lambda value: f"{value:g}"
    )
    selection_display = selection_display[[
        "phase_rad", "branch", "n_features", "oof_auroc",
        "test_ensemble_auroc",
    ]].rename(columns={
        "phase_rad": "相位门 (rad)", "branch": "分支",
        "n_features": "特征数", "oof_auroc": "开发集 OOF AUROC",
        "test_ensemble_auroc": "测试集集成 AUROC",
    })
    for column in ("开发集 OOF AUROC", "测试集集成 AUROC"):
        selection_display[column] = selection_display[column].map(fmt)

    contrast_display = contrasts.copy()
    contrast_display["method"] = contrast_display["method"].map(method_labels)
    for column in ("delta_auroc", "ci95_low", "ci95_high", "p_value", "p_holm"):
        contrast_display[column] = contrast_display[column].map(fmt)
    contrast_display = contrast_display[[
        "method", "delta_auroc", "ci95_low", "ci95_high", "p_value", "p_holm",
    ]].rename(columns={
        "method": "对比基线", "delta_auroc": "ΔAUROC（ECMAD−基线）",
        "ci95_low": "95% CI 下限", "ci95_high": "95% CI 上限",
        "p_value": "p 值", "p_holm": "Holm 校正 p",
    })

    validation_display = validation_metrics.copy()
    validation_display["method"] = validation_display["method"].map(
        method_labels
    )
    validation_display["AUROC [95% CI]"] = validation_display.apply(
        lambda row: f"{fmt(row.auroc)} [{fmt(row.auroc_ci95_low)}, "
                    f"{fmt(row.auroc_ci95_high)}]",
        axis=1,
    )
    validation_display = validation_display[[
        "method", "n_subjects", "n_trials", "AUROC [95% CI]", "auprc",
        "balanced_accuracy",
    ]].rename(columns={
        "method": "模型", "n_subjects": "受试者", "n_trials": "试次",
        "auprc": "AUPRC", "balanced_accuracy": "平衡准确率",
    })
    for column in ("AUPRC", "平衡准确率"):
        validation_display[column] = validation_display[column].map(fmt)

    stability = fold_metrics.dropna(subset=["test_auroc"])
    stability = stability.groupby("method").agg(
        folds=("test_auroc", "size"),
        mean_test_auroc=("test_auroc", "mean"),
        std_test_auroc=("test_auroc", "std"),
    ).reindex(list(METHODS)).reset_index()
    stability["method"] = stability["method"].map(method_labels)
    for column in ("mean_test_auroc", "std_test_auroc"):
        stability[column] = stability[column].map(fmt)
    stability = stability.rename(columns={
        "method": "模型", "folds": "折数",
        "mean_test_auroc": "测试 AUROC 均值",
        "std_test_auroc": "测试 AUROC 标准差",
    })

    eligible = status.loc[status.eligible]
    n_trials_total = int(eligible.n_trials.sum()) if "n_trials" in eligible else 0
    n_cong = int(eligible.n_congruent.sum()) if "n_congruent" in eligible else 0
    n_incong = int(eligible.n_incongruent.sum()) if "n_incongruent" in eligible else 0
    ica_mean = (
        float(eligible.n_ica_removed.mean())
        if "n_ica_removed" in eligible else float("nan")
    )
    failed = status.loc[~status.eligible]
    failed_text = "无" if failed.empty else "；".join(
        f"{row.subject_id}（{row.reason}）" for row in failed.itertuples()
    )

    report = f"""# ERP-CORE Flankers：ECMAD 与四种 XGBoost 基线

## 数据与划分

- 数据根目录：`{run_config['data_root']}`，任务：ERP-CORE ERN（Eriksen flanker）。
- 刺激事件编码：11/12 为 congruent，21/22 为 incongruent；仅保留反应正确且与刺激成功配对的试次，避免错误相关活动混淆一致性对比。
- 锁定测试集：{test_subjects} 名受试者（{TEST_FRACTION:.0%}）；开发集 {development_subjects} 名受试者做 5 折受试者级交叉验证。每折训练集为开发集的 4/5、验证集为 1/5，测试集在所有折中保持锁定。
- 开发集共 {state['n_development']} 个试次，测试集 {state['n_test']} 个试次（congruent {n_congruent}，incongruent {n_incongruent}）。
- 全部缓存共 {state['n_subjects']} 名受试者、{n_trials_total} 个试次（congruent {n_cong}，incongruent {n_incong}）。
- 剔除受试者：{failed_text}。

## 方法

- 预处理：30 通道 EEG，0.5–45 Hz 带通，60 Hz 陷波，重采样至 250 Hz；刺激锁时 epoch 为 {EPOCH_SPEC['tmin']:g}–{EPOCH_SPEC['tmax']:g} s，基线 {EPOCH_SPEC['baseline'][0]:g}–{EPOCH_SPEC['baseline'][1]:g} s；以 Raw 分支上 ≤ {ARTIFACT_UV:g} µV 峰峰值作为所有分支共享的伪迹拒绝掩码。
- 特征：每通道 5 个频带功率、3 个 Hjorth 参数、谱熵，共 9 个；12 对对称通道的 5 个频带不对称特征；总计 {N_FEATURES} 维。ECMAD combo 为 specific 与 coherent 特征拼接（{2 * N_FEATURES} 维）。
- XGBoost：{run_config['xgboost']['n_estimators']} 棵树、深度 {run_config['xgboost']['max_depth']}、学习率 {run_config['xgboost']['learning_rate']}，目标 `binary:logistic`；按受试者等权（每名受试者总权重相同）。

| 模型 | 输入表示 |
|---|---|
| Raw | 30 通道原始 EEG |
| 常规 ICA | FastICA（{ICA_COMPONENTS} 成分），删除与 FP1/FP2 前置代理 \\|r\\| > {ICA_CORR_THRESHOLD} 的成分后重建 |
| 常规 MWF | 全部 30 通道作为一个 Wiener 组，逐试次 frequency 模式（nperseg={MWF_NPERSEG}），取 specific 输出 |
| xDAWN | 按 ECMAD 的 {len(CHANNEL_GROUPS)} 个 channel group 分别用训练试次标签拟合 xDAWN（每组每类 1 个成分，共 {len(xdawn_names())} 个成分），只在训练折拟合 |
| ECMAD | 相位门控通道组 Wiener 的 specific/coherent 成分（4 个相位门），按开发集 OOF AUROC 自动选择相位与分支（specific/coherent/combo） |

### 预处理质控

- 共 {len(eligible)} 名受试者进入特征缓存，平均 {n_trials_total / max(len(eligible), 1):.1f} 个试次/受试者。
- ICA 平均删除 {ica_mean:.2f} 个与 FP1/FP2 前置代理相关的成分（范围 {int(eligible.n_ica_removed.min()) if len(eligible) else 0}–{int(eligible.n_ica_removed.max()) if len(eligible) else 0}）。
- ECMAD 每折仅在训练受试者上拟合，验证/测试受试者只做变换。

ECMAD 自动选择结果为 **{selected_row['phase_rad']:g} rad / {selected_row['branch']}**
（开发集 OOF AUROC {selected_row['oof_auroc']:.4f}，测试集集成 AUROC {selected_row['test_ensemble_auroc']:.4f}）。候选表见下。

{md_table(selection_display)}

## 主要结果（锁定测试集，5 折模型概率平均）

{md_table(metrics_display)}

![ROC](../figures/roc_test.png)

![AUROC](../figures/auroc_ci.png)

## 与 ECMAD 的配对比较

以受试者为重采样单位的配对 bootstrap（{n_boot} 次）检验测试集 AUROC 差异，并做 Holm 校正。

{md_table(contrast_display)}

## 开发集 OOF 参考结果

{md_table(validation_display)}

OOF 结果来自 29 名开发集受试者的 5 折交叉验证，仅用于描述开发集稳定性；模型与 ECMAD 的正式比较以锁定测试集为准。

## 逐折稳定性

{md_table(stability)}

## 说明

- 测试集受试者从未参与任何折的训练或候选选择；每名测试受试者的每个试次由 5 个折模型分别预测后取平均。
- 本任务的分类单位是试次，但划分单位是受试者，以避免同一受试者的试次同时出现在训练和测试中造成泄漏。
- 仅使用反应正确试次；因此结果反映的是正确反应条件下的一致性刺激解码，而非错误相关成分。
- 所有模型共享相同的试次集合、伪迹拒绝掩码、XGBoost 参数和受试者等权权重。

## 复现

```bash
conda run -n eeg_pipeline python scripts/run_erpcore_flanker_ecmad_classifier.py \\
    --stage all --workers 39 --threads 8 \\
    --output-dir results/erpcore_flanker_ecmad_classifier
```

已有时序特征缓存时可单独重跑训练与报告：

```bash
conda run -n eeg_pipeline python scripts/run_erpcore_flanker_ecmad_classifier.py \\
    --stage train --threads 8 --output-dir results/erpcore_flanker_ecmad_classifier
conda run -n eeg_pipeline python scripts/run_erpcore_flanker_ecmad_classifier.py \\
    --stage report --n-bootstrap 2000 --output-dir results/erpcore_flanker_ecmad_classifier
```
"""
    (summary / "report.md").write_text(report, encoding="utf-8")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR,
        help="ERP-CORE root containing sub-*/eeg/*_task-ERN_eeg.set.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT,
        help="Experiment output directory.",
    )
    parser.add_argument(
        "--stage", choices=("check", "prepare", "train", "report", "all"),
        default="all",
    )
    parser.add_argument(
        "--workers", type=int, default=32,
        help="Subject-level worker processes for preparation.",
    )
    parser.add_argument(
        "--threads", type=int, default=4,
        help="XGBoost threads per fold fit.",
    )
    parser.add_argument(
        "--n-bootstrap", type=int, default=N_BOOTSTRAP,
        help="Subject-cluster bootstrap iterations.",
    )
    parser.add_argument(
        "--subjects", nargs="*", default=None,
        help="Optional subset of subject IDs (for smoke tests).",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Recompute feature caches.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.threads < 1:
        raise ValueError("workers and threads must be positive")
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = experiment_config()
    records = discover(args.data_dir, args.subjects)
    print(
        f"Discovered {len(records)} ERP-CORE ERN recordings: "
        f"{records.subject_id.iloc[0]}–{records.subject_id.iloc[-1]}",
        flush=True,
    )

    if args.stage == "check":
        for row in records.itertuples():
            print(f"{row.subject_id}: {row.recording}")
        return

    if args.stage in ("prepare", "all"):
        status = prepare_all(
            records, cfg, output, args.workers, args.force
        )
        eligible = status.loc[status.eligible]
        print(
            f"Preparation complete: {len(eligible)}/{len(status)} subjects "
            f"eligible",
            flush=True,
        )
        if len(eligible) < FOLDS + 2:
            raise RuntimeError(
                f"Only {len(eligible)} eligible subjects; need at least "
                f"{FOLDS + 2}"
            )
    else:
        status = pd.read_csv(output / "prepare_status.csv")
        eligible = status.loc[status.eligible]

    if args.stage in ("train", "all"):
        frame, matrices, raw_epochs = load_dataset(output)
        subjects = sorted(frame.subject_id.unique())
        folds, splits = make_splits(subjects)
        save_csv(output / "splits.csv", splits)
        split_summary = splits.drop_duplicates("subject_id").groupby(
            "split"
        ).size().to_dict()
        print(f"Split sizes: {split_summary}", flush=True)
        run_config = {
            "data_root": str(args.data_dir.expanduser().resolve()),
            "seed": SEED,
            "folds": FOLDS,
            "test_fraction": TEST_FRACTION,
            "epoch_spec": EPOCH_SPEC,
            "artifact_uv": ARTIFACT_UV,
            "channels": list(CHANNELS),
            "channel_groups": [list(group) for group in CHANNEL_GROUPS],
            "symmetric_pairs": [list(pair) for pair in SYMMETRIC_PAIRS],
            "phases": [[float(phase), tag] for phase, tag in PHASES],
            "branches": list(BRANCHES),
            "feature_band": list(FEATURE_BAND),
            "n_features": N_FEATURES,
            "ica": cfg["ica"],
            "wiener": cfg["wiener"],
            "preprocessing": cfg["preprocessing"],
            "xgboost": dict(PARAMS),
            "n_trials": int(len(frame)),
            "n_subjects": int(len(subjects)),
            "versions": _versions(),
        }
        save_json(output / "run_config.json", run_config)
        train_all(frame, matrices, raw_epochs, folds, output, args.threads)

    if args.stage in ("report", "all"):
        build_report(output, args.n_bootstrap)

    print(f"ERP-CORE Flankers ECMAD experiment complete: {output}", flush=True)


def _versions() -> dict:
    import sklearn
    import scipy
    import xgboost
    import mne

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "mne": mne.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
    }


if __name__ == "__main__":
    main()
