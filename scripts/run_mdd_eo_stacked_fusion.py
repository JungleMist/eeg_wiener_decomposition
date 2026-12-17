#!/usr/bin/env python3
"""Leakage-safe stacked mid-level fusion for the MDD_EO resting-state cohort.

The experiment tests whether raw power features and ECMAD component
connectivity features carry complementary information:

main groups
-----------
1. fusion_specific   raw power + gate=1 specific connectivity (stacked)
2. fusion_coherent   raw power + gate=0.02 coherent connectivity (stacked)
3. raw_power         raw power only
4. specific_power    gate=1 specific power only
5. raw_conn          raw connectivity only
6. coherent_conn     gate=0.02 coherent connectivity only

supplementary diagnostics
-------------------------
- concat_*: early feature concatenation instead of stacking
- meta_only_*: second layer sees only the two base-model probabilities
- fusion_raw_raw: stacking machinery control using raw power + raw connectivity

Stacking protocol
-----------------
The literal "train base models on train, use the outer validation set as meta
features, then fit the meta-learner on that validation set" leaks the
validation set into the meta-learner and makes the validation threshold
optimistic.  This script therefore uses nested out-of-fold (OOF) stacking:

* outer split = the locked 10-fold development/holdout split from
  ``results/mdd_eo_cv/splits.csv``;
* inside each outer training split, participant-grouped stratified inner CV
  produces OOF base-model probabilities for every training recording;
* the meta-learner is fitted on those OOF meta features plus the original
  feature blocks of the outer training split;
* base models are then refitted on the full outer training split and applied to
  the outer validation and locked test recordings;
* the test set is never used for fitting, threshold selection, or any choice.

All outputs are written below the project's ``results/`` directory.  Input EDFs
and the pre-computed EO feature cache are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eeg_bg.config.settings import load_config
from eeg_bg.features.connectivity import (
    build_connectivity_names,
    connectivity_features_for_layout,
)
from eeg_bg.features.extraction import (
    build_feature_names,
    extract_epoch_features_for_layout,
)
from eeg_bg.ml.erp_eegnet import classification_metrics
from eeg_bg.ml.xgb_pipeline import find_optimal_threshold

# ---------------------------------------------------------------------------
# Layout and dataset constants
# ---------------------------------------------------------------------------
CHANNELS = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC3", "T7", "C3", "Cz",
    "CP3", "FC4", "T8", "C4", "CPz", "CP4", "P3", "P4", "Pz", "O1", "O2",
)
PAIRS = (
    ("Fp1", "Fp2"), ("F3", "F4"), ("F7", "F8"), ("FC3", "FC4"), ("C3", "C4"),
    ("T7", "T8"), ("CP3", "CP4"), ("P3", "P4"), ("O1", "O2"),
)
POWER_NAMES = build_feature_names(CHANNELS, PAIRS)
CONNECTIVITY_NAMES = build_connectivity_names(PAIRS)
POWER_SIZE = len(POWER_NAMES)          # 22 * 9 + 9 * 5 = 243
CONNECTIVITY_SIZE = len(CONNECTIVITY_NAMES)  # 9 * 5 * 2 = 90
TOTAL_SIZE = POWER_SIZE + CONNECTIVITY_SIZE  # 333

DURATION_SEC = 120
SOURCE_RATE = 250
MODEL_RATE = 125
SEED = 42
INNER_FOLDS = 5
BOOTSTRAP_REPS = 5000

# Source-cache key -> dataset storage key.  The storage key avoids a dot in
# NPZ keys for the g0.02 bank.
BANK_SOURCE_KEYS = {
    "raw": "raw",
    "g1_specific": "g1_specific",
    "g0.02_coherent": "g0.02_coherent",
}
BANK_STORAGE_KEYS = {
    "raw": "raw",
    "g1_specific": "g1_specific",
    "g0.02_coherent": "g002_coherent",
}
BANK_LABELS = {
    "raw": "Raw",
    "g1_specific": "gate=1 specific",
    "g0.02_coherent": "gate=0.02 coherent",
}

# Default XGBoost configuration: the same fixed, untuned defaults used by the
# existing MDD CV pipeline (``run_ds003478_nested_cv.train_xgb_fold``).  A fixed
# configuration is applied to every group so the comparison is fair; no
# hyperparameter is selected on the validation or test set.
XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.3,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "eval_metric": "logloss",
}

METRIC_KEYS = ("auroc", "auprc", "f1", "balanced_accuracy", "accuracy")
SCALAR_METRIC_KEYS = (
    "auroc", "auprc", "f1", "precision", "recall", "specificity",
    "balanced_accuracy", "accuracy", "threshold",
)


@dataclass(frozen=True)
class Group:
    """One model configuration in the comparison."""

    name: str
    kind: str  # single_power | single_conn | concat | fusion
    power_bank: str | None
    conn_bank: str | None
    include_original: bool
    family: str  # main | control | diagnostic
    description: str


MAIN_GROUPS = (
    Group(
        "fusion_specific", "fusion", "raw", "g1_specific", True, "main",
        "Raw power + gate=1 specific connectivity (stacked)",
    ),
    Group(
        "fusion_coherent", "fusion", "raw", "g0.02_coherent", True, "main",
        "Raw power + gate=0.02 coherent connectivity (stacked)",
    ),
    Group(
        "raw_power", "single_power", "raw", None, True, "control",
        "Raw power only",
    ),
    Group(
        "specific_power", "single_power", "g1_specific", None, True, "control",
        "gate=1 specific power only",
    ),
    Group(
        "raw_conn", "single_conn", None, "raw", True, "control",
        "Raw connectivity only",
    ),
    Group(
        "coherent_conn", "single_conn", None, "g0.02_coherent", True, "control",
        "gate=0.02 coherent connectivity only",
    ),
    Group(
        "raw_power_conn", "concat", "raw", "raw", True, "baseline",
        "Raw power + raw connectivity (early concat baseline)",
    ),
)

DIAGNOSTIC_GROUPS = (
    Group(
        "concat_specific", "concat", "raw", "g1_specific", True, "diagnostic",
        "Raw power + gate=1 specific connectivity (early concat)",
    ),
    Group(
        "concat_coherent", "concat", "raw", "g0.02_coherent", True, "diagnostic",
        "Raw power + gate=0.02 coherent connectivity (early concat)",
    ),
    Group(
        "meta_only_specific", "fusion", "raw", "g1_specific", False, "diagnostic",
        "Meta probabilities only for raw power + specific connectivity",
    ),
    Group(
        "meta_only_coherent", "fusion", "raw", "g0.02_coherent", False, "diagnostic",
        "Meta probabilities only for raw power + coherent connectivity",
    ),
    Group(
        "fusion_raw_raw", "fusion", "raw", "raw", True, "diagnostic",
        "Stacking control: raw power + raw connectivity",
    ),
)

ALL_GROUPS = MAIN_GROUPS + DIAGNOSTIC_GROUPS
GROUP_BY_NAME = {group.name: group for group in ALL_GROUPS}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def bh_adjust(pvalues) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values, order preserved."""
    pvalues = np.asarray(pvalues, dtype=float)
    n = len(pvalues)
    if n == 0:
        return pvalues
    order = np.argsort(pvalues)
    ranked = pvalues[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pvalues)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def md_table(frame: pd.DataFrame, columns, headers=None, floatfmt: str = ".3f") -> str:
    columns = list(columns)
    headers = list(headers or columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for _, row in frame.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                cells.append("NA" if not np.isfinite(value) else format(float(value), floatfmt))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Metadata and dataset preparation
# ---------------------------------------------------------------------------
def validate_metadata(recordings: pd.DataFrame, splits: pd.DataFrame) -> None:
    required_recordings = {"participant_id", "recording_id", "label"}
    if missing := required_recordings - set(recordings.columns):
        raise ValueError(f"recordings.csv lacks columns: {sorted(missing)}")
    required_splits = {"fold", "participant_id", "label", "split"}
    if missing := required_splits - set(splits.columns):
        raise ValueError(f"splits.csv lacks columns: {sorted(missing)}")
    if recordings.recording_id.duplicated().any():
        raise ValueError("recordings.csv contains duplicate recording IDs")

    labels = recordings.drop_duplicates("participant_id").set_index("participant_id").label
    if labels.index.duplicated().any():
        raise ValueError("A participant has conflicting labels in recordings.csv")
    if labels.nunique() != 2:
        raise ValueError("Both classes are required")

    split_labels = splits.drop_duplicates("participant_id").set_index("participant_id").label
    if split_labels.index.duplicated().any():
        raise ValueError("A participant has conflicting labels in splits.csv")
    if set(split_labels.index) != set(labels.index):
        missing = sorted(set(labels.index) - set(split_labels.index))
        extra = sorted(set(split_labels.index) - set(labels.index))
        raise ValueError(f"Split/recording participant mismatch: missing={missing[:5]}, extra={extra[:5]}")
    if not split_labels.sort_index().equals(labels.sort_index()):
        raise ValueError("Participant labels differ between recordings.csv and splits.csv")

    for fold, group in splits.groupby("fold", sort=True):
        counts = group.groupby("participant_id").size()
        if counts.max() > 1:
            raise ValueError(f"Fold {fold} lists a participant more than once")
        if set(group.participant_id) != set(labels.index):
            raise ValueError(f"Fold {fold} does not cover exactly the participant cohort")
        if set(group.split) != {"train", "validation", "test"}:
            raise ValueError(f"Fold {fold} has an unknown split role")
        roles = group.groupby("participant_id").split.nunique()
        if roles.max() > 1:
            raise ValueError(f"Fold {fold} reuses a participant across roles")
        for role in ("train", "validation", "test"):
            selected = group.loc[group.split.eq(role), "participant_id"]
            if selected.empty:
                raise ValueError(f"Fold {fold} has an empty {role} split")
            if selected.map(labels).nunique() != 2:
                raise ValueError(f"Fold {fold} lacks both classes in {role}")

    test_sets = [
        set(group.loc[group.split.eq("test"), "participant_id"])
        for _, group in splits.groupby("fold", sort=True)
    ]
    if any(test_set != test_sets[0] for test_set in test_sets):
        raise ValueError("The locked holdout differs across folds")


def build_folds(splits: pd.DataFrame) -> dict[int, dict[str, list[str]]]:
    folds: dict[int, dict[str, list[str]]] = {}
    for fold, group in splits.groupby("fold", sort=True):
        folds[int(fold)] = {
            role: sorted(group.loc[group.split.eq(role), "participant_id"].tolist())
            for role in ("train", "validation", "test")
        }
    return folds


def stack_blocks(recordings: pd.DataFrame, block_map: dict) -> tuple[dict, dict]:
    power = {bank: [] for bank in BANK_SOURCE_KEYS}
    connectivity = {bank: [] for bank in BANK_SOURCE_KEYS}
    for recording_id in recordings.recording_id:
        blocks = block_map[recording_id]
        for bank in BANK_SOURCE_KEYS:
            value_power, value_conn = blocks[bank]
            power[bank].append(np.asarray(value_power, dtype=np.float32))
            connectivity[bank].append(np.asarray(value_conn, dtype=np.float32))
    return (
        {bank: np.stack(values) for bank, values in power.items()},
        {bank: np.stack(values) for bank, values in connectivity.items()},
    )


def load_blocks_from_source(feature_dir: Path, recordings: pd.DataFrame):
    block_map = {}
    for index, record in enumerate(recordings.itertuples(), start=1):
        path = feature_dir / f"{record.recording_id}.npz"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing source feature cache: {path}. "
                "Run with --recompute-features to rebuild from EDFs."
            )
        blocks = {}
        with np.load(path) as data:
            for bank, source_key in BANK_SOURCE_KEYS.items():
                if source_key not in data.files:
                    raise ValueError(f"{path} lacks key {source_key}")
                values = np.asarray(data[source_key]).reshape(-1)
                if values.size != TOTAL_SIZE:
                    raise ValueError(
                        f"{path}:{source_key} has {values.size} values, expected {TOTAL_SIZE}"
                    )
                power = values[:POWER_SIZE].astype(np.float32)
                conn = values[POWER_SIZE:].astype(np.float32)
                if not np.isfinite(power).all() or not np.isfinite(conn).all():
                    raise ValueError(f"{path}:{source_key} contains non-finite values")
                blocks[bank] = (power, conn)
        block_map[record.recording_id] = blocks
        if index % 100 == 0 or index == len(recordings):
            print(f"Loaded source feature blocks {index}/{len(recordings)}", flush=True)
    return stack_blocks(recordings, block_map)


def _extract_record_blocks(job):
    """Worker: rebuild power/connectivity blocks for one recording from EDFs."""
    from run_mdd_ec_cv import open_edf

    recording_id, paths, cfg = job
    extracted = {}
    for bank, path in paths.items():
        raw, channels = open_edf(path, "raw" if bank == "raw" else bank)
        with raw:
            signal = raw.get_data(picks=channels, stop=DURATION_SEC * SOURCE_RATE) * 1e6
        signal = resample_poly(signal, MODEL_RATE, SOURCE_RATE, axis=-1).astype(np.float32)
        if signal.shape != (len(CHANNELS), DURATION_SEC * MODEL_RATE):
            raise ValueError(f"Unexpected resampled shape for {path}: {signal.shape}")
        power = extract_epoch_features_for_layout(
            signal, CHANNELS, MODEL_RATE, CHANNELS, PAIRS,
            nperseg=cfg["wiener"]["nperseg"],
            freq_band=tuple(cfg["wiener"]["freq_band"]),
        )
        conn = connectivity_features_for_layout(
            signal, CHANNELS, MODEL_RATE, CHANNELS, PAIRS,
            nperseg=cfg["ml"]["features"]["connectivity"]["nperseg"],
        )
        extracted[bank] = (
            np.asarray(power, dtype=np.float32),
            np.asarray(conn, dtype=np.float32),
        )
    return recording_id, extracted


def compute_blocks_from_edf(data_root: Path, recordings: pd.DataFrame, cfg, workers: int):
    from run_mdd_ec_cv import PROFILES, discover

    profile = PROFILES["eo"]
    _, sources = discover(data_root, profile, phases=("g0.02", "g1"))
    jobs = []
    for record in recordings.itertuples():
        if record.recording_id not in sources:
            raise ValueError(f"EDF discovery did not find {record.recording_id}")
        group = sources[record.recording_id]
        jobs.append((
            record.recording_id,
            {
                "raw": group["raw"],
                "g1_specific": group["g1_specific"],
                "g0.02_coherent": group["g0.02_coherent"],
            },
            cfg,
        ))
    block_map = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, (recording_id, blocks) in enumerate(
            pool.map(_extract_record_blocks, jobs), start=1
        ):
            block_map[recording_id] = blocks
            if index % 50 == 0 or index == len(jobs):
                print(f"Rebuilt feature blocks {index}/{len(jobs)}", flush=True)
    return stack_blocks(recordings, block_map)


def feature_settings(cfg) -> dict:
    return {
        "power_nperseg": int(cfg["wiener"]["nperseg"]),
        "power_freq_band": [float(x) for x in cfg["wiener"]["freq_band"]],
        "connectivity_nperseg": int(cfg["ml"]["features"]["connectivity"]["nperseg"]),
        "model_sfreq": MODEL_RATE,
        "duration_sec": DURATION_SEC,
        "channels": list(CHANNELS),
        "pairs": [list(pair) for pair in PAIRS],
        "power_size": POWER_SIZE,
        "connectivity_size": CONNECTIVITY_SIZE,
    }


def prepare(args) -> None:
    source = args.source_results
    output = args.output
    if source == output:
        raise ValueError("--source-results and --output must differ")
    output.mkdir(parents=True, exist_ok=True)
    recordings_path = source / "recordings.csv"
    splits_path = source / "splits.csv"
    if not recordings_path.is_file() or not splits_path.is_file():
        raise FileNotFoundError(
            f"Expected recordings.csv and splits.csv under {source}"
        )
    recordings = pd.read_csv(recordings_path)
    splits = pd.read_csv(splits_path)
    validate_metadata(recordings, splits)
    shutil.copy2(recordings_path, output / "recordings.csv")
    shutil.copy2(splits_path, output / "splits.csv")

    manifest = {
        "recordings_sha256": sha256_file(recordings_path),
        "splits_sha256": sha256_file(splits_path),
        "feature_settings": feature_settings(args.cfg),
        "source_results": str(source),
        "feature_source": "edf" if args.recompute_features else str(source / "features"),
        "recompute_features": bool(args.recompute_features),
    }
    dataset_path = output / "dataset.npz"
    manifest_path = output / "dataset_manifest.json"
    if not args.force and dataset_path.is_file() and manifest_path.is_file():
        existing = load_json(manifest_path)
        existing.pop("dataset_sha256", None)
        if existing == manifest:
            print("Dataset cache is current.", flush=True)
            return

    if args.recompute_features:
        power, conn = compute_blocks_from_edf(
            args.data_dir, recordings, args.cfg, args.workers
        )
    else:
        power, conn = load_blocks_from_source(source / "features", recordings)

    payload = {
        "recording_ids": recordings.recording_id.to_numpy(dtype=str),
        "participant_ids": recordings.participant_id.to_numpy(dtype=str),
        "labels": recordings.label.to_numpy(dtype=np.int64),
        "sessions": (
            recordings.session.to_numpy(dtype=str)
            if "session" in recordings.columns
            else np.array([""] * len(recordings), dtype=str)
        ),
    }
    for bank in BANK_SOURCE_KEYS:
        storage = BANK_STORAGE_KEYS[bank]
        payload[f"power_{storage}"] = power[bank]
        payload[f"conn_{storage}"] = conn[bank]
    np.savez(dataset_path, **payload)
    manifest["dataset_sha256"] = sha256_file(dataset_path)
    save_json(manifest_path, manifest)
    print(
        f"Prepared dataset: {len(recordings)} recordings, "
        f"power={POWER_SIZE}, connectivity={CONNECTIVITY_SIZE}",
        flush=True,
    )


def load_dataset(output: Path) -> dict:
    path = output / "dataset.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset cache: {path}. Run --stage prepare.")
    with np.load(path) as data:
        dataset = {
            "recording_ids": [str(value) for value in data["recording_ids"]],
            "participant_ids": np.asarray([str(value) for value in data["participant_ids"]]),
            "labels": np.asarray(data["labels"], dtype=np.int64),
            "sessions": [str(value) for value in data["sessions"]],
            "power": {},
            "conn": {},
        }
        for bank in BANK_SOURCE_KEYS:
            storage = BANK_STORAGE_KEYS[bank]
            dataset["power"][bank] = np.asarray(data[f"power_{storage}"], dtype=np.float64)
            dataset["conn"][bank] = np.asarray(data[f"conn_{storage}"], dtype=np.float64)
    expected = (len(dataset["recording_ids"]), POWER_SIZE)
    for bank in BANK_SOURCE_KEYS:
        if dataset["power"][bank].shape != expected:
            raise ValueError(f"Invalid power shape for bank {bank}")
        if dataset["conn"][bank].shape != (expected[0], CONNECTIVITY_SIZE):
            raise ValueError(f"Invalid connectivity shape for bank {bank}")
    if not np.isfinite(dataset["power"]["raw"]).all():
        raise ValueError("Non-finite dataset values")
    return dataset


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------
def make_model(seed: int, workers: int):
    from xgboost import XGBClassifier

    return XGBClassifier(
        **XGB_PARAMS,
        random_state=seed,
        n_jobs=workers,
        device="cpu",
    )


def predict_meta(model, scaler: StandardScaler, values: np.ndarray, mode: str) -> np.ndarray:
    scaled = scaler.transform(values)
    if mode == "proba":
        return model.predict_proba(scaled)[:, 1:2]
    if mode == "leaf":
        from xgboost import DMatrix

        leaves = model.get_booster().predict(DMatrix(scaled), pred_leaf=True)
        leaves = np.asarray(leaves)
        if leaves.ndim == 1:
            leaves = leaves[:, None]
        return leaves.astype(np.float64)
    raise ValueError(f"Unknown meta-feature mode: {mode}")


def fit_single(features, y, train_idx, val_idx, test_idx, seed, workers):
    scaler = StandardScaler().fit(features[train_idx])
    model = make_model(seed, workers)
    model.fit(scaler.transform(features[train_idx]), y[train_idx])
    val_proba = model.predict_proba(scaler.transform(features[val_idx]))[:, 1]
    test_proba = model.predict_proba(scaler.transform(features[test_idx]))[:, 1]
    return model, scaler, val_proba, test_proba


def fit_fusion(
    group: Group,
    power: dict,
    conn: dict,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    inner_folds,
    rows_for,
    seed: int,
    workers: int,
    meta_mode: str,
):
    n_meta = 1 if meta_mode == "proba" else int(XGB_PARAMS["n_estimators"])
    meta_train_parts, meta_val_parts, meta_test_parts = [], [], []
    base_models = {}
    for base_name, bank in (("power", group.power_bank), ("conn", group.conn_bank)):
        features = power[bank] if base_name == "power" else conn[bank]
        oof = np.full((len(y), n_meta), np.nan, dtype=np.float64)
        for inner_train, inner_val in inner_folds:
            inner_train_idx = rows_for(inner_train)
            inner_val_idx = rows_for(inner_val)
            scaler = StandardScaler().fit(features[inner_train_idx])
            model = make_model(seed, workers)
            model.fit(scaler.transform(features[inner_train_idx]), y[inner_train_idx])
            oof[inner_val_idx] = predict_meta(
                model, scaler, features[inner_val_idx], meta_mode
            )
        if np.isnan(oof[train_idx]).any():
            raise RuntimeError(
                f"Incomplete inner OOF predictions for {group.name}/{base_name}"
            )
        scaler = StandardScaler().fit(features[train_idx])
        model = make_model(seed, workers)
        model.fit(scaler.transform(features[train_idx]), y[train_idx])
        meta_train_parts.append(oof[train_idx])
        meta_val_parts.append(
            predict_meta(model, scaler, features[val_idx], meta_mode)
        )
        meta_test_parts.append(
            predict_meta(model, scaler, features[test_idx], meta_mode)
        )
        base_models[base_name] = (model, scaler)

    meta_train = np.concatenate(meta_train_parts, axis=1)
    meta_val = np.concatenate(meta_val_parts, axis=1)
    meta_test = np.concatenate(meta_test_parts, axis=1)

    if group.include_original:
        train_l2 = np.concatenate(
            [meta_train, power[group.power_bank][train_idx],
             conn[group.conn_bank][train_idx]], axis=1,
        )
        val_l2 = np.concatenate(
            [meta_val, power[group.power_bank][val_idx],
             conn[group.conn_bank][val_idx]], axis=1,
        )
        test_l2 = np.concatenate(
            [meta_test, power[group.power_bank][test_idx],
             conn[group.conn_bank][test_idx]], axis=1,
        )
    else:
        train_l2, val_l2, test_l2 = meta_train, meta_val, meta_test

    scaler = StandardScaler().fit(train_l2)
    model = make_model(seed, workers)
    model.fit(scaler.transform(train_l2), y[train_idx])
    val_proba = model.predict_proba(scaler.transform(val_l2))[:, 1]
    test_proba = model.predict_proba(scaler.transform(test_l2))[:, 1]
    return (
        base_models,
        (model, scaler),
        val_proba,
        test_proba,
        (meta_train, meta_val, meta_test),
    )


def train_group(
    group: Group,
    power: dict,
    conn: dict,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    inner_folds,
    rows_for,
    seed: int,
    workers: int,
    meta_mode: str,
):
    if group.kind == "single_power":
        model, scaler, val_proba, test_proba = fit_single(
            power[group.power_bank], y, train_idx, val_idx, test_idx, seed, workers
        )
        return {"model": (model, scaler)}, val_proba, test_proba, None
    if group.kind == "single_conn":
        model, scaler, val_proba, test_proba = fit_single(
            conn[group.conn_bank], y, train_idx, val_idx, test_idx, seed, workers
        )
        return {"model": (model, scaler)}, val_proba, test_proba, None
    if group.kind == "concat":
        features = np.concatenate(
            [power[group.power_bank], conn[group.conn_bank]], axis=1
        )
        model, scaler, val_proba, test_proba = fit_single(
            features, y, train_idx, val_idx, test_idx, seed, workers
        )
        return {"model": (model, scaler)}, val_proba, test_proba, None
    if group.kind == "fusion":
        base_models, meta_model, val_proba, test_proba, meta = fit_fusion(
            group, power, conn, y, train_idx, val_idx, test_idx,
            inner_folds, rows_for, seed, workers, meta_mode,
        )
        artifacts = {f"base_{name}": value for name, value in base_models.items()}
        artifacts["meta"] = meta_model
        return artifacts, val_proba, test_proba, meta
    raise ValueError(f"Unknown group kind: {group.kind}")


def save_artifacts(directory: Path, artifacts: dict, meta=None) -> None:
    import joblib

    directory.mkdir(parents=True, exist_ok=True)
    for name, (model, scaler) in artifacts.items():
        model.save_model(str(directory / f"{name}.ubj"))
        joblib.dump(scaler, directory / f"{name}_scaler.joblib")
    if meta is not None:
        np.savez(
            directory / "meta_features.npz",
            train_oof=meta[0],
            validation=meta[1],
            test=meta[2],
        )


def save_predictions(
    path: Path,
    dataset: dict,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    val_proba: np.ndarray,
    test_proba: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    recording_ids = np.asarray(dataset["recording_ids"])
    for split, indices, proba in (
        ("validation", val_idx, val_proba),
        ("test", test_idx, test_proba),
    ):
        frames.append(pd.DataFrame({
            "split": split,
            "recording_id": recording_ids[indices],
            "participant_id": dataset["participant_ids"][indices],
            "true_label": dataset["labels"][indices],
            "pred_proba": proba,
        }))
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)


def build_inner_folds(
    train_participants: list[str],
    participant_labels: dict[str, int],
    n_splits: int,
    seed: int,
):
    frame = pd.DataFrame({
        "participant_id": train_participants,
        "label": [participant_labels[participant] for participant in train_participants],
    })
    if frame.label.nunique() != 2:
        raise ValueError("Inner CV requires both classes")
    if frame.label.value_counts().min() < n_splits:
        raise ValueError(
            f"Need at least {n_splits} participants per class for inner CV; "
            f"got {frame.label.value_counts().to_dict()}"
        )
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [
        (
            frame.participant_id.iloc[train].tolist(),
            frame.participant_id.iloc[validation].tolist(),
        )
        for train, validation in splitter.split(frame, frame.label)
    ]


# ---------------------------------------------------------------------------
# Training driver
# ---------------------------------------------------------------------------
def group_signature(
    group: Group,
    fold: int,
    meta_mode: str,
    seed: int,
    inner_folds: int,
    dataset_sha: str,
    splits_sha: str,
) -> dict:
    return {
        "group": asdict(group),
        "fold": int(fold),
        "meta_features": meta_mode,
        "seed": int(seed),
        "inner_folds": int(inner_folds),
        "xgb_params": XGB_PARAMS,
        "dataset_sha256": dataset_sha,
        "splits_sha256": splits_sha,
        "power_size": POWER_SIZE,
        "connectivity_size": CONNECTIVITY_SIZE,
    }


def is_complete(directory: Path, signature: dict) -> bool:
    marker = directory / "complete.json"
    if not marker.is_file():
        return False
    try:
        return load_json(marker) == signature
    except (OSError, ValueError):
        return False


def write_identity(output: Path, identity: dict, force: bool) -> None:
    path = output / "run_config.json"
    if path.is_file() and load_json(path) != identity:
        if not force:
            raise ValueError(
                "Run configuration changed. Use a new --output directory or pass --force."
            )
        path.unlink()
    save_json(path, identity)


def train(args, dataset: dict, folds: dict) -> None:
    from importlib.metadata import version

    output = args.output
    if args.force:
        for name in ("models", "predictions", "summary"):
            shutil.rmtree(output / name, ignore_errors=True)
    groups = MAIN_GROUPS if args.no_diagnostics else ALL_GROUPS
    dataset_sha = sha256_file(output / "dataset.npz")
    splits_sha = sha256_file(output / "splits.csv")
    identity = {
        "version": 1,
        "dataset_sha256": dataset_sha,
        "splits_sha256": splits_sha,
        "feature_settings": feature_settings(args.cfg),
        "groups": [asdict(group) for group in groups],
        "xgb_params": XGB_PARAMS,
        "meta_features": args.meta_features,
        "seed": int(args.seed),
        "inner_folds": int(args.inner_folds),
        "labels": {"Control": 0, "MDD": 1},
        "versions": {
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scikit-learn": version("scikit-learn"),
            "xgboost": version("xgboost"),
        },
        "code_sha256": sha256_file(Path(__file__).resolve()),
    }
    write_identity(output, identity, args.force)

    participant_rows = {
        participant: np.flatnonzero(dataset["participant_ids"] == participant)
        for participant in np.unique(dataset["participant_ids"])
    }

    def rows_for(participants: list[str]) -> np.ndarray:
        if not participants:
            return np.array([], dtype=int)
        return np.sort(np.concatenate([participant_rows[p] for p in participants]))

    labels_by_participant: dict[str, int] = {}
    for participant, label in zip(dataset["participant_ids"], dataset["labels"]):
        label = int(label)
        if participant in labels_by_participant and labels_by_participant[participant] != label:
            raise ValueError(f"Conflicting labels for {participant}")
        labels_by_participant[participant] = label

    for fold, split in sorted(folds.items()):
        if args.fold is not None and fold != args.fold:
            continue
        train_idx = rows_for(split["train"])
        val_idx = rows_for(split["validation"])
        test_idx = rows_for(split["test"])
        inner_folds = build_inner_folds(
            split["train"], labels_by_participant, args.inner_folds,
            args.seed + 1000 + fold,
        )
        for group in groups:
            directory = output / "models" / f"fold_{fold:02d}" / group.name
            prediction_path = (
                output / "predictions" / f"fold_{fold:02d}" / f"{group.name}.csv"
            )
            signature = group_signature(
                group, fold, args.meta_features, args.seed, args.inner_folds,
                dataset_sha, splits_sha,
            )
            if (
                not args.force
                and is_complete(directory, signature)
                and prediction_path.is_file()
            ):
                print(f"skip fold {fold:02d} {group.name}", flush=True)
                continue
            print(f"train fold {fold:02d} {group.name}", flush=True)
            artifacts, val_proba, test_proba, meta = train_group(
                group,
                dataset["power"],
                dataset["conn"],
                dataset["labels"],
                train_idx,
                val_idx,
                test_idx,
                inner_folds,
                rows_for,
                args.seed,
                args.workers,
                args.meta_features,
            )
            save_artifacts(directory, artifacts, meta)
            save_predictions(
                prediction_path, dataset, val_idx, test_idx, val_proba, test_proba
            )
            save_json(directory / "complete.json", signature)


# ---------------------------------------------------------------------------
# Summary and statistics
# ---------------------------------------------------------------------------
def load_predictions(output: Path, folds: dict, groups) -> pd.DataFrame:
    frames = []
    for fold in sorted(folds):
        for group in groups:
            path = output / "predictions" / f"fold_{fold:02d}" / f"{group.name}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing predictions: {path}")
            frame = pd.read_csv(path)
            frame["fold"] = fold
            frame["group"] = group.name
            frames.append(frame)
    predictions = pd.concat(frames, ignore_index=True)
    if not predictions.pred_proba.between(0.0, 1.0).all():
        raise ValueError("Predictions outside [0, 1]")
    return predictions


def participant_frame(predictions: pd.DataFrame) -> pd.DataFrame:
    return predictions.groupby("participant_id", as_index=False).agg(
        true_label=("true_label", "first"),
        pred_proba=("pred_proba", "mean"),
        n_recordings=("recording_id", "size"),
    )


def build_participant_tables(predictions: pd.DataFrame, groups):
    frames = []
    for (group, fold, split), part in predictions.groupby(
        ["group", "fold", "split"], sort=True
    ):
        aggregated = participant_frame(part)
        aggregated["group"] = group
        aggregated["fold"] = fold
        aggregated["split"] = split
        frames.append(aggregated)
    table = pd.concat(frames, ignore_index=True)

    validation = table[table.split.eq("validation")].copy()
    counts = validation.groupby(["group", "participant_id"]).size()
    if counts.max() > 1:
        raise ValueError("A participant appears in more than one validation fold")

    test_folds = table[table.split.eq("test")].copy()
    test = test_folds.groupby(["group", "participant_id"], as_index=False).agg(
        true_label=("true_label", "first"),
        pred_proba=("pred_proba", "mean"),
        n_folds=("fold", "nunique"),
        n_recordings=("n_recordings", "first"),
    )
    expected_folds = test_folds.fold.nunique()
    if not test.n_folds.eq(expected_folds).all():
        raise ValueError("Some test participants are missing a fold prediction")
    return table, validation, test


def metric_values(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    prediction = (proba >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y, proba)),
        "auprc": float(average_precision_score(y, proba)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "accuracy": float(accuracy_score(y, prediction)),
    }


def stratified_bootstrap_indices(y: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    indices = []
    for _ in range(n_boot):
        indices.append(np.concatenate([
            rng.choice(positive, positive.size, replace=True),
            rng.choice(negative, negative.size, replace=True),
        ]))
    return indices


def bootstrap_samples(y, proba, thresholds, groups, n_boot, seed):
    indices = stratified_bootstrap_indices(y, n_boot, seed)
    samples = {
        group: {metric: np.empty(n_boot) for metric in METRIC_KEYS}
        for group in groups
    }
    for group in groups:
        threshold = thresholds[group]
        for rep, index in enumerate(indices):
            values = metric_values(y[index], proba[group][index], threshold)
            for metric in METRIC_KEYS:
                samples[group][metric][rep] = values[metric]
    return samples


def align_split(frame: pd.DataFrame, groups):
    common = set(frame.loc[frame.group.eq(groups[0]), "participant_id"])
    for group in groups[1:]:
        common &= set(frame.loc[frame.group.eq(group), "participant_id"])
    participants = sorted(common)
    reference = (
        frame.loc[frame.group.eq(groups[0])]
        .set_index("participant_id")
        .loc[participants]
    )
    y = reference.true_label.to_numpy(dtype=int)
    proba = {}
    for group in groups:
        selected = (
            frame.loc[frame.group.eq(group)]
            .set_index("participant_id")
            .loc[participants]
        )
        if not np.array_equal(selected.true_label.to_numpy(dtype=int), y):
            raise ValueError(f"Participant labels differ for group {group}")
        proba[group] = selected.pred_proba.to_numpy(dtype=float)
    return participants, y, proba


def bootstrap_group_table(y, proba, thresholds, groups, n_boot, seed, split):
    samples = bootstrap_samples(y, proba, thresholds, groups, n_boot, seed)
    rows = []
    for group in groups:
        point = metric_values(y, proba[group], thresholds[group])
        for metric in METRIC_KEYS:
            values = samples[group][metric]
            rows.append({
                "split": split,
                "group": group,
                "metric": metric,
                "value": point[metric],
                "ci_lo": float(np.percentile(values, 2.5)),
                "ci_hi": float(np.percentile(values, 97.5)),
            })
    return pd.DataFrame(rows), samples


def bootstrap_pvalue(samples: np.ndarray) -> float:
    finite = samples[np.isfinite(samples)]
    if not finite.size:
        return float("nan")
    value = 2.0 * min((finite <= 0).mean(), (finite >= 0).mean())
    return float(max(1.0 / (len(finite) + 1), min(1.0, value)))


CONTRASTS = (
    # name, group_a, group_b, family, rationale
    ("treat_specific_vs_raw_power", "fusion_specific", "raw_power", "primary",
     "Does adding gate=1 specific connectivity improve over raw power?"),
    ("treat_specific_vs_raw_conn", "fusion_specific", "raw_conn", "primary",
     "Does adding raw power improve over raw connectivity?"),
    ("treat_specific_vs_specific_power", "fusion_specific", "specific_power", "primary",
     "Is fusion better than power features from the specific branch?"),
    ("treat_coherent_vs_raw_power", "fusion_coherent", "raw_power", "primary",
     "Does adding gate=0.02 coherent connectivity improve over raw power?"),
    ("treat_coherent_vs_raw_conn", "fusion_coherent", "raw_conn", "primary",
     "Does adding raw power improve over raw connectivity?"),
    ("treat_coherent_vs_coherent_conn", "fusion_coherent", "coherent_conn", "primary",
     "Is fusion better than coherent-branch connectivity alone?"),
    ("treat_specific_vs_coherent", "fusion_specific", "fusion_coherent", "primary",
     "Which component connectivity branch complements raw power better?"),
    ("specific_power_vs_raw_power", "specific_power", "raw_power", "hypothesis",
     "Power cost of the specific preprocessing branch"),
    ("coherent_conn_vs_raw_conn", "coherent_conn", "raw_conn", "hypothesis",
     "Connectivity gain of the coherent preprocessing branch"),
    ("raw_power_conn_vs_raw_power", "raw_power_conn", "raw_power", "baseline",
     "Does raw connectivity add to raw power?"),
    ("raw_power_conn_vs_raw_conn", "raw_power_conn", "raw_conn", "baseline",
     "Does raw power add to raw connectivity?"),
    ("coherent_conn_vs_raw_power_conn", "coherent_conn", "raw_power_conn", "baseline",
     "Does coherent connectivity alone beat the raw combined baseline?"),
    ("concat_coherent_vs_raw_power_conn", "concat_coherent", "raw_power_conn", "baseline",
     "Does raw power + coherent connectivity early concat beat the raw combined baseline?"),
    ("treat_specific_vs_raw_power_conn", "fusion_specific", "raw_power_conn", "primary",
     "Does specific-branch fusion beat the raw combined baseline?"),
    ("treat_coherent_vs_raw_power_conn", "fusion_coherent", "raw_power_conn", "primary",
     "Does coherent-branch fusion beat the raw combined baseline?"),
    ("raw_power_conn_vs_fusion_raw_raw", "raw_power_conn", "fusion_raw_raw", "diagnostic",
     "Does early concatenation beat stacking when both use raw features?"),
    ("treat_specific_vs_concat_specific", "fusion_specific", "concat_specific", "diagnostic",
     "Does stacking beat early concatenation for the specific branch?"),
    ("treat_coherent_vs_concat_coherent", "fusion_coherent", "concat_coherent", "diagnostic",
     "Does stacking beat early concatenation for the coherent branch?"),
    ("treat_specific_vs_raw_raw_stacking", "fusion_specific", "fusion_raw_raw", "diagnostic",
     "Does processed connectivity beat raw connectivity inside the same stack?"),
    ("treat_coherent_vs_raw_raw_stacking", "fusion_coherent", "fusion_raw_raw", "diagnostic",
     "Does processed connectivity beat raw connectivity inside the same stack?"),
    ("treat_specific_vs_meta_only", "fusion_specific", "meta_only_specific", "diagnostic",
     "Do original features add value beyond the two meta probabilities?"),
    ("treat_coherent_vs_meta_only", "fusion_coherent", "meta_only_coherent", "diagnostic",
     "Do original features add value beyond the two meta probabilities?"),
)


def contrast_table(y, proba, thresholds, samples, groups, split) -> pd.DataFrame:
    rows = []
    for name, group_a, group_b, family, rationale in CONTRASTS:
        if group_a not in groups or group_b not in groups:
            continue
        point_a = metric_values(y, proba[group_a], thresholds[group_a])
        point_b = metric_values(y, proba[group_b], thresholds[group_b])
        for metric in METRIC_KEYS:
            delta = point_a[metric] - point_b[metric]
            delta_samples = samples[group_a][metric] - samples[group_b][metric]
            rows.append({
                "split": split,
                "contrast": name,
                "group_a": group_a,
                "group_b": group_b,
                "family": family,
                "rationale": rationale,
                "metric": metric,
                "delta": delta,
                "ci_lo": float(np.percentile(delta_samples, 2.5)),
                "ci_hi": float(np.percentile(delta_samples, 97.5)),
                "p_boot": bootstrap_pvalue(delta_samples),
            })
    table = pd.DataFrame(rows)
    table["p_bh"] = np.nan
    for (_, _), group in table.groupby(["split", "metric"], sort=False):
        table.loc[group.index, "p_bh"] = bh_adjust(group.p_boot.to_numpy())
    table["p_bh_family"] = np.nan
    for (_, _, _), group in table.groupby(["split", "metric", "family"], sort=False):
        table.loc[group.index, "p_bh_family"] = bh_adjust(group.p_boot.to_numpy())
    return table


def fold_contrast_table(fold_metrics: pd.DataFrame, groups) -> pd.DataFrame:
    rows = []
    for split in ("validation", "test"):
        table = fold_metrics[fold_metrics.split.eq(split)]
        pivot = table.pivot(index="fold", columns="group", values="auroc")
        for name, group_a, group_b, family, _ in CONTRASTS:
            if group_a not in groups or group_b not in groups:
                continue
            if group_a not in pivot.columns or group_b not in pivot.columns:
                continue
            difference = (pivot[group_a] - pivot[group_b]).dropna()
            if difference.empty:
                continue
            if np.allclose(difference.to_numpy(), 0.0):
                pvalue = 1.0
            else:
                try:
                    pvalue = float(
                        wilcoxon(pivot.loc[difference.index, group_a],
                                 pivot.loc[difference.index, group_b],
                                 alternative="two-sided").pvalue
                    )
                except ValueError:
                    pvalue = float("nan")
            rows.append({
                "split": split,
                "contrast": name,
                "group_a": group_a,
                "group_b": group_b,
                "family": family,
                "mean_delta_auroc": float(difference.mean()),
                "sd_delta_auroc": float(difference.std(ddof=1)) if len(difference) > 1 else float("nan"),
                "wins_a": int((difference > 0).sum()),
                "n_folds": int(len(difference)),
                "wilcoxon_p": pvalue,
            })
    table = pd.DataFrame(rows)
    table["wilcoxon_p_bh"] = np.nan
    for _, group in table.groupby("split", sort=False):
        table.loc[group.index, "wilcoxon_p_bh"] = bh_adjust(group.wilcoxon_p.to_numpy())
    return table


def summarize(args, dataset: dict, folds: dict) -> None:
    output = args.output
    groups = MAIN_GROUPS if args.no_diagnostics else ALL_GROUPS
    group_names = [group.name for group in groups]
    predictions = load_predictions(output, folds, groups)
    recording_counts = {
        participant: int(np.count_nonzero(dataset["participant_ids"] == participant))
        for participant in np.unique(dataset["participant_ids"])
    }
    counts = predictions.groupby(["fold", "group", "split"]).size()
    for (fold, group, split), count in counts.items():
        expected = sum(recording_counts[p] for p in folds[fold][split])
        if count != expected:
            raise ValueError(
                f"Unexpected prediction count for fold {fold}/{group}/{split}: "
                f"{count} != {expected}"
            )

    table, validation, test = build_participant_tables(predictions, group_names)
    summary_path = output / "summary"
    summary_path.mkdir(parents=True, exist_ok=True)
    table.to_csv(summary_path / "participant_predictions.csv", index=False)

    thresholds = {}
    summary_rows = []
    fold_rows = []
    for group in group_names:
        validation_group = validation[validation.group.eq(group)].sort_values("participant_id")
        test_group = test[test.group.eq(group)].sort_values("participant_id")
        threshold = find_optimal_threshold(validation_group)
        thresholds[group] = threshold
        validation_metrics = classification_metrics(
            validation_group.true_label.to_numpy(),
            validation_group.pred_proba.to_numpy(),
            threshold,
        )
        test_metrics = classification_metrics(
            test_group.true_label.to_numpy(),
            test_group.pred_proba.to_numpy(),
            threshold,
        )
        spec = GROUP_BY_NAME[group]
        row = {
            "group": group,
            "family": spec.family,
            "description": spec.description,
            "n_validation": len(validation_group),
            "n_test": len(test_group),
            "threshold": threshold,
        }
        for metric in SCALAR_METRIC_KEYS:
            row[f"val_{metric}"] = validation_metrics[metric]
            row[f"test_{metric}"] = test_metrics[metric]
        summary_rows.append(row)

        for fold in sorted(folds):
            for split in ("validation", "test"):
                selected = table[
                    table.group.eq(group)
                    & table.fold.eq(fold)
                    & table.split.eq(split)
                ]
                metrics = classification_metrics(
                    selected.true_label.to_numpy(),
                    selected.pred_proba.to_numpy(),
                    threshold,
                )
                fold_rows.append({
                    "group": group,
                    "fold": fold,
                    "split": split,
                    **{metric: metrics[metric] for metric in SCALAR_METRIC_KEYS},
                })

    summary = pd.DataFrame(summary_rows)
    fold_metrics = pd.DataFrame(fold_rows)

    # Bootstrap uncertainty for every group on both splits.
    validation_participants, y_val, proba_val = align_split(validation, group_names)
    test_participants, y_test, proba_test = align_split(test, group_names)
    val_group_table, val_samples = bootstrap_group_table(
        y_val, proba_val, thresholds, group_names, args.bootstrap,
        args.seed + 2000, "validation",
    )
    test_group_table, test_samples = bootstrap_group_table(
        y_test, proba_test, thresholds, group_names, args.bootstrap,
        args.seed + 3000, "test",
    )
    for split, group_table in (("val", val_group_table), ("test", test_group_table)):
        pivot = group_table[group_table.metric.eq("auroc")].set_index("group")
        summary[f"{split}_auroc_ci_lo"] = summary.group.map(pivot.ci_lo)
        summary[f"{split}_auroc_ci_hi"] = summary.group.map(pivot.ci_hi)

    contrast_frames = [
        contrast_table(
            y_val, proba_val, thresholds, val_samples, group_names, "validation"
        ),
        contrast_table(
            y_test, proba_test, thresholds, test_samples, group_names, "test"
        ),
    ]
    contrasts = pd.concat(contrast_frames, ignore_index=True)
    fold_contrasts = fold_contrast_table(fold_metrics, group_names)

    summary.to_csv(summary_path / "group_summary.csv", index=False)
    fold_metrics.to_csv(summary_path / "fold_metrics.csv", index=False)
    val_group_table.to_csv(summary_path / "bootstrap_group_validation.csv", index=False)
    test_group_table.to_csv(summary_path / "bootstrap_group_test.csv", index=False)
    contrasts.to_csv(summary_path / "contrast_bootstrap.csv", index=False)
    fold_contrasts.to_csv(summary_path / "contrast_fold_wilcoxon.csv", index=False)

    plot_main_auroc(summary, summary_path / "fig_main_holdout_auroc.png")
    plot_delta_forest(contrasts, summary_path / "fig_delta_forest.png")
    plot_fold_heatmap(
        fold_metrics,
        [group.name for group in groups if group.family in ("main", "control", "baseline")],
        summary_path / "fig_fold_test_auroc.png",
    )
    plot_validation_test(summary, summary_path / "fig_validation_vs_test.png")
    write_report(
        output, summary, contrasts, fold_metrics, fold_contrasts, args
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_main_auroc(summary: pd.DataFrame, path: Path) -> None:
    main = summary[summary.family.isin(["main", "control", "baseline"])].copy()
    if main.empty:
        return
    main = main.sort_values("test_auroc")
    colors = [
        "#d95f02" if group.startswith("fusion")
        else "#4d4d4d" if group == "raw_power_conn"
        else "#1b9e77"
        for group in main.group
    ]
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    lower = main.test_auroc - main.test_auroc_ci_lo
    upper = main.test_auroc_ci_hi - main.test_auroc
    ax.barh(
        main.group, main.test_auroc, xerr=[lower, upper],
        color=colors, edgecolor="black", linewidth=0.6, capsize=3,
    )
    for y, (value, low, high) in enumerate(
        zip(main.test_auroc, main.test_auroc_ci_lo, main.test_auroc_ci_hi)
    ):
        ax.text(high + 0.005, y, f"{value:.3f}", va="center", fontsize=9)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Locked-holdout AUROC (participant level, mean across folds)")
    ax.set_title("MDD_EO: stacked fusion vs controls and raw baseline")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_delta_forest(contrasts: pd.DataFrame, path: Path) -> None:
    table = contrasts[
        contrasts.split.eq("test") & contrasts.metric.eq("auroc")
    ].copy()
    if table.empty:
        return
    table = table.sort_values("delta")
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(table) + 2.0))
    y = np.arange(len(table))
    lower = table.delta - table.ci_lo
    upper = table.ci_hi - table.delta
    colors = [
        "#d95f02" if family == "primary" else
        "#7570b3" if family == "hypothesis" else "#999999"
        for family in table.family
    ]
    for row, (delta, low, high, color) in enumerate(
        zip(table.delta, lower, upper, colors)
    ):
        ax.errorbar(
            delta, y[row], xerr=[[low], [high]], fmt="o",
            color="black", ecolor=color, elinewidth=2.0, capsize=3,
        )
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(table.contrast, fontsize=8)
    ax.set_xlabel("Delta AUROC (group A - group B), test split")
    ax.set_title("Paired bootstrap contrasts (95% CI)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_fold_heatmap(fold_metrics: pd.DataFrame, groups, path: Path) -> None:
    table = fold_metrics[fold_metrics.split.eq("test")]
    if table.empty:
        return
    main_names = [name for name in groups if name in set(table.group)]
    if not main_names:
        return
    pivot = table[table.group.isin(main_names)].pivot(
        index="group", columns="fold", values="auroc"
    )
    pivot = pivot.reindex(main_names)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    image = ax.imshow(pivot.to_numpy(), cmap="viridis", vmin=0.5, vmax=1.0, aspect="auto")
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = pivot.iat[row, column]
            ax.text(column, row, f"{value:.3f}", ha="center", va="center",
                    color="white" if value < 0.8 else "black", fontsize=7)
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels([f"fold {fold}" for fold in pivot.columns], rotation=45, ha="right")
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_title("Per-fold locked-holdout AUROC")
    fig.colorbar(image, ax=ax, label="AUROC")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_validation_test(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    cmap = plt.get_cmap("tab20")
    for index, (_, row) in enumerate(summary.iterrows()):
        ax.scatter(
            row.val_auroc, row.test_auroc, color=cmap(index % 20), s=45,
            edgecolor="black", linewidth=0.35, label=row.group,
        )
    ax.plot([0.5, 1.0], [0.5, 1.0], color="black", linestyle=":", linewidth=1)
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("OOF validation AUROC")
    ax.set_ylabel("Locked-holdout AUROC")
    ax.set_title("Validation vs holdout")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6, ncol=2, loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _contrast_row(contrasts: pd.DataFrame, name: str, split: str, metric: str = "auroc"):
    selected = contrasts[
        contrasts.contrast.eq(name)
        & contrasts.split.eq(split)
        & contrasts.metric.eq(metric)
    ]
    return None if selected.empty else selected.iloc[0]


def _describe_delta(row) -> str:
    if row is None:
        return "未计算"
    if abs(row.delta) < 0.001:
        direction = "基本相同"
    else:
        direction = "更高" if row.delta > 0 else "更低"
    if row.ci_lo > 0:
        evidence = "95% CI 不包含 0"
    elif row.ci_hi < 0:
        evidence = "95% CI 不包含 0"
    else:
        evidence = "95% CI 包含 0"
    return (
        f"ΔAUROC={row.delta:+.3f}（95% CI {row.ci_lo:+.3f} 至 "
        f"{row.ci_hi:+.3f}；BH p={row.p_bh:.3f}；{evidence}），组 A {direction}"
    )


def write_report(output, summary, contrasts, fold_metrics, fold_contrasts, args) -> None:
    summary_dir = output / "summary"
    main = summary[summary.family.isin(["main", "control", "baseline"])].copy()
    main = main.sort_values("test_auroc", ascending=False)
    main_table = md_table(
        main,
        ["group", "family", "val_auroc", "test_auroc", "test_auroc_ci_lo",
         "test_auroc_ci_hi", "test_auprc", "test_f1", "test_balanced_accuracy",
         "test_accuracy", "threshold"],
        ["Group", "Family", "Val AUROC", "Test AUROC", "CI low", "CI high",
         "Test AUPRC", "Test F1", "Test BA", "Test Acc", "Threshold"],
    )

    test_auroc = contrasts[
        contrasts.split.eq("test") & contrasts.metric.eq("auroc")
    ].copy()
    primary = test_auroc[test_auroc.family.isin(["primary", "hypothesis"])]
    primary_table = md_table(
        primary.sort_values("p_bh"),
        ["contrast", "delta", "ci_lo", "ci_hi", "p_boot", "p_bh", "family"],
        ["Contrast", "ΔAUROC", "CI low", "CI high", "p (boot)", "p (BH)", "Family"],
    )
    baseline = test_auroc[
        test_auroc.family.eq("baseline")
        | test_auroc.contrast.eq("raw_power_conn_vs_fusion_raw_raw")
    ]
    baseline_table = md_table(
        baseline.sort_values("p_bh"),
        ["contrast", "delta", "ci_lo", "ci_hi", "p_boot", "p_bh", "family"],
        ["Contrast", "ΔAUROC", "CI low", "CI high", "p (boot)", "p (BH)", "Family"],
    )
    diagnostic = test_auroc[test_auroc.family.eq("diagnostic")]
    diagnostic_table = md_table(
        diagnostic[diagnostic.contrast.ne("raw_power_conn_vs_fusion_raw_raw")].sort_values("p_bh"),
        ["contrast", "delta", "ci_lo", "ci_hi", "p_boot", "p_bh"],
        ["Contrast", "ΔAUROC", "CI low", "CI high", "p (boot)", "p (BH)"],
    )

    fold_main = fold_metrics[
        fold_metrics.split.eq("test")
        & fold_metrics.group.isin(main.group.tolist())
    ]
    fold_summary = (
        fold_main.groupby("group", as_index=False)
        .agg(mean_fold_auroc=("auroc", "mean"),
             sd_fold_auroc=("auroc", "std"),
             min_fold_auroc=("auroc", "min"),
             max_fold_auroc=("auroc", "max"))
        .sort_values("mean_fold_auroc", ascending=False)
    )
    fold_table = md_table(
        fold_summary,
        ["group", "mean_fold_auroc", "sd_fold_auroc", "min_fold_auroc", "max_fold_auroc"],
        ["Group", "Mean fold AUROC", "SD", "Min", "Max"],
    )

    def group_metrics_text(name: str) -> str:
        selected = summary[summary.group.eq(name)]
        if selected.empty:
            return "NA"
        row = selected.iloc[0]
        return (
            f"AUROC={row.test_auroc:.3f}"
            f"（95% CI {row.test_auroc_ci_lo:.3f}–{row.test_auroc_ci_hi:.3f}），"
            f"AUPRC={row.test_auprc:.3f}"
        )

    def row_text(name: str, split: str = "test") -> str:
        return _describe_delta(_contrast_row(contrasts, name, split))

    def cell(name: str, split: str) -> str:
        row = _contrast_row(contrasts, name, split)
        if row is None:
            return "NA"
        return (
            f"{row.delta:+.3f} [{row.ci_lo:+.3f}, {row.ci_hi:+.3f}], "
            f"BH p={row.p_bh:.3f}"
        )

    key_names = [
        "specific_power_vs_raw_power",
        "coherent_conn_vs_raw_conn",
        "treat_specific_vs_raw_power",
        "treat_coherent_vs_raw_power",
        "treat_specific_vs_raw_conn",
        "treat_coherent_vs_raw_conn",
        "treat_specific_vs_coherent",
        "treat_specific_vs_concat_specific",
        "treat_coherent_vs_concat_coherent",
        "treat_coherent_vs_coherent_conn",
        "raw_power_conn_vs_raw_power",
        "raw_power_conn_vs_raw_conn",
        "coherent_conn_vs_raw_power_conn",
        "concat_coherent_vs_raw_power_conn",
        "treat_specific_vs_raw_power_conn",
        "treat_coherent_vs_raw_power_conn",
        "raw_power_conn_vs_fusion_raw_raw",
        "treat_specific_vs_raw_raw_stacking",
        "treat_coherent_vs_raw_raw_stacking",
    ]
    key_rows = []
    for name in key_names:
        validation_row = _contrast_row(contrasts, name, "validation")
        test_row = _contrast_row(contrasts, name, "test")
        if validation_row is None or test_row is None:
            continue
        same_sign = np.sign(validation_row.delta) == np.sign(test_row.delta)
        robust = same_sign and (
            (validation_row.ci_lo > 0 and test_row.ci_lo > 0)
            or (validation_row.ci_hi < 0 and test_row.ci_hi < 0)
        )
        key_rows.append({
            "contrast": name,
            "validation": cell(name, "validation"),
            "test": cell(name, "test"),
            "pattern": (
                "两 split 同向，且 CI 均排除 0" if robust
                else "两 split 同向" if same_sign
                else "两 split 方向不一致"
            ),
        })
    key_table = md_table(
        pd.DataFrame(key_rows),
        ["contrast", "validation", "test", "pattern"],
        ["Contrast", "OOF validation ΔAUROC [95% CI], BH p",
         "Holdout ΔAUROC [95% CI], BH p", "Pattern"],
    )

    power_cost = _contrast_row(contrasts, "specific_power_vs_raw_power", "test")
    power_cost_val = _contrast_row(
        contrasts, "specific_power_vs_raw_power", "validation"
    )
    conn_gain = _contrast_row(contrasts, "coherent_conn_vs_raw_conn", "test")
    conn_gain_val = _contrast_row(
        contrasts, "coherent_conn_vs_raw_conn", "validation"
    )
    power_cost_text = row_text("specific_power_vs_raw_power")
    power_cost_val_text = row_text("specific_power_vs_raw_power", "validation")
    conn_gain_text = row_text("coherent_conn_vs_raw_conn")
    conn_gain_val_text = row_text("coherent_conn_vs_raw_conn", "validation")
    fusion_spec_text = row_text("treat_specific_vs_raw_power")
    fusion_spec_val_text = row_text("treat_specific_vs_raw_power", "validation")
    fusion_coh_text = row_text("treat_coherent_vs_raw_power")
    fusion_coh_val_text = row_text("treat_coherent_vs_raw_power", "validation")
    fusion_vs_conn_spec_text = row_text("treat_specific_vs_raw_conn")
    fusion_vs_conn_spec_val_text = row_text(
        "treat_specific_vs_raw_conn", "validation"
    )
    fusion_vs_conn_coh_text = row_text("treat_coherent_vs_raw_conn")
    fusion_vs_conn_coh_val_text = row_text(
        "treat_coherent_vs_raw_conn", "validation"
    )
    fusion_vs_coherent_conn_text = row_text("treat_coherent_vs_coherent_conn")
    fusion_vs_coherent_conn_val_text = row_text(
        "treat_coherent_vs_coherent_conn", "validation"
    )
    stack_vs_concat_spec_text = row_text("treat_specific_vs_concat_specific")
    stack_vs_concat_spec_val_text = row_text(
        "treat_specific_vs_concat_specific", "validation"
    )
    stack_vs_concat_coh_text = row_text("treat_coherent_vs_concat_coherent")
    stack_vs_concat_coh_val_text = row_text(
        "treat_coherent_vs_concat_coherent", "validation"
    )
    treat_compare_text = row_text("treat_specific_vs_coherent")
    treat_compare_val_text = row_text("treat_specific_vs_coherent", "validation")
    raw_raw_spec_text = row_text("treat_specific_vs_raw_raw_stacking")
    raw_raw_coh_text = row_text("treat_coherent_vs_raw_raw_stacking")
    raw_baseline_text = group_metrics_text("raw_power_conn")
    raw_baseline_vs_raw_power_text = row_text("raw_power_conn_vs_raw_power")
    raw_baseline_vs_raw_conn_text = row_text("raw_power_conn_vs_raw_conn")
    fusion_spec_vs_baseline_text = row_text("treat_specific_vs_raw_power_conn")
    fusion_spec_vs_baseline_val_text = row_text(
        "treat_specific_vs_raw_power_conn", "validation"
    )
    fusion_coh_vs_baseline_text = row_text("treat_coherent_vs_raw_power_conn")
    fusion_coh_vs_baseline_val_text = row_text(
        "treat_coherent_vs_raw_power_conn", "validation"
    )
    raw_concat_vs_stacking_text = row_text("raw_power_conn_vs_fusion_raw_raw")
    coherent_vs_baseline_text = row_text("coherent_conn_vs_raw_power_conn")
    coherent_vs_baseline_val_text = row_text(
        "coherent_conn_vs_raw_power_conn", "validation"
    )
    concat_coh_vs_baseline_text = row_text("concat_coherent_vs_raw_power_conn")
    concat_coh_vs_baseline_val_text = row_text(
        "concat_coherent_vs_raw_power_conn", "validation"
    )

    if power_cost is None or power_cost_val is None:
        power_cost_interpretation = "未计算"
    elif power_cost.ci_hi < 0 and power_cost_val.ci_hi < 0:
        power_cost_interpretation = "两个 split 均支持功率代价假设"
    elif power_cost_val.ci_hi < 0:
        power_cost_interpretation = "OOF 验证集支持功率代价假设，但锁定 holdout 未复现"
    elif power_cost.ci_hi < 0:
        power_cost_interpretation = "锁定 holdout 支持功率代价假设，但 OOF 验证集未复现"
    elif (
        power_cost.ci_lo <= 0 <= power_cost.ci_hi
        and power_cost_val.ci_lo <= 0 <= power_cost_val.ci_hi
    ):
        power_cost_interpretation = "两个 split 均未观察到明确的功率代价"
    else:
        power_cost_interpretation = "证据方向不一致"

    if conn_gain is None or conn_gain_val is None:
        conn_gain_interpretation = "未计算"
    elif conn_gain.ci_lo > 0 and conn_gain_val.ci_lo > 0:
        conn_gain_interpretation = "两个 split 均支持连接性收益假设"
    elif conn_gain_val.ci_lo > 0:
        conn_gain_interpretation = "OOF 验证集支持连接性收益假设，但锁定 holdout 未复现"
    elif conn_gain.ci_lo > 0:
        conn_gain_interpretation = "锁定 holdout 支持连接性收益假设，但 OOF 验证集未复现"
    elif (
        conn_gain.ci_lo <= 0 <= conn_gain.ci_hi
        and conn_gain_val.ci_lo <= 0 <= conn_gain_val.ci_hi
    ):
        conn_gain_interpretation = "两个 split 均未观察到明确的连接性收益"
    else:
        conn_gain_interpretation = "证据方向不一致"

    report = f"""# MDD_EO 堆叠式中期融合实验报告

## 1. 结论摘要

- 本实验在 MDD_EO 睁眼静息态数据上比较了 **2 个堆叠融合处理组**、**4 个单通路对照组** 和 **1 个 Raw (power+connect) 基线**。
- 主评估使用与现有 `results/mdd_eo_cv` 完全相同的受试者级 10 折切分和锁定 holdout；holdout 不参与任何拟合、阈值选择或特征选择。
- **Raw (power+connect) 基线**：holdout {raw_baseline_text}。
- **功率代价检验**：holdout {power_cost_text}；OOF 验证 {power_cost_val_text}。{power_cost_interpretation}。
- **连接性收益检验**：holdout {conn_gain_text}；OOF 验证 {conn_gain_val_text}。{conn_gain_interpretation}。
- **处理组 1 vs Raw 基线**：holdout {fusion_spec_vs_baseline_text}；OOF 验证 {fusion_spec_vs_baseline_val_text}。
- **处理组 2 vs Raw 基线**：holdout {fusion_coh_vs_baseline_text}；OOF 验证 {fusion_coh_vs_baseline_val_text}。
- **coherent 连接性单模型 vs Raw 基线**：holdout {coherent_vs_baseline_text}；OOF 验证 {coherent_vs_baseline_val_text}。
- **raw power + coherent 连接性直接拼接 vs Raw 基线**：holdout {concat_coh_vs_baseline_text}；OOF 验证 {concat_coh_vs_baseline_val_text}。
- **处理组 1 vs raw power**：holdout {fusion_spec_text}；OOF 验证 {fusion_spec_val_text}。
- **处理组 2 vs raw power**：holdout {fusion_coh_text}；OOF 验证 {fusion_coh_val_text}。
- **处理组 1 vs raw connectivity**：holdout {fusion_vs_conn_spec_text}；OOF 验证 {fusion_vs_conn_spec_val_text}。
- **处理组 2 vs raw connectivity**：holdout {fusion_vs_conn_coh_text}；OOF 验证 {fusion_vs_conn_coh_val_text}。
- **处理组 1 vs 处理组 2**：holdout {treat_compare_text}；OOF 验证 {treat_compare_val_text}。
- **融合 vs 单用 coherent connectivity**：holdout {fusion_vs_coherent_conn_text}；OOF 验证 {fusion_vs_coherent_conn_val_text}。
- **堆叠 vs 直接拼接（specific）**：holdout {stack_vs_concat_spec_text}；OOF 验证 {stack_vs_concat_spec_val_text}。
- **堆叠 vs 直接拼接（coherent）**：holdout {stack_vs_concat_coh_text}；OOF 验证 {stack_vs_concat_coh_val_text}。
- 上述区间为受试者级分层 bootstrap 95% CI；p 值为配对 bootstrap 的双侧 p，并在每个 split × metric 内做 BH 校正。分类性能是任务效用指标，不等同于生理意义上的“保真度”或“去噪正确性”。

## 1.1 综合判断

- **方案可行性**：可行。两个通路的记录级配对、受试者级切分和嵌套 OOF 堆叠都已实现；holdout 没有参与任何拟合或选择。
- **coherent 分支相对 raw 连接性的收益是稳健的**：`coherent_conn − raw_conn` 在两个 split 上均为正且 CI 排除 0（holdout {conn_gain_text}；OOF 验证 {conn_gain_val_text}）。但这是相对“只用 raw 连接性”的弱基线；相对 Raw (power+connect) 组合基线，`coherent_conn` 的 holdout 差异为 {coherent_vs_baseline_text}，OOF 验证为 {coherent_vs_baseline_val_text}。因此不能把该收益外推为“优于 Raw 组合基线”。
- **功率代价只有部分证据**：`specific_power` 相对 `raw_power` 在 OOF 验证集上显著更低，但在 98 人锁定 holdout 上方向为负、CI 跨 0。因此可以说“开发集上存在功率代价信号”，但不能说在 holdout 上已经复现。
- **融合没有稳定优于 Raw 组合基线**：`fusion_coherent` 的 holdout 点估计最高，但相对 `raw_power_conn` 为 {fusion_coh_vs_baseline_text}，OOF 验证为 {fusion_coh_vs_baseline_val_text}；`fusion_specific` 相对基线为 {fusion_spec_vs_baseline_text}，OOF 验证为 {fusion_spec_vs_baseline_val_text}。它相对 `raw_power`/`coherent_conn` 的增益也不显著。当前证据不足以宣称融合稳定优于单分支或 Raw 组合基线。
- **堆叠不是必要条件**：`fusion_*` 与 `concat_*` 在两个 split 上都没有稳定差异；`raw_power_conn` 与 `fusion_raw_raw` 的差异为 {raw_concat_vs_stacking_text}，说明在同一 raw 特征上直接拼接与堆叠也没有可区分差异。更简单的直接拼接/单模型在工程上更可取。
- **相对 Raw 组合基线**：`raw_power_conn` 的 holdout AUROC 为 {raw_baseline_text}；处理组 1 {fusion_spec_vs_baseline_text}，处理组 2 {fusion_coh_vs_baseline_text}；`coherent_conn` {coherent_vs_baseline_text}（OOF 验证 {coherent_vs_baseline_val_text}）；`concat_coherent` {concat_coh_vs_baseline_text}（OOF 验证 {concat_coh_vs_baseline_val_text}）。这是“预处理融合是否真正优于原始全量拼接”的直接检验。
- **建议**：
  - 若以简洁和稳健为先，直接用 `raw_power_conn`（333 维、单模型）作为首选参考；本切分上没有任何融合/堆叠方案相对它取得稳定的 holdout 增益。
  - `coherent_conn`（90 维）与 `concat_coherent`（333 维）在 holdout 上与 Raw 基线基本持平（差异 CI 均跨 0），在 OOF 验证集反而更低；可作为探索性替代，但不能宣称优于 Raw 基线。
  - `fusion_coherent` 的 holdout 点估计最高，但相对 Raw 基线 CI 跨 0、验证集方向相反，且堆叠不优于直接拼接；当前证据不足以支持部署。
  - 若继续研究，建议在独立队列/重复 holdout 上预注册 `fusion_coherent vs raw_power_conn` 作为主要对比，并补 `coherent_power` 与 `specific_conn` 完成 branch × feature-type 2×2。

## 2. 数据与切分

- 数据目录：`{args.data_dir}`。
- 受试者：489 人（MDD 314，Control 175）；记录：530 条（41 人有 2 个 session）。
- 外层切分：`{args.source_results / 'splits.csv'}`（10 折开发集 + 固定 98 人 holdout）。
- 每个外层训练折内部再做 **{args.inner_folds} 折受试者级分层交叉验证**，用于生成基模型的 out-of-fold 元特征。
- 受试者级聚合：同一受试者的多条记录先平均概率，再参与阈值选择和指标计算。

## 3. 特征与通路定义

| 通路 | 来源 | 特征块 | 维度 |
|---|---|---|---|
| Raw power | `raw/*.edf` | 22 通道 × (5 相对频带功率 + 3 Hjorth + 1 谱熵) + 9 对半球不对称 × 5 频带 | {POWER_SIZE} |
| gate=1 specific power | `sweep_g1/*_specific.edf` | 同上 | {POWER_SIZE} |
| Raw connectivity | `raw/*.edf` | 9 对同源通道 × 5 频带 × (coherence, PLV) | {CONNECTIVITY_SIZE} |
| gate=0.02 coherent connectivity | `sweep_g0.02/*_coherent.edf` | 同上 | {CONNECTIVITY_SIZE} |

> “功率特征”指项目现有的 base 特征块（频带功率、Hjorth、谱熵、半球功率不对称），不只是 5 个频带功率；这与现有 MDD_EO 管线的特征定义一致。

## 4. 堆叠设计（无泄漏）

字面意义上的“用验证集预测概率训练元分类器”会让元分类器见过验证集，且使验证集阈值选择偏乐观。本脚本采用嵌套 OOF 堆叠：

1. 对外层训练集的受试者做 {args.inner_folds} 折分层划分；
2. 在每个内折上训练两个基模型（power 基模型、connectivity 基模型），预测被留出的内折，得到外层训练集每个记录的 OOF 概率；
3. 用 OOF 元特征 + 外层训练集的原始 power/connectivity 特征训练第二层 XGBoost；
4. 基模型在外层训练集全量重训，预测外层验证集和锁定 holdout；
5. 第二层模型只在外层训练集上拟合；验证集只用于选择决策阈值；holdout 只用于最终报告。

元特征默认使用基模型的 `predict_proba[:, 1]`。脚本也支持 `--meta-features leaf`（叶子节点输出），但叶子编号在不同内折模型之间不可对齐，概率元特征更稳健，因此主结果使用概率。

## 5. 主结果（7 组：2 处理 + 4 对照 + 1 Raw 基线）

{main_table}

### 5.1 每折 holdout AUROC 稳定性

{fold_table}

完整每折指标见 `summary/fold_metrics.csv`，holdout 受试者级预测见 `summary/participant_predictions.csv`。

### 5.2 验证集与 holdout 的关键对比

{key_table}

> OOF 验证集用于模型开发和阈值选择，holdout 是最终比较。两者方向不一致时，不应只引用更有利的 split；这里的“同向且 CI 均排除 0”才表示该对比在两个 split 上都较稳健。

## 6. 配对对比（holdout，AUROC）

{primary_table}

> `contrast_bootstrap.csv` 同时给出 `p_bh_family`（在每个 family 内校正）；主表使用更保守的全对比 `p_bh`。验证集的决策阈值是在同一 OOF 预测上选择的，因此验证集的 F1/BA/Acc 及其 CI 偏乐观；AUROC/AUPRC 不受阈值影响。

### 6.1 Raw (power+connect) 基线对比

{baseline_table}

> `raw_power_conn` 是 raw power 与 raw connectivity 的直接拼接（与现有 MDD_EO 管线的 raw 条件等价）；本实验的 holdout 结果为 {raw_baseline_text}，与现有 `results/mdd_eo_cv` 的 xgboost raw 结果一致，说明基线实现与原管线等价。该基线用于判断融合是否真的优于“原始特征全量拼接”。`raw_power_conn_vs_fusion_raw_raw` 则比较同一 raw 特征下直接拼接与堆叠的差异。

### 6.2 诊断组

{diagnostic_table}

诊断组说明：
- `concat_*` 是直接特征拼接的早期融合基线；
- `meta_only_*` 只把两个基模型概率送入第二层，用于判断“元特征 + 原始特征”中的原始特征是否真正贡献；
- `fusion_raw_raw` 使用相同的堆叠机制但 connectivity 来自 raw，用于区分“堆叠机制本身”与“使用预处理连接性”的贡献。

## 7. 如何解读

1. **功率代价**：比较 `specific_power` 与 `raw_power`。若 specific 的 AUROC 更低且 CI 不跨 0，说明 specific 分支的功率特征在分类任务上损失了信息。
2. **连接性收益**：比较 `coherent_conn` 与 `raw_conn`。若 coherent 的 AUROC 更高且 CI 不跨 0，说明 coherent 分支的连接性特征更具判别力。
3. **融合是否值得**：比较 `fusion_*` 与 `raw_power`、`raw_conn` 以及对应的单分支对照。只有在融合组稳定超过两个单分支时，才能说“功率 + 连接性互补”。
4. **堆叠是否必要**：比较 `fusion_*` 与 `concat_*`。若二者差异的 CI 跨 0，则没有证据表明第二层元分类器优于直接拼接；此时更简单的早期融合应作为首选。
5. **预处理连接性是否真的优于 raw 连接性**：比较 `fusion_*` 与 `fusion_raw_raw`。这是最严格的“同机制、不同连接性来源”对照。
6. **原始特征是否必要**：比较 `fusion_*` 与 `meta_only_*`。若 meta-only 不差，第二层主要是在使用基模型输出；若 meta+original 明显更好，第二层可能在直接利用原始特征。
7. **是否优于 Raw 组合基线**：比较 `fusion_*` 与 `raw_power_conn`。这是最直接的“预处理融合是否值得”对照；若 CI 跨 0，则融合没有稳定超过 raw power+connect 的直接拼接。

## 8. 局限

- 单次固定切分、单一 holdout；98 名 holdout 受试者对小到中等效应量的检验力有限。
- 类别不平衡（MDD 约占 64%），但主指标使用阈值无关的 AUROC/AUPRC；F1/BA/Acc 依赖在 OOF 验证集上选出的固定阈值。
- XGBoost 使用固定的、未调参的默认配置，并统一应用于所有组；没有在验证集或 holdout 上做超参数搜索。
- 元特征来自 {args.inner_folds} 折内层模型，与外层全量基模型存在轻微分布差异，这是标准 stacking 的已知折衷。
- 连接性只包含 9 对同源通道的 coherence/PLV；没有覆盖全脑所有通道对。
- 对照组按设计采用 specific 功率与 coherent 连接性，因此“功率代价”证据来自 specific 分支，“连接性收益”证据来自 coherent 分支。若要严格检验同一分支的功率-连接性权衡，还需补充 specific connectivity 与 coherent power 两个对照（即完整的 branch × feature-type 2×2）。
- 本实验评估的是 **MDD 分类任务效用**，不能单独证明某种预处理在生理意义上更“干净”。信号级证据应结合项目现有的 coherence/功率分析。

## 9. 复现

```bash
conda run -n eeg_pipeline python scripts/run_mdd_eo_stacked_fusion.py \\
  --stage all --workers 8
```

仅重跑汇总：

```bash
conda run -n eeg_pipeline python scripts/run_mdd_eo_stacked_fusion.py \\
  --stage summarize
```

`--force` 会清空并重算 `models/`、`predictions/`、`summary/`；不会修改 `results/mdd_eo_cv` 或原始 EDF。

## 10. 输出文件

- `summary/group_summary.csv` — 6 个主组 + 诊断组的验证/holdout 指标、阈值、bootstrap CI。
- `summary/contrast_bootstrap.csv` — 所有配对对比的 ΔAUROC/ΔAUPRC/ΔF1/ΔBA/ΔAcc、95% CI、bootstrap p、BH p。
- `summary/contrast_fold_wilcoxon.csv` — 每折 AUROC 的配对 Wilcoxon 检验。
- `summary/fold_metrics.csv` — 每折、每 split 的指标。
- `summary/participant_predictions.csv` — 受试者级预测。
- `summary/fig_*.png` — 主结果、森林图、每折热图、验证/holdout 散点。
- `models/` — 每折每组的模型、scaler、融合组的 OOF/验证/测试元特征。
- `predictions/` — 每折每组的记录级预测。
"""
    (summary_dir / "report.md").write_text(report, encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-results", default="results/mdd_eo_cv",
        help="Existing MDD_EO CV directory containing recordings.csv, splits.csv, features/",
    )
    parser.add_argument(
        "--output", default="results/mdd_eo_stacked_fusion",
        help="Output directory (inside the project)",
    )
    parser.add_argument(
        "--config", default="configs/ds003478_ecmad.yaml",
        help="Config used for feature settings",
    )
    parser.add_argument(
        "--data-dir", default="~/Data/MDD_EO_processed",
        help="Raw EDF root; only read when --recompute-features is used",
    )
    parser.add_argument(
        "--stage", choices=("prepare", "train", "summarize", "all"), default="all",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--inner-folds", type=int, default=INNER_FOLDS)
    parser.add_argument(
        "--meta-features", choices=("proba", "leaf"), default="proba",
    )
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_REPS)
    parser.add_argument(
        "--no-diagnostics", action="store_true",
        help="Run only the 6 requested groups",
    )
    parser.add_argument(
        "--recompute-features", action="store_true",
        help="Rebuild feature blocks from EDFs instead of using the existing cache",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--fold", type=int,
        help="Run a single outer fold (train stage only; for debugging)",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.inner_folds < 2:
        parser.error("--inner-folds must be at least 2")
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")
    if args.fold is not None and args.stage != "train":
        parser.error("--fold requires --stage train")
    args.source_results = project_path(args.source_results)
    args.output = project_path(args.output)
    args.config = project_path(args.config)
    args.data_dir = project_path(args.data_dir)
    if not args.config.is_file():
        parser.error(f"Config not found: {args.config}")
    if not args.source_results.is_dir():
        parser.error(f"Source results not found: {args.source_results}")
    args.cfg = load_config(args.config)
    return args


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("prepare", "all"):
        prepare(args)
    if args.stage in ("train", "all"):
        dataset = load_dataset(args.output)
        splits = pd.read_csv(args.output / "splits.csv")
        validate_metadata(pd.read_csv(args.output / "recordings.csv"), splits)
        folds = build_folds(splits)
        train(args, dataset, folds)
    if args.stage in ("summarize", "all"):
        dataset = load_dataset(args.output)
        splits = pd.read_csv(args.output / "splits.csv")
        validate_metadata(pd.read_csv(args.output / "recordings.csv"), splits)
        folds = build_folds(splits)
        summarize(args, dataset, folds)


if __name__ == "__main__":
    main()
