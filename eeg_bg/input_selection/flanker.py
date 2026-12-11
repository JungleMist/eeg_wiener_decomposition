"""ERP-CORE Flankers adapter with independent power and connectivity banks.

Raw EEG is decomposed with the unprotected phase-gated ECMAD configuration
for every configured phase.  For the raw recording and for each ECMAD branch
(specific, coherent) two feature families are extracted separately:

* power: per-channel relative band power and log10 band power;
* connectivity: coherence and PLV for the configured homotopic pairs.

The phase-independent raw data and all branch banks are cached once per
participant so later search, fusion and nested-CV stages never re-read EEG.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from eeg_bg.config.settings import load_config
from eeg_bg.preprocessing.continuous import wiener_continuous_raw

from .dataset import atomic, write_csv, write_json
from .evaluation import subject_equal_weights
from .signals import extract_features

ROOT = Path(__file__).resolve().parents[2]
LEGACY_SCRIPT = ROOT / "scripts" / "run_erpcore_flanker_ecmad_classifier.py"
FAMILIES = ("power", "connectivity")


@dataclass
class FlankerData:
    frame: pd.DataFrame
    banks: dict
    candidates: list[str]
    splits: pd.DataFrame


def experiment_config(path: str | Path) -> dict:
    return load_config(Path(path).expanduser())


def dataset_config(cfg: dict) -> dict:
    parallel = cfg.get("dataset", {}).get("erp_core")
    if not parallel:
        raise ValueError("Config is missing dataset.erp_core")
    return parallel


def phase_tag(phase: float) -> str:
    return "pi" if np.isclose(float(phase), np.pi) else str(float(phase))


def candidate_names(cfg: dict) -> list[str]:
    parallel = dataset_config(cfg)
    branches = parallel.get("branches", ["specific", "coherent", "combo"])
    names = ["raw"]
    for phase in parallel["phases"]:
        for branch in branches:
            names.append(f"{branch}_{phase_tag(phase)}")
    return names


def candidate_metadata(cfg: dict) -> pd.DataFrame:
    rows = []
    for name in candidate_names(cfg):
        if name == "raw":
            rows.append(
                {
                    "candidate": name,
                    "branch": "raw",
                    "phase_rad": float("nan"),
                    "phase_tag": "raw",
                }
            )
            continue
        branch, tag = name.split("_", 1)
        phase = next(
            float(value)
            for value in dataset_config(cfg)["phases"]
            if phase_tag(value) == tag
        )
        rows.append(
            {
                "candidate": name,
                "branch": branch,
                "phase_rad": phase,
                "phase_tag": tag,
            }
        )
    return pd.DataFrame(rows)


def legacy_config(cfg: dict) -> dict:
    """Translate the adaptive YAML into the legacy preprocessing config."""
    parallel = dataset_config(cfg)
    resolved = deepcopy(cfg)
    resolved["preprocessing"].update(
        target_sfreq=float(parallel["sfreq"]),
        bandpass=[float(value) for value in parallel["bandpass"]],
        epoch_length_sec=float(parallel["epoch_length_sec"]),
        artifact_threshold_uv=float(parallel["artifact_uv"]),
    )
    resolved["channels"]["standard_19"] = list(parallel["channels"])
    resolved["channels"]["channel_groups"] = [
        list(group) for group in parallel["channel_groups"]
    ]
    resolved["channels"]["passthrough"] = []
    resolved["wiener"].update(parallel["wiener"])
    resolved["erp_core"] = {
        **resolved.get("erp_core", {}),
        "line_freq": float(parallel.get("line_freq", 60.0)),
    }
    resolved["ica"].update(
        n_components=int(parallel.get("ica_components", 15)),
        method="fastica",
        artifact_corr_threshold=float(
            parallel.get("ica_correlation_threshold", 0.5)
        ),
        random_state=int(cfg["selection"]["random_state"]),
        max_iter=1000,
    )
    return resolved


_SCRIPT = None


def legacy():
    global _SCRIPT
    if _SCRIPT is None:
        spec = importlib.util.spec_from_file_location(
            "_erpcore_flanker_reference", LEGACY_SCRIPT
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {LEGACY_SCRIPT}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _SCRIPT = module
    return _SCRIPT


def discover(data_root: Path, subjects: list[str] | None = None) -> pd.DataFrame:
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing ERP-CORE root: {root}")
    rows = []
    for path in sorted(root.glob("sub-*/eeg/*_task-ERN_eeg.set")):
        subject_id = path.parents[1].name
        if subjects and subject_id not in set(subjects):
            continue
        sidecar = path.with_suffix(".fdt")
        rows.append(
            {
                "subject_id": subject_id,
                "recording": str(path),
                "sidecar": str(sidecar) if sidecar.is_file() else "",
                "mtime_ns": path.stat().st_mtime_ns,
                "size": path.stat().st_size,
            }
        )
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
    if record.get("sidecar"):
        source_files.append(Path(record["sidecar"]))
    parallel = dataset_config(cfg)
    payload = {
        "schema": "erpcore-flanker-adaptive-v1",
        "source_files": [
            {
                "path": str(path.resolve()),
                "size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
            for path in source_files
        ],
        "preprocessing": legacy_config(cfg)["preprocessing"],
        "channels": legacy_config(cfg)["channels"],
        "wiener": legacy_config(cfg)["wiener"],
        "ica": legacy_config(cfg)["ica"],
        "epoch": parallel["epoch"],
        "artifact_uv": parallel["artifact_uv"],
        "min_trials_per_class": parallel["min_trials_per_class"],
        "phases": [float(value) for value in parallel["phases"]],
        "branches": list(parallel["branches"]),
        "power_nperseg": parallel["power_nperseg"],
        "connectivity_nperseg": parallel["connectivity_nperseg"],
        "pairs": [list(pair) for pair in parallel["pairs"]],
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def cache_path(output: Path, subject_id: str) -> Path:
    return Path(output) / "features" / f"{subject_id}.npz"


def feature_banks(epochs_uv: np.ndarray, cfg: dict) -> dict:
    """Extract the two independent feature families from one epoch batch."""
    parallel = dataset_config(cfg)
    channels = list(parallel["channels"])
    pairs = [list(pair) for pair in parallel["pairs"]]
    base = deepcopy(cfg)
    base["channels"]["standard_19"] = channels
    base["channels"]["channel_groups"] = [
        list(group) for group in parallel["channel_groups"]
    ]
    base["channels"]["passthrough"] = []
    base["selection"] = {
        "pairs": pairs,
        "feature_nperseg": int(parallel["power_nperseg"]),
    }
    power = extract_features(epochs_uv, channels, base, ["power"])["power"]
    connectivity_cfg = deepcopy(base)
    connectivity_cfg["selection"]["feature_nperseg"] = int(
        parallel["connectivity_nperseg"]
    )
    connectivity = extract_features(
        epochs_uv, channels, connectivity_cfg, ["connectivity"]
    )["connectivity"]
    return {
        "power": np.asarray(power, dtype=np.float32),
        "connectivity": np.asarray(connectivity, dtype=np.float32),
    }


def extract_subject(
    subject_id: str,
    recording: str,
    cfg: dict,
    output: Path,
    force: bool,
    candidates: list[str] | None = None,
) -> dict:
    import mne
    from threadpoolctl import threadpool_limits

    path = cache_path(output, subject_id)
    record = pd.Series(
        {
            "subject_id": subject_id,
            "recording": recording,
            "sidecar": (
                str(Path(recording).with_suffix(".fdt"))
                if Path(recording).with_suffix(".fdt").is_file()
                else ""
            ),
        }
    )
    fingerprint = cache_fingerprint(record, cfg)
    if not force and path.is_file():
        try:
            with np.load(path) as cached:
                if str(cached["fingerprint"].item()) == fingerprint:
                    diagnostics = json.loads(
                        str(cached["diagnostics"].item())
                    )
                    return {
                        "subject_id": subject_id,
                        "recording": recording,
                        "status": "cached",
                        "eligible": True,
                        **diagnostics,
                    }
        except Exception:
            pass

    helper = legacy().helpers()
    mne.set_log_level("ERROR")
    parallel = dataset_config(cfg)
    resolved = legacy_config(cfg)
    started = time.time()
    with threadpool_limits(limits=1):
        raw = helper._read_recording(mne, Path(recording))
        common = helper._common_preprocess(raw, resolved)
        common.reorder_channels(list(parallel["channels"]))
        events, event_id = mne.events_from_annotations(common, verbose=False)
        table = legacy().build_stimulus_table(
            helper, events, event_id, common.info["sfreq"]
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
        minimum = int(parallel["min_trials_per_class"])
        if min(n_congruent, n_incongruent) < minimum:
            raise ValueError(
                f"Only {n_congruent} congruent / {n_incongruent} "
                f"incongruent correct trials (minimum {minimum})"
            )
        raw_epochs = legacy()._shared_epochs(
            helper, common, table, parallel["epoch"], parallel["artifact_uv"]
        )
        kept = len(raw_epochs)
        if kept < 2 * minimum:
            raise ValueError(f"Only {kept} trials survived artifact rejection")
        labels = (
            raw_epochs.metadata["compatibility"].to_numpy() == "incompatible"
        ).astype(np.int8)
        if np.unique(labels).size != 2:
            raise ValueError("Both congruent and incongruent classes required")
        samples = np.asarray(raw_epochs.events[:, 0], dtype=np.int64)
        raw_epochs_uv = legacy()._epoch_array(raw_epochs).astype(np.float32)
        requested = (
            set(candidates)
            if candidates is not None
            else set(candidate_names(cfg))
        )
        features = {}
        if "raw" in requested:
            for family, values in feature_banks(raw_epochs_uv, cfg).items():
                features[f"{family}/raw"] = values
        diagnostics = {
            "n_paired": int(paired),
            "n_trials": int(kept),
            "n_rejected": int(len(table) - kept),
            "n_congruent": int((labels == 0).sum()),
            "n_incongruent": int((labels == 1).sum()),
            "phases": [float(value) for value in parallel["phases"]],
            "n_power_features": int(
                next(
                    (
                        value.shape[1]
                        for key, value in features.items()
                        if key.startswith("power/")
                    ),
                    0,
                )
            ),
            "n_connectivity_features": int(
                next(
                    (
                        value.shape[1]
                        for key, value in features.items()
                        if key.startswith("connectivity/")
                    ),
                    0,
                )
            ),
        }
        ecmad_diagnostics = {}
        for phase in parallel["phases"]:
            tag = phase_tag(phase)
            needed = {
                candidate
                for candidate in requested
                if candidate
                in {
                    f"specific_{tag}",
                    f"coherent_{tag}",
                    f"combo_{tag}",
                }
            }
            if not needed:
                continue
            want_specific = any(
                candidate in {f"specific_{tag}", f"combo_{tag}"}
                for candidate in needed
            )
            want_coherent = any(
                candidate in {f"coherent_{tag}", f"combo_{tag}"}
                for candidate in needed
            )
            phase_cfg = deepcopy(resolved)
            phase_cfg["wiener"]["mode"] = "phasegated"
            phase_cfg["wiener"]["phase_gate_threshold_rad"] = float(phase)
            phase_cfg["channels"]["channel_groups"] = [
                list(group) for group in parallel["channel_groups"]
            ]
            phase_cfg["channels"]["passthrough"] = []
            processed, diag = wiener_continuous_raw(
                common, phase_cfg, subject_id
            )
            branches = []
            if want_specific:
                specific_epochs = legacy()._branch_epochs(
                    helper,
                    common,
                    processed,
                    table,
                    parallel["epoch"],
                    parallel["artifact_uv"],
                )
                legacy()._assert_aligned(
                    raw_epochs, specific_epochs, samples
                )
                branches.append(("specific", specific_epochs))
            if want_coherent:
                coherent_raw = common.copy()
                coherent_raw._data = (
                    common.get_data() - processed.get_data()
                ).astype(np.float64)
                coherent_epochs = legacy()._branch_epochs(
                    helper,
                    common,
                    coherent_raw,
                    table,
                    parallel["epoch"],
                    parallel["artifact_uv"],
                )
                legacy()._assert_aligned(
                    raw_epochs, coherent_epochs, samples
                )
                branches.append(("coherent", coherent_epochs))
            for branch, epochs in branches:
                values = feature_banks(legacy()._epoch_array(epochs), cfg)
                for family, matrix in values.items():
                    features[f"{family}/{branch}_{tag}"] = matrix
            ecmad_diagnostics[tag] = {
                "phase_rad": float(phase),
                "windows": int(diag.get("windows", 0)),
                "below_coherence_candidates": int(
                    diag.get("below_coherence_candidates", 0)
                ),
                "solve_failures": int(diag.get("solve_failures", 0)),
            }
        diagnostics["ecmad"] = ecmad_diagnostics
        diagnostics["seconds"] = round(time.time() - started, 1)

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        temporary,
        fingerprint=np.asarray(fingerprint),
        y=labels.astype(np.int8),
        sample=samples,
        diagnostics=np.asarray(
            json.dumps(diagnostics, sort_keys=True, default=str)
        ),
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


def _prepare_worker(args):
    subject_id, recording, cfg, output, force = args
    try:
        return extract_subject(
            subject_id, recording, cfg, Path(output), bool(force)
        )
    except Exception as exc:  # pragma: no cover - exercised on real data
        return {
            "subject_id": subject_id,
            "recording": recording,
            "status": "failed",
            "eligible": False,
            "reason": str(exc),
        }


def prepare_all(
    records: pd.DataFrame,
    cfg: dict,
    output: Path,
    workers: int,
    force: bool,
) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    jobs = [
        (row.subject_id, row.recording, cfg, str(output), force)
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
        futures = {executor.submit(_prepare_worker, job): job[0] for job in jobs}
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
    status.loc[~status.eligible].to_csv(
        output / "prepare_failures.csv", index=False
    )
    return status.sort_values("subject_id").reset_index(drop=True)


def make_splits(subjects: list[str], cfg: dict) -> pd.DataFrame:
    selection = cfg["selection"]
    ordered = np.asarray(sorted(set(subjects)), dtype=object)
    folds = int(selection["folds"])
    test_fraction = float(selection["test_fraction"])
    seed = int(selection["random_state"])
    if len(ordered) < folds + 2:
        raise ValueError(
            f"Need at least {folds + 2} eligible subjects, got {len(ordered)}"
        )
    rng = np.random.default_rng(seed)
    shuffled = ordered[rng.permutation(len(ordered))]
    n_test = max(2, int(np.ceil(len(ordered) * test_fraction)))
    test = sorted(str(value) for value in shuffled[:n_test])
    development = sorted(str(value) for value in shuffled[n_test:])
    rows = [
        {"subject_id": subject_id, "split": "holdout", "fold": -1}
        for subject_id in test
    ]
    cv = KFold(n_splits=folds, shuffle=True, random_state=seed)
    folds_list = list(cv.split(development))
    for fold, (_, validation) in enumerate(folds_list):
        for index in validation:
            rows.append(
                {
                    "subject_id": development[index],
                    "split": "development",
                    "fold": fold,
                }
            )
    splits = pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)
    if splits.subject_id.duplicated().any():
        raise ValueError("Split assignment contains duplicate subjects")
    return splits


def prepare(
    cfg: dict,
    data_root: Path,
    output: Path,
    workers: int,
    force: bool = False,
    subjects: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = discover(data_root, subjects)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    status = prepare_all(records, cfg, output, workers, force)
    eligible = status.loc[status.eligible, "subject_id"].astype(str).tolist()
    splits = make_splits(eligible, cfg)
    write_csv(output / "splits.csv", splits)
    write_json(
        output / "prepare_summary.json",
        {
            "n_recordings": int(len(records)),
            "n_eligible": int(len(eligible)),
            "n_holdout": int(splits.split.eq("holdout").sum()),
            "n_development": int(splits.split.eq("development").sum()),
            "folds": int(cfg["selection"]["folds"]),
        },
    )
    return status, splits


def _bank(features: dict, candidate: str, family: str) -> np.ndarray:
    if candidate == "raw":
        return features[f"{family}/raw"]
    if candidate.startswith("combo_"):
        tag = candidate.split("_", 1)[1]
        return np.concatenate(
            [
                features[f"{family}/specific_{tag}"],
                features[f"{family}/coherent_{tag}"],
            ],
            axis=1,
        )
    return features[f"{family}/{candidate}"]


def _bundle_model(bundle: dict, family: str, candidate: str):
    models = bundle["models"]
    if (family, candidate) in models:
        return models[(family, candidate)]
    if family in models:
        return models[family]
    raise KeyError(f"No frozen model for {family}/{candidate}")


def predict_from_features(bundle: dict, features: dict) -> dict:
    """Apply a frozen bundle to precomputed feature banks.

    The function needs neither labels nor development files: only the two
    selected feature matrices, the frozen models, weights and threshold.
    """
    from .fusion import fuse_predictions

    probabilities = {}
    for family in FAMILIES:
        candidate = bundle["selected"][family]
        matrix = _bank(features, candidate, family)
        model = _bundle_model(bundle, family, candidate)
        probabilities[family] = float(
            np.asarray(model.predict_proba(matrix)[:, 1]).mean()
        )
    weights = bundle.get("fusion_weights") or bundle.get("fusion") or {
        "power": 0.5,
        "connectivity": 0.5,
    }
    power = float(weights["power"])
    connectivity = float(weights["connectivity"])
    probability = float(
        fuse_predictions(
            np.asarray([probabilities["power"]]),
            np.asarray([probabilities["connectivity"]]),
            {"power": power, "connectivity": connectivity},
        )[0]
    )
    threshold = bundle.get("threshold")
    if threshold is None:
        threshold = (bundle.get("thresholds") or {}).get("ecmad", 0.5)
    threshold = float(threshold)
    return {
        "power": probabilities["power"],
        "connectivity": probabilities["connectivity"],
        "probability": probability,
        "threshold": threshold,
        "prediction": int(probability >= threshold),
        "selected": dict(bundle["selected"]),
        "fusion_weights": {
            "power": power,
            "connectivity": connectivity,
        },
    }


def predict_subject(
    bundle: dict, recording: str | Path, workdir: str | Path | None = None
) -> dict:
    """Predict one recording from a frozen bundle using a temporary cache."""
    import tempfile

    if not bundle.get("config"):
        raise ValueError("The model bundle does not contain a frozen config")
    selected = list(dict.fromkeys(bundle["selected"].values()))
    with tempfile.TemporaryDirectory(dir=workdir) as directory:
        status = extract_subject(
            "inference",
            str(recording),
            bundle["config"],
            Path(directory),
            True,
            selected,
        )
        with np.load(cache_path(Path(directory), "inference")) as data:
            features = {
                key[2:]: np.asarray(data[key])
                for key in data.files
                if key.startswith("X_")
            }
    result = predict_from_features(bundle, features)
    result["n_trials"] = int(status["n_trials"])
    return result


def load_dataset(output: Path, cfg: dict) -> FlankerData:
    """Load every cached participant and materialise all candidate banks."""
    output = Path(output)
    splits_path = output / "splits.csv"
    if not splits_path.is_file():
        raise FileNotFoundError(f"Missing splits: {splits_path}")
    splits = pd.read_csv(splits_path, dtype={"subject_id": str})
    rows = []
    raw: dict[str, list[np.ndarray]] = {}
    for path in sorted((output / "features").glob("*.npz")):
        subject_id = path.stem
        if subject_id not in set(splits.subject_id):
            continue
        with np.load(path) as data:
            labels = np.asarray(data["y"], dtype=np.int8)
            samples = np.asarray(data["sample"], dtype=np.int64)
            rows.append(
                pd.DataFrame(
                    {
                        "subject_id": subject_id,
                        "sample": samples,
                        "label": labels,
                    }
                )
            )
            for key in data.files:
                if not key.startswith("X_"):
                    continue
                raw.setdefault(key[2:], []).append(
                    np.asarray(data[key], dtype=np.float32)
                )
    if not rows:
        raise FileNotFoundError(f"No feature caches found in {output / 'features'}")
    frame = pd.concat(rows, ignore_index=True)
    frame = frame.merge(splits, on="subject_id", validate="many_to_one")
    frame["weight"] = subject_equal_weights(
        frame.subject_id.to_numpy(dtype=str)
    )
    features = {
        key: np.concatenate(values, axis=0) for key, values in raw.items()
    }
    if any(len(matrix) != len(frame) for matrix in features.values()):
        raise ValueError("Feature cache rows do not align")
    banks = {}
    for family in FAMILIES:
        for candidate in candidate_names(cfg):
            banks[(family, candidate)] = _bank(
                features, candidate, family
            )
    return FlankerData(
        frame=frame,
        banks=banks,
        candidates=candidate_names(cfg),
        splits=splits,
    )


def split_masks(data: FlankerData) -> tuple[np.ndarray, np.ndarray]:
    development = data.frame.split.eq("development").to_numpy()
    holdout = data.frame.split.eq("holdout").to_numpy()
    if development.sum() == 0 or holdout.sum() == 0:
        raise ValueError("Both development and holdout trials are required")
    return development, holdout
