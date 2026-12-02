#!/usr/bin/env python
"""Unsupervised clustering of TDbrain ECMAD components.

Research question: does ECMAD preprocessing (specific / coherent / combo at five
phase-gate levels) yield a clustering structure that better matches the expected
phenotype grouping than Raw EEG?

The script has four resumable stages:

    extract  -> per-recording frequency + connectivity features
    cluster  -> per-condition k selection and clustering at subject/recording level
    stats    -> bootstrap, permutation, stability and paired tests
    report   -> figures and a systematic markdown report

Examples
--------
    conda run -n eeg_pipeline python scripts/29_cluster_tdbrain_ec.py --stage all
    conda run -n eeg_pipeline python scripts/29_cluster_tdbrain_ec.py --stage extract --workers 48
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg_bg.config.settings import load_config  # noqa: E402
from eeg_bg.clustering import features as feat_mod  # noqa: E402
from eeg_bg.clustering.metadata import (  # noqa: E402
    annotate_labels,
    load_subject_metadata,
)
from eeg_bg.clustering.evaluation import (  # noqa: E402
    cluster_composition,
    cluster_enrichment,
    confusion_counts,
    external_metrics,
    hopkins_statistic,
    internal_metrics,
    linear_probe,
    true_label_geometry,
)
from eeg_bg.clustering.pipeline import (  # noqa: E402
    build_feature_matrix,
    cluster_agreement,
    condition_feature_names,
    condition_list,
    kmeans_diagnostics,
    load_feature_records,
    run_kmeans,
    run_spectral,
    seed_stability,
    spectral_eigengap,
    standardize_and_pca,
)
from eeg_bg.clustering.stats import (  # noqa: E402
    benjamini_hochberg,
    bootstrap_ci_metric,
    cohens_d_paired,
    friedman_test,
    holm,
    paired_bootstrap_diff,
    permutation_test,
    spearman_phase_trend,
    wilcoxon_paired,
)
from sklearn.metrics import (  # noqa: E402
    adjusted_rand_score,
    normalized_mutual_info_score,
)

STAGE_CHOICES = [
    "extract", "cluster", "stats", "connectivity", "metadata", "report", "all"
]
LEVELS = ["subject", "recording"]


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _json_dump(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, sort_keys=True, default=str)


def _json_load(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _safe_key(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _subject_from_key(key: str) -> str:
    return key.split("_ses-")[0]


def _session_from_key(key: str) -> str:
    match = re.search(r"_ses-(\d+)", key)
    return f"ses-{match.group(1)}" if match else "ses-1"


_KEY_RE = re.compile(r"(sub-\d+_ses-\d+)")


def _recording_key(filename: str) -> str | None:
    match = _KEY_RE.search(filename)
    return match.group(1) if match else None


# ---------------------------------------------------------------------------
# Configuration and discovery
# ---------------------------------------------------------------------------

def _require(cfg: dict, key: str, default=None):
    value = cfg.get(key, default)
    if value is None:
        raise KeyError(f"missing required config key: {key}")
    return value


def _extract_params(cfg: dict) -> dict:
    tcfg = cfg["tdbrain"]
    return {
        "channels": list(tcfg["channels"]),
        "sfreq": float(tcfg["sfreq"]),
        "bandpass_hz": [float(v) for v in tcfg["bandpass_hz"]],
        "epoch_sec": float(tcfg["epoch_sec"]),
        "artifact_threshold_uv": float(tcfg["artifact_threshold_uv"]),
        "min_good_epochs": int(tcfg["min_good_epochs"]),
        "psd_nperseg_sec": float(tcfg["psd_nperseg_sec"]),
        "psd_overlap": float(tcfg["psd_overlap"]),
        "bands": {k: [float(v[0]), float(v[1])] for k, v in tcfg["bands"].items()},
        "phases": list(tcfg["phases"]),
        "cohorts": {
            k: {
                "raw_subdir": v["raw_subdir"],
                "phase_prefix": v.get("phase_prefix", ""),
                "label": v["label"],
            }
            for k, v in tcfg["cohorts"].items()
        },
    }


def _extraction_fingerprint(cfg: dict) -> dict:
    params = _extract_params(cfg)
    return {
        "params": params,
        "indication_map": cfg["tdbrain"].get("indication_map", {}),
        "feature_code_sha256": _sha256_file(
            Path(feat_mod.__file__).resolve()
        ),
        "git_commit": _git_commit(),
        "feature_dim": len(feat_mod.FEATURE_NAMES),
    }


def discover_recordings(cfg: dict) -> list[dict]:
    root = Path(os.path.expanduser(cfg["paths"]["data_root"]))
    tcfg = cfg["tdbrain"]
    phases = list(tcfg["phases"])
    recordings: dict[str, dict] = {}
    for cohort_name, cohort_cfg in tcfg["cohorts"].items():
        raw_dir = root / cohort_name / cohort_cfg["raw_subdir"]
        if not raw_dir.is_dir():
            raise FileNotFoundError(raw_dir)
        raw_files = [
            path
            for path in sorted(raw_dir.iterdir())
            if path.suffix.lower() in (".edf", ".bdf")
            and not re.search(r"_(specific|coherent)\.edf$", path.name)
        ]
        for raw_path in raw_files:
            key = _recording_key(raw_path.name)
            if key is None:
                continue
            files = {"raw": str(raw_path)}
            complete = True
            for phase in phases:
                phase_dir = root / cohort_name / (
                    f"{cohort_cfg.get('phase_prefix', '')}{phase}"
                )
                specific = sorted(phase_dir.glob(f"{key}*_specific.edf"))
                coherent = sorted(phase_dir.glob(f"{key}*_coherent.edf"))
                if not specific or not coherent:
                    complete = False
                    break
                files[f"{phase}_specific"] = str(specific[0])
                files[f"{phase}_coherent"] = str(coherent[0])
            if not complete:
                continue
            subject = _subject_from_key(key)
            recordings[key] = {
                "key": key,
                "cohort": cohort_name,
                "cohort_label": cohort_cfg["label"],
                "subject": subject,
                "session": _session_from_key(key),
                "indication": cfg["tdbrain"].get("indication_map", {}).get(
                    subject, ""
                ),
                "files": files,
            }
    return sorted(recordings.values(), key=lambda item: item["key"])


def _normalise_subject_value(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        return f"sub-{int(value)}"
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return f"sub-{int(value)}"
    text = str(value).strip()
    if not text:
        return None
    match = re.search(r"(sub-\d+)", text)
    if match:
        return match.group(1)
    if text.isdigit():
        return f"sub-{text}"
    return None


def load_indication_map(path: str | Path) -> dict[str, str]:
    """Best-effort parser for TDBRAIN_participants_V3.1.xlsx.

    The workbook is optional; when present, its ``indication`` column is mapped
    to subject IDs for the fine-label metadata stage.
    """
    try:
        frame = pd.read_excel(path)
    except Exception as exc:  # pragma: no cover - data-dependent
        print(f"[warn] could not read {path}: {exc}")
        return {}
    indication_col = next(
        (col for col in frame.columns if "indication" in str(col).lower()), None
    )
    subject_col = next(
        (
            col
            for col in frame.columns
            if str(col).lower().strip()
            in ("participant_id", "subject", "subject_id", "sub", "sub_id")
        ),
        None,
    )
    if indication_col is None or subject_col is None:
        print(
            "[warn] participants workbook lacks a usable indication/subject column"
        )
        return {}
    mapping = {}
    for _, row in frame.iterrows():
        subject = _normalise_subject_value(row[subject_col])
        if subject is None:
            continue
        indication = row[indication_col]
        if pd.isna(indication):
            indication = "Unknown"
        mapping[subject] = str(indication).strip()
    return mapping


# ---------------------------------------------------------------------------
# Stage 1: feature extraction
# ---------------------------------------------------------------------------

def _extract_worker(task: tuple[dict, dict, str]) -> dict:
    recording, params, output_dir = task
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import mne

    mne.set_log_level("ERROR")
    start = time.time()
    try:
        signals = {}
        for name, path in recording["files"].items():
            raw = mne.io.read_raw(path, preload=True, verbose="ERROR")
            raw.pick(params["channels"])
            if abs(raw.info["sfreq"] - params["sfreq"]) > 1e-6:
                raw.resample(params["sfreq"], verbose="ERROR")
            raw.filter(
                params["bandpass_hz"][0],
                params["bandpass_hz"][1],
                verbose="ERROR",
            )
            # EDF/BDF are read in volts; all features are computed in µV.
            signals[name] = raw.get_data().astype(np.float64) * 1e6
            del raw
        min_times = min(array.shape[1] for array in signals.values())
        for name in list(signals):
            signals[name] = signals[name][:, :min_times]
        epoch_samples = int(round(params["epoch_sec"] * params["sfreq"]))
        nperseg = int(round(params["psd_nperseg_sec"] * params["sfreq"]))
        noverlap = int(round(nperseg * params["psd_overlap"]))
        result = feat_mod.extract_recording_features(
            signals,
            sfreq=params["sfreq"],
            epoch_samples=epoch_samples,
            artifact_threshold_uv=params["artifact_threshold_uv"],
            min_good_epochs=params["min_good_epochs"],
            nperseg=nperseg,
            noverlap=noverlap,
        )
        arrays = {
            "key": np.array(recording["key"]),
            "cohort": np.array(recording["cohort"]),
            "cohort_label": np.array(recording["cohort_label"]),
            "subject": np.array(recording["subject"]),
            "session": np.array(recording["session"]),
            "indication": np.array(recording.get("indication", "")),
            "n_epochs": np.array(result["n_epochs"]),
            "n_good": np.array(result["n_good"]),
            "use_good": np.array(result["use_good"]),
            "bad_epochs": result["bad_epochs"],
        }
        for name, value in result.items():
            if name in ("n_epochs", "n_good", "use_good", "bad_epochs"):
                continue
            arrays[name] = value
        output_path = Path(output_dir) / f"{_safe_key(recording['key'])}.npz"
        np.savez_compressed(output_path, **arrays)
        return {
            "key": recording["key"],
            "status": "ok",
            "n_epochs": int(result["n_epochs"]),
            "n_good": int(result["n_good"]),
            "seconds": time.time() - start,
        }
    except Exception as exc:  # pragma: no cover - per-file data issues
        return {
            "key": recording["key"],
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "seconds": time.time() - start,
        }


def run_extract(cfg: dict, args) -> None:
    results_dir = Path(cfg["paths"]["results_dir"])
    output_dir = results_dir / "features" / "recordings"
    output_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = _extraction_fingerprint(cfg)
    fingerprint_path = results_dir / "features" / "fingerprint.json"
    if fingerprint_path.exists():
        previous = _json_load(fingerprint_path)
        if previous != fingerprint and not args.force:
            raise RuntimeError(
                "feature extraction settings changed; rerun with --force"
            )
    _json_dump(fingerprint_path, fingerprint)

    recordings = discover_recordings(cfg)
    if args.limit:
        recordings = recordings[: args.limit]
    params = _extract_params(cfg)
    tasks = []
    skipped = 0
    for recording in recordings:
        output_path = output_dir / f"{_safe_key(recording['key'])}.npz"
        if output_path.exists() and not args.force:
            skipped += 1
            continue
        tasks.append((recording, params, str(output_dir)))
    print(
        f"[extract] {len(tasks)} recordings to process, {skipped} cached "
        f"-> {output_dir}"
    )
    failures = []
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_extract_worker, task): task for task in tasks}
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            if result["status"] != "ok":
                failures.append(result)
                print(f"[extract] FAILED {result['key']}: {result.get('error')}")
            if index % 50 == 0 or index == len(tasks):
                elapsed = time.time() - started
                print(
                    f"[extract] {index}/{len(tasks)}  elapsed={elapsed/60:.1f} min"
                )
    if failures:
        pd.DataFrame(failures).to_csv(
            results_dir / "features" / "extraction_failures.csv", index=False
        )
    metadata = []
    for recording in recordings:
        path = output_dir / f"{_safe_key(recording['key'])}.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as data:
            metadata.append(
                {
                    "key": recording["key"],
                    "cohort": str(data["cohort"]),
                    "cohort_label": str(data["cohort_label"]),
                    "subject": str(data["subject"]),
                    "session": str(data["session"]),
                    "n_epochs": int(data["n_epochs"]),
                    "n_good": int(data["n_good"]),
                    "use_good": bool(data["use_good"]),
                }
            )
    pd.DataFrame(metadata).to_csv(
        results_dir / "features" / "recordings_index.csv", index=False
    )
    print(
        f"[extract] done: {len(metadata)} usable recordings, "
        f"{len(failures)} failures"
    )


# ---------------------------------------------------------------------------
# Label schemes and metric helpers
# ---------------------------------------------------------------------------

def _label_schemes(meta: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Return label arrays for the three evaluation schemes.

    Each value is (labels, subset_mask).  ``subset_mask`` is None when all rows
    participate.
    """
    cohort = meta["cohort"].astype(str).to_numpy()
    label_map = {"Control": 0, "MDD": 1, "Non-MDD": 2}
    y_three = np.array([label_map.get(value, -1) for value in cohort])
    y_binary = (cohort != "Control").astype(int)
    mdd_mask = np.isin(cohort, ["MDD", "Non-MDD"])
    y_mdd = (cohort == "MDD").astype(int)
    schemes = {
        "three": (y_three, None),
        "binary": (y_binary, None),
        "mdd": (y_mdd, mdd_mask),
    }
    if "indication" in meta.columns:
        indications = (
            meta["indication"].astype(str).replace("", "Unknown").to_numpy()
        )
        known = sorted(set(indications))
        if len(known) > 1:
            fine_map = {value: index for index, value in enumerate(known)}
            schemes["fine"] = (
                np.array([fine_map[value] for value in indications]),
                None,
            )
    return schemes


def _metrics_for_labels(
    Z: np.ndarray,
    labels: np.ndarray,
    meta: pd.DataFrame,
) -> dict:
    schemes = _label_schemes(meta)
    out = {}
    for scheme, (y, mask) in schemes.items():
        if mask is None:
            y_use, labels_use, z_use = y, labels, Z
        else:
            y_use, labels_use, z_use = y[mask], labels[mask], Z[mask]
        if len(y_use) < 4 or len(np.unique(y_use)) < 2:
            continue
        out.update(external_metrics(y_use, labels_use, prefix=f"{scheme}_"))
        out.update(true_label_geometry(z_use, y_use, prefix=f"{scheme}_"))
    if len(np.unique(schemes["three"][0])) > 1:
        out.update(linear_probe(Z, schemes["three"][0], prefix="three_"))
    if len(np.unique(schemes["binary"][0])) > 1:
        out.update(linear_probe(Z, schemes["binary"][0], prefix="binary_"))
    out.update(internal_metrics(Z, labels))
    out["hopkins"] = hopkins_statistic(Z)
    return out


# ---------------------------------------------------------------------------
# Stage 2: clustering
# ---------------------------------------------------------------------------

def _selected_k(
    condition_name: str,
    algorithm: str,
    diagnostics: dict,
    eigengap_k: int,
    primary_k: int,
) -> int:
    if algorithm == "kmeans":
        return int(diagnostics["knee_k"])
    return int(eigengap_k)


def _standardize_blocks(
    X: np.ndarray,
    block_slices: list[tuple[str, int, int]],
) -> np.ndarray:
    from sklearn.preprocessing import StandardScaler

    scaled = StandardScaler().fit_transform(X)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
    for _, start, stop in block_slices:
        width = stop - start
        if width > 0:
            scaled[:, start:stop] /= np.sqrt(width)
    return scaled


def _run_one_condition(
    records: list[dict],
    condition,
    level: str,
    cfg: dict,
    use_good: bool = True,
) -> dict:
    tcfg = cfg["tdbrain"]
    primary_k = int(tcfg["primary_k"])
    n_components = int(tcfg["pca_components"])
    k_range = list(tcfg["k_range"])
    spectral_neighbors = int(tcfg["spectral_n_neighbors"])
    random_state = int(tcfg["random_state"])

    X, meta, block_slices = build_feature_matrix(
        records, condition, level=level, use_good=use_good
    )
    Z, pca, scaler = standardize_and_pca(
        X, block_slices, n_components=n_components, random_state=random_state
    )
    diagnostics = kmeans_diagnostics(Z, k_range, random_state=random_state)
    eigengap_k, eigenvalues = spectral_eigengap(
        Z, k_max=max(k_range), n_neighbors=spectral_neighbors
    )
    kmeans_k = int(diagnostics["knee_k"])
    spectral_k = int(eigengap_k)

    result = {
        "X": X,
        "Z": Z,
        "meta": meta,
        "pca": pca,
        "scaler": scaler,
        "block_slices": block_slices,
        "diagnostics": diagnostics,
        "eigengap_k": spectral_k,
        "eigenvalues": eigenvalues,
        "kmeans_k": kmeans_k,
        "labels": {},
        "metrics": [],
    }

    for algorithm in ("kmeans", "spectral"):
        selected = kmeans_k if algorithm == "kmeans" else spectral_k
        for k_type, k in (("k3", primary_k), ("selected", selected)):
            if k < 2 or k >= len(meta):
                continue
            if algorithm == "kmeans":
                labels = run_kmeans(Z, k, random_state=random_state)
            else:
                labels = run_spectral(
                    Z, k, n_neighbors=spectral_neighbors,
                    random_state=random_state,
                )
            key = f"{algorithm}_{k_type}"
            result["labels"][key] = labels
            metrics = _metrics_for_labels(Z, labels, meta)
            row = {
                "level": level,
                "condition": condition.name,
                "phase": condition.phase or "",
                "branch": condition.branch,
                "algorithm": algorithm,
                "k_type": k_type,
                "k": int(k),
                "n_samples": len(meta),
                "pca_components": int(Z.shape[1]),
                "pca_explained_variance": float(
                    pca.explained_variance_ratio_.sum()
                ),
            }
            row.update(metrics)
            result["metrics"].append(row)

    result["seed_stability"] = {
        algorithm: seed_stability(
            Z,
            algorithm,
            primary_k,
            n_runs=10,
            n_neighbors=spectral_neighbors,
            random_state=random_state,
        )
        for algorithm in ("kmeans", "spectral")
    }
    result["kmeans_k"] = kmeans_k
    result["spectral_k"] = spectral_k
    result["diagnostics_table"] = diagnostics["table"].assign(
        condition=condition.name,
        phase=condition.phase or "",
        branch=condition.branch,
        best_silhouette_k=diagnostics["best_silhouette_k"],
        knee_k=diagnostics["knee_k"],
        eigengap_k=eigengap_k,
    )
    return result


def run_cluster(cfg: dict, args) -> None:
    results_dir = Path(cfg["paths"]["results_dir"])
    features_dir = results_dir / "features" / "recordings"
    records = load_feature_records(str(features_dir))
    if not records:
        raise RuntimeError("no feature records; run --stage extract first")
    conditions = condition_list(cfg["tdbrain"]["phases"])
    random_state = int(cfg["tdbrain"]["random_state"])
    print(
        f"[cluster] {len(records)} recordings, {len(conditions)} conditions"
    )

    all_metrics = []
    all_k_selection = []
    all_seed_stability = []
    all_compositions = []
    all_enrichment = []
    all_labels = {}
    embedding_dir = results_dir / "embeddings"
    embedding_dir.mkdir(parents=True, exist_ok=True)

    for level in LEVELS:
        labels_meta = None
        level_metrics = []
        level_k = []
        level_seed = []
        level_comp = []
        level_enrich = []
        level_diag = []
        level_labels = {}
        for condition in conditions:
            print(f"[cluster] {level}: {condition.name}")
            started = time.time()
            result = _run_one_condition(records, condition, level, cfg)
            Z = result["Z"]
            meta = result["meta"]
            if labels_meta is None:
                labels_meta = meta.copy()
            level_metrics.extend(result["metrics"])
            all_metrics.extend(result["metrics"])
            krow = {
                "level": level,
                "condition": condition.name,
                "phase": condition.phase or "",
                "branch": condition.branch,
                "knee_k": result["kmeans_k"],
                "best_silhouette_k": int(
                    result["diagnostics"]["best_silhouette_k"]
                ),
                "eigengap_k": result["spectral_k"],
                "n_samples": len(meta),
                "pca_explained_variance": float(
                    result["pca"].explained_variance_ratio_.sum()
                ),
            }
            level_k.append(krow)
            all_k_selection.append(krow)
            level_diag.append(result["diagnostics_table"])
            for algorithm, value in result["seed_stability"].items():
                row = {
                    "level": level,
                    "condition": condition.name,
                    "algorithm": algorithm,
                    "seed_stability_ari": value,
                }
                level_seed.append(row)
                all_seed_stability.append(row)
            schemes = _label_schemes(meta)
            for algorithm in ("kmeans", "spectral"):
                labels = result["labels"][f"{algorithm}_k3"]
                level_labels[f"{condition.name}__{algorithm}__k3"] = labels
                labels_sel = result["labels"].get(f"{algorithm}_selected")
                if labels_sel is not None:
                    level_labels[f"{condition.name}__{algorithm}__selected"] = (
                        labels_sel
                    )
                phenotype_labels = meta["cohort"].astype(str).to_numpy()
                comp = cluster_composition(
                    labels, phenotype_labels, condition.name, algorithm
                )
                level_comp.append(comp)
                enrich = cluster_enrichment(labels, phenotype_labels)
                enrich.insert(0, "algorithm", algorithm)
                enrich.insert(0, "condition", condition.name)
                level_enrich.append(enrich)
            np.savez_compressed(
                embedding_dir / f"{level}_{condition.name}.npz",
                Z=Z.astype(np.float32),
                subjects=meta["subject"].to_numpy(),
                cohorts=meta["cohort"].to_numpy(),
                keys=meta.get("key", pd.Series(meta["subject"])).to_numpy(),
            )
            print(
                f"[cluster]   {level} {condition.name} done "
                f"({time.time()-started:.1f}s, kmeans_k={result['kmeans_k']}, "
                f"spectral_k={result['spectral_k']})"
            )

        labels_frame = labels_meta.copy()
        for name, labels in level_labels.items():
            labels_frame[name] = labels
        labels_frame.to_csv(
            results_dir / f"labels_{level}.csv", index=False
        )
        pd.DataFrame(level_metrics).to_csv(
            results_dir / f"metrics_{level}.csv", index=False
        )
        pd.DataFrame(level_k).to_csv(
            results_dir / f"k_selection_{level}.csv", index=False
        )
        pd.concat(level_diag, ignore_index=True).to_csv(
            results_dir / f"k_diagnostics_{level}.csv", index=False
        )
        pd.DataFrame(level_seed).to_csv(
            results_dir / f"seed_stability_{level}.csv", index=False
        )
        pd.concat(level_comp, ignore_index=True).to_csv(
            results_dir / f"cluster_composition_{level}.csv", index=False
        )
        pd.concat(level_enrich, ignore_index=True).to_csv(
            results_dir / f"cluster_enrichment_{level}.csv", index=False
        )
        all_labels[level] = labels_frame

    pd.DataFrame(all_metrics).to_csv(
        results_dir / "metrics_all_levels.csv", index=False
    )
    pd.DataFrame(all_k_selection).to_csv(
        results_dir / "k_selection.csv", index=False
    )
    pd.DataFrame(all_seed_stability).to_csv(
        results_dir / "seed_stability.csv", index=False
    )

    # ------------------------------------------------------------------
    # Sensitivity analyses at k = primary_k
    # ------------------------------------------------------------------
    print("[cluster] sensitivity analyses")
    sensitivity_rows = []
    for level in LEVELS:
        for condition in conditions:
            X, meta, block_slices = build_feature_matrix(
                records, condition, level=level, use_good=True
            )
            schemes = _label_schemes(meta)
            for pca_dims in [20, 30, 50, 75, 100, None]:
                if pca_dims is None:
                    Z_sens = _standardize_blocks(X, block_slices)
                else:
                    Z_sens, _, _ = standardize_and_pca(
                        X,
                        block_slices,
                        n_components=pca_dims,
                        random_state=random_state,
                    )
                for algorithm in ("kmeans", "spectral"):
                    if algorithm == "kmeans":
                        labels = run_kmeans(
                            Z_sens, int(cfg["tdbrain"]["primary_k"]),
                            random_state=random_state,
                        )
                    else:
                        labels = run_spectral(
                            Z_sens,
                            int(cfg["tdbrain"]["primary_k"]),
                            n_neighbors=int(
                                cfg["tdbrain"]["spectral_n_neighbors"]
                            ),
                            random_state=random_state,
                        )
                    metrics = external_metrics(
                        schemes["three"][0], labels, prefix="three_"
                    )
                    sensitivity_rows.append(
                        {
                            "analysis": "pca_dim",
                            "level": level,
                            "condition": condition.name,
                            "algorithm": algorithm,
                            "pca_dim": -1 if pca_dims is None else pca_dims,
                            "three_ari": metrics["three_ari"],
                            "three_nmi": metrics["three_nmi"],
                            "three_balanced_accuracy": metrics[
                                "three_balanced_accuracy"
                            ],
                        }
                    )
    pd.DataFrame(sensitivity_rows).to_csv(
        results_dir / "sensitivity_pca.csv", index=False
    )

    # Feature-family ablation: frequency-only, connectivity-only and a
    # scale-invariant variant without absolute log band power.
    feature_rows = []
    for level in LEVELS:
        for condition in conditions:
            X, meta, _ = build_feature_matrix(
                records, condition, level=level, use_good=True
            )
            names = condition_feature_names(condition)
            schemes = _label_schemes(meta)
            modes = {
                "frequency_only": [
                    index for index, name in enumerate(names) if "freq_" in name
                ],
                "connectivity_only": [
                    index for index, name in enumerate(names) if "conn_" in name
                ],
                "scale_invariant": [
                    index
                    for index, name in enumerate(names)
                    if "_logpow" not in name
                ],
            }
            for mode, indices in modes.items():
                if len(indices) < 2:
                    continue
                X_sub = X[:, indices]
                Z_sub, _, _ = standardize_and_pca(
                    X_sub,
                    [(mode, 0, X_sub.shape[1])],
                    n_components=int(cfg["tdbrain"]["pca_components"]),
                    random_state=random_state,
                )
                for algorithm in ("kmeans", "spectral"):
                    if algorithm == "kmeans":
                        labels = run_kmeans(
                            Z_sub,
                            int(cfg["tdbrain"]["primary_k"]),
                            random_state=random_state,
                        )
                    else:
                        labels = run_spectral(
                            Z_sub,
                            int(cfg["tdbrain"]["primary_k"]),
                            n_neighbors=int(
                                cfg["tdbrain"]["spectral_n_neighbors"]
                            ),
                            random_state=random_state,
                        )
                    metrics = external_metrics(
                        schemes["three"][0], labels, prefix="three_"
                    )
                    feature_rows.append(
                        {
                            "level": level,
                            "condition": condition.name,
                            "algorithm": algorithm,
                            "feature_mode": mode,
                            "n_features": int(len(indices)),
                            "three_ari": metrics["three_ari"],
                            "three_nmi": metrics["three_nmi"],
                            "three_balanced_accuracy": metrics[
                                "three_balanced_accuracy"
                            ],
                        }
                    )
    pd.DataFrame(feature_rows).to_csv(
        results_dir / "sensitivity_features.csv", index=False
    )

    artifact_rows = []
    for level in LEVELS:
        for condition in conditions:
            result = _run_one_condition(
                records, condition, level, cfg, use_good=False
            )
            for row in result["metrics"]:
                if row["k_type"] != "k3":
                    continue
                artifact_rows.append(
                    {
                        "level": level,
                        "condition": condition.name,
                        "algorithm": row["algorithm"],
                        "three_ari": row["three_ari"],
                        "three_nmi": row["three_nmi"],
                        "three_balanced_accuracy": row[
                            "three_balanced_accuracy"
                        ],
                        "n_samples": row["n_samples"],
                    }
                )
    pd.DataFrame(artifact_rows).to_csv(
        results_dir / "sensitivity_artifact.csv", index=False
    )

    k_rows = []
    for level in LEVELS:
        for condition in conditions:
            X, meta, block_slices = build_feature_matrix(
                records, condition, level=level, use_good=True
            )
            Z, _, _ = standardize_and_pca(
                X,
                block_slices,
                n_components=int(cfg["tdbrain"]["pca_components"]),
                random_state=random_state,
            )
            schemes = _label_schemes(meta)
            for k in range(2, int(max(cfg["tdbrain"]["k_range"])) + 1):
                for algorithm in ("kmeans", "spectral"):
                    if algorithm == "kmeans":
                        labels = run_kmeans(Z, k, random_state=random_state)
                    else:
                        labels = run_spectral(
                            Z,
                            k,
                            n_neighbors=int(
                                cfg["tdbrain"]["spectral_n_neighbors"]
                            ),
                            random_state=random_state,
                        )
                    metrics = external_metrics(
                        schemes["three"][0], labels, prefix="three_"
                    )
                    k_rows.append(
                        {
                            "level": level,
                            "condition": condition.name,
                            "algorithm": algorithm,
                            "k": k,
                            "three_ari": metrics["three_ari"],
                            "three_nmi": metrics["three_nmi"],
                            "three_balanced_accuracy": metrics[
                                "three_balanced_accuracy"
                            ],
                        }
                    )
    pd.DataFrame(k_rows).to_csv(
        results_dir / "sensitivity_k.csv", index=False
    )
    print("[cluster] done")


# ---------------------------------------------------------------------------
# Stage 3: statistical analysis
# ---------------------------------------------------------------------------

def _metric_functions() -> dict[str, callable]:
    from scipy.optimize import linear_sum_assignment

    def balanced_accuracy(y_true: np.ndarray, labels: np.ndarray) -> float:
        y_true = np.asarray(y_true)
        labels = np.asarray(labels)
        classes, clusters, cm = confusion_counts(y_true, labels)
        row_ind, col_ind = linear_sum_assignment(-cm)
        mapping = {clusters[c]: classes[r] for r, c in zip(row_ind, col_ind)}
        for cluster in clusters:
            if cluster in mapping:
                continue
            values, counts = np.unique(
                y_true[labels == cluster], return_counts=True
            )
            mapping[cluster] = values[np.argmax(counts)]
        mapped = np.array([mapping[label] for label in labels])
        recalls = [
            float(np.mean(mapped[y_true == cls] == cls))
            if np.any(y_true == cls) else np.nan
            for cls in classes
        ]
        return float(np.nanmean(recalls))

    return {
        "ari": adjusted_rand_score,
        "nmi": normalized_mutual_info_score,
        "balanced_accuracy": balanced_accuracy,
    }


def _paired_bootstrap_for_condition(
    y_true: np.ndarray,
    labels_a: np.ndarray,
    labels_b: np.ndarray,
    label_a: str,
    label_b: str,
    n_boot: int,
    random_state: int,
) -> list[dict]:
    rows = []
    for metric_name, metric_fn in _metric_functions().items():
        result = paired_bootstrap_diff(
            y_true,
            labels_a,
            labels_b,
            metric_fn,
            n_boot=n_boot,
            random_state=random_state,
        )
        result.update(
            {
                "metric": metric_name,
                "condition_a": label_a,
                "condition_b": label_b,
            }
        )
        rows.append(result)
    return rows


def run_stats(cfg: dict, args) -> None:
    results_dir = Path(cfg["paths"]["results_dir"])
    stats_dir = results_dir / "statistics"
    stats_dir.mkdir(parents=True, exist_ok=True)
    n_boot = int(cfg["tdbrain"]["n_bootstrap"])
    n_perm = int(cfg["tdbrain"]["n_permutations"])
    n_stability = int(cfg["tdbrain"]["n_stability"])
    stability_fraction = float(cfg["tdbrain"]["stability_fraction"])
    random_state = int(cfg["tdbrain"]["random_state"])
    phases = list(cfg["tdbrain"]["phases"])
    conditions = condition_list(phases)
    records = load_feature_records(str(results_dir / "features" / "recordings"))
    metric_fns = _metric_functions()

    for level in LEVELS:
        labels_frame = pd.read_csv(results_dir / f"labels_{level}.csv")
        meta = labels_frame[
            ["subject", "cohort"]
            + (["indication"] if "indication" in labels_frame else [])
        ].copy()
        schemes = _label_schemes(meta)
        print(f"[stats] {level}: bootstrap, permutation and paired tests")

        bootstrap_rows = []
        permutation_rows = []
        paired_rows = []
        for condition in conditions:
            for algorithm in ("kmeans", "spectral"):
                column = f"{condition.name}__{algorithm}__k3"
                if column not in labels_frame:
                    continue
                labels = labels_frame[column].to_numpy()
                for scheme, (y, mask) in schemes.items():
                    if mask is None:
                        y_use, labels_use = y, labels
                    else:
                        y_use, labels_use = y[mask], labels[mask]
                    for metric_name, metric_fn in metric_fns.items():
                        ci = bootstrap_ci_metric(
                            y_use,
                            labels_use,
                            metric_fn,
                            n_boot=n_boot,
                            random_state=random_state,
                        )
                        bootstrap_rows.append(
                            {
                                "level": level,
                                "condition": condition.name,
                                "phase": condition.phase or "",
                                "branch": condition.branch,
                                "algorithm": algorithm,
                                "scheme": scheme,
                                "metric": metric_name,
                                **ci,
                            }
                        )
                        perm = permutation_test(
                            y_use,
                            labels_use,
                            metric_fn,
                            n_perm=n_perm,
                            random_state=random_state,
                        )
                        permutation_rows.append(
                            {
                                "level": level,
                                "condition": condition.name,
                                "phase": condition.phase or "",
                                "branch": condition.branch,
                                "algorithm": algorithm,
                                "scheme": scheme,
                                "metric": metric_name,
                                **perm,
                            }
                        )
                # Paired comparisons against Raw, same algorithm/label scheme.
                raw_column = f"raw__{algorithm}__k3"
                if raw_column not in labels_frame:
                    continue
                raw_labels = labels_frame[raw_column].to_numpy()
                for scheme, (y, mask) in schemes.items():
                    if mask is None:
                        y_use, a, b = y, labels, raw_labels
                    else:
                        y_use, a, b = y[mask], labels[mask], raw_labels[mask]
                    paired_rows.extend(
                        _paired_bootstrap_for_condition(
                            y_use,
                            a,
                            b,
                            condition.name,
                            "raw",
                            n_boot,
                            random_state,
                        )
                    )
                    for row in paired_rows[-3:]:
                        row.update(
                            {
                                "level": level,
                                "condition": condition.name,
                                "phase": condition.phase or "",
                                "branch": condition.branch,
                                "algorithm": algorithm,
                                "scheme": scheme,
                            }
                        )

        bootstrap = pd.DataFrame(bootstrap_rows)
        permutation = pd.DataFrame(permutation_rows)
        paired = pd.DataFrame(paired_rows)
        for frame, p_col, q_col in (
            (permutation, "p_value", "q_value"),
            (paired, "p_value", "q_value"),
        ):
            frame[q_col] = np.nan
            for (algorithm, scheme, metric), group in frame.groupby(
                ["algorithm", "scheme", "metric"]
            ):
                frame.loc[group.index, q_col] = benjamini_hochberg(
                    group[p_col].to_numpy()
                )
        bootstrap.to_csv(stats_dir / f"bootstrap_ci_{level}.csv", index=False)
        permutation.to_csv(
            stats_dir / f"permutation_{level}.csv", index=False
        )
        paired.to_csv(stats_dir / f"paired_vs_raw_{level}.csv", index=False)

        # --------------------------------------------------------------
        # Bootstrap refit stability and paired Wilcoxon tests
        # --------------------------------------------------------------
        print(f"[stats] {level}: bootstrap refits ({n_stability} per condition)")
        replicate_rows = []
        for condition in conditions:
            X, meta_cond, block_slices = build_feature_matrix(
                records, condition, level=level, use_good=True
            )
            cond_schemes = _label_schemes(meta_cond)
            full_labels = {
                algorithm: labels_frame[
                    f"{condition.name}__{algorithm}__k3"
                ].to_numpy()
                for algorithm in ("kmeans", "spectral")
            }
            rng = np.random.default_rng(random_state)
            n = len(meta_cond)
            subset_size = max(20, int(round(n * stability_fraction)))
            for replicate in range(n_stability):
                idx = np.sort(rng.choice(n, size=subset_size, replace=False))
                Z_sub, _, _ = standardize_and_pca(
                    X[idx],
                    block_slices,
                    n_components=int(cfg["tdbrain"]["pca_components"]),
                    random_state=random_state + replicate,
                )
                for algorithm in ("kmeans", "spectral"):
                    if algorithm == "kmeans":
                        labels_sub = run_kmeans(
                            Z_sub,
                            int(cfg["tdbrain"]["primary_k"]),
                            random_state=random_state + replicate,
                        )
                    else:
                        labels_sub = run_spectral(
                            Z_sub,
                            int(cfg["tdbrain"]["primary_k"]),
                            n_neighbors=int(
                                cfg["tdbrain"]["spectral_n_neighbors"]
                            ),
                            random_state=random_state + replicate,
                        )
                    y_sub = cond_schemes["three"][0][idx]
                    metrics = external_metrics(
                        y_sub, labels_sub, prefix="three_"
                    )
                    consistency = cluster_agreement(
                        labels_sub, full_labels[algorithm][idx]
                    )
                    replicate_rows.append(
                        {
                            "level": level,
                            "condition": condition.name,
                            "phase": condition.phase or "",
                            "branch": condition.branch,
                            "algorithm": algorithm,
                            "replicate": replicate,
                            "n_samples": len(idx),
                            "three_ari": metrics["three_ari"],
                            "three_nmi": metrics["three_nmi"],
                            "three_balanced_accuracy": metrics[
                                "three_balanced_accuracy"
                            ],
                            "consistency_with_full_ari": consistency,
                        }
                    )
            print(f"[stats]   {level} {condition.name} done")

        replicates = pd.DataFrame(replicate_rows)
        replicates.to_csv(
            stats_dir / f"stability_replicates_{level}.csv", index=False
        )
        summary_rows = []
        for (condition_name, algorithm), group in replicates.groupby(
            ["condition", "algorithm"]
        ):
            row = {
                "level": level,
                "condition": condition_name,
                "algorithm": algorithm,
                "n_replicates": len(group),
            }
            for metric in (
                "three_ari",
                "three_nmi",
                "three_balanced_accuracy",
                "consistency_with_full_ari",
            ):
                row[f"{metric}_mean"] = float(group[metric].mean())
                row[f"{metric}_sd"] = float(group[metric].std(ddof=1))
            summary_rows.append(row)
        stability_summary = pd.DataFrame(summary_rows)
        stability_summary.to_csv(
            stats_dir / f"stability_summary_{level}.csv", index=False
        )

        # Wilcoxon tests on the paired replicate metrics (Raw vs treatment).
        wilcoxon_rows = []
        for algorithm in ("kmeans", "spectral"):
            raw_group = replicates[
                (replicates["condition"] == "raw")
                & (replicates["algorithm"] == algorithm)
            ].sort_values("replicate")
            for condition in conditions:
                if condition.branch == "raw":
                    continue
                group = replicates[
                    (replicates["condition"] == condition.name)
                    & (replicates["algorithm"] == algorithm)
                ].sort_values("replicate")
                if len(group) != len(raw_group):
                    continue
                for metric in ("three_ari", "three_nmi", "three_balanced_accuracy"):
                    result = wilcoxon_paired(
                        group[metric].to_numpy(), raw_group[metric].to_numpy()
                    )
                    result.update(
                        {
                            "level": level,
                            "condition": condition.name,
                            "algorithm": algorithm,
                            "metric": metric,
                        }
                    )
                    wilcoxon_rows.append(result)
        wilcoxon_frame = pd.DataFrame(wilcoxon_rows)
        if not wilcoxon_frame.empty:
            wilcoxon_frame["q_value"] = np.nan
            for (algorithm, metric), group in wilcoxon_frame.groupby(
                ["algorithm", "metric"]
            ):
                wilcoxon_frame.loc[group.index, "q_value"] = holm(
                    group["p_value"].fillna(1.0).to_numpy()
                )
        wilcoxon_frame.to_csv(
            stats_dir / f"stability_wilcoxon_{level}.csv", index=False
        )

        # Friedman test across all conditions on replicate ARI.
        friedman_rows = []
        for algorithm in ("kmeans", "spectral"):
            pivot = replicates[replicates["algorithm"] == algorithm].pivot(
                index="replicate", columns="condition", values="three_ari"
            )
            if pivot.shape[1] >= 3:
                result = friedman_test(pivot.to_numpy())
                result.update({"level": level, "algorithm": algorithm})
                friedman_rows.append(result)
        pd.DataFrame(friedman_rows).to_csv(
            stats_dir / f"friedman_{level}.csv", index=False
        )

        # --------------------------------------------------------------
        # Phase trends, branch contrasts and algorithm contrasts
        # --------------------------------------------------------------
        phase_rows = []
        metrics_frame = pd.read_csv(results_dir / f"metrics_{level}.csv")
        k3 = metrics_frame[metrics_frame["k_type"] == "k3"]
        for algorithm in ("kmeans", "spectral"):
            for branch in ("specific", "coherent", "combo"):
                subset = k3[
                    (k3["algorithm"] == algorithm) & (k3["branch"] == branch)
                ].copy()
                if subset.empty:
                    continue
                subset["phase_value"] = subset["phase"].astype(float)
                subset = subset.sort_values("phase_value")
                for metric in ("three_ari", "three_nmi", "three_balanced_accuracy"):
                    result = spearman_phase_trend(
                        subset["phase_value"].to_numpy(),
                        subset[metric].to_numpy(),
                        n_perm=2000,
                        random_state=random_state,
                    )
                    result.update(
                        {
                            "level": level,
                            "algorithm": algorithm,
                            "branch": branch,
                            "metric": metric,
                        }
                    )
                    phase_rows.append(result)
        pd.DataFrame(phase_rows).to_csv(
            stats_dir / f"phase_trends_{level}.csv", index=False
        )

        branch_rows = []
        for algorithm in ("kmeans", "spectral"):
            for phase in phases:
                for scheme, (y, mask) in schemes.items():
                    if mask is None:
                        y_use = y
                    else:
                        y_use = y[mask]
                    for a_branch, b_branch in (
                        ("specific", "coherent"),
                        ("specific", "combo"),
                        ("coherent", "combo"),
                    ):
                        a_name = f"{phase}_{a_branch}"
                        b_name = f"{phase}_{b_branch}"
                        a_col = f"{a_name}__{algorithm}__k3"
                        b_col = f"{b_name}__{algorithm}__k3"
                        if a_col not in labels_frame or b_col not in labels_frame:
                            continue
                        a = labels_frame[a_col].to_numpy()
                        b = labels_frame[b_col].to_numpy()
                        if mask is not None:
                            a, b = a[mask], b[mask]
                        rows = _paired_bootstrap_for_condition(
                            y_use, a, b, a_name, b_name,
                            n_boot, random_state,
                        )
                        for row in rows:
                            row.update(
                                {
                                    "level": level,
                                    "phase": phase,
                                    "algorithm": algorithm,
                                    "scheme": scheme,
                                }
                            )
                        branch_rows.extend(rows)
        branch_frame = pd.DataFrame(branch_rows)
        if not branch_frame.empty:
            branch_frame["q_value"] = np.nan
            for (algorithm, scheme, metric), group in branch_frame.groupby(
                ["algorithm", "scheme", "metric"]
            ):
                branch_frame.loc[group.index, "q_value"] = benjamini_hochberg(
                    group["p_value"].to_numpy()
                )
        branch_frame.to_csv(
            stats_dir / f"branch_contrasts_{level}.csv", index=False
        )

        algorithm_rows = []
        for condition in conditions:
            for scheme, (y, mask) in schemes.items():
                a_col = f"{condition.name}__kmeans__k3"
                b_col = f"{condition.name}__spectral__k3"
                if a_col not in labels_frame or b_col not in labels_frame:
                    continue
                a = labels_frame[a_col].to_numpy()
                b = labels_frame[b_col].to_numpy()
                y_use = y
                if mask is not None:
                    a, b, y_use = a[mask], b[mask], y[mask]
                rows = _paired_bootstrap_for_condition(
                    y_use, a, b, "kmeans", "spectral",
                    n_boot, random_state,
                )
                for row in rows:
                    row.update(
                        {
                            "level": level,
                            "condition": condition.name,
                            "scheme": scheme,
                        }
                    )
                algorithm_rows.extend(rows)
        algorithm_frame = pd.DataFrame(algorithm_rows)
        if not algorithm_frame.empty:
            algorithm_frame["q_value"] = np.nan
            for (scheme, metric), group in algorithm_frame.groupby(
                ["scheme", "metric"]
            ):
                algorithm_frame.loc[group.index, "q_value"] = benjamini_hochberg(
                    group["p_value"].to_numpy()
                )
        algorithm_frame.to_csv(
            stats_dir / f"algorithm_contrasts_{level}.csv", index=False
        )
        print(f"[stats] {level} done")

    print("[stats] done")


# ---------------------------------------------------------------------------
# Connectivity-dominant sensitivity analysis
# ---------------------------------------------------------------------------

def run_connectivity_sensitivity(cfg: dict, args) -> None:
    """Focused follow-up suggested by the feature-family ablation.

    The primary pipeline gives each feature block equal total variance, which
    boosts the 264 frequency features relative to the 2,310 connectivity
    features.  Here we compare equal-per-feature weighting, connectivity-only
    and connectivity sub-metrics, and quantify the robustness of the strongest
    solution (0.02 rad coherent, spectral clustering).
    """
    results_dir = Path(cfg["paths"]["results_dir"])
    records = load_feature_records(str(results_dir / "features" / "recordings"))
    phases = list(cfg["tdbrain"]["phases"])
    conditions = {condition.name: condition for condition in condition_list(phases)}
    random_state = int(cfg["tdbrain"]["random_state"])
    primary_k = int(cfg["tdbrain"]["primary_k"])
    n_components = int(cfg["tdbrain"]["pca_components"])
    n_neighbors = int(cfg["tdbrain"]["spectral_n_neighbors"])
    focus = [
        "raw", "0.02_specific", "0.02_coherent", "0.05_coherent",
        "0.1_coherent", "0.02_combo", "3.1_specific",
    ]
    modes = [
        "all_block", "all_equal", "frequency_only", "connectivity_only",
        "coherence_only", "wpli_only", "scale_invariant",
    ]

    def subset_indices(mode: str, names: list[str], n_features: int) -> list[int]:
        if mode in ("all_block", "all_equal"):
            return list(range(n_features))
        if mode == "frequency_only":
            return [i for i, name in enumerate(names) if "freq_" in name]
        if mode == "connectivity_only":
            return [i for i, name in enumerate(names) if "conn_" in name]
        if mode == "coherence_only":
            return [i for i, name in enumerate(names) if name.endswith("_coh")]
        if mode == "wpli_only":
            return [i for i, name in enumerate(names) if name.endswith("_wpli")]
        if mode == "scale_invariant":
            return [i for i, name in enumerate(names) if "_logpow" not in name]
        raise ValueError(mode)

    rows = []
    composition_rows = []
    for level in LEVELS:
        for condition_name in focus:
            condition = conditions[condition_name]
            X, meta, block_slices = build_feature_matrix(
                records, condition, level=level, use_good=True
            )
            names = condition_feature_names(condition)
            phenotype = meta["cohort"].astype(str).to_numpy()
            y = _label_schemes(meta)["three"][0]
            for mode in modes:
                indices = subset_indices(mode, names, X.shape[1])
                if len(indices) < 2:
                    continue
                if mode == "all_block":
                    Z, _, _ = standardize_and_pca(
                        X, block_slices, n_components=n_components,
                        random_state=random_state,
                    )
                else:
                    X_sub = X[:, indices]
                    Z, _, _ = standardize_and_pca(
                        X_sub, [(mode, 0, X_sub.shape[1])],
                        n_components=n_components, random_state=random_state,
                    )
                labels = run_spectral(
                    Z, primary_k, n_neighbors=n_neighbors,
                    random_state=random_state,
                )
                metrics = external_metrics(y, labels, prefix="three_")
                rows.append(
                    {
                        "level": level,
                        "condition": condition_name,
                        "mode": mode,
                        "n_features": int(len(indices)),
                        "three_ari": metrics["three_ari"],
                        "three_nmi": metrics["three_nmi"],
                        "three_balanced_accuracy": metrics[
                            "three_balanced_accuracy"
                        ],
                        "three_purity": metrics["three_purity"],
                    }
                )
                if (
                    level == "subject"
                    and condition_name == "0.02_coherent"
                    and mode == "connectivity_only"
                ):
                    composition = cluster_composition(
                        labels, phenotype, condition_name, "spectral"
                    )
                    composition_rows.append(composition)
            print(
                f"[connectivity] {level} {condition_name} done", flush=True
            )

    pd.DataFrame(rows).to_csv(
        results_dir / "connectivity_sensitivity.csv", index=False
    )
    if composition_rows:
        pd.concat(composition_rows, ignore_index=True).to_csv(
            results_dir / "connectivity_composition.csv", index=False
        )

    # Robustness of the strongest solution: 0.02 rad coherent, connectivity
    # features, subject level, spectral clustering.
    condition = conditions["0.02_coherent"]
    X, meta, _ = build_feature_matrix(
        records, condition, level="subject", use_good=True
    )
    names = condition_feature_names(condition)
    indices = [i for i, name in enumerate(names) if "conn_" in name]
    X_sub = X[:, indices]
    y = _label_schemes(meta)["three"][0]
    robustness_rows = []

    def record(setting: str, labels: np.ndarray, analysis: str) -> None:
        metrics = external_metrics(y, labels, prefix="three_")
        robustness_rows.append(
            {
                "analysis": analysis,
                "setting": setting,
                "three_ari": metrics["three_ari"],
                "three_nmi": metrics["three_nmi"],
                "three_balanced_accuracy": metrics["three_balanced_accuracy"],
            }
        )

    for pca_dim in [10, 20, 30, 50, 75, 100]:
        Z, _, _ = standardize_and_pca(
            X_sub, [("conn", 0, X_sub.shape[1])],
            n_components=pca_dim, random_state=random_state,
        )
        labels = run_spectral(
            Z, primary_k, n_neighbors=n_neighbors, random_state=random_state
        )
        record(f"pca_dim={pca_dim}", labels, "pca_dim")
    # No-PCA high-dimensional control.
    from sklearn.preprocessing import StandardScaler

    Z_no_pca = StandardScaler().fit_transform(X_sub)
    Z_no_pca = np.nan_to_num(
        Z_no_pca, nan=0.0, posinf=0.0, neginf=0.0
    ) / np.sqrt(X_sub.shape[1])
    record(
        "pca_dim=none",
        run_spectral(
            Z_no_pca, primary_k, n_neighbors=n_neighbors,
            random_state=random_state,
        ),
        "pca_dim",
    )

    Z50, _, _ = standardize_and_pca(
        X_sub, [("conn", 0, X_sub.shape[1])],
        n_components=n_components, random_state=random_state,
    )
    for neighbors in [5, 10, 15, 20, 30, 50]:
        record(
            f"n_neighbors={neighbors}",
            run_spectral(
                Z50, primary_k, n_neighbors=neighbors,
                random_state=random_state,
            ),
            "n_neighbors",
        )

    seed_labels = []
    for seed in range(10):
        seed_labels.append(
            run_spectral(
                Z50, primary_k, n_neighbors=n_neighbors, random_state=seed
            )
        )
    agreements = [
        cluster_agreement(seed_labels[i], seed_labels[j])
        for i in range(len(seed_labels))
        for j in range(i + 1, len(seed_labels))
    ]
    seed_metrics = [
        external_metrics(y, labels, prefix="three_")
        for labels in seed_labels
    ]
    robustness_rows.append(
        {
            "analysis": "seed",
            "setting": "10 seeds",
            "three_ari": float(np.mean([m["three_ari"] for m in seed_metrics])),
            "three_nmi": float(np.mean([m["three_nmi"] for m in seed_metrics])),
            "three_balanced_accuracy": float(
                np.mean([m["three_balanced_accuracy"] for m in seed_metrics])
            ),
            "seed_pairwise_ari": float(np.mean(agreements)),
        }
    )

    rng = np.random.default_rng(random_state)
    n = len(X_sub)
    full_labels = run_spectral(
        Z50, primary_k, n_neighbors=n_neighbors, random_state=random_state
    )
    bootstrap_ari = []
    bootstrap_consistency = []
    bootstrap_balanced = []
    for replicate in range(20):
        idx = np.sort(
            rng.choice(n, size=int(0.8 * n), replace=False)
        )
        Z_boot, _, _ = standardize_and_pca(
            X_sub[idx], [("conn", 0, X_sub.shape[1])],
            n_components=n_components,
            random_state=random_state + replicate,
        )
        labels_boot = run_spectral(
            Z_boot, primary_k, n_neighbors=n_neighbors,
            random_state=random_state + replicate,
        )
        metrics_boot = external_metrics(
            y[idx], labels_boot, prefix="three_"
        )
        bootstrap_ari.append(metrics_boot["three_ari"])
        bootstrap_balanced.append(metrics_boot["three_balanced_accuracy"])
        bootstrap_consistency.append(
            cluster_agreement(labels_boot, full_labels[idx])
        )
    robustness_rows.append(
        {
            "analysis": "bootstrap_80pct",
            "setting": "20 replicates",
            "three_ari": float(np.mean(bootstrap_ari)),
            "three_nmi": float("nan"),
            "three_balanced_accuracy": float(np.mean(bootstrap_balanced)),
            "seed_pairwise_ari": float(np.mean(bootstrap_consistency)),
        }
    )

    # KMeans comparison and graph connectivity.
    record(
        "kmeans_k3",
        run_kmeans(Z50, primary_k, random_state=random_state),
        "algorithm",
    )
    from scipy.sparse.csgraph import connected_components
    from sklearn.neighbors import kneighbors_graph

    adjacency = kneighbors_graph(
        Z50, n_neighbors=n_neighbors, mode="connectivity", include_self=False
    )
    adjacency = adjacency.maximum(adjacency.T)
    n_components_graph, _ = connected_components(adjacency, directed=False)
    robustness_rows.append(
        {
            "analysis": "graph",
            "setting": f"n_neighbors={n_neighbors}",
            "three_ari": float("nan"),
            "three_nmi": float("nan"),
            "three_balanced_accuracy": float("nan"),
            "connected_components": int(n_components_graph),
        }
    )
    pd.DataFrame(robustness_rows).to_csv(
        results_dir / "connectivity_robustness.csv", index=False
    )

    # Paired bootstrap contrasts for the strongest solution.
    def labels_for(condition_name: str, mode: str) -> np.ndarray:
        cond = conditions[condition_name]
        Xc, metac, blocksc = build_feature_matrix(
            records, cond, level="subject", use_good=True
        )
        namesc = condition_feature_names(cond)
        if mode == "all_block":
            Zc, _, _ = standardize_and_pca(
                Xc, blocksc, n_components=n_components,
                random_state=random_state,
            )
        else:
            idx = subset_indices(mode, namesc, Xc.shape[1])
            Xc_sub = Xc[:, idx]
            Zc, _, _ = standardize_and_pca(
                Xc_sub, [(mode, 0, Xc_sub.shape[1])],
                n_components=n_components, random_state=random_state,
            )
        return run_spectral(
            Zc, primary_k, n_neighbors=n_neighbors,
            random_state=random_state,
        )

    y_stats = _label_schemes(meta)["three"][0]
    labels_raw_conn = labels_for("raw", "connectivity_only")
    labels_05_conn = labels_for("0.05_coherent", "connectivity_only")
    labels_all_equal = labels_for("0.02_coherent", "all_equal")
    labels_all_block = labels_for("0.02_coherent", "all_block")
    comparisons = [
        (full_labels, labels_raw_conn, "0.02_coherent_conn", "raw_conn"),
        (full_labels, labels_05_conn, "0.02_coherent_conn", "0.05_coherent_conn"),
        (full_labels, labels_all_equal, "0.02_coherent_conn", "0.02_coherent_all_equal"),
        (
            full_labels,
            labels_all_block,
            "0.02_coherent_conn",
            "0.02_coherent_all_block_primary",
        ),
    ]
    stats_rows = []
    for labels_a, labels_b, name_a, name_b in comparisons:
        for metric_name, metric_fn in (
            ("ari", adjusted_rand_score),
            ("nmi", normalized_mutual_info_score),
        ):
            result = paired_bootstrap_diff(
                y_stats, labels_a, labels_b, metric_fn,
                n_boot=2000, random_state=random_state,
            )
            result.update(
                {
                    "condition_a": name_a,
                    "condition_b": name_b,
                    "metric": metric_name,
                }
            )
            stats_rows.append(result)
        balanced = paired_bootstrap_diff(
            y_stats,
            labels_a,
            labels_b,
            lambda yy, ll: external_metrics(yy, ll)["balanced_accuracy"],
            n_boot=2000,
            random_state=random_state,
        )
        balanced.update(
            {
                "condition_a": name_a,
                "condition_b": name_b,
                "metric": "balanced_accuracy",
            }
        )
        stats_rows.append(balanced)
        perm = permutation_test(
            y_stats, labels_a, adjusted_rand_score,
            n_perm=2000, random_state=random_state,
        )
        stats_rows.append(
            {
                "condition_a": name_a,
                "condition_b": name_b,
                "metric": "ari_permutation",
                "mean_diff": perm["observed"],
                "ci_low": perm["null_mean"],
                "ci_high": perm["null_sd"],
                "p_value": perm["p_value"],
            }
        )
    pd.DataFrame(stats_rows).to_csv(
        results_dir / "connectivity_stats.csv", index=False
    )
    print("[connectivity] done")



# ---------------------------------------------------------------------------
# Fine indication labels (xlsx + Non-MDD manifest)
# ---------------------------------------------------------------------------

def _fine_schemes(meta: pd.DataFrame) -> dict:
    """Return fine-label schemes with labels, masks and class names."""
    schemes = {}
    family = meta["diagnosis_family"].astype(str).to_numpy()
    family_mask = family != "Unknown"
    family_classes = sorted(set(family[family_mask]))
    family_map = {value: index for index, value in enumerate(family_classes)}
    schemes["family"] = (
        np.array([family_map.get(value, -1) for value in family]),
        family_mask,
        family_classes,
    )
    top = meta["indication_top"].astype(str).to_numpy()
    top_mask = top != "Unknown"
    top_classes = sorted(set(top[top_mask]))
    top_map = {value: index for index, value in enumerate(top_classes)}
    schemes["top"] = (
        np.array([top_map.get(value, -1) for value in top]),
        top_mask,
        top_classes,
    )
    return schemes


def _fine_metric_row(
    y: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    prefix: str,
) -> dict:
    metrics = external_metrics(y[mask], labels[mask], prefix=f"{prefix}_")
    return {
        f"{prefix}_ari": metrics[f"{prefix}_ari"],
        f"{prefix}_nmi": metrics[f"{prefix}_nmi"],
        f"{prefix}_ami": metrics[f"{prefix}_ami"],
        f"{prefix}_v_measure": metrics[f"{prefix}_v_measure"],
        f"{prefix}_fmi": metrics[f"{prefix}_fmi"],
        f"{prefix}_purity": metrics[f"{prefix}_purity"],
        f"{prefix}_balanced_accuracy": metrics[f"{prefix}_balanced_accuracy"],
        f"{prefix}_cohen_kappa": metrics[f"{prefix}_cohen_kappa"],
        f"{prefix}_cramers_v": metrics[f"{prefix}_cramers_v"],
    }


def run_metadata_analysis(cfg: dict, args) -> None:
    """Join participant metadata and rerun the phenotype-alignment analysis.

    The feature cache is reused; fine labels are attached by subject, and
    clustering is repeated only where the number of fine classes differs from
    the primary k=3 analysis.
    """
    results_dir = Path(cfg["paths"]["results_dir"])
    labels_subject = pd.read_csv(results_dir / "labels_subject.csv")
    labels_recording = pd.read_csv(results_dir / "labels_recording.csv")
    metadata = load_subject_metadata(
        labels_subject[["subject", "cohort"]],
        cfg["tdbrain"].get(
            "participants_xlsx",
            "~/Data/TDbrain_EC/TDBRAIN_participants_V3.1.xlsx",
        ),
        cfg["tdbrain"].get(
            "nonmdd_manifest",
            "~/Data/TDbrain_EC/non-MDD_manifest.csv",
        ),
    )
    metadata.to_csv(results_dir / "subject_metadata.csv", index=False)
    annotate_labels(labels_subject, metadata).to_csv(
        results_dir / "labels_subject_metadata.csv", index=False
    )
    annotate_labels(labels_recording, metadata).to_csv(
        results_dir / "labels_recording_metadata.csv", index=False
    )
    counts = (
        metadata.groupby(
            ["cohort", "indication", "indication_top", "diagnosis_family"]
        )
        .size()
        .reset_index(name="n")
        .sort_values(["cohort", "n"], ascending=[True, False])
    )
    counts.to_csv(results_dir / "indication_counts.csv", index=False)
    print(
        "[metadata] subjects: "
        + ", ".join(
            f"{cohort}={n}" for cohort, n in metadata["cohort"].value_counts().items()
        )
    )
    print(
        "[metadata] diagnosis_family: "
        + ", ".join(
            f"{name}={n}"
            for name, n in metadata["diagnosis_family"].value_counts().items()
        )
    )

    metadata_noco = metadata.drop(columns=["cohort"], errors="ignore")
    annotated = annotate_labels(labels_subject, metadata)
    schemes = _fine_schemes(annotated)

    # Existing k=3 and selected-k solutions evaluated against fine labels.
    existing_rows = []
    conditions = condition_list(cfg["tdbrain"]["phases"])
    for condition in conditions:
        for algorithm in ("kmeans", "spectral"):
            for k_type in ("k3", "selected"):
                column = f"{condition.name}__{algorithm}__{k_type}"
                if column not in annotated:
                    continue
                labels = annotated[column].to_numpy()
                for scheme_name, (y, mask, classes) in schemes.items():
                    row = {
                        "condition": condition.name,
                        "phase": condition.phase or "",
                        "branch": condition.branch,
                        "algorithm": algorithm,
                        "k_type": k_type,
                        "k": int(len(np.unique(labels))),
                        "scheme": scheme_name,
                        "n_classes": len(classes),
                        "n_samples": int(mask.sum()),
                    }
                    row.update(_fine_metric_row(y, mask, labels, scheme_name))
                    existing_rows.append(row)
    pd.DataFrame(existing_rows).to_csv(
        results_dir / "fine_metrics_existing.csv", index=False
    )

    # Clustering at k = number of fine classes, for the block-equal and
    # connectivity-only feature modes.
    records = load_feature_records(str(results_dir / "features" / "recordings"))
    random_state = int(cfg["tdbrain"]["random_state"])
    n_components = int(cfg["tdbrain"]["pca_components"])
    n_neighbors = int(cfg["tdbrain"]["spectral_n_neighbors"])
    fine_rows = []
    fine_labels = {}
    for mode in ("all_block", "connectivity_only"):
        for condition in conditions:
            X, meta_cond, block_slices = build_feature_matrix(
                records, condition, level="subject", use_good=True
            )
            meta_annotated = meta_cond.merge(
                metadata_noco, on="subject", how="left"
            )
            cond_schemes = _fine_schemes(meta_annotated)
            names = condition_feature_names(condition)
            if mode == "all_block":
                Z, _, _ = standardize_and_pca(
                    X, block_slices, n_components=n_components,
                    random_state=random_state,
                )
            else:
                indices = [
                    index for index, name in enumerate(names)
                    if "conn_" in name
                ]
                X_sub = X[:, indices]
                Z, _, _ = standardize_and_pca(
                    X_sub, [(mode, 0, X_sub.shape[1])],
                    n_components=n_components, random_state=random_state,
                )
            for scheme_name, (y, mask, classes) in cond_schemes.items():
                k = len(classes)
                for algorithm in ("kmeans", "spectral"):
                    if algorithm == "kmeans":
                        labels = run_kmeans(Z, k, random_state=random_state)
                    else:
                        labels = run_spectral(
                            Z, k, n_neighbors=n_neighbors,
                            random_state=random_state,
                        )
                    row = {
                        "condition": condition.name,
                        "phase": condition.phase or "",
                        "branch": condition.branch,
                        "mode": mode,
                        "algorithm": algorithm,
                        "scheme": scheme_name,
                        "k": k,
                        "n_classes": len(classes),
                        "n_samples": int(mask.sum()),
                    }
                    row.update(
                        _fine_metric_row(y, mask, labels, scheme_name)
                    )
                    fine_rows.append(row)
                    if mode == "all_block" and scheme_name == "family":
                        fine_labels[(condition.name, algorithm)] = labels
            print(f"[metadata] fine {mode} {condition.name} done", flush=True)
    fine_metrics = pd.DataFrame(fine_rows)
    fine_metrics.to_csv(results_dir / "fine_metrics_kclass.csv", index=False)

    # Paired bootstrap vs Raw for the fine family scheme.
    y_family, mask_family, _ = _fine_schemes(annotated)["family"]
    metric_fns = _metric_functions()
    paired_rows = []
    for algorithm in ("kmeans", "spectral"):
        raw_labels = fine_labels.get(("raw", algorithm))
        if raw_labels is None:
            continue
        for condition in conditions:
            if condition.branch == "raw":
                continue
            labels = fine_labels.get((condition.name, algorithm))
            if labels is None:
                continue
            for metric_name, metric_fn in metric_fns.items():
                result = paired_bootstrap_diff(
                    y_family[mask_family],
                    labels[mask_family],
                    raw_labels[mask_family],
                    metric_fn,
                    n_boot=1000,
                    random_state=random_state,
                )
                result.update(
                    {
                        "condition": condition.name,
                        "algorithm": algorithm,
                        "scheme": "family",
                        "metric": metric_name,
                        "condition_a": condition.name,
                        "condition_b": "raw",
                    }
                )
                paired_rows.append(result)
    paired = pd.DataFrame(paired_rows)
    if not paired.empty:
        paired["q_value"] = np.nan
        for (algorithm, metric), group in paired.groupby(["algorithm", "metric"]):
            paired.loc[group.index, "q_value"] = benjamini_hochberg(
                group["p_value"].to_numpy()
            )
    paired.to_csv(results_dir / "fine_paired_vs_raw.csv", index=False)

    # Within-Non-MDD subtype clustering.
    nonmdd_rows = []
    nonmdd_labels = {}
    nonmdd_meta = None
    nonmdd_mask = None
    for mode in ("all_block", "connectivity_only"):
        for condition in conditions:
            X, meta_cond, block_slices = build_feature_matrix(
                records, condition, level="subject", use_good=True
            )
            meta_annotated = meta_cond.merge(
                metadata_noco, on="subject", how="left"
            )
            if nonmdd_meta is None:
                nonmdd_meta = meta_annotated
                nonmdd_mask = (
                    (meta_annotated["cohort"] == "Non-MDD").to_numpy()
                    & (meta_annotated["diagnosis_family"] != "Unknown").to_numpy()
                )
            family = meta_annotated["diagnosis_family"].astype(str).to_numpy()
            mask = nonmdd_mask
            classes = sorted(set(family[mask]))
            class_map = {value: index for index, value in enumerate(classes)}
            y = np.array([class_map.get(value, -1) for value in family])
            names = condition_feature_names(condition)
            if mode == "all_block":
                X_sub = X[mask]
                Z, _, _ = standardize_and_pca(
                    X_sub, block_slices, n_components=n_components,
                    random_state=random_state,
                )
            else:
                indices = [
                    index for index, name in enumerate(names)
                    if "conn_" in name
                ]
                X_sub = X[mask][:, indices]
                Z, _, _ = standardize_and_pca(
                    X_sub, [(mode, 0, X_sub.shape[1])],
                    n_components=n_components, random_state=random_state,
                )
            k = len(classes)
            for algorithm in ("kmeans", "spectral"):
                if algorithm == "kmeans":
                    labels = run_kmeans(Z, k, random_state=random_state)
                else:
                    labels = run_spectral(
                        Z, k, n_neighbors=n_neighbors,
                        random_state=random_state,
                    )
                row = {
                    "condition": condition.name,
                    "phase": condition.phase or "",
                    "branch": condition.branch,
                    "mode": mode,
                    "algorithm": algorithm,
                    "k": k,
                    "n_classes": len(classes),
                    "n_samples": int(mask.sum()),
                }
                row.update(
                    _fine_metric_row(y[mask], np.ones(mask.sum(), dtype=bool), labels, "family")
                )
                nonmdd_rows.append(row)
                nonmdd_labels[(condition.name, mode, algorithm)] = labels
            print(f"[metadata] nonmdd {mode} {condition.name} done", flush=True)
    nonmdd_metrics = pd.DataFrame(nonmdd_rows)
    nonmdd_metrics.to_csv(
        results_dir / "nonmdd_subtype_metrics.csv", index=False
    )

    # Paired bootstrap within Non-MDD.
    nonmdd_paired_rows = []
    for mode in ("all_block", "connectivity_only"):
        for algorithm in ("kmeans", "spectral"):
            raw_labels = nonmdd_labels.get(("raw", mode, algorithm))
            if raw_labels is None:
                continue
            for condition in conditions:
                if condition.branch == "raw":
                    continue
                labels = nonmdd_labels.get((condition.name, mode, algorithm))
                if labels is None:
                    continue
                for metric_name, metric_fn in metric_fns.items():
                    result = paired_bootstrap_diff(
                        y_family[nonmdd_mask],
                        labels,
                        raw_labels,
                        metric_fn,
                        n_boot=1000,
                        random_state=random_state,
                    )
                    result.update(
                        {
                            "condition": condition.name,
                            "mode": mode,
                            "algorithm": algorithm,
                            "scheme": "family",
                            "metric": metric_name,
                            "condition_a": condition.name,
                            "condition_b": "raw",
                        }
                    )
                    nonmdd_paired_rows.append(result)
    nonmdd_paired = pd.DataFrame(nonmdd_paired_rows)
    if not nonmdd_paired.empty:
        nonmdd_paired["q_value"] = np.nan
        for (mode, algorithm, metric), group in nonmdd_paired.groupby(
            ["mode", "algorithm", "metric"]
        ):
            nonmdd_paired.loc[group.index, "q_value"] = benjamini_hochberg(
                group["p_value"].to_numpy()
            )
    nonmdd_paired.to_csv(
        results_dir / "nonmdd_subtype_paired.csv", index=False
    )

    # Fine-label counterpart of the connectivity-dominant solution.
    connectivity_rows = []
    connectivity_composition_rows = []
    connectivity_labels = {}
    for mode_condition in (
        "raw", "0.02_coherent", "0.05_coherent", "0.02_combo"
    ):
        condition = conditions[conditions.index(next(c for c in conditions if c.name == mode_condition))]
        X, meta_cond, _ = build_feature_matrix(
            records, condition, level="subject", use_good=True
        )
        meta_annotated = meta_cond.merge(
            metadata_noco, on="subject", how="left"
        )
        cond_schemes = _fine_schemes(meta_annotated)
        names = condition_feature_names(condition)
        indices = [index for index, name in enumerate(names) if "conn_" in name]
        X_sub = X[:, indices]
        Z, _, _ = standardize_and_pca(
            X_sub, [("conn", 0, X_sub.shape[1])],
            n_components=n_components, random_state=random_state,
        )
        for scheme_name, (y, mask, classes) in cond_schemes.items():
            k = len(classes)
            labels = run_spectral(
                Z, k, n_neighbors=n_neighbors, random_state=random_state
            )
            row = {
                "condition": condition.name,
                "mode": "connectivity_only",
                "algorithm": "spectral",
                "scheme": scheme_name,
                "k": k,
                "n_classes": len(classes),
                "n_samples": int(mask.sum()),
            }
            row.update(_fine_metric_row(y, mask, labels, scheme_name))
            connectivity_rows.append(row)
            if scheme_name == "family":
                connectivity_labels[condition.name] = labels
            if condition.name == "0.02_coherent" and scheme_name == "top":
                phenotype = meta_annotated["indication_top"].astype(str)
                composition = cluster_composition(
                    labels, phenotype.to_numpy(), condition.name, "spectral_conn"
                )
                connectivity_composition_rows.append(composition)
    pd.DataFrame(connectivity_rows).to_csv(
        results_dir / "fine_connectivity_metrics.csv", index=False
    )
    if connectivity_composition_rows:
        pd.concat(connectivity_composition_rows, ignore_index=True).to_csv(
            results_dir / "fine_connectivity_composition.csv", index=False
        )
    connectivity_stats_rows = []
    raw_labels = connectivity_labels.get("raw")
    if raw_labels is not None:
        for condition_name in (
            "0.02_coherent", "0.05_coherent", "0.02_combo"
        ):
            labels = connectivity_labels.get(condition_name)
            if labels is None:
                continue
            for metric_name, metric_fn in metric_fns.items():
                result = paired_bootstrap_diff(
                    y_family[mask_family],
                    labels[mask_family],
                    raw_labels[mask_family],
                    metric_fn,
                    n_boot=1000,
                    random_state=random_state,
                )
                result.update(
                    {
                        "condition": condition_name,
                        "condition_a": condition_name,
                        "condition_b": "raw",
                        "metric": metric_name,
                        "scheme": "family",
                        "mode": "connectivity_only",
                        "algorithm": "spectral",
                    }
                )
                connectivity_stats_rows.append(result)
    connectivity_stats = pd.DataFrame(connectivity_stats_rows)
    if not connectivity_stats.empty:
        connectivity_stats["q_value"] = np.nan
        for metric, group in connectivity_stats.groupby("metric"):
            connectivity_stats.loc[group.index, "q_value"] = benjamini_hochberg(
                group["p_value"].to_numpy()
            )
    connectivity_stats.to_csv(
        results_dir / "fine_connectivity_stats.csv", index=False
    )
    print("[metadata] done")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/tdbrain_clustering.yaml",
        help="YAML config path",
    )
    parser.add_argument(
        "--stage", choices=STAGE_CHOICES, default="all",
        help="pipeline stage to run",
    )
    parser.add_argument(
        "--workers", type=int, default=32,
        help="process workers for feature extraction",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="debug: limit the number of recordings extracted",
    )
    parser.add_argument(
        "--participants-xlsx", default=None,
        help="optional TDBRAIN participants workbook with an indication column",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if "tdbrain" not in cfg:
        raise KeyError("config must contain a top-level 'tdbrain' section")
    if args.participants_xlsx:
        mapping = load_indication_map(args.participants_xlsx)
        cfg["tdbrain"]["indication_map"] = mapping
        print(f"[config] loaded {len(mapping)} indication labels")
    stages = (
        ["extract", "cluster", "stats", "report"]
        if args.stage == "all" else [args.stage]
    )
    for stage in stages:
        started = time.time()
        print(f"\n===== stage: {stage} =====")
        if stage == "extract":
            run_extract(cfg, args)
        elif stage == "cluster":
            run_cluster(cfg, args)
        elif stage == "stats":
            run_stats(cfg, args)
        elif stage == "connectivity":
            run_connectivity_sensitivity(cfg, args)
        elif stage == "metadata":
            run_metadata_analysis(cfg, args)
        elif stage == "report":
            from eeg_bg.clustering.reporting import run_report
            run_report(cfg, args)
        print(f"===== stage {stage} finished in {(time.time()-started)/60:.1f} min =====")


if __name__ == "__main__":
    main()
