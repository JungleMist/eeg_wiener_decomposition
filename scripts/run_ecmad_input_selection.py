#!/usr/bin/env python3
"""Dataset-adaptive ECMAD-XGBoost input-selection experiments.

Stages
------
prepare   Cache per-participant raw/power/connectivity banks for every phase.
baseline  Phase 0: frozen four-phase independent search with equal fusion.
search    Phase 1: independent versus shared phase/branch search.
fusion    Phase 2-4: adaptive, confidence-aware, OOF and regularised fusion.
joint     Phase 5: Top-K joint representation and fusion optimisation.
nested    Phase 6: participant-level nested CV, ablations and stability.
report    Assemble the final report from the existing artifacts.
predict   Apply a frozen bundle to one recording (no labels or dev files).
all       Run every stage in order (holdout is only touched after freezing).

Every split is participant-disjoint.  Holdout predictions are descriptive:
the confirmatory estimate is the nested cross-validation on development data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eeg_bg.input_selection import (  # noqa: E402
    evaluation,
    flanker,
    fusion,
    joint_search,
    selection,
    statistics,
)
from eeg_bg.input_selection.dataset import atomic, write_csv, write_json  # noqa: E402

FAMILIES = ("power", "connectivity")
STRATEGIES = fusion.STRATEGIES
METHODS = (
    "B0",
    "B1",
    "B2",
    "B3",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M7",
    "M8",
    "M9",
    "M10",
)
METHOD_NAMES = {
    "B0": "Raw Power",
    "B1": "Raw Connectivity",
    "B2": "Raw Equal Fusion",
    "B3": "Raw Adaptive Fusion",
    "M1": "Fixed ECMAD + Equal Fusion",
    "M2": "Shared Search + Equal Fusion",
    "M3": "Independent Search + Equal Fusion",
    "M4": "Independent Search + Power Law",
    "M5": "Independent Search + Hard Selection",
    "M6": "Independent Search + Confidence-aware Fusion",
    "M7": "Independent Search + OOF Search",
    "M8": "Independent Search + Regularized OOF",
    "M9": "Top-K Joint Search + Regularized OOF",
    "M10": "Independent Search + Gated Power Law",
}
PHASE_DIRS = (
    "baseline",
    "phase1",
    "phase2",
    "phase3",
    "phase4",
    "phase5",
    "phase6",
)


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------
def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path: Path, value) -> None:
    write_json(Path(path), _clean(value))


def _versions() -> dict:
    import importlib.metadata

    return {
        name: importlib.metadata.version(name)
        for name in (
            "numpy",
            "scipy",
            "pandas",
            "mne",
            "xgboost",
            "scikit-learn",
        )
    }


def _run_id(cfg: dict, splits: pd.DataFrame) -> str:
    payload = {
        "config": cfg,
        "splits": splits.to_dict("records"),
        "versions": _versions(),
    }
    return hashlib.sha256(
        json.dumps(_clean(payload), sort_keys=True).encode()
    ).hexdigest()


def _mkdirs(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name in PHASE_DIRS:
        (output / name).mkdir(parents=True, exist_ok=True)


def _md_table(frame: pd.DataFrame, digits: int = 4) -> str:
    def fmt(value):
        if isinstance(value, float):
            if not math.isfinite(value):
                return "NA"
            return f"{value:.{digits}f}"
        return str(value)

    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(value) for value in row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Data views and shared search helpers
# ---------------------------------------------------------------------------
def _search_candidates(cfg: dict) -> list[str]:
    parallel = flanker.dataset_config(cfg)
    phases = cfg["selection"].get("search_phases") or parallel["phases"]
    branches = parallel["branches"]
    names = ["raw"]
    for phase in phases:
        tag = flanker.phase_tag(phase)
        for branch in branches:
            names.append(f"{branch}_{tag}")
    return names


def _views(data: flanker.FlankerData, candidates: list[str]):
    names = set(candidates)
    development = data.frame.split.eq("development").to_numpy()
    holdout = data.frame.split.eq("holdout").to_numpy()
    if not development.any() or not holdout.any():
        raise ValueError("Both development and holdout trials are required")
    dev_frame = data.frame.loc[development].reset_index(drop=True)
    hold_frame = data.frame.loc[holdout].reset_index(drop=True)
    dev_banks = {
        key: np.asarray(value)[development]
        for key, value in data.banks.items()
        if key[1] in names
    }
    hold_banks = {
        key: np.asarray(value)[holdout]
        for key, value in data.banks.items()
        if key[1] in names
    }
    return dev_frame, dev_banks, hold_frame, hold_banks


def _run_oof(cfg, frame, banks, candidates, threads, label: str):
    params = evaluation.resolve_params(
        cfg["selection"].get("xgboost") or {}, threads
    )
    folds = np.unique(frame.fold.to_numpy()).tolist()
    total = len(FAMILIES) * len(candidates) * len(folds)
    print(
        f"[{label}] fitting {len(FAMILIES) * len(candidates)} candidates "
        f"x {len(folds)} folds = {total} models",
        flush=True,
    )

    def progress(done, count, family, candidate):
        if done % max(1, count // 10) == 0 or done == count:
            print(
                f"[{label}] {done}/{count} {family}/{candidate}",
                flush=True,
            )

    oof, leaderboard = evaluation.oof_predictions(
        banks,
        frame.label.to_numpy(),
        frame.subject_id.to_numpy(dtype=str),
        frame.fold.to_numpy(),
        candidates,
        FAMILIES,
        params,
        progress=progress,
    )
    metadata = flanker.candidate_metadata(cfg)
    leaderboard = leaderboard.merge(
        metadata, on="candidate", how="left", validate="many_to_one"
    )
    return oof, leaderboard, params


def _oof_frame(frame: pd.DataFrame, oof: dict) -> pd.DataFrame:
    output = frame[["subject_id", "sample", "label", "fold"]].copy()
    for (family, candidate), values in oof.items():
        output[f"{family}/{candidate}"] = np.asarray(values, dtype=float)
    return output


def _load_oof(path: Path) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(path, dtype={"subject_id": str})
    oof = {}
    for column in frame.columns:
        if "/" not in column:
            continue
        family, candidate = column.split("/", 1)
        oof[(family, candidate)] = frame[column].to_numpy(dtype=float)
    return frame, oof


def _load_search(output: Path, dev_frame: pd.DataFrame):
    frame, oof = _load_oof(output / "phase1" / "development_oof.csv")
    keys = ["subject_id", "sample", "label", "fold"]
    if not np.array_equal(frame[keys].to_numpy(), dev_frame[keys].to_numpy()):
        raise ValueError("Cached OOF rows and current development view differ")
    leaderboard = pd.read_csv(output / "phase1" / "leaderboard.csv")
    selection_data = json.loads(
        (output / "phase1" / "selection.json").read_text()
    )
    return oof, leaderboard, selection_data


def _bootstrap(cfg, labels, power, connectivity, subjects, folds):
    return statistics.paired_subject_bootstrap(
        np.asarray(labels),
        np.asarray(power),
        np.asarray(connectivity),
        np.asarray(subjects),
        n_boot=int(cfg["selection"].get("bootstrap_samples", 2000)),
        seed=int(cfg["selection"]["random_state"]),
        folds=np.asarray(folds),
    )


def _weights_for(
    cfg: dict,
    strategy: str,
    power: np.ndarray,
    connectivity: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    bootstrap: statistics.PairedBootstrapResult | None = None,
) -> fusion.FusionWeights:
    fusion_cfg = cfg["selection"]["fusion"]
    tau = float(fusion_cfg.get("tau", 0.1))
    gamma = float(fusion_cfg.get("gamma", 2.0))
    grid = int(fusion_cfg.get("grid_size", 101))
    regularization = float(fusion_cfg.get("regularization", 0.05))
    effect = float(fusion_cfg.get("effect_threshold", 0.01))
    auc_power = statistics.mean_fold_auc(labels, power, folds)
    auc_connectivity = statistics.mean_fold_auc(
        labels, connectivity, folds
    )
    if strategy == "equal":
        return fusion.equal_weights()
    if strategy == "hard":
        return fusion.hard_weights(auc_power, auc_connectivity)
    if strategy == "power_law":
        return fusion.power_law_weights(
            auc_power, auc_connectivity, tau, gamma
        )
    if strategy == "gated_power_law":
        if bootstrap is None:
            raise ValueError("gated_power_law requires paired development predictions")
        return bootstrap.gated_weights(tau, gamma)
    if strategy == "confidence_power_law":
        if bootstrap is None:
            raise ValueError("confidence fusion requires a bootstrap result")
        return fusion.confidence_power_law_weights(
            auc_power,
            auc_connectivity,
            bootstrap.ci_low,
            bootstrap.ci_high,
            tau,
            gamma,
            effect,
        )
    if strategy == "oof_search":
        return fusion.oof_search_weights(
            power, connectivity, labels, folds, grid
        )
    if strategy == "regularized_oof":
        return fusion.regularized_oof_weights(
            power,
            connectivity,
            labels,
            folds,
            auc_power,
            auc_connectivity,
            tau,
            gamma,
            regularization,
            grid,
        )
    raise ValueError(f"Unknown fusion strategy: {strategy}")


def _fit_pair(banks, frame, pair, params):
    labels = frame.label.to_numpy()
    weights = evaluation.subject_equal_weights(
        frame.subject_id.to_numpy(dtype=str)
    )
    weights = weights / weights.mean()
    models = {}
    for family in FAMILIES:
        models[family] = evaluation.fit_model(
            banks[(family, pair[family])], labels, weights, params
        )
    return models


def _predict_pair(models, banks, pair, mask=None):
    output = {}
    for family in FAMILIES:
        matrix = banks[(family, pair[family])]
        if mask is not None:
            matrix = matrix[mask]
        output[family] = evaluation.predict_probability(
            models[family], matrix
        )
    return output


def _fuse(predictions: dict, weights: fusion.FusionWeights) -> np.ndarray:
    return fusion.fuse_predictions(
        predictions["power"], predictions["connectivity"], weights
    )


def _pair_weights(scope: str, strategy: str, weight_map: dict) -> dict:
    return {"scope": scope, "strategy": strategy, **_clean(
        weight_map[strategy].as_dict()
    )}


# ---------------------------------------------------------------------------
# Stage: prepare
# ---------------------------------------------------------------------------
def stage_prepare(cfg: dict, output: Path, args) -> None:
    status, splits = flanker.prepare(
        cfg,
        Path(cfg["paths"]["data_root"]),
        output,
        args.workers,
        force=args.force,
        subjects=args.subjects,
    )
    eligible = int(status.eligible.sum())
    print(
        f"Prepared {eligible}/{len(status)} recordings; "
        f"{int(splits.split.eq('development').sum())} development, "
        f"{int(splits.split.eq('holdout').sum())} holdout",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage: Phase 0 baseline
# ---------------------------------------------------------------------------
def stage_baseline(cfg: dict, data: flanker.FlankerData, output: Path, args) -> None:
    candidates = _search_candidates(cfg)
    dev_frame, dev_banks, hold_frame, hold_banks = _views(data, candidates)
    run_id = _run_id(cfg, data.splits)
    started = time.time()
    oof, leaderboard, params = _run_oof(
        cfg, dev_frame, dev_banks, candidates, args.threads, "baseline"
    )
    selection_result = selection.select_independent(leaderboard)
    pair = selection_result.selected
    equal = fusion.equal_weights()
    fused_dev = _fuse(
        {
            "power": oof[("power", pair["power"])],
            "connectivity": oof[("connectivity", pair["connectivity"])],
        },
        equal,
    )
    threshold = evaluation.choose_threshold(
        dev_frame.label.to_numpy(), fused_dev
    )
    raw_dev = {
        "power": oof[("power", "raw")],
        "connectivity": oof[("connectivity", "raw")],
    }
    raw_fused_dev = _fuse(raw_dev, equal)
    raw_threshold = evaluation.choose_threshold(
        dev_frame.label.to_numpy(), raw_fused_dev
    )

    models = _fit_pair(dev_banks, dev_frame, pair, params)
    raw_pair = {"power": "raw", "connectivity": "raw"}
    raw_models = _fit_pair(dev_banks, dev_frame, raw_pair, params)
    hold = _predict_pair(models, hold_banks, pair)
    raw_hold = _predict_pair(raw_models, hold_banks, raw_pair)
    labels_hold = hold_frame.label.to_numpy()
    predictions = {
        "ecmad_equal": _fuse(hold, equal),
        "raw_equal": _fuse(raw_hold, equal),
        "raw_power": raw_hold["power"],
        "raw_connectivity": raw_hold["connectivity"],
    }
    holdout_metrics = {}
    for name, values in predictions.items():
        cut = threshold if name.startswith("ecmad") else raw_threshold
        holdout_metrics[name] = evaluation.binary_metrics(
            labels_hold, values, cut
        )
    development_metrics = {
        "ecmad_equal": evaluation.binary_metrics(
            dev_frame.label.to_numpy(), fused_dev, threshold
        ),
        "raw_equal": evaluation.binary_metrics(
            dev_frame.label.to_numpy(), raw_fused_dev, raw_threshold
        ),
        "raw_power": evaluation.binary_metrics(
            dev_frame.label.to_numpy(),
            raw_dev["power"],
            evaluation.choose_threshold(
                dev_frame.label.to_numpy(), raw_dev["power"]
            ),
        ),
        "raw_connectivity": evaluation.binary_metrics(
            dev_frame.label.to_numpy(),
            raw_dev["connectivity"],
            evaluation.choose_threshold(
                dev_frame.label.to_numpy(), raw_dev["connectivity"]
            ),
        ),
    }

    reproducibility = {"checked": False}
    if args.repro_check:
        repeated, repeated_leaderboard, _ = _run_oof(
            cfg,
            dev_frame,
            dev_banks,
            candidates,
            args.threads,
            "baseline-repro",
        )
        differences = [
            float(np.max(np.abs(oof[key] - repeated[key]))) for key in oof
        ]
        reproducibility = {
            "checked": True,
            "max_abs_difference": max(differences),
            "tolerance": 1e-6,
            "passed": bool(max(differences) <= 1e-6),
            "mean_auroc_max_difference": float(
                np.max(
                    np.abs(
                        leaderboard.set_index(["family", "candidate"])[
                            "mean_auroc"
                        ].sort_index()
                        - repeated_leaderboard.set_index(
                            ["family", "candidate"]
                        )["mean_auroc"].sort_index()
                    )
                )
            ),
        }
        if not reproducibility["passed"]:
            raise RuntimeError(
                "Baseline is not reproducible within the configured tolerance"
            )

    target = output / "baseline"
    (target / "baseline_config.yaml").write_text(
        yaml.safe_dump(_clean(cfg), sort_keys=True)
    )
    write_csv(target / "splits.csv", data.splits)
    write_csv(
        target / "subjects.csv",
        data.splits.assign(
            n_trials=data.splits.subject_id.map(
                data.frame.groupby("subject_id").size()
            )
        ),
    )
    write_csv(target / "leaderboard.csv", leaderboard)
    write_csv(target / "development_oof.csv", _oof_frame(dev_frame, oof))
    save_json(
        target / "selection.json",
        {
            "run_id": run_id,
            "selected": pair,
            "scores": _clean(selection_result.scores),
            "top_two_gaps": _clean(selection_result.margins),
            "candidate_fits": int(len(candidates) * 2 * cfg["selection"]["folds"]),
            "candidates": candidates,
            "thresholds": {"ecmad": threshold, "raw": raw_threshold},
        },
    )
    save_json(
        target / "baseline_metrics.json",
        {
            "run_id": run_id,
            "n_subjects": int(dev_frame.subject_id.nunique()),
            "n_trials": int(len(dev_frame)),
            "n_holdout_subjects": int(hold_frame.subject_id.nunique()),
            "n_holdout_trials": int(len(hold_frame)),
            "positives": int(dev_frame.label.sum()),
            "selected": pair,
            "fusion": equal.as_dict(),
            "thresholds": {"ecmad": threshold, "raw": raw_threshold},
            "development": development_metrics,
            "holdout": holdout_metrics,
            "reproducibility": reproducibility,
            "seconds": round(time.time() - started, 1),
        },
    )
    _write_baseline_report(
        target / "baseline_report.md",
        leaderboard,
        selection_result,
        development_metrics,
        holdout_metrics,
        threshold,
        raw_threshold,
        reproducibility,
        cfg,
    )
    print(
        f"Baseline selected power={pair['power']} "
        f"connectivity={pair['connectivity']} "
        f"(holdout AUROC {holdout_metrics['ecmad_equal']['auroc']:.4f})",
        flush=True,
    )


def _write_baseline_report(
    path: Path,
    leaderboard: pd.DataFrame,
    result: selection.SearchResult,
    development_metrics: dict,
    holdout_metrics: dict,
    threshold: float,
    raw_threshold: float,
    reproducibility: dict,
    cfg: dict,
) -> None:
    top = leaderboard.sort_values(
        ["family", "mean_auroc"], ascending=[True, False]
    ).groupby("family").head(3)
    table = top[
        ["family", "candidate", "mean_auroc", "fold_auroc_std", "n_features"]
    ]
    metrics = pd.DataFrame(
        [
            {
                "phase": phase,
                "model": name,
                "auroc": values["auroc"],
                "auprc": values["auprc"],
                "balanced_accuracy": values["balanced_accuracy"],
                "threshold": values["threshold"],
            }
            for phase, source in (
                ("development", development_metrics),
                ("holdout", holdout_metrics),
            )
            for name, values in source.items()
        ]
    )
    lines = [
        "# Phase 0 — 冻结基线",
        "",
        f"数据：ERP-CORE Flankers（ERN），受试者级划分，"
        f"测试集比例 {float(cfg['selection']['test_fraction']):.0%}，"
        f"开发集 {int(cfg['selection']['folds'])} 折。",
        "",
        "## 选中的管线",
        "",
        f"- Power：`{result.selected['power']}`（三折均值 AUROC "
        f"{result.scores['power']:.4f}）",
        f"- Connectivity：`{result.selected['connectivity']}`（三折均值 AUROC "
        f"{result.scores['connectivity']:.4f}）",
        f"- 融合：等权 0.5:0.5，ECMAD 阈值 {threshold:.6f}，Raw 阈值 "
        f"{raw_threshold:.6f}",
        "",
        "## 候选模型（每族前三）",
        "",
        _md_table(table),
        "",
        "## 评价指标",
        "",
        _md_table(metrics),
        "",
        "## 可复现性",
        "",
        (
            f"重复运行 OOF 预测最大绝对差 "
            f"{reproducibility.get('max_abs_difference', float('nan')):.3e}，"
            f"容差 {reproducibility.get('tolerance', 1e-6):.0e}，"
            f"结果：{'通过' if reproducibility.get('passed') else '未检查'}"
        ),
        "",
        "基线冻结后，后续阶段的融合权重与阈值只使用开发集 OOF 预测确定；",
        "Holdout 仅用于描述性评估，确认性统计结论来自 Phase 6 的 Nested CV。",
        "",
    ]
    path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Stage: Phase 1 independent/shared search
# ---------------------------------------------------------------------------
def stage_search(cfg: dict, data: flanker.FlankerData, output: Path, args) -> None:
    candidates = _search_candidates(cfg)
    dev_frame, dev_banks, _, _ = _views(data, candidates)
    run_id = _run_id(cfg, data.splits)
    started = time.time()
    oof, leaderboard, _ = _run_oof(
        cfg, dev_frame, dev_banks, candidates, args.threads, "search"
    )
    independent = selection.select_independent(leaderboard)
    shared = selection.select_shared(leaderboard)
    target = output / "phase1"
    write_csv(target / "leaderboard.csv", leaderboard)
    write_csv(target / "development_oof.csv", _oof_frame(dev_frame, oof))
    write_csv(
        target / "fold_winners.csv",
        selection.fold_winner_frequency(leaderboard),
    )
    phase_table = selection.phase_performance(leaderboard)
    write_csv(target / "phase_performance.csv", phase_table)
    if not phase_table.empty:
        evaluation.plot_phase_performance(
            phase_table, target / "phase_performance.png"
        )
        evaluation.plot_branch_heatmap(
            leaderboard, target / "branch_heatmap.png"
        )
    save_json(
        target / "selection.json",
        {
            "run_id": run_id,
            "search": cfg["selection"]["search"],
            "search_phases": [
                float(value)
                for value in (
                    cfg["selection"].get("search_phases")
                    or flanker.dataset_config(cfg)["phases"]
                )
            ],
            "n_candidates": int(len(candidates) * 2),
            "candidate_fits": int(
                len(candidates) * 2 * cfg["selection"]["folds"]
            ),
            "independent": independent.as_dict(),
            "shared": shared.as_dict(),
            "seconds": round(time.time() - started, 1),
        },
    )
    print(
        "Independent: power="
        f"{independent.selected['power']} "
        f"({independent.scores['power']:.4f}), connectivity="
        f"{independent.selected['connectivity']} "
        f"({independent.scores['connectivity']:.4f}); shared="
        f"{shared.selected['power']}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage: Phase 2-4 fusion
# ---------------------------------------------------------------------------
def stage_fusion(cfg: dict, data: flanker.FlankerData, output: Path, args) -> None:
    candidates = _search_candidates(cfg)
    dev_frame, dev_banks, hold_frame, hold_banks = _views(data, candidates)
    oof, leaderboard, selection_data = _load_search(output, dev_frame)
    selected = selection_data["independent"]["selected"]
    labels = dev_frame.label.to_numpy()
    folds = dev_frame.fold.to_numpy()
    subjects = dev_frame.subject_id.to_numpy(dtype=str)
    power = oof[("power", selected["power"])]
    connectivity = oof[("connectivity", selected["connectivity"])]
    bootstrap = _bootstrap(cfg, labels, power, connectivity, subjects, folds)
    weights = {
        strategy: _weights_for(
            cfg,
            strategy,
            power,
            connectivity,
            labels,
            folds,
            bootstrap,
        )
        for strategy in STRATEGIES
    }
    raw_power = oof[("power", "raw")]
    raw_connectivity = oof[("connectivity", "raw")]
    raw_bootstrap = _bootstrap(
        cfg, labels, raw_power, raw_connectivity, subjects, folds
    )
    raw_weights = {
        strategy: _weights_for(
            cfg,
            strategy,
            raw_power,
            raw_connectivity,
            labels,
            folds,
            raw_bootstrap,
        )
        for strategy in STRATEGIES
    }
    params = evaluation.resolve_params(
        cfg["selection"].get("xgboost") or {}, args.threads
    )
    models = _fit_pair(dev_banks, dev_frame, selected, params)
    raw_models = _fit_pair(
        dev_banks,
        dev_frame,
        {"power": "raw", "connectivity": "raw"},
        params,
    )
    hold_auto = _predict_pair(models, hold_banks, selected)
    hold_raw = _predict_pair(
        raw_models, hold_banks, {"power": "raw", "connectivity": "raw"}
    )
    labels_hold = hold_frame.label.to_numpy()
    rows = []
    dev_predictions = {}
    hold_predictions = {}
    thresholds = {}
    for scope, weight_map, dev_pair, hold_pair in (
        (
            "ecmad",
            weights,
            {"power": power, "connectivity": connectivity},
            hold_auto,
        ),
        (
            "raw",
            raw_weights,
            {"power": raw_power, "connectivity": raw_connectivity},
            hold_raw,
        ),
    ):
        for strategy in STRATEGIES:
            fused_dev = _fuse(dev_pair, weight_map[strategy])
            cut = evaluation.choose_threshold(labels, fused_dev)
            fused_hold = _fuse(hold_pair, weight_map[strategy])
            dev_metrics = evaluation.binary_metrics(labels, fused_dev, cut)
            hold_metrics = evaluation.binary_metrics(
                labels_hold, fused_hold, cut
            )
            thresholds[(scope, strategy)] = cut
            dev_predictions[(scope, strategy)] = fused_dev
            hold_predictions[(scope, strategy)] = fused_hold
            rows.append(
                {
                    "scope": scope,
                    "strategy": strategy,
                    "weight_power": weight_map[strategy].power,
                    "weight_connectivity": weight_map[
                        strategy
                    ].connectivity,
                    "dev_auroc": dev_metrics["auroc"],
                    "dev_auprc": dev_metrics["auprc"],
                    "dev_threshold": cut,
                    "holdout_auroc": hold_metrics["auroc"],
                    "holdout_auprc": hold_metrics["auprc"],
                    "holdout_brier": hold_metrics["brier"],
                    "holdout_log_loss": hold_metrics["log_loss"],
                    "holdout_balanced_accuracy": hold_metrics[
                        "balanced_accuracy"
                    ],
                    "holdout_sensitivity": hold_metrics["sensitivity"],
                    "holdout_specificity": hold_metrics["specificity"],
                    "holdout_f1": hold_metrics["f1"],
                }
            )
    if (
        selected["power"] == "raw"
        and selected["connectivity"] == "raw"
    ):
        for strategy in STRATEGIES:
            np.testing.assert_allclose(
                dev_predictions[("ecmad", strategy)],
                dev_predictions[("raw", strategy)],
                atol=0.0,
            )
            np.testing.assert_allclose(
                hold_predictions[("ecmad", strategy)],
                hold_predictions[("raw", strategy)],
                atol=0.0,
            )
    comparison = pd.DataFrame(rows)
    _holdout_fusion_statistics(
        cfg,
        output / "phase2",
        hold_frame,
        labels_hold,
        hold_predictions,
        hold_auto,
        hold_raw,
    )
    baseline_reproduction = _baseline_reproduction(
        output,
        dev_frame,
        dev_banks,
        hold_frame,
        hold_banks,
        oof,
        labels,
        labels_hold,
        selected,
        models,
        hold_auto,
        weights["equal"],
        params,
    )
    if baseline_reproduction is not None:
        rows.append(baseline_reproduction["row"])
        comparison = pd.DataFrame(rows)
        save_json(
            output / "phase2" / "baseline_reproduction.json",
            baseline_reproduction["audit"],
        )
    best_single_power = statistics.mean_fold_auc(labels, power, folds)
    best_single_connectivity = statistics.mean_fold_auc(
        labels, connectivity, folds
    )
    best_single = max(best_single_power, best_single_connectivity)
    comparison["delta_vs_best_single"] = (
        comparison["dev_auroc"] - best_single
    )
    equal_row = comparison.loc[
        comparison.scope.eq("ecmad") & comparison.strategy.eq("equal")
    ].iloc[0]
    comparison["delta_vs_equal"] = (
        comparison["dev_auroc"] - equal_row["dev_auroc"]
    )

    target = output / "phase2"
    write_csv(target / "fusion_comparison.csv", comparison)
    chosen = cfg["selection"]["fusion"]["strategy"]
    save_json(
        target / "fusion_weights.json",
        {
            "run_id": selection_data["run_id"],
            "selected": selected,
            "development": {
                "power_auroc": best_single_power,
                "connectivity_auroc": best_single_connectivity,
                "delta": bootstrap.as_dict(),
            },
            "strategies": {
                name: weight.as_dict() for name, weight in weights.items()
            },
            "raw_strategies": {
                name: weight.as_dict()
                for name, weight in raw_weights.items()
            },
            "chosen_strategy": chosen,
            "chosen": weights[chosen].as_dict(),
            "threshold": thresholds[("ecmad", chosen)],
        },
    )
    curve = fusion.weight_curve(
        best_single_power,
        best_single_connectivity,
        float(cfg["selection"]["fusion"]["tau"]),
        float(cfg["selection"]["fusion"]["gamma"]),
    )
    evaluation.plot_fusion_curve(
        curve,
        target / "fusion_curve.png",
        float(cfg["selection"]["fusion"]["tau"]),
        float(cfg["selection"]["fusion"]["gamma"]),
    )
    bundle = {
        "run_id": selection_data["run_id"],
        "selected": selected,
        "fusion": weights[chosen].as_dict(),
        "raw_fusion": raw_weights[chosen].as_dict(),
        "fusion_weights": {
            "power": weights[chosen].power,
            "connectivity": weights[chosen].connectivity,
        },
        "thresholds": {
            "ecmad": thresholds[("ecmad", chosen)],
            "raw": thresholds[("raw", chosen)],
        },
        "models": models,
        "raw_models": raw_models,
        "params": params,
        "config": cfg,
        "positive_label": cfg["selection"]["positive_label"],
    }
    with atomic(target / "model.joblib") as handle:
        joblib.dump(bundle, handle)

    _phase3_statistics(
        cfg,
        target.parent,
        labels,
        subjects,
        folds,
        power,
        connectivity,
        bootstrap,
        weights,
        dev_predictions,
        hold_predictions,
    )
    _phase4_analysis(
        cfg,
        target.parent,
        labels,
        subjects,
        folds,
        power,
        connectivity,
        bootstrap,
        selected,
        dev_predictions,
        hold_predictions,
        thresholds,
        labels_hold,
        hold_auto,
    )
    print(
        f"Fusion chosen={chosen} weights="
        f"{weights[chosen].power:.3f}/{weights[chosen].connectivity:.3f}; "
        f"holdout AUROC "
        f"{comparison.loc[comparison.scope.eq('ecmad') & comparison.strategy.eq(chosen), 'holdout_auroc'].iloc[0]:.4f}",
        flush=True,
    )


def _holdout_fusion_statistics(
    cfg,
    target,
    hold_frame,
    labels_hold,
    hold_predictions,
    hold_auto,
    hold_raw,
) -> None:
    """Descriptive paired fusion comparisons on the frozen holdout."""
    target = Path(target)
    table = hold_frame[["subject_id", "sample", "label"]].reset_index(drop=True)
    methods = {}
    for (scope, strategy), values in hold_predictions.items():
        name = f"{scope}:{strategy}"
        methods[name] = np.asarray(values, dtype=float)
    for scope, predictions in (("ecmad", hold_auto), ("raw", hold_raw)):
        for family in FAMILIES:
            methods[f"{scope}:{family}"] = np.asarray(
                predictions[family], dtype=float
            )
    for name, values in methods.items():
        table[name] = values
    write_csv(target / "holdout_predictions.csv", table)
    subjects = hold_frame.subject_id.to_numpy(dtype=str)
    n_boot = int(cfg["selection"].get("bootstrap_samples", 2000))
    seed = int(cfg["selection"]["random_state"])
    pairs = [
        ("ecmad:equal", f"ecmad:{strategy}", "fusion_vs_equal")
        for strategy in STRATEGIES
        if strategy != "equal"
    ]
    pairs.extend(
        [
            ("ecmad:power", "ecmad:power_law", "fusion_vs_single"),
            ("ecmad:connectivity", "ecmad:power_law", "fusion_vs_single"),
            ("ecmad:power", "ecmad:gated_power_law", "fusion_vs_single"),
            ("ecmad:connectivity", "ecmad:gated_power_law", "fusion_vs_single"),
            ("ecmad:power", "ecmad:regularized_oof", "fusion_vs_single"),
            (
                "ecmad:connectivity",
                "ecmad:regularized_oof",
                "fusion_vs_single",
            ),
            ("raw:equal", "raw:regularized_oof", "raw_adaptive"),
        ]
    )
    rows = []
    for reference, method, role in pairs:
        result = statistics.paired_subject_bootstrap(
            labels_hold,
            methods[reference],
            methods[method],
            subjects,
            n_boot=n_boot,
            seed=seed,
        )
        rows.append(
            {
                "role": role,
                "reference": reference,
                "method": method,
                "delta_auroc": float(result.delta),
                "ci95_low": float(result.ci_low),
                "ci95_high": float(result.ci_high),
                "p_value": float(result.p_value),
                "n_boot": int(result.n_boot),
            }
        )
    adjusted = statistics.holm_adjust(
        [row["p_value"] for row in rows]
    )
    for row, value in zip(rows, adjusted):
        row["p_holm"] = float(value)
        row["significant_0_05"] = bool(value < 0.05)
    write_csv(
        target / "holdout_paired_comparison.csv", pd.DataFrame(rows)
    )


def _baseline_reproduction(
    output,
    dev_frame,
    dev_banks,
    hold_frame,
    hold_banks,
    oof,
    labels,
    labels_hold,
    selected,
    models,
    hold_auto,
    equal,
    params,
):
    """Re-evaluate the frozen Phase 0 pair and audit equality with Phase 0."""
    selection_path = Path(output) / "baseline" / "selection.json"
    metrics_path = Path(output) / "baseline" / "baseline_metrics.json"
    if not selection_path.is_file() or not metrics_path.is_file():
        return None
    stored_selection = json.loads(selection_path.read_text())
    stored_metrics = json.loads(metrics_path.read_text())
    pair = stored_selection["selected"]
    threshold = float(stored_selection["thresholds"]["ecmad"])
    power = oof[("power", pair["power"])]
    connectivity = oof[("connectivity", pair["connectivity"])]
    fused_dev = _fuse(
        {"power": power, "connectivity": connectivity}, equal
    )
    if pair == selected:
        fused_hold = _fuse(hold_auto, equal)
    else:
        pair_models = _fit_pair(dev_banks, dev_frame, pair, params)
        fused_hold = _fuse(
            _predict_pair(pair_models, hold_banks, pair), equal
        )
    dev_metrics = evaluation.binary_metrics(
        labels, fused_dev, threshold
    )
    hold_metrics = evaluation.binary_metrics(
        labels_hold, fused_hold, threshold
    )
    stored_frame, _ = _load_oof(
        Path(output) / "baseline" / "development_oof.csv"
    )
    stored_dev = (
        stored_frame[f"power/{pair['power']}"]
        + stored_frame[f"connectivity/{pair['connectivity']}"]
    ) / 2.0
    max_prediction_difference = float(
        np.max(np.abs(stored_dev.to_numpy() - fused_dev))
    )
    deltas = {
        "development_auroc": dev_metrics["auroc"]
        - stored_metrics["development"]["ecmad_equal"]["auroc"],
        "holdout_auroc": hold_metrics["auroc"]
        - stored_metrics["holdout"]["ecmad_equal"]["auroc"],
        "threshold": threshold - stored_metrics["thresholds"]["ecmad"],
    }
    tolerance = 1e-6
    audit = {
        "same_selection": bool(pair == selected),
        "pair": pair,
        "max_abs_prediction_difference": max_prediction_difference,
        "metric_deltas": deltas,
        "tolerance": tolerance,
        "passed": bool(
            max_prediction_difference <= tolerance
            and all(abs(value) <= tolerance for value in deltas.values())
        ),
    }
    row = {
        "scope": "baseline",
        "strategy": "equal",
        "weight_power": equal.power,
        "weight_connectivity": equal.connectivity,
        "dev_auroc": dev_metrics["auroc"],
        "dev_auprc": dev_metrics["auprc"],
        "dev_threshold": threshold,
        "holdout_auroc": hold_metrics["auroc"],
        "holdout_auprc": hold_metrics["auprc"],
        "holdout_brier": hold_metrics["brier"],
        "holdout_log_loss": hold_metrics["log_loss"],
        "holdout_balanced_accuracy": hold_metrics["balanced_accuracy"],
        "holdout_sensitivity": hold_metrics["sensitivity"],
        "holdout_specificity": hold_metrics["specificity"],
        "holdout_f1": hold_metrics["f1"],
    }
    return {"row": row, "audit": audit}


def _research_gains(ablation: pd.DataFrame, complementarity: dict | None = None) -> dict:
    """Core research contrasts computed from the nested-CV ablation table."""
    values = ablation.set_index("method")["auroc_mean_fold"]

    def get(method: str) -> float:
        return float(values.loc[method]) if method in values.index else float("nan")

    gains = {
        "ECMAD Gain": get("M8") - get("B3"),
        "Independence Gain": get("M3") - get("M2"),
        "Adaptive Fusion Gain": get("M8") - get("M3"),
        "Joint Search Gain": get("M9") - get("M8"),
        "Hard Gate Gain": get("M5") - get("M3"),
        "Power Law Gain": get("M4") - get("M3"),
        "Gated Power Law Gain": get("M10") - get("M3"),
        "Confidence Fusion Gain": get("M6") - get("M4"),
        "OOF Search Gain": get("M7") - get("M3"),
        "Regularized OOF Gain": get("M8") - get("M7"),
    }
    if complementarity:
        gains["Complementarity Gain (development)"] = complementarity.get(
            "fusion_gain_over_best_single", {}
        ).get("regularized_oof")
    return gains


def _phase3_statistics(
    cfg,
    output: Path,
    labels,
    subjects,
    folds,
    power,
    connectivity,
    bootstrap,
    weights,
    dev_predictions,
    hold_predictions,
) -> None:
    target = output / "phase3"
    save_json(
        target / "paired_auc_statistics.json",
        {
            "metric": "mean_fold_auroc",
            "power_auroc": bootstrap.auc_a,
            "connectivity_auroc": bootstrap.auc_b,
            "delta": bootstrap.as_dict(),
            "significant_positive": bool(bootstrap.ci_low > 0),
            "significant_negative": bool(bootstrap.ci_high < 0),
            "effect_threshold": float(
                cfg["selection"]["fusion"].get("effect_threshold", 0.01)
            ),
            "hard_gate_allowed": bool(
                bootstrap.ci_low
                > float(
                    cfg["selection"]["fusion"].get("effect_threshold", 0.01)
                )
                or bootstrap.ci_high
                < -float(
                    cfg["selection"]["fusion"].get("effect_threshold", 0.01)
                )
            ),
            "confidence_weights": weights[
                "confidence_power_law"
            ].as_dict(),
        },
    )
    bootstrap_sensitivity = pd.DataFrame(
        [
            {
                "bootstrap": name,
                **result.as_dict(),
                "primary": primary,
            }
            for name, result, primary in (
                ("subject_cluster", bootstrap, True),
                (
                    "class_stratified_subject",
                    statistics.paired_subject_bootstrap(
                        labels,
                        power,
                        connectivity,
                        subjects,
                        n_boot=int(
                            cfg["selection"].get("bootstrap_samples", 2000)
                        ),
                        seed=int(cfg["selection"]["random_state"]),
                        folds=folds,
                        stratify_classes=True,
                    ),
                    False,
                ),
            )
        ]
    )
    write_csv(
        target / "bootstrap_sensitivity.csv", bootstrap_sensitivity
    )
    tau = float(cfg["selection"]["fusion"]["tau"])
    gamma = float(cfg["selection"]["fusion"]["gamma"])
    power_law_rows = statistics.bootstrap_weight_table(
        bootstrap, tau, gamma
    )
    confidence_rows = statistics.confidence_bootstrap_weight_table(
        bootstrap, tau, gamma
    )
    for row in power_law_rows:
        row["strategy"] = "power_law"
    for row in confidence_rows:
        row["strategy"] = "confidence_power_law"
    table = pd.DataFrame(power_law_rows + confidence_rows)
    write_csv(target / "bootstrap_weights.csv", table)
    evaluation.plot_weight_uncertainty(
        table.loc[table.strategy.eq("power_law")],
        table.loc[table.strategy.eq("confidence_power_law")],
        target / "weight_uncertainty.png",
    )

    rows = []
    for tau_value in (0.02, 0.05, 0.1, 0.2, 0.3):
        for gamma_value in (0.5, 1.0, 2.0, 3.0, 4.0):
            candidate = fusion.power_law_weights(
                bootstrap.auc_a, bootstrap.auc_b, tau_value, gamma_value
            )
            fused = fusion.fuse_predictions(power, connectivity, candidate)
            rows.append(
                {
                    "strategy": "power_law",
                    "tau": tau_value,
                    "gamma": gamma_value,
                    "effect_threshold": float("nan"),
                    "weight_power": candidate.power,
                    "weight_connectivity": candidate.connectivity,
                    "dev_auroc": _pooled(labels, fused),
                    "selected": bool(
                        np.isclose(tau_value, tau)
                        and np.isclose(gamma_value, gamma)
                    ),
                }
            )
    for effect in (0.0, 0.005, 0.01, 0.02, 0.05):
        candidate = fusion.confidence_power_law_weights(
            bootstrap.auc_a,
            bootstrap.auc_b,
            bootstrap.ci_low,
            bootstrap.ci_high,
            tau,
            gamma,
            effect,
        )
        fused = fusion.fuse_predictions(power, connectivity, candidate)
        rows.append(
            {
                "strategy": "confidence_power_law",
                "tau": tau,
                "gamma": gamma,
                "effect_threshold": effect,
                "weight_power": candidate.power,
                "weight_connectivity": candidate.connectivity,
                "dev_auroc": _pooled(labels, fused),
                "selected": bool(
                    np.isclose(
                        effect,
                        float(
                            cfg["selection"]["fusion"].get(
                                "effect_threshold", 0.01
                            )
                        ),
                    )
                ),
            }
        )
    write_csv(target / "sensitivity_analysis.csv", pd.DataFrame(rows))


def _pooled(labels, predictions) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, predictions))


def _phase4_analysis(
    cfg,
    output: Path,
    labels,
    subjects,
    folds,
    power,
    connectivity,
    bootstrap,
    selected,
    dev_predictions,
    hold_predictions,
    thresholds,
    labels_hold,
    hold_auto,
) -> None:
    target = output / "phase4"
    fusion_cfg = cfg["selection"]["fusion"]
    tau = float(fusion_cfg.get("tau", 0.1))
    gamma = float(fusion_cfg.get("gamma", 2.0))
    grid = int(fusion_cfg.get("grid_size", 101))
    regularization = float(fusion_cfg.get("regularization", 0.05))
    auc_power = statistics.mean_fold_auc(labels, power, folds)
    auc_connectivity = statistics.mean_fold_auc(
        labels, connectivity, folds
    )
    prior = fusion.power_law_weights(
        auc_power, auc_connectivity, tau, gamma
    )
    plain = fusion.search_weights(
        power, connectivity, labels, folds, grid_size=grid
    )
    regularized = fusion.search_weights(
        power,
        connectivity,
        labels,
        folds,
        grid_size=grid,
        prior_power=prior.power,
        regularization=regularization,
    )
    search_rows = []
    for mode, result in (("oof_search", plain), ("regularized_oof", regularized)):
        for row in result["rows"]:
            search_rows.append({"mode": mode, **row})
    search_table = pd.DataFrame(search_rows)
    write_csv(target / "weight_search.csv", search_table)
    evaluation.plot_weight_search(
        pd.DataFrame(plain["rows"]), target / "weight_auroc_curve.png"
    )

    from scipy.stats import pearsonr, spearmanr

    error_power = _error_mask(
        labels, power, thresholds[("ecmad", "equal")]
    )
    error_connectivity = _error_mask(
        labels, connectivity, thresholds[("ecmad", "equal")]
    )
    both = int((error_power & error_connectivity).sum())
    only_power = int((error_power & ~error_connectivity).sum())
    only_connectivity = int((~error_power & error_connectivity).sum())
    neither = int((~error_power & ~error_connectivity).sum())
    best_single = max(auc_power, auc_connectivity)
    fused_plain = fusion.fuse_predictions(
        power,
        connectivity,
        fusion.FusionWeights(
            plain["best"]["weight_power"],
            plain["best"]["weight_connectivity"],
            "oof_search",
            {},
        ),
    )
    fused_regularized = dev_predictions[("ecmad", "regularized_oof")]
    gain_boot = statistics.paired_subject_bootstrap(
        labels,
        fused_regularized,
        power if auc_power >= auc_connectivity else connectivity,
        subjects,
        n_boot=int(cfg["selection"].get("bootstrap_samples", 2000)),
        seed=int(cfg["selection"]["random_state"]),
        folds=folds,
    )
    complementarity = {
        "selected": selected,
        "pearson": float(pearsonr(power, connectivity)[0]),
        "spearman": float(spearmanr(power, connectivity)[0]),
        "errors": {
            "both_wrong": both,
            "only_power_wrong": only_power,
            "only_connectivity_wrong": only_connectivity,
            "neither_wrong": neither,
            "jaccard": float(
                both / max(1, both + only_power + only_connectivity)
            ),
        },
        "auroc": {
            "power": auc_power,
            "connectivity": auc_connectivity,
            "best_single": best_single,
            "equal": float(
                _pooled(labels, dev_predictions[("ecmad", "equal")])
            ),
            "oof_search": float(_pooled(labels, fused_plain)),
            "regularized_oof": float(_pooled(labels, fused_regularized)),
        },
        "fusion_gain_over_best_single": {
            "equal": float(
                _pooled(labels, dev_predictions[("ecmad", "equal")])
                - best_single
            ),
            "oof_search": float(_pooled(labels, fused_plain) - best_single),
            "regularized_oof": float(
                _pooled(labels, fused_regularized) - best_single
            ),
        },
        "regularized_vs_best_single_paired": gain_boot.as_dict(),
        "weight_search": {
            "plain_best_weight": plain["best"]["weight_power"],
            "plain_best_auroc": plain["best"]["mean_fold_auroc"],
            "regularized_best_weight": regularized["best"]["weight_power"],
            "regularized_best_auroc": regularized["best"][
                "mean_fold_auroc"
            ],
        },
    }
    save_json(target / "complementarity.json", complementarity)
    save_json(
        target / "calibration_metrics.json",
        _calibration_metrics(
            labels,
            labels_hold,
            power,
            connectivity,
            hold_auto["power"],
            hold_auto["connectivity"],
            dev_predictions,
            hold_predictions,
        ),
    )
    ablation_rows = []
    for scope in ("ecmad", "raw"):
        for strategy in STRATEGIES:
            dev_values = dev_predictions[(scope, strategy)]
            hold_values = hold_predictions[(scope, strategy)]
            ablation_rows.append(
                {
                    "scope": scope,
                    "strategy": strategy,
                    "dev_auroc": float(_pooled(labels, dev_values)),
                    "dev_auprc": float(
                        evaluation.binary_metrics(
                            labels,
                            dev_values,
                            thresholds[(scope, strategy)],
                        )["auprc"]
                    ),
                    "holdout_auroc": float(
                        _pooled(labels_hold, hold_values)
                    ),
                    "holdout_brier": float(
                        evaluation.binary_metrics(
                            labels_hold,
                            hold_values,
                            thresholds[(scope, strategy)],
                        )["brier"]
                    ),
                    "threshold": thresholds[(scope, strategy)],
                }
            )
    ablation = pd.DataFrame(ablation_rows)
    write_csv(target / "fusion_ablation.csv", ablation)


def _error_mask(labels, scores, threshold) -> np.ndarray:
    labels = np.asarray(labels).astype(int)
    return (np.asarray(scores) >= threshold).astype(int) != labels


def _calibration_metrics(
    labels,
    labels_hold,
    power,
    connectivity,
    hold_power,
    hold_connectivity,
    dev_predictions,
    hold_predictions,
) -> dict:
    rows = {}
    for name, values, hold_values in (
        ("power", power, hold_power),
        ("connectivity", connectivity, hold_connectivity),
        ("equal", dev_predictions[("ecmad", "equal")],
         hold_predictions[("ecmad", "equal")]),
        ("regularized_oof", dev_predictions[("ecmad", "regularized_oof")],
         hold_predictions[("ecmad", "regularized_oof")]),
    ):
        rows[name] = {
            "development": {
                "brier": float(
                    evaluation.brier_score_loss(
                        labels, np.clip(values, 0, 1)
                    )
                ),
                "log_loss": float(
                    evaluation.log_loss(
                        labels,
                        np.clip(values, 1e-12, 1 - 1e-12),
                        labels=[0, 1],
                    )
                ),
                "ece10": float(evaluation.calibration_error(labels, values)),
            }
        }
        model = evaluation.fit_platt(values, labels)
        calibrated = evaluation.apply_platt(model, values)
        rows[name]["development_calibrated"] = {
            "brier": float(
                evaluation.brier_score_loss(
                    labels, np.clip(calibrated, 0, 1)
                )
            ),
            "log_loss": float(
                evaluation.log_loss(
                    labels,
                    np.clip(calibrated, 1e-12, 1 - 1e-12),
                    labels=[0, 1],
                )
            ),
            "ece10": float(
                evaluation.calibration_error(labels, calibrated)
            ),
        }
        if hold_values is not None:
            calibrated_hold = evaluation.apply_platt(model, hold_values)
            rows[name]["holdout"] = {
                "brier": float(
                    evaluation.brier_score_loss(
                        labels_hold, np.clip(hold_values, 0, 1)
                    )
                ),
                "log_loss": float(
                    evaluation.log_loss(
                        labels_hold,
                        np.clip(hold_values, 1e-12, 1 - 1e-12),
                        labels=[0, 1],
                    )
                ),
                "ece10": float(
                    evaluation.calibration_error(labels_hold, hold_values)
                ),
            }
            rows[name]["holdout_calibrated"] = {
                "brier": float(
                    evaluation.brier_score_loss(
                        labels_hold, np.clip(calibrated_hold, 0, 1)
                    )
                ),
                "log_loss": float(
                    evaluation.log_loss(
                        labels_hold,
                        np.clip(calibrated_hold, 1e-12, 1 - 1e-12),
                        labels=[0, 1],
                    )
                ),
                "ece10": float(
                    evaluation.calibration_error(
                        labels_hold, calibrated_hold
                    )
                ),
            }
    return rows


# ---------------------------------------------------------------------------
# Stage: Phase 5 joint search
# ---------------------------------------------------------------------------
def stage_joint(cfg: dict, data: flanker.FlankerData, output: Path, args) -> None:
    candidates = _search_candidates(cfg)
    dev_frame, dev_banks, hold_frame, hold_banks = _views(data, candidates)
    oof, leaderboard, selection_data = _load_search(output, dev_frame)
    labels = dev_frame.label.to_numpy()
    folds = dev_frame.fold.to_numpy()
    joint_cfg = cfg["selection"].get("joint", {})
    k = int(joint_cfg.get("k", 3))
    regularization = float(
        joint_cfg.get("regularization", cfg["selection"]["fusion"]["regularization"])
    )
    grid = int(joint_cfg.get("grid_size", cfg["selection"]["fusion"]["grid_size"]))
    tau = float(cfg["selection"]["fusion"].get("tau", 0.1))
    gamma = float(cfg["selection"]["fusion"].get("gamma", 2.0))
    power_top = [
        row["candidate"]
        for row in joint_search.top_k_candidates(leaderboard, "power", k)
    ]
    connectivity_top = [
        row["candidate"]
        for row in joint_search.top_k_candidates(
            leaderboard, "connectivity", k
        )
    ]
    started = time.time()
    import tracemalloc

    tracemalloc.start()
    table, best, _ = joint_search.joint_search(
        oof,
        labels,
        folds,
        power_top,
        connectivity_top,
        tau=tau,
        gamma=gamma,
        regularization=regularization,
        grid_size=grid,
    )
    _, peak_python_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    seconds = time.time() - started
    candidate_oof_mb = (
        sum(
            np.asarray(oof[("power", name)]).nbytes
            for name in power_top
        )
        + sum(
            np.asarray(oof[("connectivity", name)]).nbytes
            for name in connectivity_top
        )
    ) / 1e6
    target = output / "phase5"
    write_csv(target / "joint_leaderboard.csv", table)
    matrix = joint_search.heatmap_matrix(table)
    evaluation.plot_joint_heatmap(matrix, target / "joint_heatmap.png")
    pair = {
        "power": best["power_candidate"],
        "connectivity": best["connectivity_candidate"],
    }
    weights = fusion.FusionWeights(
        float(best["weight_power"]),
        float(best["weight_connectivity"]),
        "regularized_oof",
        {
            "prior_power": float(best["prior_power"]),
            "regularization": regularization,
            "tau": tau,
            "gamma": gamma,
            "mean_fold_auroc": float(best["mean_fold_auroc"]),
            "objective": float(best["objective"]),
        },
    )
    save_json(
        target / "joint_selection.json",
        {
            "run_id": selection_data["run_id"],
            "k": k,
            "power_candidates": power_top,
            "connectivity_candidates": connectivity_top,
            "pairs_evaluated": int(len(table) // grid),
            "weight_grid": grid,
            "combinations_evaluated": int(len(table)),
            "seconds": round(seconds, 3),
            "peak_python_memory_mb": round(
                peak_python_bytes / 1e6, 3
            ),
            "candidate_oof_mb": round(candidate_oof_mb, 3),
            "selected": pair,
            "weights": weights.as_dict(),
            "independent": selection_data["independent"]["selected"],
            "changed_by_joint_search": bool(
                pair["power"]
                != selection_data["independent"]["selected"]["power"]
                or pair["connectivity"]
                != selection_data["independent"]["selected"][
                    "connectivity"
                ]
            ),
        },
    )
    params = evaluation.resolve_params(
        cfg["selection"].get("xgboost") or {}, args.threads
    )
    models = _fit_pair(dev_banks, dev_frame, pair, params)
    fused_dev = _fuse(
        {
            "power": oof[("power", pair["power"])],
            "connectivity": oof[("connectivity", pair["connectivity"])],
        },
        weights,
    )
    threshold = evaluation.choose_threshold(labels, fused_dev)
    hold = _predict_pair(models, hold_banks, pair)
    fused_hold = _fuse(hold, weights)
    hold_metrics = evaluation.binary_metrics(
        hold_frame.label.to_numpy(), fused_hold, threshold
    )
    save_json(
        target / "joint_holdout_metrics.json",
        {
            "selected": pair,
            "fusion": weights.as_dict(),
            "threshold": threshold,
            "holdout": hold_metrics,
            "development_auroc": float(_pooled(labels, fused_dev)),
        },
    )
    with atomic(target / "joint_model.joblib") as handle:
        joblib.dump(
            {
                "run_id": selection_data["run_id"],
                "selected": pair,
                "fusion": weights.as_dict(),
                "threshold": threshold,
                "models": models,
                "params": params,
                "config": cfg,
                "positive_label": cfg["selection"]["positive_label"],
            },
            handle,
        )

    sensitivity_rows = []
    for sensitivity_k in joint_cfg.get("sensitivity_k", [1, 3, 5]):
        sensitivity_k = int(sensitivity_k)
        power_k = [
            row["candidate"]
            for row in joint_search.top_k_candidates(
                leaderboard, "power", sensitivity_k
            )
        ]
        connectivity_k = [
            row["candidate"]
            for row in joint_search.top_k_candidates(
                leaderboard, "connectivity", sensitivity_k
            )
        ]
        tick = time.time()
        tracemalloc.start()
        table_k, best_k, _ = joint_search.joint_search(
            oof,
            labels,
            folds,
            power_k,
            connectivity_k,
            tau=tau,
            gamma=gamma,
            regularization=regularization,
            grid_size=grid,
        )
        _, peak_k = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        elapsed = time.time() - tick
        oof_mb_k = (
            sum(np.asarray(oof[("power", name)]).nbytes for name in power_k)
            + sum(
                np.asarray(oof[("connectivity", name)]).nbytes
                for name in connectivity_k
            )
        ) / 1e6
        pair_k = {
            "power": best_k["power_candidate"],
            "connectivity": best_k["connectivity_candidate"],
        }
        weights_k = fusion.FusionWeights(
            float(best_k["weight_power"]),
            float(best_k["weight_connectivity"]),
            "regularized_oof",
            {},
        )
        models_k = _fit_pair(dev_banks, dev_frame, pair_k, params)
        hold_k = _fuse(
            _predict_pair(models_k, hold_banks, pair_k), weights_k
        )
        sensitivity_rows.append(
            {
                "k": sensitivity_k,
                "pairs_evaluated": sensitivity_k * sensitivity_k,
                "combinations_evaluated": int(len(table_k)),
                "seconds": round(elapsed, 3),
                "peak_python_memory_mb": round(peak_k / 1e6, 3),
                "candidate_oof_mb": round(oof_mb_k, 3),
                "power_candidate": pair_k["power"],
                "connectivity_candidate": pair_k["connectivity"],
                "weight_power": weights_k.power,
                "dev_objective": float(best_k["objective"]),
                "dev_mean_fold_auroc": float(best_k["mean_fold_auroc"]),
                "holdout_auroc": float(
                    _pooled(hold_frame.label.to_numpy(), hold_k)
                ),
                "matches_independent": bool(
                    pair_k["power"]
                    == selection_data["independent"]["selected"]["power"]
                    and pair_k["connectivity"]
                    == selection_data["independent"]["selected"][
                        "connectivity"
                    ]
                ),
            }
        )
    sensitivity = pd.DataFrame(sensitivity_rows)
    write_csv(target / "topk_sensitivity.csv", sensitivity)
    print(
        f"Joint search selected {pair['power']} + {pair['connectivity']} "
        f"(w={weights.power:.3f}, holdout AUROC {hold_metrics['auroc']:.4f})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage: Phase 6 nested CV
# ---------------------------------------------------------------------------
def stage_nested(cfg: dict, data: flanker.FlankerData, output: Path, args) -> None:
    from sklearn.model_selection import KFold

    candidates = _search_candidates(cfg)
    dev_frame, dev_banks, hold_frame, hold_banks = _views(data, candidates)
    labels = dev_frame.label.to_numpy()
    subjects = dev_frame.subject_id.to_numpy(dtype=str)
    unique_subjects = sorted(set(subjects.tolist()))
    nested_cfg = cfg["selection"].get("nested", {})
    outer_folds = int(nested_cfg.get("outer_folds", 5))
    inner_folds = int(nested_cfg.get("inner_folds", 3))
    outer_seed = int(
        nested_cfg.get("outer_seed", cfg["selection"]["random_state"] + 1)
    )
    primary = str(nested_cfg.get("primary_method", "M9"))
    reference = str(nested_cfg.get("reference_method", "M3"))
    baseline_selection = json.loads(
        (output / "baseline" / "selection.json").read_text()
    )
    fixed_pair = baseline_selection["selected"]
    tau = float(cfg["selection"]["fusion"].get("tau", 0.1))
    gamma = float(cfg["selection"]["fusion"].get("gamma", 2.0))
    regularization = float(
        cfg["selection"]["fusion"].get("regularization", 0.05)
    )
    grid = int(cfg["selection"]["fusion"].get("grid_size", 101))
    joint_cfg = cfg["selection"].get("joint", {})
    k = int(joint_cfg.get("k", 3))
    n_boot = int(cfg["selection"].get("bootstrap_samples", 2000))
    seed = int(cfg["selection"]["random_state"])
    params = evaluation.resolve_params(
        cfg["selection"].get("xgboost") or {}, args.threads
    )
    outer_predictions = {
        method: np.full(len(dev_frame), np.nan) for method in METHODS
    }
    outer_thresholds = {
        method: np.full(len(dev_frame), np.nan) for method in METHODS
    }
    outer_assignment = np.full(len(dev_frame), -1, dtype=int)
    fold_rows = []
    selection_rows = []
    weight_rows = []
    outer = KFold(
        n_splits=outer_folds, shuffle=True, random_state=outer_seed
    )
    for outer_index, (train_index, valid_index) in enumerate(
        outer.split(unique_subjects)
    ):
        train_subjects = [unique_subjects[index] for index in train_index]
        valid_subjects = [unique_subjects[index] for index in valid_index]
        train_mask = dev_frame.subject_id.isin(train_subjects).to_numpy()
        valid_mask = dev_frame.subject_id.isin(valid_subjects).to_numpy()
        outer_assignment[valid_mask] = outer_index
        train_frame = (
            dev_frame.loc[train_mask].reset_index(drop=True).copy()
        )
        inner = KFold(
            n_splits=inner_folds,
            shuffle=True,
            random_state=seed + outer_index,
        )
        inner_subjects = sorted(train_subjects)
        fold_of = {}
        for fold_index, (_, validation) in enumerate(
            inner.split(inner_subjects)
        ):
            for position in validation:
                fold_of[inner_subjects[position]] = fold_index
        train_frame["fold"] = train_frame.subject_id.map(fold_of).astype(int)
        train_banks = {
            key: np.asarray(value)[train_mask]
            for key, value in dev_banks.items()
        }
        oof, leaderboard, _ = _run_oof(
            cfg,
            train_frame,
            train_banks,
            candidates,
            args.threads,
            f"outer{outer_index + 1}",
        )
        independent = selection.select_independent(leaderboard)
        shared = selection.select_shared(leaderboard)
        power_top = [
            row["candidate"]
            for row in joint_search.top_k_candidates(
                leaderboard, "power", k
            )
        ]
        connectivity_top = [
            row["candidate"]
            for row in joint_search.top_k_candidates(
                leaderboard, "connectivity", k
            )
        ]
        _, joint_best, _ = joint_search.joint_search(
            oof,
            train_frame.label.to_numpy(),
            train_frame.fold.to_numpy(),
            power_top,
            connectivity_top,
            tau=tau,
            gamma=gamma,
            regularization=regularization,
            grid_size=grid,
        )
        joint_pair = {
            "power": joint_best["power_candidate"],
            "connectivity": joint_best["connectivity_candidate"],
        }
        train_labels = train_frame.label.to_numpy()
        train_folds = train_frame.fold.to_numpy()
        train_subjects = train_frame.subject_id.to_numpy(dtype=str)
        selected_power = oof[("power", independent.selected["power"])]
        selected_connectivity = oof[
            ("connectivity", independent.selected["connectivity"])
        ]
        bootstrap = _bootstrap(
            cfg,
            train_labels,
            selected_power,
            selected_connectivity,
            train_subjects,
            train_folds,
        )
        weights = {
            strategy: _weights_for(
                cfg,
                strategy,
                selected_power,
                selected_connectivity,
                train_labels,
                train_folds,
                bootstrap,
            )
            for strategy in STRATEGIES
        }
        raw_power = oof[("power", "raw")]
        raw_connectivity = oof[("connectivity", "raw")]
        raw_bootstrap = _bootstrap(
            cfg,
            train_labels,
            raw_power,
            raw_connectivity,
            train_subjects,
            train_folds,
        )
        raw_weights = {
            strategy: _weights_for(
                cfg,
                strategy,
                raw_power,
                raw_connectivity,
                train_labels,
                train_folds,
                raw_bootstrap,
            )
            for strategy in STRATEGIES
        }
        joint_weights = fusion.FusionWeights(
            float(joint_best["weight_power"]),
            float(joint_best["weight_connectivity"]),
            "regularized_oof",
            {
                "objective": float(joint_best["objective"]),
                "prior_power": float(joint_best["prior_power"]),
            },
        )
        raw_pair = {"power": "raw", "connectivity": "raw"}
        inner_predictions = {
            "B0": raw_power,
            "B1": raw_connectivity,
            "B2": _fuse(
                {"power": raw_power, "connectivity": raw_connectivity},
                raw_weights["equal"],
            ),
            "B3": _fuse(
                {"power": raw_power, "connectivity": raw_connectivity},
                raw_weights["regularized_oof"],
            ),
            "M1": _fuse(
                {
                    "power": oof[("power", fixed_pair["power"])],
                    "connectivity": oof[
                        ("connectivity", fixed_pair["connectivity"])
                    ],
                },
                weights["equal"],
            ),
            "M2": _fuse(
                {
                    "power": oof[("power", shared.selected["power"])],
                    "connectivity": oof[
                        ("connectivity", shared.selected["connectivity"])
                    ],
                },
                weights["equal"],
            ),
            "M3": _fuse(
                {
                    "power": selected_power,
                    "connectivity": selected_connectivity,
                },
                weights["equal"],
            ),
            "M4": _fuse(
                {
                    "power": selected_power,
                    "connectivity": selected_connectivity,
                },
                weights["power_law"],
            ),
            "M5": _fuse(
                {
                    "power": selected_power,
                    "connectivity": selected_connectivity,
                },
                weights["hard"],
            ),
            "M6": _fuse(
                {
                    "power": selected_power,
                    "connectivity": selected_connectivity,
                },
                weights["confidence_power_law"],
            ),
            "M7": _fuse(
                {
                    "power": selected_power,
                    "connectivity": selected_connectivity,
                },
                weights["oof_search"],
            ),
            "M8": _fuse(
                {
                    "power": selected_power,
                    "connectivity": selected_connectivity,
                },
                weights["regularized_oof"],
            ),
            "M10": fusion.fuse_predictions(
                selected_power, selected_connectivity, weights["gated_power_law"]
            ),
            "M9": _fuse(
                {
                    "power": oof[("power", joint_pair["power"])],
                    "connectivity": oof[
                        ("connectivity", joint_pair["connectivity"])
                    ],
                },
                joint_weights,
            ),
        }
        inner_thresholds = {
            method: evaluation.choose_threshold(train_labels, values)
            for method, values in inner_predictions.items()
        }
        outer_models = {
            "raw": _fit_pair(train_banks, train_frame, raw_pair, params),
            "fixed": _fit_pair(train_banks, train_frame, fixed_pair, params),
            "shared": _fit_pair(
                train_banks, train_frame, shared.selected, params
            ),
            "independent": _fit_pair(
                train_banks, train_frame, independent.selected, params
            ),
            "joint": _fit_pair(train_banks, train_frame, joint_pair, params),
        }
        hold_raw = _predict_pair(
            outer_models["raw"], dev_banks, raw_pair, mask=valid_mask
        )
        hold_fixed = _predict_pair(
            outer_models["fixed"], dev_banks, fixed_pair, mask=valid_mask
        )
        hold_shared = _predict_pair(
            outer_models["shared"],
            dev_banks,
            shared.selected,
            mask=valid_mask,
        )
        hold_independent = _predict_pair(
            outer_models["independent"],
            dev_banks,
            independent.selected,
            mask=valid_mask,
        )
        hold_joint = _predict_pair(
            outer_models["joint"],
            dev_banks,
            joint_pair,
            mask=valid_mask,
        )
        outer_predictions_fold = {
            "B0": hold_raw["power"],
            "B1": hold_raw["connectivity"],
            "B2": _fuse(hold_raw, raw_weights["equal"]),
            "B3": _fuse(hold_raw, raw_weights["regularized_oof"]),
            "M1": _fuse(hold_fixed, weights["equal"]),
            "M2": _fuse(hold_shared, weights["equal"]),
            "M3": _fuse(hold_independent, weights["equal"]),
            "M4": _fuse(hold_independent, weights["power_law"]),
            "M5": _fuse(hold_independent, weights["hard"]),
            "M6": _fuse(hold_independent, weights["confidence_power_law"]),
            "M7": _fuse(hold_independent, weights["oof_search"]),
            "M8": _fuse(hold_independent, weights["regularized_oof"]),
            "M9": _fuse(hold_joint, joint_weights),
            "M10": _fuse(hold_independent, weights["gated_power_law"]),
        }
        for method in METHODS:
            outer_predictions[method][valid_mask] = outer_predictions_fold[
                method
            ]
            outer_thresholds[method][valid_mask] = inner_thresholds[method]
            fold_rows.append(
                {
                    "outer_fold": outer_index,
                    "method": method,
                    "method_name": METHOD_NAMES[method],
                    "auroc": float(
                        _pooled(
                            labels[valid_mask],
                            outer_predictions_fold[method],
                        )
                    ),
                    "threshold": inner_thresholds[method],
                    "n_subjects": int(len(valid_subjects)),
                    "n_trials": int(valid_mask.sum()),
                    "power_selected": (
                        joint_pair["power"]
                        if method == "M9"
                        else independent.selected["power"]
                        if method in {"M3", "M4", "M5", "M6", "M7", "M8", "M10"}
                        else shared.selected["power"]
                        if method == "M2"
                        else fixed_pair["power"]
                        if method == "M1"
                        else "raw"
                    ),
                    "connectivity_selected": (
                        joint_pair["connectivity"]
                        if method == "M9"
                        else independent.selected["connectivity"]
                        if method in {"M3", "M4", "M5", "M6", "M7", "M8", "M10"}
                        else shared.selected["connectivity"]
                        if method == "M2"
                        else fixed_pair["connectivity"]
                        if method == "M1"
                        else "raw"
                    ),
                }
            )
        selection_rows.append(
            {
                "outer_fold": outer_index,
                "independent_power": independent.selected["power"],
                "independent_connectivity": independent.selected[
                    "connectivity"
                ],
                "shared_candidate": shared.selected["power"],
                "joint_power": joint_pair["power"],
                "joint_connectivity": joint_pair["connectivity"],
                "joint_weight_power": joint_weights.power,
            }
        )
        for scope, weight_map in (("ecmad", weights), ("raw", raw_weights)):
            for strategy, value in weight_map.items():
                weight_rows.append(
                    {
                        "outer_fold": outer_index,
                        "scope": scope,
                        "strategy": strategy,
                        "weight_power": value.power,
                        "weight_connectivity": value.connectivity,
                        "hard_gate": bool(
                            value.detail.get("hard_gate", False)
                        ),
                    }
                )
        print(
            f"Outer fold {outer_index + 1}/{outer_folds} complete "
            f"(independent={independent.selected['power']}/"
            f"{independent.selected['connectivity']}, "
            f"joint={joint_pair['power']}/{joint_pair['connectivity']})",
            flush=True,
        )
    for method in METHODS:
        if np.isnan(outer_predictions[method]).any():
            raise ValueError(
                f"Outer OOF predictions incomplete for {method}"
            )
    if (outer_assignment < 0).any():
        raise ValueError("Every development trial must belong to one outer fold")
    target = output / "phase6"
    outer_frame = dev_frame[["subject_id", "sample", "label", "fold"]].copy()
    outer_frame["outer_fold"] = outer_assignment
    for method in METHODS:
        outer_frame[method] = outer_predictions[method]
        outer_frame[f"{method}_threshold"] = outer_thresholds[method]
    write_csv(target / "outer_oof_predictions.csv", outer_frame)
    fold_table = pd.DataFrame(fold_rows)
    write_csv(target / "nested_cv_results.csv", fold_table)
    summary = evaluation.summarize_methods(
        labels, outer_predictions, outer_assignment
    )
    summary["method_name"] = summary["method"].map(METHOD_NAMES)
    intervals = []
    for method in METHODS:
        interval = statistics.subject_auc_ci(
            labels,
            outer_predictions[method],
            subjects,
            outer_assignment,
            n_boot=n_boot,
            seed=seed,
        )
        intervals.append({"method": method, **interval})
    summary = summary.merge(
        pd.DataFrame(intervals), on="method", how="left"
    )
    summary["n_subjects"] = int(len(unique_subjects))
    comparisons = statistics.compare_methods(
        labels,
        outer_predictions,
        subjects,
        outer_assignment,
        reference=reference,
        n_boot=n_boot,
        seed=seed,
    )
    comparison_table = pd.DataFrame(comparisons)
    comparison_table["is_primary"] = comparison_table["method"].eq(primary)
    secondary = ~comparison_table["is_primary"]
    comparison_table["p_holm_secondary"] = comparison_table["p_value"]
    if secondary.any():
        comparison_table.loc[secondary, "p_holm_secondary"] = (
            statistics.holm_adjust(
                comparison_table.loc[secondary, "p_value"].tolist()
            )
        )
    comparison_table["significant_secondary_0_05"] = (
        comparison_table["p_holm_secondary"] < 0.05
    )
    write_csv(target / "statistical_comparison.csv", comparison_table)
    write_csv(target / "ablation_results.csv", summary)

    stability = pd.DataFrame(selection_rows)
    write_csv(target / "selection_by_fold.csv", stability)
    frequency_rows = []
    for column, label in (
        ("independent_power", "power"),
        ("independent_connectivity", "connectivity"),
        ("shared_candidate", "shared"),
        ("joint_power", "joint_power"),
        ("joint_connectivity", "joint_connectivity"),
    ):
        counts = stability[column].value_counts()
        for candidate, count in counts.items():
            branch, phase_tag = (
                ("raw", "raw")
                if candidate == "raw"
                else tuple(candidate.split("_", 1))
            )
            frequency_rows.append(
                {
                    "role": label,
                    "candidate": candidate,
                    "branch": branch,
                    "phase_tag": phase_tag,
                    "count": int(count),
                    "frequency": float(count / len(stability)),
                }
            )
    frequency_frame = pd.DataFrame(frequency_rows)
    write_csv(target / "selection_stability.csv", frequency_frame)
    for column in ("branch", "phase_tag"):
        aggregated = (
            frequency_frame.groupby(["role", column])["count"]
            .sum()
            .rename("count")
            .reset_index()
        )
        aggregated["frequency"] = aggregated["count"] / len(stability)
        write_csv(
            target / f"{column}_frequency.csv", aggregated
        )
    weight_table = pd.DataFrame(weight_rows)
    weight_summary = (
        weight_table.groupby(["scope", "strategy"])["weight_power"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    hard_fraction = (
        weight_table.groupby(["scope", "strategy"])["hard_gate"]
        .mean()
        .rename("hard_gate_fraction")
        .reset_index()
    )
    weight_summary = weight_summary.merge(
        hard_fraction, on=["scope", "strategy"], how="left"
    )
    write_csv(target / "weight_stability.csv", weight_summary)
    write_csv(target / "weight_by_fold.csv", weight_table)

    final = {
        "final_method": primary,
        "final_method_name": METHOD_NAMES[primary],
        "primary_endpoint": f"{primary} vs {reference}",
        "final_selection": (
            json.loads(
                (output / "phase5" / "joint_selection.json").read_text()
            )
            if (output / "phase5" / "joint_selection.json").is_file()
            else None
        ),
        "final_holdout": (
            json.loads(
                (output / "phase5" / "joint_holdout_metrics.json").read_text()
            )
            if (output / "phase5" / "joint_holdout_metrics.json").is_file()
            else None
        ),
        "final_model": "phase5/joint_model.joblib",
        "nested_estimate": summary.loc[
            summary.method.eq(primary)
        ].to_dict("records")[0],
        "nested_ci95": {
            "low": float(
                summary.loc[summary.method.eq(primary), "ci95_low"].iloc[0]
            ),
            "high": float(
                summary.loc[summary.method.eq(primary), "ci95_high"].iloc[0]
            ),
        },
        "primary_comparison": comparison_table.loc[
            comparison_table.method.eq(primary)
        ].to_dict("records"),
        "research_gains": _research_gains(
            summary,
            json.loads(
                (output / "phase4" / "complementarity.json").read_text()
            )
            if (output / "phase4" / "complementarity.json").is_file()
            else None,
        ),
        "holdout_used_for_exploration": True,
        "note": (
            "The confirmatory estimate is the participant-level nested CV "
            "on development data. Holdout comparisons in Phases 2-5 are "
            "descriptive; the final method was pre-specified as M9."
        ),
    }
    save_json(target / "final_metrics.json", final)
    cross_rows = [
        evaluation.cross_dataset_table("erp_core_flanker", summary, primary)
    ]
    holdout_path = output / "phase5" / "joint_holdout_metrics.json"
    if holdout_path.is_file():
        cross_rows[0]["holdout_auroc"] = float(
            json.loads(holdout_path.read_text())["holdout"]["auroc"]
        )
    write_csv(
        target / "cross_dataset_results.csv", pd.DataFrame(cross_rows)
    )
    print(
        f"Nested CV complete: {primary} mean-fold AUROC "
        f"{summary.loc[summary.method.eq(primary), 'auroc_mean_fold'].iloc[0]:.4f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Stage: final report
# ---------------------------------------------------------------------------
def stage_report(cfg: dict, output: Path) -> None:
    target = output / "phase6"
    lines = [
        "# Dataset-adaptive ECMAD-XGBoost 研究实验报告",
        "",
        "数据：ERP-CORE Flankers（ERN 任务），受试者级不交叉划分。",
        f"开发集 {int(cfg['selection']['folds'])} 折用于候选选择，"
        f"20% 受试者作为 Holdout；Phase 6 使用 5 折外层 × 3 折内层 "
        f"Nested CV；确认性结论来自 Nested CV。",
        "",
    ]
    baseline_path = output / "baseline" / "baseline_metrics.json"
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text())
        rows = []
        for phase in ("development", "holdout"):
            for name, values in baseline[phase].items():
                rows.append(
                    {
                        "phase": phase,
                        "model": name,
                        "auroc": values["auroc"],
                        "auprc": values["auprc"],
                        "balanced_accuracy": values["balanced_accuracy"],
                    }
                )
        lines.extend(
            [
                "## Phase 0 — 冻结基线",
                "",
                f"选中 Power=`{baseline['selected']['power']}`，"
                f"Connectivity=`{baseline['selected']['connectivity']}`。",
                "",
                f"开发集 {baseline['n_subjects']} 人 / "
                f"{baseline['n_trials']} 试次；Holdout "
                f"{baseline['n_holdout_subjects']} 人 / "
                f"{baseline['n_holdout_trials']} 试次。",
                "",
                _md_table(pd.DataFrame(rows)),
                "",
                f"可复现性：重复 OOF 最大绝对差 "
                f"{baseline['reproducibility'].get('max_abs_difference', float('nan')):.3e}"
                f"（容差 {baseline['reproducibility'].get('tolerance', 1e-6):.0e}），"
                f"通过={baseline['reproducibility'].get('passed')}。",
                "",
            ]
        )
    selection_path = output / "phase1" / "selection.json"
    if selection_path.is_file():
        search = json.loads(selection_path.read_text())
        lines.extend(
            [
                "## Phase 1 — 独立与共享搜索",
                "",
                f"候选模型 {search['n_candidates']} 个，候选拟合 "
                f"{search['candidate_fits']} 次。",
                "",
                f"- Independent：power=`{search['independent']['selected']['power']}`，"
                f"connectivity=`{search['independent']['selected']['connectivity']}`",
                f"- Shared：`{search['shared']['selected']['power']}`",
                "",
            ]
        )
    fusion_path = output / "phase2" / "fusion_comparison.csv"
    if fusion_path.is_file():
        table = pd.read_csv(fusion_path)
        shown = table[
            [
                "scope",
                "strategy",
                "weight_power",
                "dev_auroc",
                "delta_vs_best_single",
                "holdout_auroc",
                "holdout_brier",
            ]
        ]
        lines.extend(
            [
                "## Phase 2-4 — 自适应融合",
                "",
                _md_table(shown),
                "",
            ]
        )
    reproduction_path = output / "phase2" / "baseline_reproduction.json"
    if reproduction_path.is_file():
        reproduction = json.loads(reproduction_path.read_text())
        lines.extend(
            [
                "Phase 0 等权基线复现审计："
                f"预测最大绝对差 "
                f"{reproduction['max_abs_prediction_difference']:.3e}，"
                f"开发/留出 AUROC 差 "
                f"{reproduction['metric_deltas']['development_auroc']:+.3e} / "
                f"{reproduction['metric_deltas']['holdout_auroc']:+.3e}，"
                f"通过={reproduction['passed']}。",
                "",
            ]
        )
    holdout_comparison_path = (
        output / "phase2" / "holdout_paired_comparison.csv"
    )
    if holdout_comparison_path.is_file():
        holdout_comparison = pd.read_csv(holdout_comparison_path)
        lines.extend(
            [
                "Holdout 配对比较（描述性，不用于选择方法）：",
                "",
                _md_table(
                    holdout_comparison[
                        [
                            "role",
                            "reference",
                            "method",
                            "delta_auroc",
                            "ci95_low",
                            "ci95_high",
                            "p_value",
                            "p_holm",
                        ]
                    ]
                ),
                "",
            ]
        )
    statistics_path = output / "phase3" / "paired_auc_statistics.json"
    if statistics_path.is_file():
        stats = json.loads(statistics_path.read_text())
        lines.extend(
            [
                "## Phase 3 — 统计不确定性",
                "",
                f"Power − Connectivity 的配对 AUROC 差值 "
                f"{stats['delta']['delta']:+.4f}，95% CI "
                f"[{stats['delta']['ci95_low']:+.4f}, "
                f"{stats['delta']['ci95_high']:+.4f}]，"
                f"p={stats['delta']['p_value']:.4f}。",
                f"效应阈值 {stats['effect_threshold']:.3f}，"
                f"是否允许硬门控：{stats['hard_gate_allowed']}。",
                "",
            ]
        )
        bootstrap_sensitivity_path = (
            output / "phase3" / "bootstrap_sensitivity.csv"
        )
        if bootstrap_sensitivity_path.is_file():
            bootstrap_sensitivity = pd.read_csv(bootstrap_sensitivity_path)
            lines.extend(
                [
                    "Bootstrap 方案敏感性（主分析为 subject_cluster；"
                    "class_stratified_subject 为按类别分层的受试者级重采样）：",
                    "",
                    _md_table(
                        bootstrap_sensitivity[
                            [
                                "bootstrap",
                                "delta",
                                "ci95_low",
                                "ci95_high",
                                "p_value",
                                "primary",
                            ]
                        ]
                    ),
                    "",
                ]
            )
    complementarity_path = output / "phase4" / "complementarity.json"
    if complementarity_path.is_file():
        complementarity = json.loads(complementarity_path.read_text())
        paired = complementarity["regularized_vs_best_single_paired"]
        lines.extend(
            [
                "## Phase 4 — 预测互补性",
                "",
                f"Power 与 Connectivity 预测相关：Pearson "
                f"{complementarity['pearson']:+.3f}，Spearman "
                f"{complementarity['spearman']:+.3f}；误差 Jaccard "
                f"{complementarity['errors']['jaccard']:.3f}。",
                f"正则化融合相对最强单管线 AUROC 差 "
                f"{paired['delta']:+.4f}，95% CI "
                f"[{paired['ci95_low']:+.4f}, {paired['ci95_high']:+.4f}]，"
                f"p={paired['p_value']:.4f}。",
                "",
            ]
        )
    joint_path = output / "phase5" / "joint_selection.json"
    if joint_path.is_file():
        joint = json.loads(joint_path.read_text())
        lines.extend(
            [
                "## Phase 5 — Top-K 联合搜索",
                "",
                f"K={joint['k']}，评价组合 {joint['combinations_evaluated']} 个，"
                f"耗时 {joint['seconds']:.2f}s。选中 "
                f"`{joint['selected']['power']}` + "
                f"`{joint['selected']['connectivity']}`，"
                f"权重 {joint['weights']['power']:.3f}/"
                f"{joint['weights']['connectivity']:.3f}。"
                f"是否改变独立选择：{joint['changed_by_joint_search']}。",
                "",
            ]
        )
        holdout_path = output / "phase5" / "joint_holdout_metrics.json"
        if holdout_path.is_file():
            holdout = json.loads(holdout_path.read_text())["holdout"]
            lines.extend(
                [
                    f"冻结后 Holdout（描述性）：AUROC "
                    f"{holdout['auroc']:.4f}，AUPRC {holdout['auprc']:.4f}，"
                    f"Brier {holdout['brier']:.4f}，平衡准确率 "
                    f"{holdout['balanced_accuracy']:.4f}。",
                    "",
                ]
            )
        sensitivity_path = output / "phase5" / "topk_sensitivity.csv"
        if sensitivity_path.is_file():
            sensitivity = pd.read_csv(sensitivity_path)
            lines.extend(
                [
                    _md_table(
                        sensitivity[
                            [
                                "k",
                                "pairs_evaluated",
                                "combinations_evaluated",
                                "seconds",
                                "power_candidate",
                                "connectivity_candidate",
                                "weight_power",
                                "dev_mean_fold_auroc",
                                "holdout_auroc",
                                "matches_independent",
                            ]
                        ]
                    ),
                    "",
                ]
            )
    ablation_path = target / "ablation_results.csv"
    if ablation_path.is_file():
        ablation = pd.read_csv(ablation_path)
        shown = ablation[
            [
                "method",
                "method_name",
                "auroc_mean_fold",
                "auroc_pooled",
                "ci95_low",
                "ci95_high",
                "auprc",
                "brier",
            ]
        ]
        lines.extend(
            [
                "## Phase 6 — Nested CV 与消融",
                "",
                _md_table(shown),
                "",
            ]
        )
    stability_path = target / "selection_stability.csv"
    if stability_path.is_file():
        stability = pd.read_csv(stability_path)
        lines.extend(
            [
                "## 选择稳定性（外层折频率）",
                "",
                _md_table(
                    stability[
                        [
                            "role",
                            "candidate",
                            "branch",
                            "phase_tag",
                            "count",
                            "frequency",
                        ]
                    ]
                ),
                "",
            ]
        )
    comparison_path = target / "statistical_comparison.csv"
    if comparison_path.is_file():
        comparison = pd.read_csv(comparison_path)
        lines.extend(
            [
                "## 配对统计比较（参考 M3）",
                "",
                _md_table(
                    comparison[
                        [
                            "method",
                            "delta_auroc",
                            "ci95_low",
                            "ci95_high",
                            "p_value",
                            "p_holm_secondary",
                            "is_primary",
                        ]
                    ]
                ),
                "",
            ]
        )
        primary_rows = comparison.loc[comparison["is_primary"].astype(bool)]
        if len(primary_rows):
            row = primary_rows.iloc[0]
            lines.extend(
                [
                    f"主要终点 {row['method']} vs {row['reference']}："
                    f"ΔAUROC {row['delta_auroc']:+.4f}，95% CI "
                    f"[{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}]，"
                    f"p={row['p_value']:.4f}（主要终点不校正）；"
                    "次要终点采用 Holm 校正并报告于 p_holm_secondary。",
                    "",
                ]
            )
    final_path = target / "final_metrics.json"
    if final_path.is_file():
        final = json.loads(final_path.read_text())
        gains = final.get("research_gains") or {}
        if gains:
            lines.extend(
                [
                    "## 核心研究指标",
                    "",
                    _md_table(
                        pd.DataFrame(
                            [
                                {"metric": name, "gain": value}
                                for name, value in gains.items()
                            ]
                        )
                    ),
                    "",
                    "Gain 的正负号直接表示方向；未达到统计显著或为负值时，"
                    "不解释为方法收益。Complementarity Gain 为开发集 OOF 估计。",
                    "",
                ]
            )
    weight_path = target / "weight_stability.csv"
    if weight_path.is_file():
        weights = pd.read_csv(weight_path)
        lines.extend(
            [
                "## 融合权重稳定性",
                "",
                _md_table(weights),
                "",
            ]
        )
    lines.extend(
        [
            "## 负向与不显著结果",
            "",
            "所有融合策略与消融结果均保留在 `phase2/fusion_comparison.csv`、"
            "`phase4/fusion_ablation.csv`、`phase5/topk_sensitivity.csv` 和 "
            "`phase6/ablation_results.csv`。未达到统计显著的比较不会被删除，"
            "也不会被解释为性能提升。",
            "",
            "## 局限性",
            "",
            "- Holdout 受试者数量有限，区间较宽；Phase 2-5 的 Holdout 数字为描述性。",
            "- 只有 ERP-CORE Flankers 一个符合条件的数据集，跨数据集接口保留但未执行第二数据集。",
            "- 阈值在开发集 OOF 上选择，再冻结用于 Holdout；其不确定性未单独做区间估计。",
            "",
            "## 复现",
            "",
            "```bash",
            "conda run --no-capture-output -n eeg_pipeline python "
            "scripts/run_ecmad_input_selection.py all --workers 16 --threads 4",
            "```",
            "",
        ]
    )
    (target / "final_report.md").write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        nargs="?",
        choices=(
            "prepare",
            "baseline",
            "search",
            "fusion",
            "joint",
            "nested",
            "report",
            "predict",
            "all",
        ),
        default="all",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "adaptive_fusion.yaml",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--repro-check", action="store_true")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--recording", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == "predict":
        if args.bundle is None or args.recording is None:
            raise SystemExit("predict requires --bundle and --recording")
        bundle = joblib.load(args.bundle)
        print(
            json.dumps(
                flanker.predict_subject(bundle, args.recording),
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )
        return
    if args.workers < 1 or args.threads < 1:
        raise ValueError("workers and threads must be positive")
    cfg = flanker.experiment_config(args.config)
    output = Path(
        args.output_dir or cfg["paths"]["results_dir"]
    ).expanduser().resolve()
    _mkdirs(output)
    stages = (
        ("prepare", "baseline", "search", "fusion", "joint", "nested", "report")
        if args.stage == "all"
        else (args.stage,)
    )
    baseline_cfg = cfg
    if "baseline" in stages:
        baseline_cfg = flanker.experiment_config(
            ROOT / "configs" / "baseline_config.yaml"
        )
    data = None
    if "prepare" not in stages and any(stage != "prepare" for stage in stages):
        data = flanker.load_dataset(output, cfg)
        print(
            f"Loaded {len(data.frame)} trials from "
            f"{data.frame.subject_id.nunique()} subjects "
            f"({int(data.frame.split.eq('development').sum())} development, "
            f"{int(data.frame.split.eq('holdout').sum())} holdout)",
            flush=True,
        )
    for stage in stages:
        started = time.time()
        print(f"=== Stage {stage} ===", flush=True)
        if stage == "prepare":
            stage_prepare(cfg, output, args)
            data = flanker.load_dataset(output, cfg)
        elif stage == "baseline":
            stage_baseline(baseline_cfg, data, output, args)
        elif stage == "search":
            stage_search(cfg, data, output, args)
        elif stage == "fusion":
            stage_fusion(cfg, data, output, args)
        elif stage == "joint":
            stage_joint(cfg, data, output, args)
        elif stage == "nested":
            stage_nested(cfg, data, output, args)
        elif stage == "report":
            stage_report(cfg, output)
        print(f"=== Stage {stage} finished in {time.time() - started:.1f}s ===", flush=True)
    print(f"Artifacts: {output}", flush=True)


if __name__ == "__main__":
    main()
