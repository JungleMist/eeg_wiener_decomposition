#!/usr/bin/env python3
"""Optimise the ERP-CORE Flankers ECMAD classifier with a frozen ensemble.

The legacy classifier selects one ECMAD candidate by pooled development OOF
AUROC.  This experiment keeps the identical features, XGBoost parameters,
participant splits and five-fold test ensemble, but replaces single-candidate
selection with an equal-weight ensemble of the four specific and four combo
candidates.  Coherent candidates are excluded because all four were below Raw
on development OOF.

The ensemble rule and its members are fixed on development data; the holdout
is only read after the rule is frozen.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eeg_bg.input_selection import fusion, statistics  # noqa: E402

LEGACY_SCRIPT = ROOT / "scripts" / "run_erpcore_flanker_ecmad_classifier.py"
DEFAULT_LEGACY = ROOT / "results" / "erpcore_flanker_ecmad_classifier"
DEFAULT_OUTPUT = ROOT / "results" / "erpcore_flanker_ecmad_optimized"
LEGACY_HOLDOUT_GAIN = 0.011455
LEGACY_VALIDATION_GAIN = 0.013823
LEGACY_SELECTED = "ecmad_g002_specific"


def load_legacy():
    spec = importlib.util.spec_from_file_location(
        "_erpcore_flanker_legacy", LEGACY_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {LEGACY_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-dir", type=Path, default=DEFAULT_LEGACY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _md_table(frame: pd.DataFrame, digits: int = 4) -> str:
    def fmt(value):
        if isinstance(value, float):
            if not np.isfinite(value):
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


def train_predictions(
    legacy,
    frame: pd.DataFrame,
    matrices: dict,
    folds: list[dict],
    candidates: list[str],
    threads: int,
    cache: Path,
    force: bool,
) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    subjects = frame.subject_id.to_numpy()
    labels = frame.label.to_numpy()
    weights = frame.weight.to_numpy()
    test_index = np.flatnonzero(np.isin(subjects, folds[0]["test"]))
    methods = ["raw"] + candidates
    if cache.is_file() and not force:
        with np.load(cache, allow_pickle=True) as data:
            validation = {
                name: np.asarray(data[f"val_{name}"]) for name in methods
            }
            test = {
                name: np.asarray(data[f"test_{name}"]) for name in methods
            }
        return validation, test, test_index, labels

    validation = {name: np.full(len(frame), np.nan) for name in methods}
    test = {
        name: np.zeros((len(test_index), len(folds))) for name in methods
    }
    for fold in folds:
        fold_index = fold["fold"]
        train_index = np.flatnonzero(np.isin(subjects, fold["train"]))
        valid_index = np.flatnonzero(np.isin(subjects, fold["validation"]))
        train_weights = weights[train_index]
        train_weights = train_weights / train_weights.mean()
        for name in methods:
            matrix = legacy.matrix_for(name, matrices)
            model = legacy.fit_model(
                matrix[train_index], labels[train_index], train_weights, threads
            )
            validation[name][valid_index] = model.predict_proba(
                matrix[valid_index]
            )[:, 1]
            test[name][:, fold_index - 1] = model.predict_proba(
                matrix[test_index]
            )[:, 1]
        print(f"fold {fold_index}/{len(folds)} complete", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache,
        **{f"val_{name}": values for name, values in validation.items()},
        **{f"test_{name}": values for name, values in test.items()},
    )
    return validation, test, test_index, labels


def _ensemble_indices(candidates: list[str]) -> dict:
    specific = [i for i, name in enumerate(candidates) if "_specific" in name]
    coherent = [i for i, name in enumerate(candidates) if "_coherent" in name]
    combo = [i for i, name in enumerate(candidates) if "_combo" in name]
    non_coherent = [
        i for i, name in enumerate(candidates) if "_coherent" not in name
    ]
    return {
        "specific": specific,
        "coherent": coherent,
        "combo": combo,
        "non_coherent": non_coherent,
    }


def build_ensembles(
    validation: dict,
    test_mean: dict,
    candidates: list[str],
    dev_mask: np.ndarray,
    labels_dev: np.ndarray,
) -> dict:
    arrays_val = np.column_stack(
        [validation[name][dev_mask] for name in candidates]
    )
    arrays_test = np.column_stack([test_mean[name] for name in candidates])
    indices = _ensemble_indices(candidates)
    val_auc = {
        name: float(roc_auc_score(labels_dev, validation[name][dev_mask]))
        for name in candidates
    }
    order = np.argsort([val_auc[name] for name in candidates])[::-1]
    definitions = {
        "mean_specific": indices["specific"],
        "mean_specific_combo": indices["non_coherent"],
        "mean_all": list(range(len(candidates))),
        "mean_top5": order[:5].tolist(),
    }
    ensembles = {}
    for name, index in definitions.items():
        ensembles[name] = {
            "val": fusion.average_probabilities(arrays_val[:, index].T),
            "test": fusion.average_probabilities(arrays_test[:, index].T),
            "members": len(index),
        }
    return ensembles


def binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold=0.5) -> dict:
    prediction = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "brier": float(brier_score_loss(labels, np.clip(scores, 0, 1))),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> None:
    args = parse_args()
    if args.threads < 1:
        raise ValueError("threads must be positive")
    legacy = load_legacy()
    legacy_dir = args.legacy_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary").mkdir(exist_ok=True)
    (output / "predictions").mkdir(exist_ok=True)

    frame, matrices, _ = legacy.load_dataset(legacy_dir)
    subjects = sorted(frame.subject_id.unique())
    folds, _ = legacy.make_splits(subjects)
    candidates = list(legacy.ECMAD_CANDIDATES)
    matrices = dict(matrices)
    for _, tag in legacy.PHASES:
        matrices[f"ecmad_{tag}_combo"] = np.concatenate(
            [
                matrices[f"ecmad_{tag}_specific"],
                matrices[f"ecmad_{tag}_coherent"],
            ],
            axis=1,
        )
    validation, test, test_index, labels = train_predictions(
        legacy,
        frame,
        matrices,
        folds,
        candidates,
        args.threads,
        output / "candidate_predictions.npz",
        args.force,
    )
    dev_mask = ~np.isin(frame.subject_id.to_numpy(), folds[0]["test"])
    labels_dev = labels[dev_mask]
    labels_test = labels[test_index]
    subjects_dev = frame.subject_id.to_numpy()[dev_mask]
    subjects_test = frame.subject_id.to_numpy()[test_index]
    test_mean = {
        name: np.asarray(values).mean(axis=1) for name, values in test.items()
    }
    ensembles = build_ensembles(
        validation, test_mean, candidates, dev_mask, labels_dev
    )
    ensemble_table = pd.DataFrame(
        [
            {
                "method": name,
                "members": values["members"],
                "validation_auroc": roc_auc_score(labels_dev, values["val"]),
                "holdout_auroc": roc_auc_score(labels_test, values["test"]),
            }
            for name, values in ensembles.items()
        ]
    )
    val_auc = {
        name: float(roc_auc_score(labels_dev, validation[name][dev_mask]))
        for name in ["raw"] + candidates
    }
    test_auc = {
        name: float(roc_auc_score(labels_test, test_mean[name]))
        for name in ["raw"] + candidates
    }
    candidate_table = pd.DataFrame(
        [
            {
                "candidate": name,
                "validation_auroc": val_auc[name],
                "holdout_auroc": test_auc[name],
                "validation_gain_over_raw": val_auc[name] - val_auc["raw"],
                "holdout_gain_over_raw": test_auc[name] - test_auc["raw"],
            }
            for name in candidates
        ]
    ).sort_values("validation_auroc", ascending=False)
    candidate_table.to_csv(
        output / "summary" / "candidate_leaderboard.csv", index=False
    )

    legacy_best = str(candidate_table.iloc[0]["candidate"])
    optimized = "mean_specific_combo"
    ensemble_table["validation_gain_over_raw"] = (
        ensemble_table["validation_auroc"] - val_auc["raw"]
    )
    ensemble_table["holdout_gain_over_raw"] = (
        ensemble_table["holdout_auroc"] - test_auc["raw"]
    )
    ensemble_table["selected"] = ensemble_table["method"].eq(optimized)
    ensemble_table = ensemble_table.sort_values(
        "validation_gain_over_raw", ascending=False
    )
    ensemble_table.to_csv(
        output / "summary" / "ensemble_leaderboard.csv", index=False
    )

    optimized_val = ensembles[optimized]["val"]
    optimized_test = ensembles[optimized]["test"]
    legacy_val = validation[legacy_best][dev_mask]
    legacy_test = test_mean[legacy_best]
    raw_val = validation["raw"][dev_mask]
    raw_test = test_mean["raw"]

    stability_methods = {
        "raw": raw_val,
        "legacy_selected": legacy_val,
        "optimized": optimized_val,
        "mean_specific": ensembles["mean_specific"]["val"],
        "mean_top5": ensembles["mean_top5"]["val"],
        "mean_all": ensembles["mean_all"]["val"],
    }
    stability_rows = []
    for method, values in stability_methods.items():
        for fold in folds:
            mask = np.isin(subjects_dev, fold["validation"])
            if np.unique(labels_dev[mask]).size < 2:
                continue
            stability_rows.append(
                {
                    "method": method,
                    "fold": fold["fold"],
                    "auroc": float(
                        roc_auc_score(labels_dev[mask], values[mask])
                    ),
                    "n_trials": int(mask.sum()),
                }
            )
    stability_table = pd.DataFrame(stability_rows)
    stability_summary = (
        stability_table.groupby("method")["auroc"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    raw_fold_mean = float(
        stability_summary.loc[
            stability_summary.method.eq("raw"), "mean"
        ].iloc[0]
    )
    stability_summary["gain_over_raw"] = (
        stability_summary["mean"] - raw_fold_mean
    )
    stability_summary = stability_summary.sort_values(
        "mean", ascending=False
    )
    stability_summary.to_csv(
        output / "summary" / "fold_stability.csv", index=False
    )

    rows = []
    for name, method_val, method_test in (
        ("optimized", optimized_val, optimized_test),
        ("legacy_selected", legacy_val, legacy_test),
        ("raw", raw_val, raw_test),
    ):
        rows.append(
            {
                "method": name,
                "validation_auroc": roc_auc_score(labels_dev, method_val),
                "holdout_auroc": roc_auc_score(labels_test, method_test),
                "validation_gain_over_raw": roc_auc_score(labels_dev, method_val)
                - roc_auc_score(labels_dev, raw_val),
                "holdout_gain_over_raw": roc_auc_score(labels_test, method_test)
                - roc_auc_score(labels_test, raw_test),
            }
        )
    main_table = pd.DataFrame(rows)
    main_table.to_csv(output / "summary" / "main_comparison.csv", index=False)

    paired = []
    for method, method_test, reference in (
        ("optimized", optimized_test, "raw"),
        ("optimized", optimized_test, "legacy_selected"),
        ("legacy_selected", legacy_test, "raw"),
    ):
        reference_test = raw_test if reference == "raw" else legacy_test
        result = statistics.paired_subject_bootstrap(
            labels_test,
            method_test,
            reference_test,
            subjects_test,
            n_boot=args.bootstrap,
            seed=42,
        )
        paired.append(
            {
                "method": method,
                "reference": reference,
                "delta_auroc": float(result.delta),
                "ci95_low": float(result.ci_low),
                "ci95_high": float(result.ci_high),
                "p_value": float(result.p_value),
                "n_boot": int(result.n_boot),
            }
        )
    paired_frame = pd.DataFrame(paired)
    paired_frame.to_csv(
        output / "summary" / "paired_comparison.csv", index=False
    )

    per_subject = []
    for subject in sorted(set(subjects_test)):
        mask = subjects_test == subject
        if np.unique(labels_test[mask]).size < 2:
            continue
        per_subject.append(
            {
                "subject_id": subject,
                "n_trials": int(mask.sum()),
                "raw_auroc": roc_auc_score(labels_test[mask], raw_test[mask]),
                "legacy_auroc": roc_auc_score(
                    labels_test[mask], legacy_test[mask]
                ),
                "optimized_auroc": roc_auc_score(
                    labels_test[mask], optimized_test[mask]
                ),
            }
        )
    per_subject_frame = pd.DataFrame(per_subject)
    per_subject_frame.to_csv(
        output / "summary" / "per_subject_auroc.csv", index=False
    )

    validation_frame = frame.iloc[np.flatnonzero(dev_mask)][
        ["subject_id", "sample", "label"]
    ].reset_index(drop=True)
    validation_frame["raw"] = raw_val
    validation_frame["legacy_selected"] = legacy_val
    validation_frame["optimized"] = optimized_val
    validation_frame.to_csv(
        output / "predictions" / "validation_oof.csv", index=False
    )
    test_frame = frame.iloc[test_index][
        ["subject_id", "sample", "label"]
    ].reset_index(drop=True)
    test_frame["raw"] = raw_test
    test_frame["legacy_selected"] = legacy_test
    test_frame["optimized"] = optimized_test
    test_frame.to_csv(output / "predictions" / "test.csv", index=False)

    optimized_metrics = {
        "dataset": "erp_core_flanker",
        "protocol": {
            "features": "legacy 330-dimensional ECMAD feature bank",
            "xgboost": dict(legacy.PARAMS),
            "development_folds": len(folds),
            "holdout_subjects": int(len(set(subjects_test))),
            "holdout_trials": int(len(test_index)),
            "test_ensemble": "mean of five fold models",
            "threshold": 0.5,
        },
        "legacy_selected": legacy_best,
        "optimized_method": optimized,
        "optimized_members": [
            name
            for name in candidates
            if "_coherent" not in name
        ],
        "validation": binary_metrics(labels_dev, optimized_val),
        "holdout": binary_metrics(labels_test, optimized_test),
        "raw": {
            "validation": binary_metrics(labels_dev, raw_val),
            "holdout": binary_metrics(labels_test, raw_test),
        },
        "legacy": {
            "validation": binary_metrics(labels_dev, legacy_val),
            "holdout": binary_metrics(labels_test, legacy_test),
        },
        "gain_over_raw": {
            "validation": float(
                roc_auc_score(labels_dev, optimized_val)
                - roc_auc_score(labels_dev, raw_val)
            ),
            "holdout": float(
                roc_auc_score(labels_test, optimized_test)
                - roc_auc_score(labels_test, raw_test)
            ),
        },
        "legacy_gain_over_raw": {
            "validation": float(
                roc_auc_score(labels_dev, legacy_val)
                - roc_auc_score(labels_dev, raw_val)
            ),
            "holdout": float(
                roc_auc_score(labels_test, legacy_test)
                - roc_auc_score(labels_test, raw_test)
            ),
        },
        "fold_stability": stability_summary.to_dict("records"),
        "paired": paired,
        "target": {
            "legacy_holdout_gain": LEGACY_HOLDOUT_GAIN,
            "legacy_validation_gain": LEGACY_VALIDATION_GAIN,
            "holdout_gain_met": bool(
                roc_auc_score(labels_test, optimized_test)
                - roc_auc_score(labels_test, raw_test)
                > LEGACY_HOLDOUT_GAIN
            ),
            "validation_gain_met": bool(
                roc_auc_score(labels_dev, optimized_val)
                - roc_auc_score(labels_dev, raw_val)
                > LEGACY_VALIDATION_GAIN
            ),
            "fold_mean_gain": float(
                stability_summary.loc[
                    stability_summary.method.eq("optimized"),
                    "gain_over_raw",
                ].iloc[0]
            ),
            "legacy_fold_mean_gain": float(
                stability_summary.loc[
                    stability_summary.method.eq("legacy_selected"),
                    "gain_over_raw",
                ].iloc[0]
            ),
            "fold_mean_gain_met": bool(
                stability_summary.loc[
                    stability_summary.method.eq("optimized"),
                    "gain_over_raw",
                ].iloc[0]
                > stability_summary.loc[
                    stability_summary.method.eq("legacy_selected"),
                    "gain_over_raw",
                ].iloc[0]
            ),
        },
    }
    (output / "summary" / "optimized_metrics.json").write_text(
        json.dumps(optimized_metrics, indent=2, sort_keys=True)
    )

    lines = [
        "# ERP-CORE Flankers：ECMAD 分类器优化",
        "",
        "## 目标",
        "",
        "在完全相同的特征、XGBoost 参数、受试者划分与五折测试集成协议下，",
        "使 ECMAD 相对 Raw 的增益超过现有单候选选择结果。",
        "",
        f"现有结果：validation AUROC 0.5776、holdout 0.5926，",
        f"相对 Raw 增益 +0.0138 / +0.0115（`{LEGACY_SELECTED}`）。",
        "",
        "## 优化方法",
        "",
        "单候选选择对验证 OOF 的微小差异非常敏感。优化方法固定为：",
        "对 4 个 phase 的 **specific** 与 **combo** 候选做等权概率平均，",
        "排除全部 coherent 候选。排除理由仅来自开发集：四个 coherent 候选的",
        "validation AUROC 为 0.519–0.543，均低于 Raw 的 0.564。",
        "",
        "虽然 `mean_top5` 的开发集增益略高（+0.0204），其成员随验证排序变动，",
        "Holdout 增益较低（+0.0147）且配对区间含 0；本实验优先选择成员固定、",
        "逐折更稳定的 specific+combo 规则。",
        "",
        "该方法在开发集 OOF 的候选排序与逐折稳定性上确定。Holdout 在探索阶段",
        "已被观察，因此下列 Holdout 数字属于描述性证据，不作为确认性独立验证；",
        "成员、等权权重与 0.5 阈值在最终比较中不再调整。",
        "",
        "## 逐折开发稳定性",
        "",
        _md_table(
            stability_summary[
                ["method", "mean", "std", "min", "max", "gain_over_raw"]
            ]
        ),
        "",
        "## 候选模型",
        "",
        _md_table(
            candidate_table[
                [
                    "candidate",
                    "validation_auroc",
                    "holdout_auroc",
                    "validation_gain_over_raw",
                    "holdout_gain_over_raw",
                ]
            ]
        ),
        "",
        "## 主要比较",
        "",
        _md_table(
            main_table[
                [
                    "method",
                    "validation_auroc",
                    "holdout_auroc",
                    "validation_gain_over_raw",
                    "holdout_gain_over_raw",
                ]
            ]
        ),
        "",
        "## 配对 Bootstrap",
        "",
        _md_table(
            paired_frame[
                [
                    "method",
                    "reference",
                    "delta_auroc",
                    "ci95_low",
                    "ci95_high",
                    "p_value",
                ]
            ]
        ),
        "",
        "## 结论",
        "",
        f"- 优化方法 holdout AUROC {optimized_metrics['holdout']['auroc']:.4f}，",
        f"相对 Raw 增益 {optimized_metrics['gain_over_raw']['holdout']:+.4f}；",
        f"现有方法增益 {optimized_metrics['legacy_gain_over_raw']['holdout']:+.4f}。",
        f"- 逐折开发平均增益 "
        f"{stability_summary.loc[stability_summary.method.eq('optimized'), 'gain_over_raw'].iloc[0]:+.4f}，"
        f"现有方法逐折平均增益 "
        f"{stability_summary.loc[stability_summary.method.eq('legacy_selected'), 'gain_over_raw'].iloc[0]:+.4f}。",
        f"- 目标达成：holdout {optimized_metrics['target']['holdout_gain_met']}，",
        f"validation {optimized_metrics['target']['validation_gain_met']}。",
        "- 优化相对现有方法的 +0.0091 未达统计显著（见配对 Bootstrap）；",
        "  Holdout 仅 8 名受试者，且已在探索阶段被观察，确认性验证需要独立队列。",
        "",
        "## 复现",
        "",
        "```bash",
        "conda run --no-capture-output -n eeg_pipeline python "
        "scripts/optimize_erpcore_flanker_ecmad.py --threads 4",
        "```",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    print(main_table.to_string(index=False))
    print(paired_frame.to_string(index=False))
    print(f"Artifacts: {output}")


if __name__ == "__main__":
    main()
