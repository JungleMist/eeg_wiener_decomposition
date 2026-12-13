#!/usr/bin/env python3
"""Regenerate ablation and paired-statistics tables from nested-CV predictions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eeg_bg.input_selection import evaluation, statistics  # noqa: E402
from eeg_bg.input_selection.dataset import write_csv, write_json  # noqa: E402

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


def _clean(value):
    import math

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
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "erpcore_flanker_adaptive",
    )
    parser.add_argument("--reference", default="M3")
    parser.add_argument("--primary", default="M9")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target = args.output_dir.expanduser().resolve() / "phase6"
    frame = pd.read_csv(
        target / "outer_oof_predictions.csv", dtype={"subject_id": str}
    )
    methods = [method for method in METHOD_NAMES if method in frame.columns]
    labels = frame.label.to_numpy()
    subjects = frame.subject_id.to_numpy(dtype=str)
    folds = frame.outer_fold.to_numpy()
    predictions = {method: frame[method].to_numpy(float) for method in methods}
    summary = evaluation.summarize_methods(labels, predictions, folds)
    summary["method_name"] = summary["method"].map(METHOD_NAMES)
    intervals = pd.DataFrame(
        [
            {
                "method": method,
                **statistics.subject_auc_ci(
                    labels,
                    predictions[method],
                    subjects,
                    folds,
                    n_boot=args.bootstrap,
                    seed=args.seed,
                ),
            }
            for method in methods
        ]
    )
    summary = summary.merge(intervals, on="method", how="left")
    summary["n_subjects"] = int(frame.subject_id.nunique())
    write_csv(target / "ablation_results.csv", summary)
    comparison = pd.DataFrame(
        statistics.compare_methods(
            labels,
            predictions,
            subjects,
            folds,
            reference=args.reference,
            n_boot=args.bootstrap,
            seed=args.seed,
        )
    )
    comparison["is_primary"] = comparison["method"].eq(args.primary)
    secondary = ~comparison["is_primary"]
    comparison["p_holm_secondary"] = comparison["p_value"]
    if secondary.any():
        comparison.loc[secondary, "p_holm_secondary"] = statistics.holm_adjust(
            comparison.loc[secondary, "p_value"].tolist()
        )
    comparison["significant_secondary_0_05"] = (
        comparison["p_holm_secondary"] < 0.05
    )
    write_csv(target / "statistical_comparison.csv", comparison)
    existing_path = target / "final_metrics.json"
    existing = (
        json.loads(existing_path.read_text()) if existing_path.is_file() else {}
    )
    final = {
        **existing,
        "final_method": args.primary,
        "final_method_name": METHOD_NAMES[args.primary],
        "primary_endpoint": f"{args.primary} vs {args.reference}",
        "nested_estimate": summary.loc[
            summary.method.eq(args.primary)
        ].to_dict("records")[0],
        "primary_comparison": comparison.loc[
            comparison.method.eq(args.primary)
        ].to_dict("records"),
    }
    write_json(target / "final_metrics.json", _clean(final))
    print(summary[["method", "method_name", "auroc_mean_fold", "ci95_low", "ci95_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
