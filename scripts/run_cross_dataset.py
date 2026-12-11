#!/usr/bin/env python3
"""Aggregate nested-CV results across every registered dataset adapter."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eeg_bg.input_selection import evaluation  # noqa: E402
from eeg_bg.input_selection.dataset import write_csv  # noqa: E402

# The optimisation plan currently registers ERP-CORE Flankers.  Additional
# adapters can be added here without changing the evaluation protocol.
DATASETS = {
    "erp_core_flanker": ROOT / "results" / "erpcore_flanker_adaptive",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="name=results_dir pairs; defaults to every registered dataset",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    registry = dict(DATASETS)
    if args.dataset:
        registry = {}
        for item in args.dataset:
            name, directory = item.split("=", 1)
            registry[name] = Path(directory)
    rows = []
    for name, directory in registry.items():
        ablation_path = directory / "phase6" / "ablation_results.csv"
        if not ablation_path.is_file():
            print(f"[skip] {name}: missing {ablation_path}")
            continue
        ablation = pd.read_csv(ablation_path)
        final_path = directory / "phase6" / "final_metrics.json"
        final_method = "M9"
        if final_path.is_file():
            final_method = json.loads(final_path.read_text())["final_method"]
        rows.append(
            evaluation.cross_dataset_table(name, ablation, final_method)
        )
        holdout_path = directory / "phase5" / "joint_holdout_metrics.json"
        if holdout_path.is_file():
            rows[-1]["holdout_auroc"] = float(
                json.loads(holdout_path.read_text())["holdout"]["auroc"]
            )
    if not rows:
        raise SystemExit("No completed dataset results found")
    table = pd.DataFrame(rows)
    output = args.output or (
        registry[next(iter(registry))] / "phase6" / "cross_dataset_results.csv"
    )
    write_csv(output, table)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
