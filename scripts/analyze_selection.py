#!/usr/bin/env python3
"""Analyse the Phase 1 leaderboard: phase curves, branch heatmaps, top candidates."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eeg_bg.input_selection import evaluation, selection  # noqa: E402
from eeg_bg.input_selection.dataset import write_csv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "erpcore_flanker_adaptive",
    )
    parser.add_argument("--phase-dir", default="phase1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target = args.output_dir.expanduser().resolve() / args.phase_dir
    leaderboard = pd.read_csv(target / "leaderboard.csv")
    phase_table = selection.phase_performance(leaderboard)
    write_csv(target / "phase_performance.csv", phase_table)
    if not phase_table.empty:
        evaluation.plot_phase_performance(
            phase_table, target / "phase_performance.png"
        )
        evaluation.plot_branch_heatmap(
            leaderboard, target / "branch_heatmap.png"
        )
    write_csv(
        target / "fold_winners.csv",
        selection.fold_winner_frequency(leaderboard),
    )
    independent = selection.select_independent(leaderboard)
    shared = selection.select_shared(leaderboard)
    print("Independent:", independent.as_dict())
    print("Shared:", shared.as_dict())
    print(
        leaderboard.sort_values(
            ["family", "mean_auroc"], ascending=[True, False]
        )
        .groupby("family")
        .head(5)
        [
            ["family", "candidate", "mean_auroc", "fold_auroc_std", "n_features"]
        ]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
