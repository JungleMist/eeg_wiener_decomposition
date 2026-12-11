"""Candidate ranking and independent/shared ECMAD representation search."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FAMILIES = ("power", "connectivity")


@dataclass(frozen=True)
class SearchResult:
    mode: str
    selected: dict
    scores: dict
    margins: dict
    shared_score: float | None = None

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "selected": dict(self.selected),
            "scores": {key: float(value) for key, value in self.scores.items()},
            "top_two_gaps": {
                key: float(value) for key, value in self.margins.items()
            },
            "shared_mean_auroc": (
                None if self.shared_score is None else float(self.shared_score)
            ),
        }


def candidate_scores(leaderboard: pd.DataFrame, family: str) -> dict:
    subset = leaderboard.loc[leaderboard["family"].eq(family)]
    if subset.empty:
        raise ValueError(f"No candidates for family {family!r}")
    return dict(zip(subset["candidate"], subset["mean_auroc"]))


def _best(scores: dict) -> str:
    return min(scores, key=lambda name: (-scores[name], name))


def _margin(scores: dict) -> float:
    if len(scores) < 2:
        return 0.0
    ranked = sorted(scores.values(), reverse=True)
    return float(ranked[0] - ranked[1])


def select_independent(leaderboard: pd.DataFrame) -> SearchResult:
    """Pick the best candidate separately for each feature family."""
    selected, scores, margins = {}, {}, {}
    for family in FAMILIES:
        values = candidate_scores(leaderboard, family)
        selected[family] = _best(values)
        scores[family] = values[selected[family]]
        margins[family] = _margin(values)
    return SearchResult("independent", selected, scores, margins)


def select_shared(leaderboard: pd.DataFrame) -> SearchResult:
    """Pick one branch/phase used by both feature families.

    The shared candidate maximises the mean of its two family AUROCs.  Raw is
    eligible and wins when the decomposition does not improve either family.
    """
    per_family = {
        family: candidate_scores(leaderboard, family) for family in FAMILIES
    }
    shared = set(per_family["power"]) & set(per_family["connectivity"])
    if not shared:
        raise ValueError("Power and connectivity candidate sets do not overlap")
    means = {
        candidate: float(
            np.mean(
                [per_family[family][candidate] for family in FAMILIES]
            )
        )
        for candidate in shared
    }
    winner = min(means, key=lambda name: (-means[name], name))
    selected = {family: winner for family in FAMILIES}
    scores = {family: per_family[family][winner] for family in FAMILIES}
    margins = {
        family: _margin(per_family[family]) for family in FAMILIES
    }
    return SearchResult(
        "shared", selected, scores, margins, shared_score=means[winner]
    )


def select_by_mode(leaderboard: pd.DataFrame, mode: str) -> SearchResult:
    if mode == "independent":
        return select_independent(leaderboard)
    if mode == "shared":
        return select_shared(leaderboard)
    raise ValueError(f"Unknown search mode: {mode}")


def fold_column_names(leaderboard: pd.DataFrame) -> list[str]:
    columns = [
        column
        for column in leaderboard.columns
        if column.startswith("fold_") and column.endswith("_auroc")
    ]
    return sorted(columns, key=lambda name: int(name.split("_")[1]))


def fold_winner_frequency(leaderboard: pd.DataFrame) -> pd.DataFrame:
    """Count how often each candidate wins a single validation fold."""
    columns = fold_column_names(leaderboard)
    if not columns:
        raise ValueError("Leaderboard has no fold-level AUROC columns")
    rows = []
    for family in FAMILIES:
        subset = leaderboard.loc[leaderboard["family"].eq(family)]
        for column in columns:
            winner = min(
                subset.itertuples(index=False),
                key=lambda row, column=column: (
                    -float(getattr(row, column)),
                    str(row.candidate),
                ),
            )
            rows.append(
                {
                    "family": family,
                    "fold": int(column.split("_")[1]),
                    "candidate": str(winner.candidate),
                    "fold_auroc": float(getattr(winner, column)),
                }
            )
    wins = (
        pd.DataFrame(rows)
        .groupby(["family", "candidate"])
        .size()
        .rename("fold_wins")
        .reset_index()
    )
    n_folds = len(columns)
    wins["fold_frequency"] = wins["fold_wins"] / n_folds
    return wins.sort_values(
        ["family", "fold_wins", "candidate"], ascending=[True, False, True]
    ).reset_index(drop=True)


def phase_performance(leaderboard: pd.DataFrame) -> pd.DataFrame:
    """Aggregate branch/phase performance for the phase and branch plots."""
    subset = leaderboard.loc[leaderboard["branch"].ne("raw")].copy()
    if subset.empty:
        return pd.DataFrame(
            columns=[
                "family",
                "branch",
                "phase_rad",
                "mean_auroc",
                "fold_auroc_std",
            ]
        )
    columns = fold_column_names(subset)
    grouped = []
    for keys, rows in subset.groupby(["family", "branch", "phase_rad"]):
        family, branch, phase = keys
        fold_values = rows[columns].to_numpy(dtype=float)
        grouped.append(
            {
                "family": family,
                "branch": branch,
                "phase_rad": float(phase),
                "mean_auroc": float(rows["mean_auroc"].mean()),
                "fold_auroc_std": float(fold_values.std()),
                "best_candidate": str(
                    rows.sort_values(
                        ["mean_auroc", "candidate"],
                        ascending=[False, True],
                    ).iloc[0]["candidate"]
                ),
            }
        )
    return pd.DataFrame(grouped).sort_values(
        ["family", "branch", "phase_rad"]
    ).reset_index(drop=True)


def selection_frequency_from_selections(
    selections: list[dict], threshold: float = 0.5
) -> pd.DataFrame:
    """Selection frequency of each branch/phase across outer folds."""
    rows = []
    for fold, selection in enumerate(selections):
        for family, candidate in selection.items():
            rows.append(
                {"fold": fold, "family": family, "candidate": candidate}
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    n_folds = frame["fold"].nunique()
    counts = (
        frame.groupby(["family", "candidate"]).size().rename("count").reset_index()
    )
    counts["frequency"] = counts["count"] / n_folds
    return counts.sort_values(
        ["family", "count", "candidate"], ascending=[True, False, True]
    ).reset_index(drop=True)
