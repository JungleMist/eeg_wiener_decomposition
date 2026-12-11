"""Top-K joint search over power and connectivity candidate combinations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .fusion import fold_aucs, power_law_weights, search_weights


def top_k_candidates(
    leaderboard: pd.DataFrame, family: str, k: int
) -> list[dict]:
    """Highest-AUROC candidates of one family, deterministically ordered."""
    if k < 1:
        raise ValueError("k must be positive")
    subset = leaderboard.loc[leaderboard["family"].eq(family)].copy()
    if subset.empty:
        raise ValueError(f"No candidates for family {family!r}")
    subset = subset.sort_values(
        ["mean_auroc", "candidate"], ascending=[False, True]
    )
    return subset.head(k).to_dict("records")


def joint_search(
    oof: dict,
    labels: np.ndarray,
    folds: np.ndarray,
    power_candidates: list[str],
    connectivity_candidates: list[str],
    tau: float = 0.1,
    gamma: float = 2.0,
    regularization: float = 0.05,
    grid_size: int = 101,
) -> tuple[pd.DataFrame, dict, list[dict]]:
    """Evaluate every pair and fusion weight inside the development data.

    The returned table contains one row per candidate pair and weight, so a
    K × K search with a 101-point grid yields 101·K² rows.  No candidate model
    is refitted: the search reuses frozen inner-CV OOF predictions.
    """
    rows: list[dict] = []
    for power_name in power_candidates:
        for connectivity_name in connectivity_candidates:
            power_oof = np.asarray(oof[("power", power_name)], dtype=float)
            connectivity_oof = np.asarray(
                oof[("connectivity", connectivity_name)], dtype=float
            )
            auc_power = float(
                np.mean(fold_aucs(labels, power_oof, folds))
            )
            auc_connectivity = float(
                np.mean(fold_aucs(labels, connectivity_oof, folds))
            )
            prior = power_law_weights(
                auc_power, auc_connectivity, tau, gamma
            )
            result = search_weights(
                power_oof,
                connectivity_oof,
                labels,
                folds,
                grid_size=grid_size,
                prior_power=prior.power,
                regularization=regularization,
            )
            for weight_row in result["rows"]:
                rows.append(
                    {
                        "power_candidate": power_name,
                        "connectivity_candidate": connectivity_name,
                        "power_auroc": auc_power,
                        "connectivity_auroc": auc_connectivity,
                        "prior_power": prior.power,
                        **weight_row,
                        "power_branch": str(
                            power_name.split("_")[0]
                            if "_" in power_name
                            else "raw"
                        ),
                        "connectivity_branch": str(
                            connectivity_name.split("_")[0]
                            if "_" in connectivity_name
                            else "raw"
                        ),
                    }
                )
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError("Joint search received no candidate pairs")
    best_row = min(
        table.to_dict("records"),
        key=lambda row: (
            -row["objective"],
            abs(row["weight_power"] - 0.5),
            row["weight_power"],
            row["power_candidate"],
            row["connectivity_candidate"],
        ),
    )
    return table, best_row, rows


def best_per_pair(table: pd.DataFrame) -> pd.DataFrame:
    """Collapse the weight grid to the best objective per candidate pair."""
    columns = [
        "power_candidate",
        "connectivity_candidate",
        "weight_power",
        "mean_fold_auroc",
        "objective",
    ]
    return (
        table.sort_values(
            ["objective", "mean_fold_auroc"], ascending=[False, False]
        )
        .groupby(
            ["power_candidate", "connectivity_candidate"], as_index=False
        )
        .first()[columns]
    )


def heatmap_matrix(table: pd.DataFrame) -> pd.DataFrame:
    """Power candidate × connectivity candidate objective matrix."""
    collapsed = best_per_pair(table)
    return collapsed.pivot(
        index="power_candidate",
        columns="connectivity_candidate",
        values="objective",
    )
