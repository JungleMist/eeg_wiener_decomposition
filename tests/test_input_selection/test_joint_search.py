import numpy as np
import pandas as pd
import pytest

from eeg_bg.input_selection import joint_search


def _leaderboard():
    rows = []
    for family, candidates in (
        ("power", ["a", "b", "c"]),
        ("connectivity", ["x", "y", "z"]),
    ):
        for index, candidate in enumerate(candidates):
            rows.append(
                {
                    "family": family,
                    "candidate": candidate,
                    "mean_auroc": 0.70 - 0.02 * index,
                    "n_features": 10,
                }
            )
    return pd.DataFrame(rows)


def _problem(seed=0, n=600):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    folds = np.repeat(np.arange(3), n // 3)
    oof = {}
    for index, candidate in enumerate(["a", "b", "c"]):
        oof[("power", candidate)] = np.clip(
            0.5
            + (0.18 - 0.02 * index) * labels
            + rng.normal(0, 0.25, n),
            0,
            1,
        )
    for index, candidate in enumerate(["x", "y", "z"]):
        oof[("connectivity", candidate)] = np.clip(
            0.5
            + (0.12 - 0.02 * index) * labels
            + rng.normal(0, 0.25, n),
            0,
            1,
        )
    return oof, labels, folds


def test_top_k_is_sorted_and_deterministic():
    top = joint_search.top_k_candidates(_leaderboard(), "power", 2)
    assert [row["candidate"] for row in top] == ["a", "b"]
    with pytest.raises(ValueError):
        joint_search.top_k_candidates(_leaderboard(), "power", 0)


def test_joint_search_covers_k_squared_grid():
    oof, labels, folds = _problem()
    table, best, rows = joint_search.joint_search(
        oof,
        labels,
        folds,
        ["a", "b"],
        ["x", "y"],
        regularization=0.05,
        grid_size=11,
    )
    assert len(table) == 2 * 2 * 11
    assert len(rows) == 2 * 2 * 11
    assert best["power_candidate"] in {"a", "b"}
    assert best["weight_power"] + best["weight_connectivity"] == pytest.approx(1.0)
    assert best["objective"] == pytest.approx(table["objective"].max())


def test_k1_matches_independent_regularized_search():
    from eeg_bg.input_selection import fusion, selection

    oof, labels, folds = _problem()
    leaderboard = pd.DataFrame(
        [
            {
                "family": family,
                "candidate": candidate,
                "mean_auroc": float(
                    fusion.fold_aucs(labels, values, folds)[0]
                ),
            }
            for (family, candidate), values in oof.items()
        ]
    )
    independent = selection.select_independent(leaderboard)
    _, best, _ = joint_search.joint_search(
        oof,
        labels,
        folds,
        [independent.selected["power"]],
        [independent.selected["connectivity"]],
        regularization=0.05,
        grid_size=21,
    )
    direct = fusion.regularized_oof_weights(
        oof[("power", independent.selected["power"])],
        oof[("connectivity", independent.selected["connectivity"])],
        labels,
        folds,
        auc_power=best["power_auroc"],
        auc_connectivity=best["connectivity_auroc"],
        regularization=0.05,
        grid_size=21,
    )
    assert best["weight_power"] == pytest.approx(direct.power)
    assert best["mean_fold_auroc"] == pytest.approx(
        direct.detail["mean_fold_auroc"]
    )


def test_heatmap_shape():
    oof, labels, folds = _problem()
    table, _, _ = joint_search.joint_search(
        oof,
        labels,
        folds,
        ["a", "b", "c"],
        ["x", "y", "z"],
        regularization=0.05,
        grid_size=11,
    )
    matrix = joint_search.heatmap_matrix(table)
    assert matrix.shape == (3, 3)
    assert not matrix.isna().any().any()
