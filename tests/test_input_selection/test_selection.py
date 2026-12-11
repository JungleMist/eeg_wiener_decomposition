import numpy as np
import pandas as pd
import pytest

from eeg_bg.input_selection import selection


def _leaderboard():
    rows = []
    scores = {
        ("power", "raw"): [0.60, 0.62, 0.61],
        ("power", "specific_0.1"): [0.66, 0.68, 0.67],
        ("power", "combo_0.1"): [0.63, 0.64, 0.62],
        ("connectivity", "raw"): [0.58, 0.57, 0.59],
        ("connectivity", "specific_0.1"): [0.61, 0.60, 0.62],
        ("connectivity", "combo_0.1"): [0.64, 0.65, 0.63],
    }
    for (family, candidate), folds in scores.items():
        row = {
            "family": family,
            "candidate": candidate,
            "mean_auroc": float(np.mean(folds)),
            "n_features": 10,
            "branch": candidate.split("_")[0] if "_" in candidate else "raw",
            "phase_rad": float(candidate.split("_")[1]) if "_" in candidate else np.nan,
        }
        for index, value in enumerate(folds):
            row[f"fold_{index}_auroc"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def test_independent_selection_per_family():
    result = selection.select_independent(_leaderboard())
    assert result.selected == {
        "power": "specific_0.1",
        "connectivity": "combo_0.1",
    }
    assert result.scores["power"] == pytest.approx(0.67)
    assert result.margins["power"] == pytest.approx(0.04)
    assert result.mode == "independent"


def test_shared_selection_maximises_family_mean():
    result = selection.select_shared(_leaderboard())
    assert result.selected["power"] == "specific_0.1"
    assert result.selected["connectivity"] == "specific_0.1"
    assert result.shared_score == pytest.approx((0.67 + 0.61) / 2)


def test_shared_supports_raw():
    frame = _leaderboard()
    mask = frame.candidate.isin(["raw"])
    frame = frame.loc[mask | frame.candidate.eq("specific_0.1")].copy()
    frame.loc[frame.candidate.eq("specific_0.1") & frame.family.eq("power"), "mean_auroc"] = 0.50
    frame.loc[frame.candidate.eq("specific_0.1") & frame.family.eq("connectivity"), "mean_auroc"] = 0.50
    result = selection.select_shared(frame)
    assert result.selected == {"power": "raw", "connectivity": "raw"}


def test_fold_winner_frequency():
    frequency = selection.fold_winner_frequency(_leaderboard())
    power = frequency.loc[frequency.family.eq("power")]
    assert power.iloc[0].candidate == "specific_0.1"
    assert power.iloc[0].fold_frequency == pytest.approx(1.0)
    assert set(frequency.family) == {"power", "connectivity"}


def test_phase_performance_aggregation():
    table = selection.phase_performance(_leaderboard())
    assert set(table.family) == {"power", "connectivity"}
    assert table.loc[table.family.eq("power"), "mean_auroc"].max() == pytest.approx(
        0.67
    )


def test_selection_frequency_from_outer_folds():
    selections = [
        {"power": "specific_0.1", "connectivity": "raw"},
        {"power": "specific_0.1", "connectivity": "combo_0.1"},
    ]
    table = selection.selection_frequency_from_selections(selections)
    power = table.loc[table.family.eq("power")]
    assert power.iloc[0].candidate == "specific_0.1"
    assert power.iloc[0].frequency == pytest.approx(1.0)


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        selection.select_by_mode(_leaderboard(), "unknown")
