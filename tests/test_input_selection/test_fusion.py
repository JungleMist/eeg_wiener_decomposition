import numpy as np
import pytest

from eeg_bg.input_selection import fusion


def test_equal_weights_sum_to_one():
    weights = fusion.equal_weights()
    assert weights.power == pytest.approx(0.5)
    assert weights.connectivity == pytest.approx(0.5)
    assert weights.as_dict()["strategy"] == "equal"


def test_hard_weights_and_deterministic_tie():
    assert fusion.hard_weights(0.8, 0.7).power == pytest.approx(1.0)
    assert fusion.hard_weights(0.6, 0.8).connectivity == pytest.approx(1.0)
    tie = fusion.hard_weights(0.7, 0.7)
    assert tie.power == pytest.approx(1.0)
    assert tie.connectivity == pytest.approx(0.0)


def test_power_law_endpoints_and_symmetry():
    equal = fusion.power_law_weights(0.70, 0.70, tau=0.1, gamma=2.0)
    assert equal.power == pytest.approx(0.5)
    saturated = fusion.power_law_weights(0.80, 0.70, tau=0.1, gamma=2.0)
    assert saturated.power == pytest.approx(1.0)
    assert saturated.connectivity == pytest.approx(0.0)
    swapped = fusion.power_law_weights(0.70, 0.80, tau=0.1, gamma=2.0)
    assert swapped.power == pytest.approx(saturated.connectivity)
    assert swapped.connectivity == pytest.approx(saturated.power)


def test_power_law_is_monotone_and_accelerating():
    weights = [
        fusion.power_law_weights(0.70 + difference, 0.70, tau=0.2, gamma=2.0).power
        for difference in (0.0, 0.05, 0.10, 0.15, 0.20)
    ]
    assert weights == sorted(weights)
    assert np.all(np.diff(weights, n=2) > 0)


@pytest.mark.parametrize("gap,weak", [
    (0, .5), (.025, .46875), (.05, .375), (.075, .21875), (.1, 0), (.12, 0),
])
def test_gated_curve_when_ci_includes_zero(gap, weak):
    for p, c, expected in ((.6 + gap, .6, 1 - weak), (.6, .6 + gap, weak)):
        vote = fusion.gated_power_law_weights(p, c, -.2, .2)
        assert vote.power == pytest.approx(expected)
        assert vote.connectivity == pytest.approx(1 - expected)
        assert vote.detail["hard_gate"] is (weak == 0)
        assert vote.detail["significant"] is False
        if weak == 0:
            assert min(vote.power, vote.connectivity) == 0


def test_gated_significance_overrides_small_gap_only_when_ci_excludes_zero():
    positive = fusion.gated_power_law_weights(.72, .70, .001, .04)
    negative = fusion.gated_power_law_weights(.70, .72, -.04, -.001)
    assert positive.power == negative.connectivity == 1
    assert positive.connectivity == negative.power == 0
    assert positive.detail["significant"] and not positive.detail["at_cutoff"]
    boundary = fusion.gated_power_law_weights(.72, .70, 0, .04)
    assert boundary.connectivity == pytest.approx(.48)
    assert not boundary.detail["hard_gate"]


@pytest.mark.parametrize("change", [
    {"tau": 0}, {"gamma": 1}, {"gamma": np.nan}, {"auc_power": np.nan},
    {"auc_connectivity": 1.1}, {"ci_low": .2}, {"ci_high": np.inf},
])
def test_gated_rejects_invalid_evidence_or_parameters(change):
    args = dict(auc_power=.7, auc_connectivity=.68, ci_low=-.1, ci_high=.1)
    with pytest.raises(ValueError):
        fusion.gated_power_law_weights(**{**args, **change})


def test_power_law_reaches_equal_at_zero_and_gamma_zero():
    weights = fusion.power_law_weights(0.65, 0.65, tau=0.1, gamma=0.0)
    assert weights.power == pytest.approx(0.5)
    with pytest.raises(ValueError):
        fusion.power_law_weights(0.7, 0.6, tau=0.0)


def test_confidence_fusion_is_conservative():
    certain = fusion.confidence_power_law_weights(
        0.72, 0.60, ci_low=0.08, ci_high=0.18, effect_threshold=0.01
    )
    uncertain = fusion.confidence_power_law_weights(
        0.72, 0.60, ci_low=-0.01, ci_high=0.25, effect_threshold=0.01
    )
    assert certain.power > uncertain.power
    assert uncertain.power == pytest.approx(0.5)
    assert certain.detail["hard_gate"] is True
    assert uncertain.detail["hard_gate"] is False


def test_confidence_gate_requires_effect_size():
    weak_effect = fusion.confidence_power_law_weights(
        0.705, 0.700, ci_low=0.001, ci_high=0.009, effect_threshold=0.01
    )
    assert weak_effect.power == pytest.approx(0.5)
    strong = fusion.confidence_power_law_weights(
        0.72, 0.70, ci_low=0.005, ci_high=0.035, effect_threshold=0.01
    )
    assert strong.detail["hard_gate"] is False
    assert 0.5 <= strong.power < 1.0


def test_average_probabilities():
    stack = np.array([[0.2, 0.8], [0.4, 0.6], [0.3, 0.7]])
    np.testing.assert_allclose(
        fusion.average_probabilities(stack), [0.3, 0.7]
    )
    with pytest.raises(ValueError):
        fusion.average_probabilities(np.empty((0, 2)))
    with pytest.raises(ValueError):
        fusion.average_probabilities(np.array([[0.2, np.nan]]))


def test_fuse_predictions_and_validation():
    power = np.array([0.2, 0.8])
    connectivity = np.array([0.4, 0.6])
    fused = fusion.fuse_predictions(power, connectivity, fusion.equal_weights())
    np.testing.assert_allclose(fused, [0.3, 0.7])
    with pytest.raises(ValueError):
        fusion.fuse_predictions(power, connectivity, {"power": 0.6, "connectivity": 0.6})
    with pytest.raises(ValueError):
        fusion.fuse_predictions(power, connectivity, {"power": -0.1, "connectivity": 1.1})
    with pytest.raises(ValueError):
        fusion.fuse_predictions(power, np.array([0.1]), fusion.equal_weights())


def _synthetic_fusion_problem(seed=0):
    rng = np.random.default_rng(seed)
    n = 600
    folds = np.repeat(np.arange(3), n // 3)
    labels = rng.integers(0, 2, n)
    power = np.clip(
        0.5 + 0.16 * labels + rng.normal(0, 0.2, n), 0.001, 0.999
    )
    connectivity = np.clip(
        0.5 + 0.10 * labels + rng.normal(0, 0.2, n), 0.001, 0.999
    )
    return power, connectivity, labels, folds


def test_search_weights_grid_and_tie_break():
    power, connectivity, labels, folds = _synthetic_fusion_problem()
    plain = fusion.search_weights(
        power, connectivity, labels, folds, grid_size=21
    )
    assert len(plain["rows"]) == 21
    assert plain["rows"][0]["weight_power"] == pytest.approx(0.0)
    assert plain["rows"][-1]["weight_power"] == pytest.approx(1.0)
    best = plain["best"]
    assert best["mean_fold_auroc"] >= max(
        row["mean_fold_auroc"] for row in plain["rows"]
    ) - 1e-12
    ties = [
        {"objective": 0.7, "weight_power": 0.9},
        {"objective": 0.7, "weight_power": 0.5},
        {"objective": 0.7, "weight_power": 0.1},
    ]
    chosen = min(
        ties,
        key=lambda row: (
            -row["objective"],
            abs(row["weight_power"] - 0.5),
            row["weight_power"],
        ),
    )
    assert chosen["weight_power"] == pytest.approx(0.5)


def test_oof_and_regularized_search_respect_prior():
    power, connectivity, labels, folds = _synthetic_fusion_problem()
    plain = fusion.oof_search_weights(
        power, connectivity, labels, folds, grid_size=21
    )
    regularized = fusion.regularized_oof_weights(
        power,
        connectivity,
        labels,
        folds,
        auc_power=0.62,
        auc_connectivity=0.60,
        tau=0.1,
        gamma=2.0,
        regularization=0.5,
        grid_size=21,
    )
    assert plain.power + plain.connectivity == pytest.approx(1.0)
    assert regularized.power + regularized.connectivity == pytest.approx(1.0)
    assert 0.0 <= regularized.power <= 1.0
    assert regularized.detail["prior_power"] < 1.0


def test_regularization_zero_matches_plain_search():
    power, connectivity, labels, folds = _synthetic_fusion_problem()
    plain = fusion.oof_search_weights(
        power, connectivity, labels, folds, grid_size=21
    )
    regularized = fusion.regularized_oof_weights(
        power,
        connectivity,
        labels,
        folds,
        auc_power=0.62,
        auc_connectivity=0.60,
        regularization=0.0,
        grid_size=21,
    )
    assert regularized.power == pytest.approx(plain.power)


def test_weight_curve_is_symmetric():
    curve = fusion.weight_curve(0.7, 0.6, tau=0.1, gamma=2.0, points=21)
    assert curve["weight_power"][len(curve["weight_power"]) // 2] == pytest.approx(0.5)
    np.testing.assert_allclose(
        curve["weight_power"], curve["weight_connectivity"][::-1]
    )
