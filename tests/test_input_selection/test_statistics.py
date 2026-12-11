import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from eeg_bg.input_selection import statistics


def _problem(seed=42, n_subjects=20, trials=30):
    rng = np.random.default_rng(seed)
    subjects = np.repeat([f"s{index:02d}" for index in range(n_subjects)], trials)
    labels = rng.integers(0, 2, len(subjects))
    scores_a = np.clip(0.5 + 0.18 * labels + rng.normal(0, 0.25, len(labels)), 0, 1)
    scores_b = np.clip(0.5 + 0.10 * labels + rng.normal(0, 0.25, len(labels)), 0, 1)
    folds = np.repeat(np.arange(3), len(subjects) // 3)
    folds = np.r_[folds, np.zeros(len(subjects) - len(folds), dtype=int)]
    return labels, scores_a, scores_b, subjects, folds


def test_rank_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 500)
    scores = np.round(rng.random(500), 1)
    assert statistics.rank_auc(labels, scores) == pytest.approx(
        roc_auc_score(labels, scores)
    )


def test_mean_fold_auc_matches_manual_average():
    labels, scores, _, _, folds = _problem()
    values = [
        roc_auc_score(labels[folds == fold], scores[folds == fold])
        for fold in np.unique(folds)
    ]
    assert statistics.mean_fold_auc(labels, scores, folds) == pytest.approx(
        np.mean(values)
    )


def test_paired_bootstrap_is_deterministic_and_paired():
    labels, scores_a, scores_b, subjects, folds = _problem()
    first = statistics.paired_subject_bootstrap(
        labels, scores_a, scores_b, subjects, n_boot=200, seed=7, folds=folds
    )
    second = statistics.paired_subject_bootstrap(
        labels, scores_a, scores_b, subjects, n_boot=200, seed=7, folds=folds
    )
    np.testing.assert_allclose(first.deltas, second.deltas)
    assert first.delta > 0
    assert first.ci_low <= first.delta <= first.ci_high
    assert first.n_boot <= 200
    assert 0 <= first.p_value <= 1


def test_subject_resampling_keeps_all_trials_of_a_subject():
    labels = np.array([0, 1, 0, 1])
    scores_a = np.array([0.1, 0.9, 0.2, 0.8])
    scores_b = np.array([0.2, 0.8, 0.1, 0.9])
    subjects = np.array(["a", "a", "b", "b"])
    result = statistics.paired_subject_bootstrap(
        labels, scores_a, scores_b, subjects, n_boot=20, seed=1
    )
    assert result.auc_a == pytest.approx(1.0)
    assert result.auc_b == pytest.approx(1.0)
    assert result.delta == pytest.approx(0.0)


def test_holm_adjust_known_values():
    adjusted = statistics.holm_adjust([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])
    assert statistics.holm_adjust([0.5]) == [0.5]


def test_bootstrap_weight_tables_sum_to_one():
    labels, scores_a, scores_b, subjects, folds = _problem()
    result = statistics.paired_subject_bootstrap(
        labels, scores_a, scores_b, subjects, n_boot=100, seed=3, folds=folds
    )
    plain = statistics.bootstrap_weight_table(result)
    confidence = statistics.confidence_bootstrap_weight_table(result)
    for rows in (plain, confidence):
        for row in rows:
            assert row["weight_power"] + row["weight_connectivity"] == pytest.approx(
                1.0
            )
            assert 0.0 <= row["weight_power"] <= 1.0
    assert len(plain) == result.n_boot


def test_confidence_distribution_is_tighter_than_plain():
    labels, scores_a, scores_b, subjects, folds = _problem()
    result = statistics.paired_subject_bootstrap(
        labels, scores_a, scores_b, subjects, n_boot=200, seed=5, folds=folds
    )
    plain = np.asarray(
        [row["weight_power"] for row in statistics.bootstrap_weight_table(result)]
    )
    confidence = np.asarray(
        [
            row["weight_power"]
            for row in statistics.confidence_bootstrap_weight_table(result)
        ]
    )
    assert confidence.std() <= plain.std() + 1e-12


def test_class_stratified_subject_bootstrap_is_paired_and_deterministic():
    labels = np.array([0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0])
    subjects = np.array(["a"] * 4 + ["b"] * 4 + ["c"] * 4)
    scores_a = np.array(
        [0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.6, 0.75, 0.25, 0.15, 0.65, 0.35]
    )
    scores_b = np.array(
        [0.5, 0.2, 0.55, 0.9, 0.3, 0.5, 0.6, 0.75, 0.25, 0.5, 0.65, 0.35]
    )
    first = statistics.paired_subject_bootstrap(
        labels,
        scores_a,
        scores_b,
        subjects,
        n_boot=100,
        seed=11,
        stratify_classes=True,
    )
    second = statistics.paired_subject_bootstrap(
        labels,
        scores_a,
        scores_b,
        subjects,
        n_boot=100,
        seed=11,
        stratify_classes=True,
    )
    np.testing.assert_allclose(first.deltas, second.deltas)
    assert first.delta > 0
    assert first.ci_low <= first.delta <= first.ci_high
    with pytest.raises(ValueError):
        statistics.paired_subject_bootstrap(
            labels,
            scores_a,
            scores_b,
            subjects,
            n_boot=10,
            strata=np.array([0, 1, 0]),
            stratify_classes=True,
        )


def test_subject_auc_ci_and_compare_methods():
    labels, scores_a, scores_b, subjects, folds = _problem()
    interval = statistics.subject_auc_ci(
        labels, scores_a, subjects, folds, n_boot=100, seed=2
    )
    assert interval["ci95_low"] <= interval["auroc"] <= interval["ci95_high"]
    rows = statistics.compare_methods(
        labels,
        {"M3": scores_a, "M4": scores_b},
        subjects,
        folds,
        reference="M3",
        n_boot=100,
        seed=2,
    )
    assert len(rows) == 1
    assert rows[0]["reference"] == "M3"
    assert rows[0]["method"] == "M4"
    assert rows[0]["delta_auroc"] > 0
    assert 0 <= rows[0]["p_holm"] <= 1
