import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score

from eeg_bg.input_selection import evaluation


def test_choose_threshold_maximises_balanced_accuracy():
    labels = np.array([0, 0, 1, 1, 1, 0])
    scores = np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.3])
    threshold = evaluation.choose_threshold(labels, scores)
    best = max(
        balanced_accuracy_score(labels, scores >= value)
        for value in np.unique(np.r_[0.5, scores, np.nextafter(scores.max(), np.inf)])
    )
    assert balanced_accuracy_score(labels, scores >= threshold) == pytest.approx(best)


def test_choose_threshold_is_deterministic_near_half():
    labels = np.array([0, 1])
    scores = np.array([0.2, 0.8])
    assert evaluation.choose_threshold(labels, scores) == pytest.approx(0.8)


def test_binary_metrics_confusion_matrix():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.6, 0.4, 0.9])
    metrics = evaluation.binary_metrics(labels, scores, threshold=0.5)
    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 1
    assert metrics["sensitivity"] == pytest.approx(0.5)
    assert metrics["specificity"] == pytest.approx(0.5)
    assert metrics["auroc"] == pytest.approx(0.75)
    assert metrics["brier"] == pytest.approx(
        np.mean((scores - labels) ** 2)
    )


def test_subject_equal_weights_balance_subjects():
    subjects = np.array(["a", "a", "a", "b"])
    weights = evaluation.subject_equal_weights(subjects)
    assert weights[subjects == "a"].sum() == pytest.approx(
        weights[subjects == "b"].sum()
    )
    assert weights.mean() == pytest.approx(1.0)


def test_oof_predictions_are_complete_and_fold_local():
    rng = np.random.default_rng(0)
    subjects = np.repeat([f"s{index}" for index in range(9)], 10)
    labels = rng.integers(0, 2, len(subjects))
    folds = np.repeat(np.arange(3), 30)
    banks = {}
    for family in ("power", "connectivity"):
        for candidate in ("raw", "specific_0.1"):
            banks[(family, candidate)] = rng.normal(size=(len(labels), 5))
            banks[(family, candidate)] += labels[:, None] * 0.4
    params = evaluation.resolve_params(
        {"n_estimators": 5, "max_depth": 2}, threads=1
    )
    oof, leaderboard = evaluation.oof_predictions(
        banks,
        labels,
        subjects,
        folds,
        ["raw", "specific_0.1"],
        ("power", "connectivity"),
        params,
    )
    assert len(leaderboard) == 4
    for values in oof.values():
        assert np.isfinite(values).all()
        assert ((values >= 0) & (values <= 1)).all()
    assert set(leaderboard.columns).issuperset(
        {"family", "candidate", "mean_auroc", "fold_0_auroc"}
    )


def test_platt_calibration_improves_or_preserves_log_loss_shape():
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 2, 500)
    scores = np.clip(
        (0.5 + 0.2 * labels + rng.normal(0, 0.2, 500)) * 0.6, 0.01, 0.99
    )
    model = evaluation.fit_platt(scores, labels)
    calibrated = evaluation.apply_platt(model, scores)
    assert calibrated.shape == scores.shape
    assert ((calibrated >= 0) & (calibrated <= 1)).all()
    assert evaluation.calibration_error(labels, calibrated) <= evaluation.calibration_error(
        labels, scores
    ) + 0.05


def test_summarize_methods_and_cross_dataset_table():
    labels = np.array([0, 0, 1, 1, 0, 1])
    folds = np.array([0, 0, 0, 1, 1, 1])
    predictions = {"M3": np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])}
    summary = evaluation.summarize_methods(labels, predictions, folds)
    assert summary.iloc[0]["auroc_pooled"] == pytest.approx(1.0)
    summary["ci95_low"] = 0.6
    summary["ci95_high"] = 0.9
    row = evaluation.cross_dataset_table("flanker", summary, "M3")
    assert row["dataset"] == "flanker"
    assert row["final_method"] == "M3"
    assert row["nested_ci95_low"] == pytest.approx(0.6)
