"""Frozen-model fitting, out-of-fold prediction and binary evaluation metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from .model import PARAMS as FROZEN_XGB_PARAMS

DEFAULT_PARAMS = dict(FROZEN_XGB_PARAMS)


def resolve_params(overrides: dict | None = None, threads: int = 4) -> dict:
    """Merge config overrides onto the frozen XGBoost parameter set."""
    params = dict(DEFAULT_PARAMS)
    if overrides:
        params.update(overrides)
    params.update(device="cpu", tree_method="hist", n_jobs=int(threads))
    return params


def subject_equal_weights(subjects: np.ndarray) -> np.ndarray:
    """One unit of total weight per participant, normalised to mean one."""
    subjects = np.asarray(subjects)
    _, counts = np.unique(subjects, return_counts=True)
    mapping = {value: count for value, count in zip(np.unique(subjects), counts)}
    weights = np.asarray(
        [1.0 / mapping[value] for value in subjects], dtype=float
    )
    return weights / weights.mean()


def fit_model(
    matrix: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    params: dict,
):
    model = XGBClassifier(**params)
    model.fit(
        matrix,
        labels,
        sample_weight=weights,
        verbose=False,
    )
    return model


def predict_probability(model, matrix: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict_proba(matrix)[:, 1], dtype=float)


def choose_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Threshold maximising balanced accuracy with a deterministic tie-break."""
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    unique_scores, first = np.unique(sorted_scores, return_index=True)
    cumulative_positive = np.cumsum(sorted_labels)
    cumulative_negative = np.cumsum(~sorted_labels)
    positive_below = np.r_[0, cumulative_positive[first[1:] - 1]]
    negative_below = np.r_[0, cumulative_negative[first[1:] - 1]]
    total_positive = int(sorted_labels.sum())
    total_negative = len(sorted_labels) - total_positive
    true_positive = total_positive - positive_below
    true_negative = negative_below
    balanced = 0.5 * (
        true_positive / max(total_positive, 1)
        + true_negative / max(total_negative, 1)
    )
    thresholds = np.r_[
        unique_scores, np.nextafter(unique_scores[-1], np.inf)
    ]
    balanced = np.r_[balanced, 0.5]
    best = min(
        range(len(thresholds)),
        key=lambda index: (
            -float(balanced[index]),
            abs(float(thresholds[index]) - 0.5),
            float(thresholds[index]),
        ),
    )
    return float(thresholds[best])


def binary_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict:
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    prediction = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        labels, prediction, labels=[0, 1]
    ).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "brier": float(brier_score_loss(labels, np.clip(scores, 0, 1))),
        "log_loss": float(
            log_loss(labels, np.clip(scores, 1e-12, 1 - 1e-12), labels=[0, 1])
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, prediction)
        ),
        "accuracy": float(accuracy_score(labels, prediction)),
        "sensitivity": float(recall_score(labels, prediction, zero_division=0)),
        "specificity": float(specificity),
        "precision": float(
            precision_score(labels, prediction, zero_division=0)
        ),
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def calibration_error(
    labels: np.ndarray, scores: np.ndarray, bins: int = 10
) -> float:
    """Expected calibration error over equal-width probability bins."""
    labels = np.asarray(labels, dtype=float)
    scores = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        mask = (scores >= edges[index]) & (
            scores < edges[index + 1]
            if index < bins - 1
            else scores <= edges[index + 1]
        )
        if not mask.any():
            continue
        total += float(mask.mean()) * abs(
            float(labels[mask].mean()) - float(scores[mask].mean())
        )
    return total


def fit_platt(scores: np.ndarray, labels: np.ndarray):
    """Fit a one-dimensional logistic recalibration on development scores."""
    from sklearn.linear_model import LogisticRegression

    clipped = np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(logits, np.asarray(labels, dtype=int))
    return model


def apply_platt(model, scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return np.asarray(model.predict_proba(logits)[:, 1], dtype=float)


def oof_predictions(
    banks: dict,
    labels: np.ndarray,
    subjects: np.ndarray,
    folds: np.ndarray,
    candidates: list[str],
    families: tuple[str, ...],
    params: dict,
    progress=None,
) -> tuple[dict, pd.DataFrame]:
    """Fold-local XGBoost fits for every candidate in both feature families.

    Models for feature fold ``f`` are trained only on subjects whose fold is
    not ``f``.  Predictions for fold ``f`` therefore never depend on that
    fold's labels.
    """
    labels = np.asarray(labels)
    folds = np.asarray(folds)
    weights = subject_equal_weights(subjects)
    oof: dict[tuple[str, str], np.ndarray] = {}
    rows = []
    total = len(families) * len(candidates)
    finished = 0
    for family in families:
        for candidate in candidates:
            matrix = banks[(family, candidate)]
            predictions = np.full(len(labels), np.nan, dtype=float)
            fold_scores = []
            for fold in sorted(np.unique(folds).tolist()):
                valid = folds == fold
                train = ~valid
                train_weights = weights[train]
                train_weights = train_weights / train_weights.mean()
                model = fit_model(
                    matrix[train], labels[train], train_weights, params
                )
                predictions[valid] = predict_probability(
                    model, matrix[valid]
                )
                fold_labels = labels[valid]
                if np.unique(fold_labels).size > 1:
                    fold_scores.append(
                        float(
                            roc_auc_score(
                                fold_labels, predictions[valid]
                            )
                        )
                    )
                else:
                    fold_scores.append(float("nan"))
            if np.isnan(predictions).any():
                raise ValueError(
                    f"Incomplete OOF predictions for {family}/{candidate}"
                )
            oof[(family, candidate)] = predictions
            row = {
                "family": family,
                "candidate": candidate,
                "n_features": int(matrix.shape[1]),
                "mean_auroc": float(np.nanmean(fold_scores)),
                "fold_auroc_std": float(np.nanstd(fold_scores)),
                "fold_auroc_min": float(np.nanmin(fold_scores)),
                "fold_auroc_max": float(np.nanmax(fold_scores)),
            }
            for index, value in enumerate(fold_scores):
                row[f"fold_{index}_auroc"] = float(value)
            rows.append(row)
            finished += 1
            if progress is not None:
                progress(finished, total, family, candidate)
    return oof, pd.DataFrame(rows)


def prediction_frame(
    frame: pd.DataFrame,
    predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    output = frame.copy()
    for name, values in predictions.items():
        output[name] = np.asarray(values, dtype=float)
    return output


def summarize_methods(
    labels: np.ndarray,
    predictions: dict[str, np.ndarray],
    folds: np.ndarray,
) -> pd.DataFrame:
    """Threshold-free and fold-mean metrics for every evaluated method."""
    from .statistics import mean_fold_auc

    rows = []
    labels = np.asarray(labels)
    for method, values in predictions.items():
        values = np.asarray(values, dtype=float)
        row = {
            "method": method,
            "n_trials": int(len(values)),
            "auroc_pooled": float(roc_auc_score(labels, values)),
            "auroc_mean_fold": float(mean_fold_auc(labels, values, folds)),
            "auprc": float(average_precision_score(labels, values)),
            "brier": float(brier_score_loss(labels, np.clip(values, 0, 1))),
            "log_loss": float(
                log_loss(
                    labels,
                    np.clip(values, 1e-12, 1 - 1e-12),
                    labels=[0, 1],
                )
            ),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def cross_dataset_table(
    dataset: str, ablation: pd.DataFrame, final_method: str
) -> dict:
    """One row of the cross-dataset summary from a nested-CV ablation table."""
    row = ablation.loc[ablation["method"].eq(final_method)]
    if row.empty:
        raise ValueError(f"Final method {final_method!r} not in ablation table")
    values = row.iloc[0]
    return {
        "dataset": dataset,
        "final_method": final_method,
        "nested_auroc_mean_fold": float(values["auroc_mean_fold"]),
        "nested_auroc_pooled": float(values["auroc_pooled"]),
        "nested_ci95_low": float(values.get("ci95_low", float("nan"))),
        "nested_ci95_high": float(values.get("ci95_high", float("nan"))),
        "holdout_auroc": float(values.get("holdout_auroc", float("nan"))),
        "n_subjects": int(values.get("n_subjects", 0)),
        "n_trials": int(values.get("n_trials", 0)),
        "note": (
            "Only one eligible dataset is registered; the interface accepts "
            "additional adapters without changing the evaluation protocol."
        ),
    }


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_phase_performance(table: pd.DataFrame, path) -> None:
    plt = _pyplot()
    families = sorted(table.family.unique())
    figure, axes = plt.subplots(
        1, len(families), figsize=(5.5 * len(families), 4.2), squeeze=False
    )
    for axis, family in zip(axes[0], families):
        subset = table.loc[table.family.eq(family)]
        for branch, rows in subset.groupby("branch"):
            rows = rows.sort_values("phase_rad")
            axis.plot(
                rows.phase_rad,
                rows.mean_auroc,
                marker="o",
                label=branch,
            )
        axis.set_xscale("log")
        axis.set_xlabel("Phase gate (rad, log scale)")
        axis.set_ylabel("Mean validation AUROC")
        axis.set_title(f"{family} phase–performance")
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_branch_heatmap(leaderboard: pd.DataFrame, path) -> None:
    plt = _pyplot()
    subset = leaderboard.loc[leaderboard.branch.ne("raw")]
    families = sorted(subset.family.unique())
    branches = sorted(subset.branch.unique())
    phases = sorted(subset.phase_rad.unique())
    figure, axes = plt.subplots(
        1, len(families), figsize=(5.5 * len(families), 3.8), squeeze=False
    )
    for axis, family in zip(axes[0], families):
        rows = subset.loc[subset.family.eq(family)]
        matrix = np.full((len(branches), len(phases)), np.nan)
        for row in rows.itertuples():
            matrix[branches.index(row.branch), phases.index(row.phase_rad)] = (
                row.mean_auroc
            )
        image = axis.imshow(matrix, aspect="auto", cmap="viridis")
        axis.set_xticks(range(len(phases)))
        axis.set_xticklabels([f"{value:g}" for value in phases])
        axis.set_yticks(range(len(branches)))
        axis.set_yticklabels(branches)
        axis.set_xlabel("Phase (rad)")
        axis.set_title(f"{family} branch × phase")
        figure.colorbar(image, ax=axis, label="Mean validation AUROC")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_fusion_curve(curve: dict, path, tau: float, gamma: float) -> None:
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    axis.plot(
        curve["auc_difference"],
        curve["weight_power"],
        label="power weight",
    )
    axis.plot(
        curve["auc_difference"],
        curve["weight_connectivity"],
        label="connectivity weight",
    )
    axis.axvline(0.0, color="black", linewidth=0.8, linestyle=":")
    axis.axvline(tau, color="tab:red", linewidth=0.8, linestyle="--")
    axis.axvline(-tau, color="tab:red", linewidth=0.8, linestyle="--")
    axis.set_xlabel("AUROC(power) − AUROC(connectivity)")
    axis.set_ylabel("Fusion weight")
    axis.set_title(f"Power-law controller (τ={tau:g}, γ={gamma:g})")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_weight_search(table: pd.DataFrame, path) -> None:
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    axis.plot(table.weight_power, table.mean_fold_auroc, label="mean fold AUROC")
    if "objective" in table:
        axis.plot(
            table.weight_power,
            table.objective,
            label="regularised objective",
            linestyle="--",
        )
    axis.set_xlabel("Power fusion weight")
    axis.set_ylabel("Validation AUROC")
    axis.set_title("Fusion weight search (development OOF)")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_weight_uncertainty(
    power_law: pd.DataFrame, confidence: pd.DataFrame, path
) -> None:
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    axis.hist(
        power_law.weight_power,
        bins=40,
        alpha=0.6,
        label="power_law",
        density=True,
    )
    axis.hist(
        confidence.weight_power,
        bins=40,
        alpha=0.6,
        label="confidence_power_law",
        density=True,
    )
    axis.set_xlabel("Power fusion weight")
    axis.set_ylabel("Bootstrap density")
    axis.set_title("Bootstrap weight distribution")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_joint_heatmap(matrix: pd.DataFrame, path) -> None:
    plt = _pyplot()
    figure, axis = plt.subplots(
        figsize=(max(4.5, 1.1 * matrix.shape[1]), max(3.5, 0.8 * matrix.shape[0]))
    )
    image = axis.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap="magma")
    axis.set_xticks(range(matrix.shape[1]))
    axis.set_xticklabels(matrix.columns, rotation=35, ha="right")
    axis.set_yticks(range(matrix.shape[0]))
    axis.set_yticklabels(matrix.index)
    axis.set_xlabel("Connectivity candidate")
    axis.set_ylabel("Power candidate")
    axis.set_title("Joint search objective")
    figure.colorbar(image, ax=axis, label="Regularised objective")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_roc_curves(
    predictions: dict[str, tuple[np.ndarray, np.ndarray]], path
) -> None:
    plt = _pyplot()
    from sklearn.metrics import roc_curve

    figure, axis = plt.subplots(figsize=(5.6, 4.8))
    for name, (labels, scores) in predictions.items():
        false_positive, true_positive, _ = roc_curve(labels, scores)
        axis.plot(
            false_positive,
            true_positive,
            label=f"{name} (AUROC {roc_auc_score(labels, scores):.3f})",
        )
    axis.plot([0, 1], [0, 1], color="black", linewidth=0.8, linestyle=":")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("Holdout ROC")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
