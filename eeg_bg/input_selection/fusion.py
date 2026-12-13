"""Fusion strategies for the two ECMAD feature-family pipelines.

Every fusion scheme returns an explicit weight dictionary with the keys
``power`` and ``connectivity``.  Weights are frozen on development
out-of-fold predictions and are never re-estimated on holdout data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

FAMILIES = ("power", "connectivity")
STRATEGIES = (
    "equal",
    "hard",
    "power_law",
    "gated_power_law",
    "confidence_power_law",
    "oof_search",
    "regularized_oof",
)


@dataclass(frozen=True)
class FusionWeights:
    """Frozen two-pipeline weights plus the evidence used to derive them."""

    power: float
    connectivity: float
    strategy: str
    detail: dict

    def as_dict(self) -> dict:
        return {
            "power": float(self.power),
            "connectivity": float(self.connectivity),
            "strategy": self.strategy,
            **self.detail,
        }


def _validate_weights(power: float, connectivity: float) -> None:
    for value in (power, connectivity):
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"Fusion weights must lie in [0, 1], got {value}")
    if not np.isclose(power + connectivity, 1.0, atol=1e-9):
        raise ValueError(
            f"Fusion weights must sum to 1, got {power} + {connectivity}"
        )


def equal_weights() -> FusionWeights:
    """Fixed 0.5:0.5 fusion (the frozen Phase 0 baseline)."""
    return FusionWeights(0.5, 0.5, "equal", {"auc_difference": 0.0})


def hard_weights(
    auc_power: float, auc_connectivity: float
) -> FusionWeights:
    """Use only the family with the higher development AUROC.

    Ties deterministically prefer the power family so that repeated runs and
    swapped-label audits are reproducible.
    """
    difference = float(auc_power - auc_connectivity)
    if difference >= 0.0:
        return FusionWeights(
            1.0, 0.0, "hard", {"auc_difference": difference}
        )
    return FusionWeights(0.0, 1.0, "hard", {"auc_difference": difference})


def _weights_from_difference(
    difference: float, tau: float, gamma: float
) -> tuple[float, float]:
    """Power-law controller on a signed AUROC difference.

    At ``|difference| = 0`` both pipelines receive 0.5.  The weaker weight
    follows ``0.5 * (1 - (|d| / tau) ** gamma)`` and reaches zero when the
    difference equals ``tau``.  ``gamma > 1`` makes the weak weight fall
    increasingly fast as the evidence approaches the threshold.
    """
    if not np.isfinite([difference, tau, gamma]).all() or tau <= 0.0 or gamma < 0.0:
        raise ValueError("tau must be positive and gamma non-negative")
    if difference == 0.0:
        return 0.5, 0.5
    # Decimal AUROCs such as 0.7 - 0.6 can round just below 0.1.
    if abs(difference) >= tau or np.isclose(abs(difference), tau, rtol=1e-14, atol=0):
        return (1.0, 0.0) if difference > 0 else (0.0, 1.0)
    fraction = abs(difference) / tau
    weak = 0.5 * (1.0 - fraction ** gamma) if gamma else 0.5
    if difference >= 0.0:
        return (1.0 - weak, weak)
    return (weak, 1.0 - weak)


def power_law_weights(
    auc_power: float,
    auc_connectivity: float,
    tau: float = 0.1,
    gamma: float = 2.0,
) -> FusionWeights:
    """Non-linear weights driven only by the development AUROC difference."""
    difference = float(auc_power - auc_connectivity)
    power, connectivity = _weights_from_difference(difference, tau, gamma)
    return FusionWeights(
        power,
        connectivity,
        "power_law",
        {
            "auc_difference": difference,
            "tau": float(tau),
            "gamma": float(gamma),
            "effective_difference": difference,
        },
    )


def gated_power_law_weights(
    auc_power: float,
    auc_connectivity: float,
    ci_low: float,
    ci_high: float,
    tau: float = 0.1,
    gamma: float = 2.0,
) -> FusionWeights:
    """Use the paired development AUROC difference CI or gap to drop a line."""
    if not (0 <= auc_power <= 1 and 0 <= auc_connectivity <= 1):
        raise ValueError("Both AUROCs must lie in [0, 1]")
    if not np.isfinite([ci_low, ci_high]).all() or ci_low > ci_high:
        raise ValueError("Expected an ordered finite paired AUROC difference CI")
    if gamma <= 1:
        raise ValueError("gated_power_law requires gamma > 1 for accelerating decay")
    difference = float(auc_power - auc_connectivity)
    power, connectivity = _weights_from_difference(difference, tau, gamma)
    at_cutoff = min(power, connectivity) == 0.0
    significant = (difference > 0 and ci_low > 0) or (difference < 0 and ci_high < 0)
    if significant:
        power, connectivity = (1.0, 0.0) if difference > 0 else (0.0, 1.0)
    return FusionWeights(power, connectivity, "gated_power_law", {
        "auc_power": float(auc_power), "auc_connectivity": float(auc_connectivity),
        "auc_difference": difference, "tau": float(tau), "gamma": float(gamma),
        "ci_low": float(ci_low), "ci_high": float(ci_high),
        "significant": bool(significant), "at_cutoff": at_cutoff,
        "hard_gate": bool(significant or at_cutoff),
    })


def confidence_power_law_weights(
    auc_power: float,
    auc_connectivity: float,
    ci_low: float,
    ci_high: float,
    tau: float = 0.1,
    gamma: float = 2.0,
    effect_threshold: float = 0.01,
) -> FusionWeights:
    """Uncertainty-aware power-law fusion.

    A hard gate is allowed only when the paired bootstrap confidence interval
    supports an absolute AUROC difference larger than ``effect_threshold``.
    Otherwise the controller uses the smallest difference consistent with the
    interval minus the effect threshold, which shrinks the weights toward
    0.5:0.5 as uncertainty grows.
    """
    if ci_low > ci_high:
        raise ValueError("ci_low must not exceed ci_high")
    difference = float(auc_power - auc_connectivity)
    if ci_low > effect_threshold or ci_high < -effect_threshold:
        effective = difference
        gated = True
    elif ci_low <= 0.0 <= ci_high:
        effective = 0.0
        gated = False
    elif ci_low > 0.0:
        effective = max(0.0, ci_low - effect_threshold)
        gated = False
    else:
        effective = -max(0.0, -ci_high - effect_threshold)
        gated = False
    power, connectivity = _weights_from_difference(effective, tau, gamma)
    return FusionWeights(
        power,
        connectivity,
        "confidence_power_law",
        {
            "auc_difference": difference,
            "effective_difference": float(effective),
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "effect_threshold": float(effect_threshold),
            "tau": float(tau),
            "gamma": float(gamma),
            "hard_gate": bool(gated),
        },
    )


def fuse_predictions(
    power: np.ndarray,
    connectivity: np.ndarray,
    weights: FusionWeights | dict,
) -> np.ndarray:
    """Weighted probability-space fusion shared by training and inference."""
    power_values = np.asarray(power, dtype=float)
    connectivity_values = np.asarray(connectivity, dtype=float)
    if power_values.shape != connectivity_values.shape:
        raise ValueError("Power and connectivity predictions must align")
    if not np.isfinite(power_values).all() or not np.isfinite(
        connectivity_values
    ).all():
        raise ValueError("Fusion inputs must be finite")
    if isinstance(weights, FusionWeights):
        w_power, w_connectivity = weights.power, weights.connectivity
    else:
        w_power = float(weights["power"])
        w_connectivity = float(weights["connectivity"])
    _validate_weights(w_power, w_connectivity)
    return w_power * power_values + w_connectivity * connectivity_values


def average_probabilities(predictions) -> np.ndarray:
    """Equal-weight probability average over a stack of model predictions."""
    values = np.asarray(predictions, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(
            "Expected a non-empty (n_models, n_trials) prediction stack"
        )
    if not np.isfinite(values).all():
        raise ValueError("Ensemble inputs must be finite")
    return values.mean(axis=0)


def fold_aucs(
    labels: np.ndarray, predictions: np.ndarray, folds: np.ndarray
) -> list[float]:
    """AUROC computed independently inside every validation fold."""
    values: list[float] = []
    for fold in np.unique(folds):
        mask = folds == fold
        if np.unique(labels[mask]).size < 2:
            continue
        values.append(float(roc_auc_score(labels[mask], predictions[mask])))
    return values


def search_weights(
    power: np.ndarray,
    connectivity: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    grid_size: int = 101,
    prior_power: float | None = None,
    regularization: float = 0.0,
) -> dict:
    """Grid-search the power weight against the mean validation-fold AUROC.

    ``regularization > 0`` penalises the squared distance from
    ``prior_power``; with ``regularization = 0`` this is the plain OOF search.
    Ties are broken deterministically: closest to 0.5, then the smaller
    power weight.
    """
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")
    if regularization < 0.0:
        raise ValueError("regularization must be non-negative")
    if regularization > 0.0 and prior_power is None:
        raise ValueError("A prior weight is required for regularized search")
    grid = np.linspace(0.0, 1.0, grid_size)
    rows = []
    for weight in grid:
        fused = weight * power + (1.0 - weight) * connectivity
        fold_values = fold_aucs(labels, fused, folds)
        if not fold_values:
            continue
        mean_auc = float(np.mean(fold_values))
        objective = mean_auc
        if regularization > 0.0:
            objective = mean_auc - regularization * (weight - prior_power) ** 2
        rows.append(
            {
                "weight_power": float(weight),
                "weight_connectivity": float(1.0 - weight),
                "mean_fold_auroc": mean_auc,
                "fold_auroc_std": float(np.std(fold_values)),
                "objective": float(objective),
                **{
                    f"fold_{index}_auroc": value
                    for index, value in enumerate(fold_values)
                },
            }
        )
    if not rows:
        raise ValueError("No validation fold contains both classes")
    best = min(
        rows,
        key=lambda row: (
            -row["objective"],
            abs(row["weight_power"] - 0.5),
            row["weight_power"],
        ),
    )
    return {"best": best, "rows": rows}


def oof_search_weights(
    power: np.ndarray,
    connectivity: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    grid_size: int = 101,
) -> FusionWeights:
    """Plain OOF weight search (no regularisation)."""
    result = search_weights(
        power, connectivity, labels, folds, grid_size=grid_size
    )
    best = result["best"]
    return FusionWeights(
        best["weight_power"],
        best["weight_connectivity"],
        "oof_search",
        {
            "mean_fold_auroc": best["mean_fold_auroc"],
            "fold_auroc_std": best["fold_auroc_std"],
            "grid_size": int(grid_size),
        },
    )


def regularized_oof_weights(
    power: np.ndarray,
    connectivity: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    auc_power: float,
    auc_connectivity: float,
    tau: float = 0.1,
    gamma: float = 2.0,
    regularization: float = 0.05,
    grid_size: int = 101,
) -> FusionWeights:
    """OOF search regularised toward the power-law prior."""
    prior = power_law_weights(auc_power, auc_connectivity, tau, gamma)
    result = search_weights(
        power,
        connectivity,
        labels,
        folds,
        grid_size=grid_size,
        prior_power=prior.power,
        regularization=regularization,
    )
    best = result["best"]
    return FusionWeights(
        best["weight_power"],
        best["weight_connectivity"],
        "regularized_oof",
        {
            "prior_power": prior.power,
            "regularization": float(regularization),
            "tau": float(tau),
            "gamma": float(gamma),
            "mean_fold_auroc": best["mean_fold_auroc"],
            "fold_auroc_std": best["fold_auroc_std"],
            "grid_size": int(grid_size),
        },
    )


def weight_curve(
    auc_power: float,
    auc_connectivity: float,
    tau: float = 0.1,
    gamma: float = 2.0,
    points: int = 401,
) -> dict[str, np.ndarray]:
    """Sample the power-law controller over the possible AUROC difference."""
    differences = np.linspace(-tau, tau, points)
    weights = np.asarray(
        [
            _weights_from_difference(float(value), tau, gamma)[0]
            for value in differences
        ]
    )
    return {
        "auc_difference": differences,
        "weight_power": weights,
        "weight_connectivity": 1.0 - weights,
    }
