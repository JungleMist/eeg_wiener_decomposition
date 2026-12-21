"""Subject-level paired statistics for two-pipeline predictions.

The bootstrap resamples whole participants, not trials, so every replicate
preserves the paired relationship between the power and connectivity
predictions and keeps each participant's class composition intact.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import rankdata

from .fusion import (
    FusionWeights,
    _weights_from_difference,
    equal_weights,
    gated_power_law_weights,
)


@dataclass(frozen=True)
class PairedBootstrapResult:
    auc_a: float
    auc_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n_boot: int
    auc_a_samples: np.ndarray
    auc_b_samples: np.ndarray
    deltas: np.ndarray

    def gated_weights(self, tau: float = 0.1, gamma: float = 2.0) -> FusionWeights:
        """Keep the point estimates and interval on the same AUROC scale."""
        weights = gated_power_law_weights(
            self.auc_a, self.auc_b, self.ci_low, self.ci_high, tau, gamma
        )
        return replace(weights, detail={
            **weights.detail, "confidence": 0.95, "bootstrap_samples": self.n_boot,
        })

    def as_dict(self) -> dict:
        return {
            "auc_a": float(self.auc_a),
            "auc_b": float(self.auc_b),
            "delta": float(self.delta),
            "ci95_low": float(self.ci_low),
            "ci95_high": float(self.ci_high),
            "p_value": float(self.p_value),
            "n_boot": int(self.n_boot),
        }


def rank_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Tie-aware AUROC via the Mann-Whitney rank formula."""
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=float)
    n_positive = int(labels.sum())
    n_negative = len(labels) - n_positive
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    ranks = rankdata(scores, method="average")
    return float(
        (ranks[labels].sum() - n_positive * (n_positive + 1) / 2.0)
        / (n_positive * n_negative)
    )


def mean_fold_auc(
    labels: np.ndarray,
    scores: np.ndarray,
    folds: np.ndarray,
) -> float:
    """Mean AUROC over validation folds, matching the selection metric."""
    values = []
    for fold in np.unique(folds):
        mask = folds == fold
        if np.unique(np.asarray(labels)[mask]).size < 2:
            continue
        values.append(rank_auc(np.asarray(labels)[mask], np.asarray(scores)[mask]))
    if not values:
        return float("nan")
    return float(np.mean(values))


def _metric(
    labels: np.ndarray,
    scores: np.ndarray,
    folds: np.ndarray | None,
) -> float:
    if folds is None:
        return rank_auc(labels, scores)
    return mean_fold_auc(labels, scores, folds)


def subject_clusters(subjects: np.ndarray) -> tuple[list, list[np.ndarray]]:
    """Return unique subject identifiers and their trial indices."""
    subjects = np.asarray(subjects)
    unique = sorted(set(subjects.tolist()))
    mapping = {value: index for index, value in enumerate(unique)}
    codes = np.asarray([mapping[value] for value in subjects], dtype=int)
    order = np.argsort(codes, kind="stable")
    boundaries = np.searchsorted(codes[order], np.arange(len(unique) + 1))
    clusters = [
        order[boundaries[index] : boundaries[index + 1]]
        for index in range(len(unique))
    ]
    return unique, clusters


def _stratified_choice(
    rng: np.random.Generator,
    unique: list,
    strata: np.ndarray | None,
    n_subjects: int,
) -> np.ndarray:
    if strata is None:
        return rng.integers(0, n_subjects, n_subjects)
    grouped: dict[object, list[int]] = {}
    for index, value in enumerate(np.asarray(strata).tolist()):
        grouped.setdefault(value, []).append(index)
    chosen: list[int] = []
    for indices in grouped.values():
        drawn = rng.integers(0, len(indices), len(indices))
        chosen.extend(indices[position] for position in drawn)
    return np.asarray(chosen, dtype=int)


def _class_clusters(
    labels: np.ndarray, subjects: np.ndarray
) -> list[list[np.ndarray]]:
    """Per-class subject clusters, used by class-stratified resampling."""
    labels = np.asarray(labels)
    groups = []
    for value in (0, 1):
        mask = labels == value
        if not mask.any():
            continue
        _, clusters = subject_clusters(np.asarray(subjects)[mask])
        global_indices = np.flatnonzero(mask)
        groups.append([global_indices[cluster] for cluster in clusters])
    return groups


def paired_subject_bootstrap(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    subjects: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    strata: np.ndarray | None = None,
    folds: np.ndarray | None = None,
    stratify_classes: bool = False,
) -> PairedBootstrapResult:
    """Paired subject-cluster bootstrap of two AUROCs and their difference.

    ``strata`` optionally assigns one stratum per participant (for datasets
    with a participant-level label); resampling is then done within strata.
    ``stratify_classes`` instead resamples participants separately inside
    each trial class, preserving subject-level clustering while fixing the
    number of resampled participants per class.  When ``folds`` is given,
    every replicate uses the mean validation-fold AUROC.
    """
    labels = np.asarray(labels)
    scores_a = np.asarray(scores_a, dtype=float)
    scores_b = np.asarray(scores_b, dtype=float)
    if not (len(labels) == len(scores_a) == len(scores_b)):
        raise ValueError("Labels and both prediction vectors must align")
    if stratify_classes and strata is not None:
        raise ValueError("Use either strata or stratify_classes, not both")
    if folds is not None:
        folds = np.asarray(folds)
        if len(folds) != len(labels):
            raise ValueError("folds must align with labels")
    unique, clusters = subject_clusters(subjects)
    if strata is not None:
        strata = np.asarray(strata)
        if len(strata) != len(unique):
            raise ValueError("strata must contain one value per subject")
    class_groups = (
        _class_clusters(labels, subjects) if stratify_classes else None
    )
    rng = np.random.default_rng(seed)
    auc_a_samples: list[float] = []
    auc_b_samples: list[float] = []
    for _ in range(n_boot):
        if class_groups is not None:
            parts = []
            for class_clusters in class_groups:
                chosen = rng.integers(
                    0, len(class_clusters), len(class_clusters)
                )
                parts.append(
                    np.concatenate(
                        [class_clusters[position] for position in chosen]
                    )
                )
            index = np.concatenate(parts)
        else:
            chosen = _stratified_choice(rng, unique, strata, len(unique))
            index = np.concatenate([clusters[position] for position in chosen])
        if np.unique(labels[index]).size < 2:
            continue
        replicate_folds = folds[index] if folds is not None else None
        auc_a_samples.append(_metric(labels[index], scores_a[index], replicate_folds))
        auc_b_samples.append(_metric(labels[index], scores_b[index], replicate_folds))
    if not auc_a_samples:
        raise ValueError("No bootstrap replicate contained both classes")
    auc_a_values = np.asarray(auc_a_samples)
    auc_b_values = np.asarray(auc_b_samples)
    delta_values = auc_a_values - auc_b_values
    auc_a = _metric(labels, scores_a, folds)
    auc_b = _metric(labels, scores_b, folds)
    return PairedBootstrapResult(
        auc_a=float(auc_a),
        auc_b=float(auc_b),
        delta=float(auc_a - auc_b),
        ci_low=float(np.quantile(delta_values, 0.025)),
        ci_high=float(np.quantile(delta_values, 0.975)),
        p_value=float(
            min(
                1.0,
                2.0
                * min(
                    float((delta_values <= 0.0).mean()),
                    float((delta_values >= 0.0).mean()),
                ),
            )
        ),
        n_boot=int(len(delta_values)),
        auc_a_samples=auc_a_values,
        auc_b_samples=auc_b_values,
        deltas=delta_values,
    )


def participant_fusion_weights(
    labels, power, connectivity, tau: float = 0.1, gamma: float = 2.0,
    n_boot: int = 2000, seed: int = 42,
) -> FusionWeights:
    """Pooled OOF fusion for one aligned row per development participant."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or set(labels.tolist()) != {0, 1}:
        raise ValueError("Fusion requires both binary classes")
    for scores in (power, connectivity):
        if np.shape(scores) != labels.shape or not np.isfinite(scores).all():
            raise ValueError("Expected aligned finite participant probabilities")
    paired = paired_subject_bootstrap(
        labels, power, connectivity, np.arange(len(labels)), n_boot=n_boot,
        seed=seed, strata=labels,
    )
    return paired.gated_weights(tau, gamma)


def development_fusion_weights(
    strategy: str,
    labels,
    power,
    connectivity,
    subjects,
    *,
    n_boot: int = 2000,
    seed: int = 42,
    tau: float = 0.1,
    gamma: float = 2.0,
    strata=None,
    stratify_classes: bool = False,
) -> FusionWeights:
    """Selectable two-line fusion frozen on development predictions.

    ``equal`` uses fixed 0.5:0.5 weights.  ``gated_power_law`` estimates the
    weights from a paired subject-cluster bootstrap of the two AUROCs.
    """
    if strategy == "equal":
        return equal_weights()
    if strategy != "gated_power_law":
        raise ValueError(f"Unsupported fusion strategy: {strategy}")
    paired = paired_subject_bootstrap(
        labels, power, connectivity, subjects, n_boot=n_boot, seed=seed,
        strata=strata, stratify_classes=stratify_classes,
    )
    return paired.gated_weights(tau, gamma)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down correction, preserving the input order."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.ones_like(values)
    running = 0.0
    for rank, position in enumerate(np.argsort(values, kind="stable")):
        running = max(running, values[position] * (len(values) - rank))
        adjusted[position] = min(1.0, running)
    return adjusted.tolist()


def bootstrap_weight_table(
    result: PairedBootstrapResult,
    tau: float = 0.1,
    gamma: float = 2.0,
) -> list[dict]:
    """Power-law weights implied by every bootstrap AUROC pair."""
    rows = []
    for index, (auc_a, auc_b) in enumerate(
        zip(result.auc_a_samples, result.auc_b_samples)
    ):
        difference = float(auc_a - auc_b)
        power, connectivity = _weights_from_difference(
            difference, tau, gamma
        )
        rows.append(
            {
                "replicate": index,
                "auc_power": float(auc_a),
                "auc_connectivity": float(auc_b),
                "auc_difference": difference,
                "weight_power": power,
                "weight_connectivity": connectivity,
            }
        )
    return rows


def confidence_bootstrap_weight_table(
    result: PairedBootstrapResult,
    tau: float = 0.1,
    gamma: float = 2.0,
) -> list[dict]:
    """Confidence-aware weights per replicate using the frozen interval.

    Each replicate difference is first clipped to the observed 95% interval;
    the clipping encodes the uncertainty estimated on the original sample and
    makes the bootstrap distribution deliberately conservative.
    """
    rows = []
    for index, (auc_a, auc_b) in enumerate(
        zip(result.auc_a_samples, result.auc_b_samples)
    ):
        difference = float(auc_a - auc_b)
        effective = float(np.clip(difference, result.ci_low, result.ci_high))
        power, connectivity = _weights_from_difference(
            effective, tau, gamma
        )
        rows.append(
            {
                "replicate": index,
                "auc_power": float(auc_a),
                "auc_connectivity": float(auc_b),
                "auc_difference": difference,
                "effective_difference": effective,
                "weight_power": power,
                "weight_connectivity": connectivity,
            }
        )
    return rows


def summarize(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "median": float(np.median(array)),
        "ci95_low": float(np.quantile(array, 0.025)),
        "ci95_high": float(np.quantile(array, 0.975)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def subject_auc_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    subjects: np.ndarray,
    folds: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    stratify_classes: bool = False,
) -> dict:
    """Subject-cluster bootstrap confidence interval for one AUROC."""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    folds = None if folds is None else np.asarray(folds)
    unique, clusters = subject_clusters(subjects)
    class_groups = (
        _class_clusters(labels, subjects) if stratify_classes else None
    )
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_boot):
        if class_groups is not None:
            parts = []
            for class_clusters in class_groups:
                chosen = rng.integers(
                    0, len(class_clusters), len(class_clusters)
                )
                parts.append(
                    np.concatenate(
                        [class_clusters[position] for position in chosen]
                    )
                )
            index = np.concatenate(parts)
        else:
            chosen = rng.integers(0, len(unique), len(unique))
            index = np.concatenate([clusters[position] for position in chosen])
        if np.unique(labels[index]).size < 2:
            continue
        replicate_folds = folds[index] if folds is not None else None
        values.append(_metric(labels[index], scores[index], replicate_folds))
    point = _metric(labels, scores, folds)
    if not values:
        return {
            "auroc": float(point),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "n_boot": 0,
        }
    return {
        "auroc": float(point),
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
        "n_boot": int(len(values)),
    }


def compare_methods(
    labels: np.ndarray,
    predictions: dict[str, np.ndarray],
    subjects: np.ndarray,
    folds: np.ndarray | None,
    reference: str,
    n_boot: int = 2000,
    seed: int = 42,
    stratify_classes: bool = False,
) -> list[dict]:
    """Paired subject-cluster comparisons of every method against a reference.

    A negative delta means the reference has the higher AUROC.  P-values are
    Holm-adjusted across all secondary comparisons in the returned table.
    """
    rows = []
    for method, values in predictions.items():
        if method == reference:
            continue
        result = paired_subject_bootstrap(
            labels,
            predictions[reference],
            values,
            subjects,
            n_boot=n_boot,
            seed=seed,
            folds=folds,
            stratify_classes=stratify_classes,
        )
        rows.append(
            {
                "reference": reference,
                "method": method,
                "delta_auroc": float(result.delta),
                "ci95_low": float(result.ci_low),
                "ci95_high": float(result.ci_high),
                "p_value": float(result.p_value),
                "n_boot": int(result.n_boot),
            }
        )
    if not rows:
        return rows
    adjusted = holm_adjust([row["p_value"] for row in rows])
    for row, value in zip(rows, adjusted):
        row["p_holm"] = float(value)
        row["significant_0_05"] = bool(value < 0.05)
    return rows
