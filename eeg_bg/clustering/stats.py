"""Bootstrap, permutation and paired statistical tests for clustering metrics."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)
    order = np.argsort(p_values)
    ranked = p_values[order]
    q_values = ranked * n / (np.arange(n) + 1)
    q_values = np.minimum.accumulate(q_values[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q_values, 0.0, 1.0)
    return out


def holm(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = np.maximum.accumulate(ranked * (n - np.arange(n)))
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def bootstrap_ci_metric(
    y_true: np.ndarray,
    labels: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    random_state: int = 42,
) -> dict:
    y_true = np.asarray(y_true)
    labels = np.asarray(labels)
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    values = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        values[b] = metric_fn(y_true[idx], labels[idx])
    return {
        "mean": float(np.nanmean(values)),
        "se": float(np.nanstd(values, ddof=1)),
        "ci_low": float(np.nanpercentile(values, 2.5)),
        "ci_high": float(np.nanpercentile(values, 97.5)),
    }


def paired_bootstrap_diff(
    y_true: np.ndarray,
    labels_a: np.ndarray,
    labels_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    random_state: int = 42,
) -> dict:
    """Bootstrap the difference metric(a) - metric(b) with shared resamples."""
    y_true = np.asarray(y_true)
    labels_a = np.asarray(labels_a)
    labels_b = np.asarray(labels_b)
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = metric_fn(y_true[idx], labels_a[idx]) - metric_fn(
            y_true[idx], labels_b[idx]
        )
    mean = float(np.nanmean(diffs))
    ci_low, ci_high = np.nanpercentile(diffs, [2.5, 97.5])
    # Two-sided bootstrap p-value: mass on the opposite side of zero, doubled.
    # The +1 correction avoids p=0 with a finite number of resamples.
    if mean >= 0:
        opposite = int(np.sum(diffs <= 0))
    else:
        opposite = int(np.sum(diffs >= 0))
    p_value = min(1.0, 2.0 * (opposite + 1) / (n_boot + 1))
    return {
        "mean_diff": mean,
        "se": float(np.nanstd(diffs, ddof=1)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_value,
    }


def permutation_test(
    y_true: np.ndarray,
    labels: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_perm: int = 1000,
    random_state: int = 42,
) -> dict:
    y_true = np.asarray(y_true)
    labels = np.asarray(labels)
    observed = float(metric_fn(y_true, labels))
    rng = np.random.default_rng(random_state)
    null = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        null[i] = metric_fn(rng.permutation(y_true), labels)
    p_value = (1.0 + float(np.sum(null >= observed))) / (n_perm + 1.0)
    return {
        "observed": observed,
        "null_mean": float(np.nanmean(null)),
        "null_sd": float(np.nanstd(null, ddof=1)),
        "p_value": p_value,
    }


def cohens_d_paired(differences: np.ndarray) -> float:
    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]
    if len(differences) < 2:
        return float("nan")
    sd = differences.std(ddof=1)
    return float(differences.mean() / (sd + 1e-12))


def rank_biserial_paired(differences: np.ndarray) -> float:
    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(nonzero))) + 1
    positive = ranks[nonzero > 0].sum()
    negative = ranks[nonzero < 0].sum()
    return float((positive - negative) / (positive + negative + 1e-12))


def wilcoxon_paired(
    values_a: np.ndarray, values_b: np.ndarray
) -> dict:
    values_a = np.asarray(values_a, dtype=float)
    values_b = np.asarray(values_b, dtype=float)
    mask = np.isfinite(values_a) & np.isfinite(values_b)
    values_a = values_a[mask]
    values_b = values_b[mask]
    differences = values_a - values_b
    result = {
        "n_pairs": int(mask.sum()),
        "median_diff": float(np.median(differences)) if mask.any() else float("nan"),
        "cohens_d": cohens_d_paired(differences),
        "rank_biserial": rank_biserial_paired(differences),
    }
    if mask.sum() < 3 or np.allclose(differences, 0):
        result.update({"statistic": float("nan"), "p_value": float("nan")})
        return result
    try:
        stat, p_value = wilcoxon(values_a, values_b, zero_method="wilcox")
        result.update({"statistic": float(stat), "p_value": float(p_value)})
    except ValueError:
        result.update({"statistic": float("nan"), "p_value": float("nan")})
    return result


def friedman_test(matrix: np.ndarray) -> dict:
    """Friedman test across columns (conditions) with rows as paired blocks."""
    matrix = np.asarray(matrix, dtype=float)
    matrix = matrix[np.isfinite(matrix).all(axis=1)]
    if matrix.shape[0] < 3 or matrix.shape[1] < 3:
        return {"statistic": float("nan"), "p_value": float("nan")}
    try:
        stat, p_value = friedmanchisquare(
            *[matrix[:, i] for i in range(matrix.shape[1])]
        )
    except ValueError:
        return {"statistic": float("nan"), "p_value": float("nan")}
    return {"statistic": float(stat), "p_value": float(p_value)}


def spearman_phase_trend(
    phases: np.ndarray,
    values: np.ndarray,
    n_perm: int = 1000,
    random_state: int = 42,
) -> dict:
    phases = np.asarray(phases, dtype=float)
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(phases) & np.isfinite(values)
    phases = phases[mask]
    values = values[mask]
    if len(phases) < 3:
        return {
            "rho": float("nan"),
            "p_value": float("nan"),
            "perm_p_value": float("nan"),
        }
    rho, p_value = spearmanr(phases, values)
    rng = np.random.default_rng(random_state)
    null = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        null[i] = spearmanr(rng.permutation(phases), values).statistic
    perm_p = (1.0 + float(np.sum(np.abs(null) >= abs(rho)))) / (n_perm + 1.0)
    return {
        "rho": float(rho),
        "p_value": float(p_value),
        "perm_p_value": perm_p,
    }
