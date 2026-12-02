"""Clustering evaluation: external phenotype alignment and internal structure."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2_contingency
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    cohen_kappa_score,
    confusion_matrix,
    davies_bouldin_score,
    fowlkes_mallows_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
    silhouette_score,
)


def confusion_counts(
    y_true: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Confusion matrix with rows = observed classes and columns = clusters.

    ``sklearn.metrics.confusion_matrix`` pads columns with classes that occur
    only in ``y_true``; this helper keeps the two label sets separate.
    """
    classes, class_inverse = np.unique(y_true, return_inverse=True)
    clusters, cluster_inverse = np.unique(labels, return_inverse=True)
    flat = class_inverse * len(clusters) + cluster_inverse
    matrix = np.bincount(
        flat, minlength=len(classes) * len(clusters)
    ).reshape(len(classes), len(clusters))
    return classes, clusters, matrix


def external_metrics(y_true: np.ndarray, labels: np.ndarray, prefix: str = "") -> dict:
    """Metrics that compare cluster labels with the expected phenotype labels."""
    y_true = np.asarray(y_true)
    labels = np.asarray(labels)
    n = len(y_true)
    ari = adjusted_rand_score(y_true, labels)
    nmi = normalized_mutual_info_score(y_true, labels, average_method="arithmetic")
    ami = adjusted_mutual_info_score(y_true, labels, average_method="arithmetic")
    hom, comp, v_measure = homogeneity_completeness_v_measure(y_true, labels)
    fmi = fowlkes_mallows_score(y_true, labels)

    classes, clusters, cm = confusion_counts(y_true, labels)
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {clusters[c]: classes[r] for r, c in zip(row_ind, col_ind)}
    # When there are more clusters than classes, assign each unmatched cluster
    # to its majority phenotype instead of an arbitrary default class.
    for cluster in clusters:
        if cluster in mapping:
            continue
        values, counts = np.unique(
            y_true[labels == cluster], return_counts=True
        )
        mapping[cluster] = values[np.argmax(counts)]
    mapped = np.array([mapping[label] for label in labels])
    accuracy = float(np.mean(mapped == y_true))
    recalls = []
    for cls in classes:
        mask = y_true == cls
        recalls.append(float(np.mean(mapped[mask] == cls)) if mask.any() else np.nan)
    balanced_accuracy = float(np.nanmean(recalls))
    kappa = float(cohen_kappa_score(y_true, mapped))
    purity = float(cm.max(axis=0).sum() / n)

    chi2, _, _, _ = chi2_contingency(cm, correction=False)
    cramers_v = float(
        np.sqrt(chi2 / (n * (min(cm.shape) - 1)))
        if min(cm.shape) > 1 else np.nan
    )

    out = {
        f"{prefix}ari": float(ari),
        f"{prefix}nmi": float(nmi),
        f"{prefix}ami": float(ami),
        f"{prefix}homogeneity": float(hom),
        f"{prefix}completeness": float(comp),
        f"{prefix}v_measure": float(v_measure),
        f"{prefix}fmi": float(fmi),
        f"{prefix}purity": purity,
        f"{prefix}accuracy": accuracy,
        f"{prefix}balanced_accuracy": balanced_accuracy,
        f"{prefix}cohen_kappa": kappa,
        f"{prefix}cramers_v": cramers_v,
        f"{prefix}n_clusters": int(len(clusters)),
    }
    for cls, recall in zip(classes, recalls):
        out[f"{prefix}recall_{cls}"] = recall
    return out


def dunn_index(Z: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import pairwise_distances

    unique = np.unique(labels)
    if len(unique) < 2:
        return float("nan")
    distances = pairwise_distances(Z)
    intra = []
    for cluster in unique:
        mask = labels == cluster
        if mask.sum() > 1:
            intra.append(float(distances[np.ix_(mask, mask)].max()))
    inter = []
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            mask_i = labels == unique[i]
            mask_j = labels == unique[j]
            inter.append(float(distances[np.ix_(mask_i, mask_j)].min()))
    if not intra or not inter:
        return float("nan")
    return float(min(inter) / (max(intra) + 1e-12))


def cluster_size_entropy(labels: np.ndarray) -> float:
    counts = np.bincount(labels)
    counts = counts[counts > 0]
    p = counts / counts.sum()
    return float(-np.sum(p * np.log(p)) / np.log(max(len(p), 2)))


def internal_metrics(Z: np.ndarray, labels: np.ndarray, prefix: str = "") -> dict:
    unique = np.unique(labels)
    out = {
        f"{prefix}n_clusters": int(len(unique)),
        f"{prefix}cluster_size_entropy": cluster_size_entropy(labels),
        f"{prefix}min_cluster_fraction": float(
            np.bincount(labels).min() / len(labels)
        ),
    }
    if len(unique) > 1:
        out[f"{prefix}silhouette"] = float(silhouette_score(Z, labels))
        out[f"{prefix}calinski_harabasz"] = float(
            calinski_harabasz_score(Z, labels)
        )
        out[f"{prefix}davies_bouldin"] = float(davies_bouldin_score(Z, labels))
        out[f"{prefix}dunn"] = dunn_index(Z, labels)
    else:
        for key in ["silhouette", "calinski_harabasz", "davies_bouldin", "dunn"]:
            out[f"{prefix}{key}"] = float("nan")
    return out


def true_label_geometry(Z: np.ndarray, y_true: np.ndarray, prefix: str = "") -> dict:
    """How well the representation separates the expected phenotype groups.

    These metrics are label-aware but do not involve clustering or model
    training, so they are a useful complement to the cluster-alignment scores.
    """
    y_true = np.asarray(y_true)
    classes = np.unique(y_true)
    out = {}
    if len(classes) < 2:
        return out
    out[f"{prefix}true_silhouette"] = float(silhouette_score(Z, y_true))
    out[f"{prefix}true_calinski_harabasz"] = float(
        calinski_harabasz_score(Z, y_true)
    )
    overall_mean = Z.mean(axis=0)
    between = 0.0
    within = 0.0
    for cls in classes:
        mask = y_true == cls
        class_mean = Z[mask].mean(axis=0)
        between += mask.sum() * np.sum((class_mean - overall_mean) ** 2)
        within += np.sum((Z[mask] - class_mean) ** 2)
    out[f"{prefix}fisher_ratio"] = float(between / (within + 1e-12))
    return out


def linear_probe(
    Z: np.ndarray,
    y_true: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
    prefix: str = "",
) -> dict:
    """Balanced accuracy of a cross-validated multinomial logistic probe."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    y_true = np.asarray(y_true)
    classes, counts = np.unique(y_true, return_counts=True)
    if len(classes) < 2:
        return {}
    n_splits = int(min(n_splits, counts.min()))
    if n_splits < 2:
        return {}
    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=random_state,
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_val_score(
        clf, Z, y_true, cv=cv, scoring="balanced_accuracy", n_jobs=1
    )
    return {
        f"{prefix}linear_probe_balanced_accuracy": float(scores.mean()),
        f"{prefix}linear_probe_balanced_accuracy_sd": float(scores.std()),
    }


def hopkins_statistic(
    Z: np.ndarray, fraction: float = 0.1, random_state: int = 42
) -> float:
    """Hopkins clustering tendency; ~0.5 means random, >0.5 means clusterable."""
    from sklearn.neighbors import NearestNeighbors

    n, d = Z.shape
    m = max(10, int(n * fraction))
    m = min(m, n - 1)
    rng = np.random.default_rng(random_state)
    sample_idx = rng.choice(n, size=m, replace=False)
    rest_idx = np.setdiff1d(np.arange(n), sample_idx)
    nn = NearestNeighbors(n_neighbors=1).fit(Z[rest_idx])
    d_sample, _ = nn.kneighbors(Z[sample_idx])
    uniform = rng.uniform(Z.min(axis=0), Z.max(axis=0), size=(m, d))
    d_uniform, _ = nn.kneighbors(uniform)
    denom = d_uniform.mean() + d_sample.mean()
    return float(d_uniform.mean() / denom) if denom > 0 else float("nan")


def cluster_composition(
    labels: np.ndarray, y_true: np.ndarray, condition: str = "", algorithm: str = ""
) -> pd.DataFrame:
    df = pd.DataFrame({"cluster": labels, "phenotype": y_true})
    table = pd.crosstab(df["cluster"], df["phenotype"])
    table.index = [f"cluster_{i}" for i in table.index]
    table = table.reset_index().rename(columns={"index": "cluster"})
    table.insert(0, "condition", condition)
    table.insert(1, "algorithm", algorithm)
    return table


def cluster_enrichment(
    labels: np.ndarray, y_true: np.ndarray
) -> pd.DataFrame:
    """Per-cluster phenotype composition and Fisher enrichment tests."""
    from scipy.stats import fisher_exact

    rows = []
    for cluster in np.unique(labels):
        mask = labels == cluster
        for phenotype in np.unique(y_true):
            a = int(np.sum(mask & (y_true == phenotype)))
            b = int(np.sum(mask & (y_true != phenotype)))
            c = int(np.sum(~mask & (y_true == phenotype)))
            d = int(np.sum(~mask & (y_true != phenotype)))
            odds, p_value = fisher_exact([[a, b], [c, d]])
            rows.append(
                {
                    "cluster": int(cluster),
                    "phenotype": str(phenotype),
                    "n_in_cluster": a,
                    "cluster_size": int(mask.sum()),
                    "phenotype_total": int(np.sum(y_true == phenotype)),
                    "fraction_in_cluster": a / max(mask.sum(), 1),
                    "enrichment_odds_ratio": float(odds),
                    "fisher_p": float(p_value),
                }
            )
    return pd.DataFrame(rows)
