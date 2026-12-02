"""Feature-matrix construction, dimensionality reduction and clustering."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler

from .features import (
    BLOCK_SLICES,
    CHANNELS_22,
    FEATURE_NAMES,
    FREQUENCY_NAMES,
    CONNECTIVITY_NAMES,
)

FEATURE_DIM = len(FEATURE_NAMES)
FREQ_DIM = len(FREQUENCY_NAMES)
CONN_DIM = len(CONNECTIVITY_NAMES)


@dataclass(frozen=True)
class Condition:
    name: str
    phase: str | None
    branch: str  # "raw", "specific", "coherent" or "combo"
    base_names: tuple[str, ...]

    @property
    def label(self) -> str:
        if self.branch == "raw":
            return "Raw"
        phase = self.phase if self.phase is not None else ""
        return f"{phase} {self.branch}"


def condition_list(phases: Iterable[str]) -> list[Condition]:
    conditions = [Condition("raw", None, "raw", ("raw",))]
    for phase in phases:
        conditions.append(
            Condition(
                f"{phase}_specific", phase, "specific",
                (f"{phase}_specific",),
            )
        )
        conditions.append(
            Condition(
                f"{phase}_coherent", phase, "coherent",
                (f"{phase}_coherent",),
            )
        )
        conditions.append(
            Condition(
                f"{phase}_combo", phase, "combo",
                (f"{phase}_specific", f"{phase}_coherent"),
            )
        )
    return conditions


def condition_block_slices(condition: Condition) -> list[tuple[str, int, int]]:
    if condition.branch == "combo":
        return [
            ("frequency_specific", 0, FREQ_DIM),
            ("connectivity_specific", FREQ_DIM, FEATURE_DIM),
            ("frequency_coherent", FEATURE_DIM, FEATURE_DIM + FREQ_DIM),
            (
                "connectivity_coherent",
                FEATURE_DIM + FREQ_DIM,
                2 * FEATURE_DIM,
            ),
        ]
    return [
        ("frequency", 0, FREQ_DIM),
        ("connectivity", FREQ_DIM, FEATURE_DIM),
    ]


def condition_feature_names(condition: Condition) -> list[str]:
    if condition.branch == "combo":
        return [
            f"specific_{name}" for name in FEATURE_NAMES
        ] + [f"coherent_{name}" for name in FEATURE_NAMES]
    return list(FEATURE_NAMES)


def load_feature_records(features_dir: str) -> list[dict]:
    records = []
    for path in sorted(
        os.path.join(features_dir, name)
        for name in os.listdir(features_dir)
        if name.endswith(".npz")
    ):
        with np.load(path, allow_pickle=False) as data:
            key = str(data["key"])
            record = {
                "key": key,
                "cohort": str(data["cohort"]),
                "cohort_label": str(
                    data["cohort_label"]
                    if "cohort_label" in data.files
                    else data["cohort"]
                ),
                "subject": str(data["subject"]),
                "session": str(data["session"]),
                "indication": str(
                    data["indication"] if "indication" in data.files else ""
                ),
                "n_epochs": int(data["n_epochs"]),
                "n_good": int(data["n_good"]),
                "use_good": bool(data["use_good"]),
                "features": {},
                "features_all": {},
            }
            for name in data.files:
                if name.endswith("__good"):
                    record["features"][name[: -len("__good")]] = data[name].astype(
                        np.float64
                    )
                elif name.endswith("__all"):
                    record["features_all"][name[: -len("__all")]] = data[
                        name
                    ].astype(np.float64)
        records.append(record)
    return records


def _condition_vector(record: dict, condition: Condition, use_good: bool) -> np.ndarray | None:
    store = record["features"] if use_good else record["features_all"]
    if use_good and not record["use_good"]:
        return None
    parts = []
    for base in condition.base_names:
        if base not in store:
            return None
        parts.append(store[base])
    vector = np.concatenate(parts) if len(parts) > 1 else parts[0]
    if vector.shape[0] != len(condition_feature_names(condition)):
        raise ValueError(
            f"unexpected feature dimension for {condition.name}: {vector.shape}"
        )
    return vector


def build_feature_matrix(
    records: list[dict],
    condition: Condition,
    level: str = "subject",
    use_good: bool = True,
) -> tuple[np.ndarray, pd.DataFrame, list[tuple[str, int, int]]]:
    """Build a subject- or recording-level feature matrix for one condition.

    Subject level averages all recordings of a participant.  Recording level
    keeps one row per recording.
    """
    rows = []
    meta = []
    for record in records:
        vector = _condition_vector(record, condition, use_good)
        if vector is None:
            continue
        rows.append(vector)
        meta.append(
            {
                "key": record["key"],
                "subject": record["subject"],
                "cohort": record.get("cohort_label", record["cohort"]),
                "cohort_dir": record["cohort"],
                "session": record["session"],
                "indication": record.get("indication", ""),
                "n_epochs": record["n_epochs"],
                "n_good": record["n_good"],
            }
        )
    if not rows:
        raise ValueError(f"no usable recordings for {condition.name}")
    X = np.vstack(rows)
    meta_df = pd.DataFrame(meta)
    if level == "subject":
        grouped = meta_df.groupby("subject", sort=True)
        subjects = list(grouped.groups)
        X_subject = np.vstack(
            [X[grouped.indices[subject]].mean(axis=0) for subject in subjects]
        )
        meta_df = (
            grouped.agg(
                cohort=("cohort", "first"),
                indication=("indication", "first"),
                n_recordings=("key", "size"),
                n_epochs=("n_epochs", "mean"),
                n_good=("n_good", "mean"),
            )
            .reindex(subjects)
            .reset_index()
        )
        X = X_subject
    elif level == "recording":
        meta_df["n_recordings"] = 1
    else:
        raise ValueError("level must be 'subject' or 'recording'")
    return X, meta_df, condition_block_slices(condition)


def standardize_and_pca(
    X: np.ndarray,
    block_slices: list[tuple[str, int, int]],
    n_components: int = 50,
    random_state: int = 42,
) -> tuple[np.ndarray, PCA, StandardScaler]:
    """Z-score features, give each feature block equal total variance, then PCA.

    Block weighting prevents the 2,310 connectivity features from swamping the
    264 frequency features purely because of dimensionality.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    for _, start, stop in block_slices:
        width = stop - start
        if width > 0:
            X_scaled[:, start:stop] /= np.sqrt(width)
    n_components = int(min(n_components, X_scaled.shape[0] - 1, X_scaled.shape[1]))
    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=random_state,
    )
    Z = pca.fit_transform(X_scaled)
    return Z, pca, scaler


def transform_with_pca(
    X: np.ndarray,
    block_slices: list[tuple[str, int, int]],
    scaler: StandardScaler,
    pca: PCA,
) -> np.ndarray:
    X_scaled = scaler.transform(X)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    for _, start, stop in block_slices:
        width = stop - start
        if width > 0:
            X_scaled[:, start:stop] /= np.sqrt(width)
    return pca.transform(X_scaled)


def knee_point(x: np.ndarray, y: np.ndarray) -> int:
    """Return the index of the maximum-distance knee of a monotone curve."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-12)
    # Distance from each point to the chord joining the first and last points.
    x1, y1 = x_norm[0], y_norm[0]
    x2, y2 = x_norm[-1], y_norm[-1]
    numerator = np.abs((y2 - y1) * x_norm - (x2 - x1) * y_norm + x2 * y1 - y2 * x1)
    denominator = np.hypot(y2 - y1, x2 - x1) + 1e-12
    distance = numerator / denominator
    return int(np.argmax(distance))


def kmeans_diagnostics(
    Z: np.ndarray,
    k_range: Iterable[int],
    random_state: int = 42,
) -> dict:
    from sklearn.metrics import (
        calinski_harabasz_score,
        davies_bouldin_score,
        silhouette_score,
    )

    rows = []
    for k in k_range:
        if k < 2 or k >= Z.shape[0]:
            continue
        model = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = model.fit_predict(Z)
        unique = np.unique(labels)
        row = {
            "k": int(k),
            "inertia": float(model.inertia_),
            "silhouette": float("nan"),
            "calinski_harabasz": float("nan"),
            "davies_bouldin": float("nan"),
        }
        if len(unique) > 1:
            row["silhouette"] = float(silhouette_score(Z, labels))
            row["calinski_harabasz"] = float(calinski_harabasz_score(Z, labels))
            row["davies_bouldin"] = float(davies_bouldin_score(Z, labels))
        rows.append(row)
    table = pd.DataFrame(rows)
    knee_idx = knee_point(table["k"].to_numpy(), table["inertia"].to_numpy())
    knee_k = int(table.iloc[knee_idx]["k"])
    best_silhouette_k = int(
        table.loc[table["silhouette"].idxmax(), "k"]
    ) if table["silhouette"].notna().any() else knee_k
    return {
        "table": table,
        "knee_k": knee_k,
        "best_silhouette_k": best_silhouette_k,
    }


def spectral_eigengap(
    Z: np.ndarray,
    k_max: int = 10,
    n_neighbors: int = 15,
) -> tuple[int, np.ndarray]:
    """Eigengap heuristic on the symmetric normalized kNN graph Laplacian."""
    n_samples = Z.shape[0]
    n_neighbors = int(min(n_neighbors, n_samples - 1))
    adjacency = kneighbors_graph(
        Z, n_neighbors=n_neighbors, mode="connectivity", include_self=False
    )
    adjacency = adjacency.maximum(adjacency.T)
    n_components, component_labels = connected_components(
        adjacency, directed=False
    )
    if n_components > 1:
        # Make the graph connected by linking each component to the first one.
        representatives = [
            int(np.where(component_labels == component)[0][0])
            for component in range(n_components)
        ]
        adjacency = adjacency.tolil()
        for representative in representatives[1:]:
            adjacency[representatives[0], representative] = 1.0
            adjacency[representative, representatives[0]] = 1.0
        adjacency = adjacency.tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    degree = np.where(degree <= 0, 1.0, degree)
    d_inv_sqrt = 1.0 / np.sqrt(degree)
    laplacian = np.eye(n_samples) - (
        adjacency.multiply(d_inv_sqrt[:, None]).multiply(d_inv_sqrt[None, :])
    ).toarray()
    eigenvalues = eigh(laplacian, eigvals_only=True)
    k_max = int(min(k_max, n_samples - 2))
    # For k clusters the eigengap is lambda_k - lambda_{k-1} (0-indexed).
    candidate_ks = np.arange(2, k_max + 1)
    gaps = np.array(
        [eigenvalues[k] - eigenvalues[k - 1] for k in candidate_ks]
    )
    best_k = int(candidate_ks[np.argmax(gaps)])
    return best_k, eigenvalues


def run_kmeans(Z: np.ndarray, k: int, random_state: int = 42) -> np.ndarray:
    model = KMeans(n_clusters=k, n_init=50, random_state=random_state)
    return model.fit_predict(Z)


def run_spectral(
    Z: np.ndarray,
    k: int,
    n_neighbors: int = 15,
    random_state: int = 42,
) -> np.ndarray:
    n_neighbors = int(min(n_neighbors, Z.shape[0] - 1))
    model = SpectralClustering(
        n_clusters=k,
        affinity="nearest_neighbors",
        n_neighbors=n_neighbors,
        assign_labels="kmeans",
        n_init=20,
        random_state=random_state,
    )
    return model.fit_predict(Z)


def cluster_agreement(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(labels_a, labels_b))


def seed_stability(
    Z: np.ndarray,
    algorithm: str,
    k: int,
    n_runs: int = 10,
    n_neighbors: int = 15,
    random_state: int = 42,
) -> float:
    labels = []
    for run in range(n_runs):
        seed = random_state + run
        if algorithm == "kmeans":
            labels.append(run_kmeans(Z, k, seed))
        else:
            labels.append(run_spectral(Z, k, n_neighbors, seed))
    agreements = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            agreements.append(cluster_agreement(labels[i], labels[j]))
    return float(np.mean(agreements)) if agreements else float("nan")
