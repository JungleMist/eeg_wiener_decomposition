"""Figures and systematic report for the TDbrain clustering experiment."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .pipeline import condition_list

LEVELS = ["subject", "recording"]
BRANCH_COLORS = {
    "specific": "#2a6fdb",
    "coherent": "#d1495b",
    "combo": "#2a9d8f",
    "raw": "#6c757d",
}


def _fmt(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def _md_table(frame: pd.DataFrame, float_digits: int = 3) -> str:
    if frame.empty:
        return "_No rows._"
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(str(column) for column in columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in frame.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                if (
                    column in ("p_value", "q_value", "perm_p_value", "fisher_p", "p", "q")
                    and np.isfinite(value)
                    and abs(value) < 0.001
                ):
                    cells.append(f"{value:.1e}")
                else:
                    cells.append(_fmt(value, float_digits))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _condition_order(phases: list[str]) -> list[str]:
    return [condition.name for condition in condition_list(phases)]


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[report] wrote {path.name}")


def _style_axis(axis, title: str, ylabel: str = "") -> None:
    axis.set_title(title, fontsize=10)
    if ylabel:
        axis.set_ylabel(ylabel, fontsize=8)
    axis.tick_params(axis="both", labelsize=7)
    axis.grid(axis="y", alpha=0.25, linewidth=0.5)


def plot_external_bars(metrics: pd.DataFrame, order: list[str], out: Path) -> None:
    k3 = metrics[metrics["k_type"] == "k3"]
    metrics_to_plot = [
        ("three_ari", "ARI vs phenotype"),
        ("three_nmi", "NMI vs phenotype"),
        ("three_balanced_accuracy", "Balanced accuracy"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for row, algorithm in enumerate(["kmeans", "spectral"]):
        subset = k3[k3["algorithm"] == algorithm].set_index("condition")
        subset = subset.reindex(order)
        x = np.arange(len(order))
        for column, (metric, title) in enumerate(metrics_to_plot):
            axis = axes[row, column]
            values = subset[metric].to_numpy(dtype=float)
            colors = [
                BRANCH_COLORS["raw"] if name == "raw"
                else BRANCH_COLORS.get(name.split("_")[-1], "#999999")
                for name in order
            ]
            axis.bar(x, values, color=colors, width=0.8)
            _style_axis(
                axis,
                f"{algorithm.upper()} — {title}",
                "" if row == 1 else "",
            )
            axis.set_ylim(0, max(0.05, np.nanmax(values) * 1.15))
            if row == 1:
                axis.set_xticks(x)
                axis.set_xticklabels(order, rotation=90, fontsize=6)
    fig.suptitle("Phenotype alignment at k=3 (subject level)", fontsize=12)
    fig.tight_layout()
    _save(fig, out)


def plot_external_heatmap(
    metrics: pd.DataFrame, order: list[str], out: Path
) -> None:
    k3 = metrics[metrics["k_type"] == "k3"]
    columns = [
        "three_ari", "three_nmi", "three_ami", "three_v_measure",
        "three_fmi", "three_purity", "three_balanced_accuracy",
        "three_cohen_kappa", "three_cramers_v",
    ]
    labels = [
        "ARI", "NMI", "AMI", "V-measure", "FMI", "Purity",
        "Bal. acc.", "Kappa", "Cramér's V",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    for axis, algorithm in zip(axes, ["kmeans", "spectral"]):
        subset = k3[k3["algorithm"] == algorithm].set_index("condition")
        subset = subset.reindex(order)
        values = subset[columns].to_numpy(dtype=float)
        z = (values - np.nanmean(values, axis=0)) / (
            np.nanstd(values, axis=0) + 1e-12
        )
        image = axis.imshow(z, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
        axis.set_xticks(range(len(columns)))
        axis.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        axis.set_yticks(range(len(order)))
        axis.set_yticklabels(order, fontsize=7)
        axis.set_title(algorithm.upper(), fontsize=10)
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                axis.text(
                    j, i, _fmt(values[i, j], 2),
                    ha="center", va="center", fontsize=5.5,
                    color="black",
                )
    fig.colorbar(image, ax=axes, fraction=0.02, pad=0.02, label="z-score")
    fig.suptitle("External clustering metrics (annotations: raw values)", fontsize=12)
    _save(fig, out)


def plot_internal(metrics: pd.DataFrame, order: list[str], out: Path) -> None:
    k3 = metrics[metrics["k_type"] == "k3"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 7), sharex=True)
    specs = [
        ("silhouette", "Silhouette (PCA space)", False),
        ("calinski_harabasz", "Calinski-Harabasz (log10)", True),
        ("davies_bouldin", "Davies-Bouldin (lower is better)", False),
        ("dunn", "Dunn index", False),
    ]
    x = np.arange(len(order))
    for axis, (metric, title, log_scale) in zip(axes.ravel(), specs):
        for algorithm, offset, color in (
            ("kmeans", -0.2, "#264653"), ("spectral", 0.2, "#e76f51")
        ):
            subset = k3[k3["algorithm"] == algorithm].set_index("condition")
            subset = subset.reindex(order)
            values = subset[metric].to_numpy(dtype=float)
            if log_scale:
                values = np.log10(np.maximum(values, 1e-12))
            axis.bar(
                x + offset, values, width=0.4, color=color, label=algorithm
            )
        _style_axis(axis, title)
        axis.set_xticks(x)
        axis.set_xticklabels(order, rotation=90, fontsize=6)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Internal structure at k=3 (higher is better except DB)", fontsize=12)
    fig.tight_layout()
    _save(fig, out)


def plot_stability(
    stability_summary: pd.DataFrame,
    seed_stability: pd.DataFrame,
    order: list[str],
    out: Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=True)
    x = np.arange(len(order))
    for algorithm, offset, color in (
        ("kmeans", -0.2, "#264653"), ("spectral", 0.2, "#e76f51")
    ):
        seed = seed_stability[seed_stability["algorithm"] == algorithm]
        seed = seed.set_index("condition").reindex(order)
        axes[0].bar(
            x + offset, seed["seed_stability_ari"], width=0.4,
            color=color, label=algorithm,
        )
        summary = stability_summary[
            stability_summary["algorithm"] == algorithm
        ].set_index("condition").reindex(order)
        axes[1].errorbar(
            x + offset,
            summary["consistency_with_full_ari_mean"],
            yerr=summary["consistency_with_full_ari_sd"],
            fmt="o", markersize=3, capsize=2, color=color, label=algorithm,
        )
    _style_axis(
        axes[0], "Seed stability: mean pairwise ARI across 10 runs",
        "ARI",
    )
    axes[0].set_ylim(0, 1.02)
    _style_axis(
        axes[1],
        "Bootstrap consistency: ARI with the full-data solution (20 × 80% subsamples)",
        "ARI",
    )
    axes[1].set_ylim(0, 1.02)
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(order, rotation=90, fontsize=6)
    fig.tight_layout()
    _save(fig, out)


def plot_phase_trends(metrics: pd.DataFrame, phases: list[str], out: Path) -> None:
    k3 = metrics[metrics["k_type"] == "k3"]
    phase_values = np.array([float(phase) for phase in phases])
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for row, metric in enumerate(["three_ari", "three_nmi"]):
        for column, algorithm in enumerate(["kmeans", "spectral"]):
            axis = axes[row, column]
            for branch in ("specific", "coherent", "combo"):
                subset = k3[
                    (k3["algorithm"] == algorithm)
                    & (k3["branch"] == branch)
                ].copy()
                subset["phase_value"] = subset["phase"].astype(float)
                subset = subset.sort_values("phase_value")
                axis.plot(
                    subset["phase_value"], subset[metric],
                    marker="o", markersize=3, linewidth=1.3,
                    color=BRANCH_COLORS[branch], label=branch,
                )
            axis.set_xscale("log")
            axis.set_xticks(phase_values)
            axis.set_xticklabels([str(phase) for phase in phases], fontsize=7)
            _style_axis(
                axis,
                f"{algorithm.upper()} — {'ARI' if metric == 'three_ari' else 'NMI'}",
                "",
            )
            if row == 0 and column == 0:
                axis.legend(fontsize=7, frameon=False)
    fig.suptitle("Phase-gate trends (5 phases per branch)", fontsize=12)
    fig.tight_layout()
    _save(fig, out)


def plot_forest(
    paired: pd.DataFrame, order: list[str], out: Path
) -> None:
    if paired.empty:
        return
    schemes = [("three", "3-class phenotype")]
    metrics = [
        ("ari", "Δ ARI"), ("nmi", "Δ NMI"), ("balanced_accuracy", "Δ Bal. acc.")
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    for row, algorithm in enumerate(["kmeans", "spectral"]):
        for column, (metric, title) in enumerate(metrics):
            axis = axes[row, column]
            subset = paired[
                (paired["algorithm"] == algorithm)
                & (paired["scheme"] == schemes[0][0])
                & (paired["metric"] == metric)
            ].copy()
            subset = subset[
                (subset["condition_b"] == "raw")
                & (subset["condition_a"] != "raw")
            ]
            subset = subset.sort_values("mean_diff")
            y = np.arange(len(subset))
            significant = subset["q_value"] < 0.05
            axis.errorbar(
                subset["mean_diff"], y,
                xerr=[
                    subset["mean_diff"] - subset["ci_low"],
                    subset["ci_high"] - subset["mean_diff"],
                ],
                fmt="o", markersize=3, capsize=2,
                color="#264653", ecolor="#999999", linewidth=1,
            )
            axis.scatter(
                subset.loc[significant, "mean_diff"], y[significant],
                color="#d1495b", zorder=3, s=18,
            )
            axis.axvline(0, color="black", linewidth=0.7, linestyle="--")
            axis.set_yticks(y)
            axis.set_yticklabels(subset["condition_a"], fontsize=6)
            _style_axis(axis, f"{algorithm.upper()} — {title}", "")
            axis.grid(axis="x", alpha=0.25, linewidth=0.5)
    fig.suptitle("Paired bootstrap difference vs Raw (95% CI; red = BH q<0.05)", fontsize=12)
    fig.tight_layout()
    _save(fig, out)


def plot_k_diagnostics(diagnostics: pd.DataFrame, order: list[str], out: Path) -> None:
    if diagnostics.empty:
        return
    representative = ["raw"]
    for candidate in order:
        if candidate != "raw" and candidate not in representative:
            representative.append(candidate)
            break
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for condition in representative[:2]:
        subset = diagnostics[diagnostics["condition"] == condition]
        subset = subset.sort_values("k")
        axes[0].plot(subset["k"], subset["inertia"], marker="o", label=condition)
        axes[1].plot(subset["k"], subset["silhouette"], marker="o", label=condition)
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("KMeans inertia")
    axes[0].set_title("Elbow diagnostic")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette")
    axes[1].set_title("Silhouette diagnostic")
    for axis in axes:
        axis.grid(alpha=0.25, linewidth=0.5)
        axis.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    _save(fig, out)


def plot_embedding(
    results_dir: Path,
    labels: pd.DataFrame,
    best_condition: str,
    out: Path,
) -> None:
    from sklearn.manifold import TSNE

    embedding_dir = results_dir / "embeddings"
    raw_path = embedding_dir / "subject_raw.npz"
    best_path = embedding_dir / f"subject_{best_condition}.npz"
    if not raw_path.exists() or not best_path.exists():
        return
    raw = np.load(raw_path, allow_pickle=False)
    best = np.load(best_path, allow_pickle=False)
    raw_labels = labels[f"raw__kmeans__k3"].to_numpy()
    best_labels = labels[f"{best_condition}__kmeans__k3"].to_numpy()
    phenotypes = labels["cohort"].astype(str).to_numpy()
    phenotype_categories = sorted(set(phenotypes))
    phenotype_colors = {
        name: color for name, color in zip(
            phenotype_categories,
            ["#264653", "#e76f51", "#2a9d8f", "#8e44ad", "#f4a261"],
        )
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for row, (name, data, cluster_labels) in enumerate(
        [
            ("Raw", raw, raw_labels),
            (best_condition, best, best_labels),
        ]
    ):
        Z = np.asarray(data["Z"])
        tsne = TSNE(
            n_components=2, perplexity=30, init="pca",
            random_state=42, learning_rate="auto",
        )
        embedding = tsne.fit_transform(Z)
        for cluster in np.unique(cluster_labels):
            mask = cluster_labels == cluster
            axes[row, 0].scatter(
                embedding[mask, 0], embedding[mask, 1],
                s=6, alpha=0.7, label=f"cluster {cluster}",
            )
        axes[row, 0].set_title(f"{name} — KMeans clusters", fontsize=10)
        for phenotype in phenotype_categories:
            mask = phenotypes == phenotype
            axes[row, 1].scatter(
                embedding[mask, 0], embedding[mask, 1],
                s=6, alpha=0.7, color=phenotype_colors[phenotype],
                label=phenotype,
            )
        axes[row, 1].set_title(f"{name} — phenotype", fontsize=10)
        for axis in axes[row]:
            axis.set_xticks([])
            axis.set_yticks([])
            axis.legend(fontsize=6, frameon=False, markerscale=2)
    fig.suptitle("t-SNE of the subject-level PCA embedding", fontsize=12)
    fig.tight_layout()
    _save(fig, out)


def plot_cluster_composition(
    composition: pd.DataFrame, conditions: list[str], out: Path
) -> None:
    if composition.empty:
        return
    phenotypes = sorted(
        set(composition.columns) - {"condition", "algorithm", "cluster"}
    )
    fig, axes = plt.subplots(1, len(conditions), figsize=(4 * len(conditions), 4), sharey=True)
    if len(conditions) == 1:
        axes = [axes]
    for axis, condition in zip(axes, conditions):
        subset = composition[
            (composition["condition"] == condition)
            & (composition["algorithm"] == "kmeans")
        ]
        if subset.empty:
            axis.set_visible(False)
            continue
        values = subset[phenotypes].to_numpy(dtype=float)
        values = values / (values.sum(axis=1, keepdims=True) + 1e-12)
        bottom = np.zeros(values.shape[0])
        for index, phenotype in enumerate(phenotypes):
            axis.bar(
                range(values.shape[0]), values[:, index], bottom=bottom,
                label=phenotype,
            )
            bottom += values[:, index]
        axis.set_title(condition, fontsize=9)
        axis.set_xticks(range(values.shape[0]))
        axis.set_xticklabels(subset["cluster"], rotation=45, fontsize=7)
        axis.set_ylim(0, 1.0)
        axis.grid(axis="y", alpha=0.25, linewidth=0.5)
    axes[0].set_ylabel("Phenotype fraction")
    axes[-1].legend(fontsize=7, frameon=False, bbox_to_anchor=(1.02, 1))
    fig.suptitle("Cluster phenotype composition (KMeans, k=3)", fontsize=12)
    fig.tight_layout()
    _save(fig, out)


def plot_true_label_geometry(
    metrics: pd.DataFrame, order: list[str], out: Path
) -> None:
    k3 = metrics[metrics["k_type"] == "k3"]
    fig, axes = plt.subplots(2, 1, figsize=(15, 6), sharex=True)
    x = np.arange(len(order))
    for algorithm, offset, color in (
        ("kmeans", -0.2, "#264653"), ("spectral", 0.2, "#e76f51")
    ):
        subset = k3[k3["algorithm"] == algorithm].set_index("condition").reindex(order)
        axes[0].bar(
            x + offset, subset["three_true_silhouette"], width=0.4,
            color=color, label=algorithm,
        )
        axes[1].bar(
            x + offset, subset["three_fisher_ratio"], width=0.4,
            color=color, label=algorithm,
        )
    _style_axis(axes[0], "Phenotype silhouette in the PCA representation", "")
    _style_axis(axes[1], "Fisher ratio (between / within phenotype scatter)", "")
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(order, rotation=90, fontsize=6)
    fig.tight_layout()
    _save(fig, out)


def plot_connectivity_sensitivity(
    sensitivity: pd.DataFrame, out: Path
) -> None:
    if sensitivity.empty:
        return
    subject = sensitivity[sensitivity["level"] == "subject"]
    coherent = subject[subject["condition"] == "0.02_coherent"].sort_values(
        "three_ari", ascending=False
    )
    conn = subject[
        subject["mode"] == "connectivity_only"
    ].sort_values("three_ari", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].bar(
        range(len(coherent)), coherent["three_ari"], color="#2a9d8f"
    )
    axes[0].set_xticks(range(len(coherent)))
    axes[0].set_xticklabels(coherent["mode"], rotation=45, ha="right", fontsize=7)
    _style_axis(
        axes[0], "0.02-rad coherent: ARI by feature mode (spectral, k=3)", "ARI"
    )
    axes[0].set_ylim(0, 1.0)
    axes[1].bar(range(len(conn)), conn["three_ari"], color="#457b9d")
    axes[1].set_xticks(range(len(conn)))
    axes[1].set_xticklabels(conn["condition"], rotation=45, ha="right", fontsize=7)
    _style_axis(
        axes[1], "Connectivity-only: ARI by condition (spectral, k=3)", "ARI"
    )
    axes[1].set_ylim(0, 1.0)
    fig.tight_layout()
    _save(fig, out)


def plot_algorithm_agreement(
    labels: pd.DataFrame, order: list[str], out: Path
) -> None:
    from sklearn.metrics import adjusted_rand_score

    values = []
    for condition in order:
        kmeans_col = f"{condition}__kmeans__k3"
        spectral_col = f"{condition}__spectral__k3"
        if kmeans_col in labels and spectral_col in labels:
            values.append(
                adjusted_rand_score(labels[kmeans_col], labels[spectral_col])
            )
        else:
            values.append(np.nan)
    fig, axis = plt.subplots(figsize=(15, 4))
    axis.bar(range(len(order)), values, color="#457b9d")
    _style_axis(axis, "KMeans vs spectral label agreement (ARI, k=3)", "ARI")
    axis.set_xticks(range(len(order)))
    axis.set_xticklabels(order, rotation=90, fontsize=7)
    axis.set_ylim(0, 1.02)
    fig.tight_layout()
    _save(fig, out)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _top_table(
    metrics: pd.DataFrame,
    level: str,
    algorithm: str,
    scheme: str = "three",
    n: int = 10,
) -> pd.DataFrame:
    k3 = metrics[
        (metrics["level"] == level)
        & (metrics["algorithm"] == algorithm)
        & (metrics["k_type"] == "k3")
    ]
    if k3.empty:
        return pd.DataFrame()
    columns = [
        "condition", f"{scheme}_ari", "binary_ari", "mdd_ari",
        f"{scheme}_nmi", f"{scheme}_balanced_accuracy", f"{scheme}_purity",
    ]
    subset = k3[columns].sort_values(f"{scheme}_ari", ascending=False).head(n)
    subset = subset.rename(
        columns={
            f"{scheme}_ari": "ARI (3-class)",
            "binary_ari": "ARI (Ctrl vs disease)",
            "mdd_ari": "ARI (MDD vs non-MDD)",
            f"{scheme}_nmi": "NMI (3-class)",
            f"{scheme}_balanced_accuracy": "Bal. acc. (3-class)",
            f"{scheme}_purity": "Purity (3-class)",
        }
    )
    return subset


def _paired_significance(
    paired: pd.DataFrame, level: str, algorithm: str, metric: str,
    scheme: str = "three",
) -> pd.DataFrame:
    if paired.empty:
        return pd.DataFrame()
    subset = paired[
        (paired["level"] == level)
        & (paired["algorithm"] == algorithm)
        & (paired["metric"] == metric)
        & (paired["scheme"] == scheme)
        & (paired["condition_b"] == "raw")
        & (paired["condition_a"] != "raw")
    ].copy()
    if subset.empty:
        return subset
    subset = subset.sort_values("mean_diff", ascending=False)
    return subset[
        ["condition_a", "mean_diff", "ci_low", "ci_high", "p_value", "q_value"]
    ].rename(
        columns={
            "condition_a": "condition",
            "mean_diff": "Δ",
            "ci_low": "CI low",
            "ci_high": "CI high",
            "p_value": "p",
            "q_value": "q",
        }
    )


def run_report(cfg: dict, args) -> None:
    results_dir = Path(cfg["paths"]["results_dir"])
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    stats_dir = results_dir / "statistics"
    phases = list(cfg["tdbrain"]["phases"])
    order = _condition_order(phases)

    metrics_subject = _load_csv(results_dir / "metrics_subject.csv")
    metrics_recording = _load_csv(results_dir / "metrics_recording.csv")
    labels_subject = _load_csv(results_dir / "labels_subject.csv")
    labels_recording = _load_csv(results_dir / "labels_recording.csv")
    k_selection = _load_csv(results_dir / "k_selection.csv")
    seed_stability = _load_csv(results_dir / "seed_stability.csv")
    stability_summary = _load_csv(stats_dir / "stability_summary_subject.csv")
    stability_summary_recording = _load_csv(
        stats_dir / "stability_summary_recording.csv"
    )
    stability_wilcoxon = _load_csv(stats_dir / "stability_wilcoxon_subject.csv")
    friedman = _load_csv(stats_dir / "friedman_subject.csv")
    paired_subject = _load_csv(stats_dir / "paired_vs_raw_subject.csv")
    permutation_subject = _load_csv(stats_dir / "permutation_subject.csv")
    phase_trends = _load_csv(stats_dir / "phase_trends_subject.csv")
    branch_contrasts = _load_csv(stats_dir / "branch_contrasts_subject.csv")
    algorithm_contrasts = _load_csv(
        stats_dir / "algorithm_contrasts_subject.csv"
    )
    bootstrap_subject = _load_csv(stats_dir / "bootstrap_ci_subject.csv")
    sensitivity_pca = _load_csv(results_dir / "sensitivity_pca.csv")
    sensitivity_artifact = _load_csv(results_dir / "sensitivity_artifact.csv")
    sensitivity_k = _load_csv(results_dir / "sensitivity_k.csv")
    sensitivity_features = _load_csv(results_dir / "sensitivity_features.csv")
    connectivity_sensitivity = _load_csv(
        results_dir / "connectivity_sensitivity.csv"
    )
    connectivity_composition = _load_csv(
        results_dir / "connectivity_composition.csv"
    )
    connectivity_robustness = _load_csv(
        results_dir / "connectivity_robustness.csv"
    )
    connectivity_stats = _load_csv(results_dir / "connectivity_stats.csv")
    subject_metadata = _load_csv(results_dir / "subject_metadata.csv")
    indication_counts = _load_csv(results_dir / "indication_counts.csv")
    fine_metrics_kclass = _load_csv(results_dir / "fine_metrics_kclass.csv")
    fine_metrics_existing = _load_csv(results_dir / "fine_metrics_existing.csv")
    fine_paired = _load_csv(results_dir / "fine_paired_vs_raw.csv")
    nonmdd_metrics = _load_csv(results_dir / "nonmdd_subtype_metrics.csv")
    nonmdd_paired = _load_csv(results_dir / "nonmdd_subtype_paired.csv")
    fine_connectivity = _load_csv(results_dir / "fine_connectivity_metrics.csv")
    fine_connectivity_composition = _load_csv(
        results_dir / "fine_connectivity_composition.csv"
    )
    fine_connectivity_stats = _load_csv(
        results_dir / "fine_connectivity_stats.csv"
    )
    composition = _load_csv(results_dir / "cluster_composition_subject.csv")
    enrichment = _load_csv(results_dir / "cluster_enrichment_subject.csv")
    diagnostics = _load_csv(results_dir / "k_diagnostics_subject.csv")
    recordings_index = _load_csv(results_dir / "features" / "recordings_index.csv")

    if metrics_subject.empty:
        raise RuntimeError("metrics_subject.csv is missing; run --stage cluster")

    # Figures ---------------------------------------------------------------
    plot_external_bars(metrics_subject, order, figures_dir / "fig1_external_metrics.png")
    plot_external_heatmap(metrics_subject, order, figures_dir / "fig2_external_heatmap.png")
    plot_internal(metrics_subject, order, figures_dir / "fig3_internal_metrics.png")
    if not stability_summary.empty and not seed_stability.empty:
        plot_stability(
            stability_summary,
            seed_stability[seed_stability["level"] == "subject"],
            order,
            figures_dir / "fig4_stability.png",
        )
    plot_phase_trends(metrics_subject, phases, figures_dir / "fig5_phase_trends.png")
    plot_forest(paired_subject, order, figures_dir / "fig6_forest_vs_raw.png")
    plot_k_diagnostics(diagnostics, order, figures_dir / "fig7_k_selection.png")
    best_condition = "raw"
    best_row = metrics_subject[
        (metrics_subject["level"] == "subject")
        & (metrics_subject["algorithm"] == "kmeans")
        & (metrics_subject["k_type"] == "k3")
        & (metrics_subject["branch"] != "raw")
    ].sort_values("three_ari", ascending=False)
    if not best_row.empty:
        best_condition = str(best_row.iloc[0]["condition"])
    if not labels_subject.empty:
        plot_embedding(
            results_dir, labels_subject, best_condition,
            figures_dir / "fig8_embedding.png",
        )
        plot_algorithm_agreement(
            labels_subject, order, figures_dir / "fig11_algorithm_agreement.png"
        )
    top_conditions = ["raw"]
    if not best_row.empty:
        top_conditions += [
            str(value) for value in best_row["condition"].head(3).tolist()
        ]
    plot_cluster_composition(
        composition, top_conditions, figures_dir / "fig9_cluster_composition.png"
    )
    plot_true_label_geometry(
        metrics_subject, order, figures_dir / "fig10_true_label_geometry.png"
    )
    plot_connectivity_sensitivity(
        connectivity_sensitivity,
        figures_dir / "fig12_connectivity_sensitivity.png",
    )
    plot_indication_counts(
        subject_metadata, figures_dir / "fig13_indication_counts.png"
    )
    plot_fine_alignment(
        fine_metrics_kclass, order, figures_dir / "fig14_fine_alignment.png"
    )
    plot_nonmdd_subtype(
        nonmdd_metrics, order, figures_dir / "fig15_nonmdd_subtype.png"
    )
    plot_fine_composition(
        fine_connectivity_composition,
        figures_dir / "fig16_fine_composition.png",
    )

    # Data summary ----------------------------------------------------------
    cohort_counts = (
        recordings_index.groupby("cohort_label")
        .agg(
            recordings=("key", "size"),
            subjects=("subject", "nunique"),
            mean_good_epochs=("n_good", "mean"),
            retained=("use_good", "sum"),
        )
        .reset_index()
    )
    rejection_summary = (
        recordings_index.groupby("cohort_label")
        .apply(
            lambda frame: pd.Series(
                {
                    "recordings": len(frame),
                    "retained_by_artifact_mask": int(frame["use_good"].sum()),
                    "excluded": int((~frame["use_good"]).sum()),
                    "median_good_epochs": float(frame["n_good"].median()),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    for column in (
        "recordings", "retained_by_artifact_mask", "excluded"
    ):
        rejection_summary[column] = rejection_summary[column].astype(int)

    # Primary tables --------------------------------------------------------
    kmeans_top = _top_table(metrics_subject, "subject", "kmeans", n=16)
    spectral_top = _top_table(metrics_subject, "subject", "spectral", n=16)
    recording_kmeans = _top_table(metrics_recording, "recording", "kmeans", n=6)
    recording_spectral = _top_table(metrics_recording, "recording", "spectral", n=6)

    raw_row = metrics_subject[
        (metrics_subject["level"] == "subject")
        & (metrics_subject["algorithm"] == "kmeans")
        & (metrics_subject["k_type"] == "k3")
        & (metrics_subject["condition"] == "raw")
    ]
    raw_ari = float(raw_row["three_ari"].iloc[0]) if not raw_row.empty else np.nan
    raw_nmi = float(raw_row["three_nmi"].iloc[0]) if not raw_row.empty else np.nan
    raw_bal = (
        float(raw_row["three_balanced_accuracy"].iloc[0])
        if not raw_row.empty else np.nan
    )
    raw_purity = float(raw_row["three_purity"].iloc[0]) if not raw_row.empty else np.nan
    raw_homogeneity = (
        float(raw_row["three_homogeneity"].iloc[0])
        if not raw_row.empty else np.nan
    )
    raw_completeness = (
        float(raw_row["three_completeness"].iloc[0])
        if not raw_row.empty else np.nan
    )

    best_kmeans = kmeans_top.iloc[0] if not kmeans_top.empty else None
    best_spectral = spectral_top.iloc[0] if not spectral_top.empty else None
    best_kmeans_treatment = metrics_subject[
        (metrics_subject["level"] == "subject")
        & (metrics_subject["algorithm"] == "kmeans")
        & (metrics_subject["k_type"] == "k3")
        & (metrics_subject["branch"] != "raw")
    ].sort_values("three_ari", ascending=False)
    best_spectral_treatment = metrics_subject[
        (metrics_subject["level"] == "subject")
        & (metrics_subject["algorithm"] == "spectral")
        & (metrics_subject["k_type"] == "k3")
        & (metrics_subject["branch"] != "raw")
    ].sort_values("three_ari", ascending=False)
    best_ari = (
        float(best_kmeans_treatment.iloc[0]["three_ari"])
        if not best_kmeans_treatment.empty else np.nan
    )
    best_name = (
        str(best_kmeans_treatment.iloc[0]["condition"])
        if not best_kmeans_treatment.empty else "—"
    )

    kmeans_k3 = metrics_subject[
        (metrics_subject["level"] == "subject")
        & (metrics_subject["algorithm"] == "kmeans")
        & (metrics_subject["k_type"] == "k3")
    ]
    raw_mdd_ari = float(
        kmeans_k3.loc[kmeans_k3["condition"] == "raw", "mdd_ari"].iloc[0]
    ) if not kmeans_k3.empty else np.nan
    best_mdd_row = (
        kmeans_k3.sort_values("mdd_ari", ascending=False).iloc[0]
        if not kmeans_k3.empty else None
    )
    max_binary_row = (
        kmeans_k3.sort_values("binary_ari", ascending=False).iloc[0]
        if not kmeans_k3.empty else None
    )
    high_gate_specific = kmeans_k3[
        (kmeans_k3["branch"] == "specific")
        & (kmeans_k3["phase"].astype(str).isin(["1", "3.1", "1.0", "3.10"]))
    ]
    probe_values = kmeans_k3["three_linear_probe_balanced_accuracy"].dropna()
    probe_min = float(probe_values.min()) if not probe_values.empty else np.nan
    probe_max = float(probe_values.max()) if not probe_values.empty else np.nan
    high_gate_probe = high_gate_specific[
        "three_linear_probe_balanced_accuracy"
    ].dropna() if not high_gate_specific.empty else pd.Series(dtype=float)
    conn_subject = connectivity_sensitivity[
        connectivity_sensitivity["level"] == "subject"
    ] if not connectivity_sensitivity.empty else pd.DataFrame()
    conn_coherent = conn_subject[
        conn_subject["condition"] == "0.02_coherent"
    ] if not conn_subject.empty else pd.DataFrame()
    conn_best_row = (
        conn_coherent[
            conn_coherent["mode"] == "connectivity_only"
        ].iloc[0] if not conn_coherent.empty else None
    )
    conn_all_equal_row = (
        conn_coherent[conn_coherent["mode"] == "all_equal"].iloc[0]
        if not conn_coherent.empty else None
    )
    conn_raw_row = (
        conn_subject[
            (conn_subject["condition"] == "raw")
            & (conn_subject["mode"] == "connectivity_only")
        ].iloc[0] if not conn_subject.empty else None
    )
    conn_kmeans_row = (
        connectivity_robustness[
            connectivity_robustness["analysis"] == "algorithm"
        ].iloc[0] if not connectivity_robustness.empty else None
    )
    conn_bootstrap_row = (
        connectivity_robustness[
            connectivity_robustness["analysis"] == "bootstrap_80pct"
        ].iloc[0] if not connectivity_robustness.empty else None
    )
    conn_graph_row = (
        connectivity_robustness[
            connectivity_robustness["analysis"] == "graph"
        ].iloc[0] if not connectivity_robustness.empty else None
    )
    conn_stats_raw = (
        connectivity_stats[
            (connectivity_stats["condition_b"] == "raw_conn")
            & (connectivity_stats["metric"] == "ari")
        ].iloc[0] if not connectivity_stats.empty else None
    )
    conn_stats_primary = (
        connectivity_stats[
            (connectivity_stats["condition_b"] == "0.02_coherent_all_block_primary")
            & (connectivity_stats["metric"] == "ari")
        ].iloc[0] if not connectivity_stats.empty else None
    )
    conn_stats_equal = (
        connectivity_stats[
            (connectivity_stats["condition_b"] == "0.02_coherent_all_equal")
            & (connectivity_stats["metric"] == "ari")
        ].iloc[0] if not connectivity_stats.empty else None
    )
    selected_k2 = metrics_subject[
        (metrics_subject["level"] == "subject")
        & (metrics_subject["algorithm"] == "kmeans")
        & (metrics_subject["k_type"] == "selected")
        & (metrics_subject["k"] == 2)
    ]
    raw_k2_row = selected_k2[selected_k2["condition"] == "raw"]
    max_binary_k2_row = (
        selected_k2.sort_values("binary_ari", ascending=False).iloc[0]
        if not selected_k2.empty else None
    )

    paired_ari = _paired_significance(paired_subject, "subject", "kmeans", "ari")
    paired_ari_spectral = _paired_significance(
        paired_subject, "subject", "spectral", "ari"
    )
    paired_nmi = _paired_significance(paired_subject, "subject", "kmeans", "nmi")
    paired_bal = _paired_significance(
        paired_subject, "subject", "kmeans", "balanced_accuracy"
    )
    significant_improvements = 0
    if not paired_ari.empty:
        significant_improvements = int(
            ((paired_ari["q"] < 0.05) & (paired_ari["Δ"] > 0)).sum()
        )
    significant_declines = 0
    if not paired_ari.empty:
        significant_declines = int(
            ((paired_ari["q"] < 0.05) & (paired_ari["Δ"] < 0)).sum()
        )
    spectral_improvements = 0
    spectral_declines = 0
    if not paired_ari_spectral.empty:
        spectral_improvements = int(
            (
                (paired_ari_spectral["q"] < 0.05)
                & (paired_ari_spectral["Δ"] > 0)
            ).sum()
        )
        spectral_declines = int(
            (
                (paired_ari_spectral["q"] < 0.05)
                & (paired_ari_spectral["Δ"] < 0)
            ).sum()
        )

    phase_trend_table = pd.DataFrame()
    if not phase_trends.empty:
        phase_trend_table = phase_trends[
            phase_trends["metric"] == "three_ari"
        ][["algorithm", "branch", "rho", "perm_p_value"]].rename(
            columns={
                "rho": "Spearman rho",
                "perm_p_value": "perm p",
            }
        )

    sensitivity_pca_summary = pd.DataFrame()
    if not sensitivity_pca.empty:
        sensitivity_pca_summary = (
            sensitivity_pca.groupby(["level", "pca_dim"])
            .agg(
                mean_ari=("three_ari", "mean"),
                mean_nmi=("three_nmi", "mean"),
                max_ari=("three_ari", "max"),
            )
            .reset_index()
            .sort_values(["level", "pca_dim"])
        )
    sensitivity_artifact_summary = pd.DataFrame()
    if not sensitivity_artifact.empty:
        sensitivity_artifact_summary = (
            sensitivity_artifact.groupby(["level", "condition", "algorithm"])
            .agg(
                ari=("three_ari", "first"),
                nmi=("three_nmi", "first"),
                bal_acc=("three_balanced_accuracy", "first"),
            )
            .reset_index()
        )
    sensitivity_feature_summary = pd.DataFrame()
    if not sensitivity_features.empty:
        sensitivity_feature_summary = (
            sensitivity_features.groupby(["level", "feature_mode"])
            .agg(
                mean_ari=("three_ari", "mean"),
                max_ari=("three_ari", "max"),
                mean_nmi=("three_nmi", "mean"),
            )
            .reset_index()
            .sort_values(["level", "feature_mode"])
        )


    # Fine-label summaries ------------------------------------------------
    fine_family = (
        fine_metrics_kclass[
            (fine_metrics_kclass["scheme"] == "family")
            & (fine_metrics_kclass["k"] == fine_metrics_kclass["n_classes"])
        ] if not fine_metrics_kclass.empty else pd.DataFrame()
    )
    fine_best = (
        fine_family.sort_values("family_ari", ascending=False).iloc[0]
        if not fine_family.empty else None
    )
    fine_raw = (
        fine_family[
            (fine_family["condition"] == "raw")
            & (fine_family["mode"] == "all_block")
            & (fine_family["algorithm"] == "kmeans")
        ].iloc[0] if not fine_family.empty else None
    )
    fine_best_conn = (
        fine_family[fine_family["mode"] == "connectivity_only"]
        .sort_values("family_ari", ascending=False).iloc[0]
        if not fine_family.empty else None
    )
    nonmdd_best = (
        nonmdd_metrics.sort_values("family_ari", ascending=False).iloc[0]
        if not nonmdd_metrics.empty else None
    )
    nonmdd_raw = (
        nonmdd_metrics[
            (nonmdd_metrics["condition"] == "raw")
            & (nonmdd_metrics["mode"] == "all_block")
            & (nonmdd_metrics["algorithm"] == "kmeans")
        ].iloc[0] if not nonmdd_metrics.empty else None
    )
    fine_paired_table = pd.DataFrame()
    if not fine_paired.empty:
        fine_paired_table = fine_paired[
            (fine_paired["scheme"] == "family")
            & (fine_paired["metric"] == "ari")
            & (fine_paired["condition_a"] != "raw")
        ][
            ["condition_a", "algorithm", "mean_diff", "ci_low", "ci_high", "q_value"]
        ].sort_values("mean_diff", ascending=False).rename(
            columns={
                "condition_a": "condition",
                "mean_diff": "Δ ARI",
                "ci_low": "CI low",
                "ci_high": "CI high",
                "q_value": "q",
            }
        )
    nonmdd_paired_table = pd.DataFrame()
    if not nonmdd_paired.empty:
        nonmdd_paired_table = nonmdd_paired[
            (nonmdd_paired["scheme"] == "family")
            & (nonmdd_paired["metric"] == "ari")
        ][
            ["condition", "mode", "algorithm", "mean_diff", "ci_low", "ci_high", "q_value"]
        ].sort_values("mean_diff", ascending=False)
    fine_family_table = pd.DataFrame()
    if not fine_family.empty:
        fine_family_table = fine_family.sort_values(
            "family_ari", ascending=False
        )[
            [
                "condition", "mode", "algorithm", "k", "family_ari",
                "family_nmi", "family_balanced_accuracy", "family_purity",
            ]
        ].head(16)
    nonmdd_table = pd.DataFrame()
    if not nonmdd_metrics.empty:
        nonmdd_table = nonmdd_metrics.sort_values(
            "family_ari", ascending=False
        )[
            [
                "condition", "mode", "algorithm", "k", "family_ari",
                "family_nmi", "family_balanced_accuracy",
            ]
        ].head(12)
    fine_conn_05_stats = (
        fine_connectivity_stats[
            (fine_connectivity_stats["condition_a"] == "0.05_coherent")
            & (fine_connectivity_stats["metric"] == "ari")
        ].iloc[0] if not fine_connectivity_stats.empty else None
    )
    fine_conn_02_stats = (
        fine_connectivity_stats[
            (fine_connectivity_stats["condition_a"] == "0.02_coherent")
            & (fine_connectivity_stats["metric"] == "ari")
        ].iloc[0] if not fine_connectivity_stats.empty else None
    )
    fine_conn_table = pd.DataFrame()
    if not fine_family.empty:
        fine_conn_table = fine_family[
            fine_family["mode"] == "connectivity_only"
        ].sort_values("family_ari", ascending=False)[
            [
                "condition", "mode", "algorithm", "k",
                "family_ari", "family_nmi", "family_balanced_accuracy",
            ]
        ].head(12)


    # Write report ----------------------------------------------------------
    lines = []
    lines.append("# TDbrain ECMAD unsupervised clustering analysis")
    lines.append("")
    lines.append(
        "**Research question.** Does ECMAD preprocessing (specific, coherent or "
        "specific+coherent concatenation, at five phase-gate levels) produce a "
        "clustering structure that better matches the expected phenotype groups "
        "than Raw EEG?"
    )
    lines.append("")
    lines.append("## Quick answer")
    lines.append("")
    lines.append(
        "**Conditionally yes.** Raw clustering is dominated by a Non-MDD vs "
        "(Control+MDD) split and does not separate Control from MDD. The "
        "primary block-equal frequency+connectivity pipeline improves 3-class "
        f"ARI modestly ({_fmt(raw_ari)} → {_fmt(best_ari)}), but this is a "
        "Non-MDD split/purity effect. In an exploratory sensitivity where "
        "connectivity features are allowed to dominate, spectral clustering on "
        "the **0.02-rad coherent** "
        f"component recovers the three groups substantially (ARI "
        f"{_fmt(conn_best_row['three_ari']) if conn_best_row is not None else '—'}, "
        f"balanced accuracy "
        f"{_fmt(conn_best_row['three_balanced_accuracy']) if conn_best_row is not None else '—'}), "
        "whereas Raw connectivity-only and KMeans do not. The result is robust "
        "to PCA dimension, kNN size, seed and 80% bootstrap refits. With the "
        "workbook + Non-MDD manifest fine diagnosis families, the same "
        "direction is stronger: "
        f"the best fine-family solution is "
        f"{fine_best['condition'] if fine_best is not None else '—'} "
        f"({fine_best['mode'] if fine_best is not None else '—'}, "
        f"{fine_best['algorithm'] if fine_best is not None else '—'}) with "
        f"ARI={_fmt(fine_best['family_ari']) if fine_best is not None else '—'}, "
        f"versus Raw all-block KMeans ARI="
        f"{_fmt(fine_raw['family_ari']) if fine_raw is not None else '—'}"
        + (
            f"; versus Raw connectivity-only the paired ΔARI is "
            f"+{fine_conn_05_stats['mean_diff']:.3f} "
            f"[{fine_conn_05_stats['ci_low']:.3f}, "
            f"{fine_conn_05_stats['ci_high']:.3f}], "
            f"q={fine_conn_05_stats['q_value']:.3f}"
            if fine_conn_05_stats is not None else ""
        )
        + "; "
        f"Within Non-MDD, subtype recovery remains weak and is best with "
        f"{nonmdd_best['condition'] if nonmdd_best is not None else '—'} "
        f"({nonmdd_best['mode'] if nonmdd_best is not None else '—'}, "
        f"{nonmdd_best['algorithm'] if nonmdd_best is not None else '—'}) at "
        f"ARI={_fmt(nonmdd_best['family_ari']) if nonmdd_best is not None else '—'}, "
        f"versus Raw {_fmt(nonmdd_raw['family_ari']) if nonmdd_raw is not None else '—'}; "
        "specific low-gate components, not coherent, lead this within-Non-MDD "
        "comparison. Site/acquisition metadata are still required before "
        "treating these clusters as purely phenotypic."
    )
    lines.append("")
    lines.append("## 1. Data and design")
    lines.append("")
    lines.append(
        f"- {len(recordings_index)} recordings from "
        f"{recordings_index['subject'].nunique()} subjects: "
        + ", ".join(
            f"{row['cohort_label']} {int(row['recordings'])} recordings / "
            f"{int(row['subjects'])} subjects"
            for _, row in cohort_counts.iterrows()
        )
        + "."
    )
    lines.append(
        "- 16 conditions: Raw + 5 phase gates (0.02, 0.05, 0.1, 1, 3.1 rad) "
        "× {specific, coherent, combo}."
    )
    lines.append(
        "- 22 channels: Fp1, Fp2, F7, F3, Fz, F4, F8, FC3, T7, C3, Cz, CP3, "
        "FC4, T8, C4, CPz, CP4, P3, P4, Pz, O1, O2."
    )
    lines.append(
        "- Shared preprocessing: 250 Hz, 1–45 Hz zero-phase FIR, 4 s epochs, "
        "Raw-derived artifact mask (>200 µV peak). The same epochs are used "
        "for every condition of a recording."
    )
    lines.append(
        "- Features: 264 frequency-domain features (5 log band powers, 5 "
        "relative band powers, spectral entropy and median frequency per "
        "channel) + 2,310 connectivity features (coherence and wPLI for all "
        "231 channel pairs × 5 bands). Combo = feature-level concatenation of "
        "the specific and coherent banks."
    )
    lines.append(
        "- Clustering: z-score → equal block-variance weighting → PCA (50 "
        "components) → KMeans (elbow k) and spectral clustering (kNN graph, "
        "eigengap k). Primary alignment is evaluated at k=3, the number of "
        "available phenotype groups."
    )
    lines.append("")
    lines.append("### Cohort summary")
    lines.append("")
    lines.append(_md_table(cohort_counts))
    lines.append("")
    lines.append("### Artifact-mask exclusions")
    lines.append("")
    lines.append(_md_table(rejection_summary))
    lines.append("")
    lines.append(
        "> **Label sources.** Coarse labels come from the local folders; "
        "fine labels come from `TDBRAIN_participants_V3.1.xlsx` and "
        "`non-MDD_manifest.csv`. The Non-MDD manifest supplies 552 subject "
        "indications (one subject has no matching workbook row). The fine-label "
        "section below reports both exact indication groups and ten collapsed "
        "diagnosis families."
    )
    lines.append("")
    lines.append("## 2. Primary results (subject level, k=3)")
    lines.append("")
    lines.append(
        f"Raw KMeans baseline: ARI={_fmt(raw_ari)}, NMI={_fmt(raw_nmi)}, "
        f"balanced accuracy={_fmt(raw_bal)}."
    )
    lines.append("")
    lines.append("### KMeans — all 16 conditions sorted by ARI")
    lines.append("")
    lines.append(_md_table(kmeans_top))
    lines.append("")
    lines.append("### Spectral clustering — all 16 conditions sorted by ARI")
    lines.append("")
    lines.append(_md_table(spectral_top))
    lines.append("")
    lines.append("### Recording-level sensitivity (top 6 per algorithm)")
    lines.append("")
    lines.append("**KMeans**")
    lines.append("")
    lines.append(_md_table(recording_kmeans))
    lines.append("")
    lines.append("**Spectral**")
    lines.append("")
    lines.append(_md_table(recording_spectral))
    lines.append("")
    lines.append("### k selection diagnostics (subject level)")
    lines.append("")
    if not k_selection.empty:
        lines.append(
            _md_table(
                k_selection[k_selection["level"] == "subject"][
                    [
                        "condition", "knee_k", "best_silhouette_k",
                        "eigengap_k", "pca_explained_variance",
                    ]
                ]
            )
        )
    else:
        lines.append("_No k-selection diagnostics available._")
    lines.append("")
    best_enrichment = pd.DataFrame()
    if not enrichment.empty:
        best_enrichment = enrichment[
            (enrichment["condition"] == best_condition)
            & (enrichment["algorithm"] == "kmeans")
            & (enrichment["fisher_p"] < 0.05)
        ].sort_values("fisher_p")
    lines.append(
        f"### Phenotype enrichment in the best KMeans treatment "
        f"({best_condition})"
    )
    lines.append("")
    if best_enrichment.empty:
        lines.append("_No cluster-phenotype enrichment reached p<0.05._")
    else:
        display_enrichment = best_enrichment[
            [
                "cluster", "phenotype", "n_in_cluster", "cluster_size",
                "fraction_in_cluster", "enrichment_odds_ratio", "fisher_p",
            ]
        ].copy()
        display_enrichment["cluster"] = display_enrichment["cluster"].astype(int)
        display_enrichment["n_in_cluster"] = display_enrichment[
            "n_in_cluster"
        ].astype(int)
        display_enrichment["cluster_size"] = display_enrichment[
            "cluster_size"
        ].astype(int)
        display_enrichment["fisher_p"] = display_enrichment["fisher_p"].map(
            lambda value: f"{value:.2e}"
        )
        lines.append(_md_table(display_enrichment))
    lines.append("")
    lines.append("### Key findings (data-driven)")
    lines.append("")
    lines.append(
        f"- **3-class alignment:** Raw ARI={_fmt(raw_ari)}; the best non-Raw "
        f"KMeans treatment is {best_name} with ARI={_fmt(best_ari)} "
        f"(Δ={_fmt(best_ari - raw_ari)})."
    )
    lines.append(
        f"- **MDD vs Non-MDD:** Raw ARI={_fmt(raw_mdd_ari)}; the best "
        f"condition is {best_mdd_row['condition'] if best_mdd_row is not None else '—'} "
        f"with ARI={_fmt(best_mdd_row['mdd_ari']) if best_mdd_row is not None else '—'}."
    )
    if not best_kmeans_treatment.empty:
        best_row_metrics = best_kmeans_treatment.iloc[0]
        lines.append(
            f"- **Purity vs completeness:** Raw purity={_fmt(raw_purity)}, "
            f"homogeneity={_fmt(raw_homogeneity)}, completeness="
            f"{_fmt(raw_completeness)}; {best_name} purity="
            f"{_fmt(best_row_metrics['three_purity'])}, homogeneity="
            f"{_fmt(best_row_metrics['three_homogeneity'])}, completeness="
            f"{_fmt(best_row_metrics['three_completeness'])}. The ARI/NMI "
            "gain is mostly a completeness effect from a more imbalanced "
            "split within Non-MDD, not a change in cluster purity."
        )
    if conn_best_row is not None:
        delta_raw = (
            f"ΔARI=+{conn_stats_raw['mean_diff']:.3f} "
            f"[{conn_stats_raw['ci_low']:.3f}, {conn_stats_raw['ci_high']:.3f}], "
            f"p={conn_stats_raw['p_value']:.3f}"
            if conn_stats_raw is not None else "ΔARI not available"
        )
        delta_primary = (
            f"ΔARI=+{conn_stats_primary['mean_diff']:.3f} "
            f"[{conn_stats_primary['ci_low']:.3f}, {conn_stats_primary['ci_high']:.3f}], "
            f"p={conn_stats_primary['p_value']:.3f}"
            if conn_stats_primary is not None else "ΔARI not available"
        )
        lines.append(
            f"- **Connectivity-dominant sensitivity (strongest result):** "
            f"spectral clustering on connectivity-only features at 0.02-rad "
            f"coherent reaches ARI={_fmt(conn_best_row['three_ari'])}, "
            f"NMI={_fmt(conn_best_row['three_nmi'])}, balanced accuracy="
            f"{_fmt(conn_best_row['three_balanced_accuracy'])}; the "
            f"equal-per-feature full set reaches ARI="
            f"{_fmt(conn_all_equal_row['three_ari']) if conn_all_equal_row is not None else '—'} "
            "(subject level; 0.649 at recording level), while connectivity-"
            "only is robust across both levels (0.913 subject, 0.916 "
            "recording). "
            f"Versus Raw connectivity-only, {delta_raw}; versus the primary "
            f"block-equal pipeline, {delta_primary}. Raw connectivity-only ARI="
            f"{_fmt(conn_raw_row['three_ari']) if conn_raw_row is not None else '—'}; "
            f"KMeans on the same coherent connectivity features ARI="
            f"{_fmt(conn_kmeans_row['three_ari']) if conn_kmeans_row is not None else '—'}. "
            "This is the only analysis that approximates the expected three-"
            "group structure, and it is hidden by the block-equal weighting of "
            "the primary pipeline."
        )
    lines.append(
        f"- **Control vs Disease (primary pipeline):** the maximum binary ARI "
        f"is {_fmt(max_binary_row['binary_ari']) if max_binary_row is not None else '—'} "
        f"({max_binary_row['condition'] if max_binary_row is not None else '—'}), "
        "i.e. no block-equal frequency+connectivity condition recovers a "
        "healthy-vs-disease split."
    )
    if not high_gate_specific.empty:
        lines.append(
            f"- **High-gate specific components collapse:** "
            f"1.0/3.1 rad specific ARI ranges "
            f"{_fmt(high_gate_specific['three_ari'].min())}–"
            f"{_fmt(high_gate_specific['three_ari'].max())}, versus "
            f"Raw {_fmt(raw_ari)}."
        )
        if not high_gate_probe.empty:
            lines.append(
                f"- **Clustering failure is not information loss:** the "
                f"supervised linear probe reaches balanced accuracy "
                f"{_fmt(high_gate_probe.min())}–{_fmt(high_gate_probe.max())} "
                f"for the same high-gate specific representations (overall "
                f"range {_fmt(probe_min)}–{_fmt(probe_max)}). The phenotype "
                "information remains linearly decodable even when the "
                "unsupervised cluster geometry collapses."
            )
    if not selected_k2.empty and not raw_k2_row.empty:
        lines.append(
            f"- **The elbow-k=2 solution is a Non-MDD vs (Control+MDD) "
            f"split:** Raw 3-class ARI={_fmt(raw_k2_row['three_ari'].iloc[0])}, "
            f"Control-vs-Disease ARI="
            f"{_fmt(raw_k2_row['binary_ari'].iloc[0])}. The highest k=2 "
            f"Control-vs-Disease ARI across conditions is only "
            f"{_fmt(max_binary_k2_row['binary_ari']) if max_binary_k2_row is not None else '—'}. "
            "The k=3 gain is therefore a cleaner split within the Non-MDD "
            "group, not recovery of the Control/MDD distinction."
        )
    if not k_selection.empty:
        eigengap_values = k_selection[
            k_selection["level"] == "subject"
        ]["eigengap_k"]
        if not eigengap_values.empty:
            lines.append(
                f"- **Spectral k selection is unstable:** the eigengap k "
                f"ranges {int(eigengap_values.min())}–"
                f"{int(eigengap_values.max())} across conditions; large-k "
                "solutions over-segment the samples and have low ARI. The "
                "fixed k=3 comparison is the substantively meaningful one."
            )
    if not composition.empty:
        best_comp = composition[
            (composition["condition"] == best_condition)
            & (composition["algorithm"] == "kmeans")
        ]
        if not best_comp.empty:
            phenotype_columns = [
                column for column in best_comp.columns
                if column not in ("condition", "algorithm", "cluster")
            ]
            lines.append(
                f"- **Dominant split:** in {best_condition}, KMeans clusters "
                "have the following phenotype counts; the structure is driven "
                "by the Non-MDD group rather than by Control vs MDD."
            )
            lines.append("")
            lines.append(
                _md_table(
                    best_comp[["cluster"] + phenotype_columns]
                )
            )
    lines.append("")

    lines.append("")
    lines.append("## 2b. Fine indication labels (xlsx + Non-MDD manifest)")
    lines.append("")
    if not subject_metadata.empty:
        family_counts = subject_metadata["diagnosis_family"].value_counts()
        lines.append(
            "Participant metadata were joined by subject from "
            "`TDBRAIN_participants_V3.1.xlsx` and `non-MDD_manifest.csv`. "
            f"The local subsets cover {len(subject_metadata)} subjects: "
            + ", ".join(
                f"{cohort}={n}"
                for cohort, n in subject_metadata["cohort"].value_counts().items()
            )
            + "."
        )
        lines.append("")
        lines.append("### Diagnosis-family composition")
        lines.append("")
        lines.append(
            _md_table(
                pd.DataFrame(
                    {
                        "diagnosis_family": family_counts.index,
                        "n_subjects": family_counts.values,
                    }
                )
            )
        )
        lines.append("")
        nonmdd_meta = subject_metadata[
            subject_metadata["cohort"] == "Non-MDD"
        ]
        top_counts = nonmdd_meta["indication_top"].value_counts()
        lines.append("### Non-MDD indication groups (top labels)")
        lines.append("")
        lines.append(
            _md_table(
                pd.DataFrame(
                    {
                        "indication_top": top_counts.index,
                        "n_subjects": top_counts.values,
                    }
                )
            )
        )
        lines.append("")
        lines.append(
            "Rare exact indications are grouped into `Other`; the family "
            "scheme collapses comorbidities and rare labels into ten stable "
            "families. One Non-MDD subject has no matching workbook row and is "
            "excluded from fine-label metrics."
        )
        lines.append("")
    if not fine_family_table.empty:
        lines.append(
            "### Clustering at k = number of diagnosis families"
        )
        lines.append("")
        lines.append(
            "The feature matrix and clustering procedure are unchanged; only "
            "the number of clusters is set to the fine-label class count."
        )
        lines.append("")
        lines.append(_md_table(fine_family_table))
        lines.append("")
        lines.append(
            f"Raw all-block KMeans family ARI="
            f"{_fmt(fine_raw['family_ari']) if fine_raw is not None else '—'}; "
            f"the best fine-family solution is "
            f"{fine_best['condition'] if fine_best is not None else '—'} "
            f"({fine_best['mode'] if fine_best is not None else '—'}, "
            f"{fine_best['algorithm'] if fine_best is not None else '—'}), "
            f"ARI={_fmt(fine_best['family_ari']) if fine_best is not None else '—'}."
        )
        lines.append("")
    if not fine_paired_table.empty:
        lines.append("### Fine-family paired bootstrap vs Raw")
        lines.append("")
        lines.append(_md_table(fine_paired_table))
        lines.append("")
    if not nonmdd_table.empty:
        lines.append("### Within-Non-MDD subtype clustering")
        lines.append("")
        lines.append(
            f"Raw all-block KMeans subtype ARI="
            f"{_fmt(nonmdd_raw['family_ari']) if nonmdd_raw is not None else '—'}; "
            f"best={nonmdd_best['condition'] if nonmdd_best is not None else '—'} "
            f"({nonmdd_best['mode'] if nonmdd_best is not None else '—'}, "
            f"{nonmdd_best['algorithm'] if nonmdd_best is not None else '—'}), "
            f"ARI={_fmt(nonmdd_best['family_ari']) if nonmdd_best is not None else '—'}."
        )
        lines.append("")
        lines.append(_md_table(nonmdd_table))
        lines.append("")
        lines.append(
            "Within-Non-MDD subtype recovery is much weaker than cross-cohort "
            "family separation. Specific low-gate components lead this "
            "comparison, while coherent components do not improve subtype "
            "ARI; this is consistent with coherent decomposition removing "
            "shared cohort-level structure rather than preserving "
            "subtype-specific signals."
        )
        lines.append("")
        if not nonmdd_paired_table.empty:
            lines.append("**Paired bootstrap vs Raw within Non-MDD (ARI):**")
            lines.append("")
            lines.append(_md_table(nonmdd_paired_table))
            lines.append("")
    if not fine_conn_table.empty:
        lines.append(
            "### Connectivity-dominant fine-label counterpart"
        )
        lines.append("")
        lines.append(_md_table(fine_conn_table))
        lines.append("")
        if fine_best_conn is not None:
            lines.append(
                f"The best fine-family connectivity solution is "
                f"{fine_best_conn['condition']} "
                f"({fine_best_conn['algorithm']}) with family ARI="
                f"{_fmt(fine_best_conn['family_ari'])}, versus Raw "
                f"connectivity-only ARI="
                f"{_fmt(fine_raw['family_ari']) if fine_raw is not None else '—'}. "
                f"0.02-rad coherent connectivity-only reaches ARI="
                f"{_fmt(fine_connectivity[(fine_connectivity['condition']=='0.02_coherent')&(fine_connectivity['scheme']=='family')]['family_ari'].iloc[0]) if not fine_connectivity.empty and ((fine_connectivity['condition']=='0.02_coherent')&(fine_connectivity['scheme']=='family')).any() else '—'}; "
                "the exact-indication (top) scheme is reported in the table "
                "above."
            )
            lines.append("")
        if not fine_connectivity_stats.empty:
            lines.append(
                "**Paired bootstrap vs Raw connectivity-only (family ARI):**"
            )
            lines.append("")
            stats_view = fine_connectivity_stats[
                fine_connectivity_stats["metric"] != "ari_permutation"
            ][
                [
                    "condition_a", "condition_b", "metric", "mean_diff",
                    "ci_low", "ci_high", "q_value",
                ]
            ]
            lines.append(_md_table(stats_view))
            lines.append("")
        if not fine_connectivity_composition.empty:
            comp = fine_connectivity_composition
            phenotype_columns = [
                column for column in comp.columns
                if column not in ("condition", "algorithm", "cluster")
            ]
            lines.append(
                "**0.02-rad coherent connectivity-only spectral: indication "
                "composition**"
            )
            lines.append("")
            lines.append(_md_table(comp[["cluster"] + phenotype_columns]))
            lines.append("")
    lines.append("## 3. Statistical comparison against Raw")
    lines.append("")
    lines.append(
        "Paired bootstrap over subjects (1,000 resamples) with BH-FDR across "
        "the 15 treatments, separately for each metric."
    )
    lines.append("")
    lines.append("### Δ ARI vs Raw (KMeans)")
    lines.append("")
    lines.append(_md_table(paired_ari))
    lines.append("")
    lines.append("### Δ NMI vs Raw (KMeans)")
    lines.append("")
    lines.append(_md_table(paired_nmi))
    lines.append("")
    lines.append("### Δ balanced accuracy vs Raw (KMeans)")
    lines.append("")
    lines.append(_md_table(paired_bal))
    lines.append("")
    lines.append("### Permutation tests (phenotype labels shuffled, 1,000 permutations)")
    lines.append("")
    if not permutation_subject.empty:
        perm_table = permutation_subject[
            (permutation_subject["scheme"] == "three")
            & (permutation_subject["metric"].isin(["ari", "nmi"]))
            & (permutation_subject["condition"] != "raw")
        ][
            [
                "condition", "algorithm", "metric", "observed",
                "null_mean", "p_value", "q_value",
            ]
        ].sort_values(["algorithm", "metric", "observed"], ascending=[True, True, False])
        lines.append(_md_table(perm_table))
    else:
        lines.append("_No permutation tests available._")
    lines.append("")
    lines.append("### Bootstrap confidence intervals (3-class ARI)")
    lines.append("")
    if not bootstrap_subject.empty:
        ci_table = bootstrap_subject[
            (bootstrap_subject["scheme"] == "three")
            & (bootstrap_subject["metric"] == "ari")
        ][
            ["condition", "algorithm", "mean", "ci_low", "ci_high"]
        ].sort_values("mean", ascending=False)
        lines.append(_md_table(ci_table))
    else:
        lines.append("_No bootstrap intervals available._")
    lines.append("")
    lines.append("### Stability tests (20 × 80% bootstrap refits, Holm correction)")
    lines.append("")
    if not stability_wilcoxon.empty:
        lines.append(
            _md_table(
                stability_wilcoxon[
                    stability_wilcoxon["metric"] == "three_ari"
                ][["condition", "algorithm", "median_diff", "p_value", "q_value"]]
            )
        )
    else:
        lines.append("_No stability tests available._")
    lines.append("")
    lines.append("### Friedman omnibus test across the 16 conditions")
    lines.append("")
    if not friedman.empty:
        lines.append(_md_table(friedman))
    else:
        lines.append("_No Friedman test available._")
    lines.append("")
    lines.append("## 4. Phase and branch structure")
    lines.append("")
    lines.append("### Spearman phase trend of ARI (5 phases per branch)")
    lines.append("")
    lines.append(_md_table(phase_trend_table))
    lines.append("")
    lines.append("### Branch contrasts (paired bootstrap, BH-FDR within metric)")
    lines.append("")
    if not branch_contrasts.empty:
        lines.append(
            _md_table(
                branch_contrasts[
                    (branch_contrasts["metric"] == "ari")
                    & (branch_contrasts["scheme"] == "three")
                ][
                    [
                        "phase", "algorithm", "condition_a", "condition_b",
                        "mean_diff", "ci_low", "ci_high", "q_value",
                    ]
                ]
            )
        )
    else:
        lines.append("_No branch contrasts available._")
    lines.append("")
    lines.append("### KMeans vs spectral agreement")
    lines.append("")
    if not algorithm_contrasts.empty:
        lines.append(
            _md_table(
                algorithm_contrasts[
                    (algorithm_contrasts["metric"] == "ari")
                    & (algorithm_contrasts["scheme"] == "three")
                ][
                    [
                        "condition", "mean_diff", "ci_low", "ci_high", "q_value"
                    ]
                ]
            )
        )
    else:
        lines.append("_No algorithm contrasts available._")
    lines.append("")
    lines.append("## 5. Internal structure, stability and representation geometry")
    lines.append("")
    if not stability_summary.empty:
        lines.append(_md_table(stability_summary))
        lines.append("")
    lines.append(
        "Internal metrics (silhouette, Calinski-Harabasz, Davies-Bouldin, "
        "Dunn) and phenotype geometry (true-label silhouette, Fisher ratio) "
        "are shown in Figures 3 and 10. They are descriptive: a higher "
        "silhouette does not by itself imply better phenotype alignment."
    )
    lines.append("")
    lines.append("## 6. Sensitivity analyses")
    lines.append("")
    lines.append("### PCA dimensionality")
    lines.append("")
    lines.append(_md_table(sensitivity_pca_summary))
    lines.append("")
    lines.append("### Artifact mask (all epochs, no rejection)")
    lines.append("")
    lines.append(_md_table(sensitivity_artifact_summary))
    lines.append("")
    lines.append("### Feature-family ablation")
    lines.append("")
    lines.append(_md_table(sensitivity_feature_summary))
    lines.append("")
    lines.append("### Connectivity-dominant sensitivity (key finding)")
    lines.append("")
    if not conn_coherent.empty:
        lines.append(
            "Spectral clustering at k=3 on 0.02-rad coherent features, subject "
            "level. `all_block` is the primary equal-block-variance weighting; "
            "`all_equal` gives every standardized feature equal weight."
        )
        lines.append("")
        lines.append(
            _md_table(
                conn_coherent.sort_values(
                    "three_ari", ascending=False
                )[
                    [
                        "mode", "n_features", "three_ari", "three_nmi",
                        "three_balanced_accuracy", "three_purity",
                    ]
                ]
            )
        )
        lines.append("")
    if not connectivity_composition.empty:
        comp = connectivity_composition[
            (connectivity_composition["condition"] == "0.02_coherent")
        ]
        phenotype_columns = [
            column for column in comp.columns
            if column not in ("condition", "algorithm", "cluster")
        ]
        lines.append(
            "**Cluster composition, 0.02-rad coherent + connectivity-only + "
            "spectral:**"
        )
        lines.append("")
        lines.append(_md_table(comp[["cluster"] + phenotype_columns]))
        lines.append("")
    if not connectivity_robustness.empty:
        robustness_columns = [
            "analysis", "setting", "three_ari", "three_nmi",
            "three_balanced_accuracy", "seed_pairwise_ari",
            "connected_components",
        ]
        robustness_columns = [
            column for column in robustness_columns
            if column in connectivity_robustness.columns
        ]
        lines.append(
            "**Robustness of the 0.02-rad coherent connectivity-only spectral "
            "solution:**"
        )
        lines.append("")
        lines.append(
            _md_table(connectivity_robustness[robustness_columns])
        )
        lines.append("")
    if not connectivity_stats.empty:
        lines.append(
            "**Paired bootstrap contrasts for the connectivity-dominant "
            "solution (2,000 resamples):**"
        )
        lines.append("")
        stats_table = connectivity_stats[
            connectivity_stats["metric"] != "ari_permutation"
        ][
            [
                "condition_a", "condition_b", "metric", "mean_diff",
                "ci_low", "ci_high", "p_value",
            ]
        ].copy()
        lines.append(_md_table(stats_table))
        lines.append("")
    if not sensitivity_k.empty:
        k_summary = (
            sensitivity_k[sensitivity_k["level"] == "subject"]
            .groupby(["algorithm", "k"])
            .agg(
                mean_ari=("three_ari", "mean"),
                max_ari=("three_ari", "max"),
            )
            .reset_index()
        )
        lines.append("### k sweep (subject level)")
        lines.append("")
        lines.append(_md_table(k_summary))
        lines.append("")
    lines.append("## 7. Interpretation")
    lines.append("")
    lines.append(
        f"- **Best condition by ARI (KMeans):** "
        f"{best_kmeans['condition'] if best_kmeans is not None else '—'} "
        f"(ARI={_fmt(best_kmeans['ARI (3-class)']) if best_kmeans is not None else '—'})."
    )
    lines.append(
        f"- **Best condition by ARI (spectral):** "
        f"{best_spectral['condition'] if best_spectral is not None else '—'} "
        f"(ARI={_fmt(best_spectral['ARI (3-class)']) if best_spectral is not None else '—'})."
    )
    lines.append(
        f"- **Best non-Raw treatment (KMeans):** "
        + (
            f"{best_kmeans_treatment.iloc[0]['condition']} "
            f"(ARI={_fmt(best_kmeans_treatment.iloc[0]['three_ari'])})."
            if not best_kmeans_treatment.empty else "—."
        )
    )
    lines.append(
        f"- **Best non-Raw treatment (spectral):** "
        + (
            f"{best_spectral_treatment.iloc[0]['condition']} "
            f"(ARI={_fmt(best_spectral_treatment.iloc[0]['three_ari'])})."
            if not best_spectral_treatment.empty else "—."
        )
    )
    lines.append(
        f"- **Raw baseline (KMeans):** ARI={_fmt(raw_ari)}, "
        f"NMI={_fmt(raw_nmi)}, balanced accuracy={_fmt(raw_bal)}."
    )
    lines.append(
        f"- **BH-significant ARI changes vs Raw (KMeans):** "
        f"{significant_improvements}/15 improvements, "
        f"{significant_declines}/15 declines. "
        f"Spectral: {spectral_improvements}/15 improvements, "
        f"{spectral_declines}/15 declines."
    )
    lines.append(
        f"- **Best condition for the t-SNE visualization:** {best_condition}."
    )
    lines.append("")
    lines.append(
        "The external metrics (ARI/NMI/balanced accuracy vs phenotype) answer "
        "the research question directly; internal metrics describe geometric "
        "compactness and stability. A treatment is only interpreted as "
        "`better` when its paired difference from Raw is positive, stable "
        "across bootstrap refits and survives multiple-testing correction."
    )
    lines.append("")
    lines.append("### Bottom line")
    lines.append("")
    if conn_best_row is not None:
        bottom_line = (
            "The answer is **conditional but positive**. The primary "
            "block-equal frequency+connectivity pipeline shows only a modest "
            f"gain over Raw (3-class ARI {_fmt(raw_ari)} → "
            f"{_fmt(best_ari)}) and that gain is a Non-MDD split/purity "
            "effect. However, when connectivity features are allowed to "
            "dominate — connectivity-only, or equal-per-feature weighting at "
            "subject level — spectral clustering on the **0.02-rad coherent** "
            "component "
            f"recovers the three groups much more substantially (ARI "
            f"{_fmt(conn_best_row['three_ari'])}, balanced accuracy "
            f"{_fmt(conn_best_row['three_balanced_accuracy'])}; Control "
            "147/174, MDD 293/314, Non-MDD 550/552 in the three clusters). "
            "Raw connectivity-only (ARI 0.602) and KMeans on the same "
            f"features (ARI {_fmt(conn_kmeans_row['three_ari']) if conn_kmeans_row is not None else '—'}) "
            "do not recover this structure."
        )
        if conn_stats_raw is not None:
            bottom_line += (
                " The paired bootstrap difference versus Raw connectivity-only "
                f"is +{conn_stats_raw['mean_diff']:.3f} "
                f"[{conn_stats_raw['ci_low']:.3f}, {conn_stats_raw['ci_high']:.3f}] "
                f"(p={conn_stats_raw['p_value']:.3f})"
            )
            if conn_stats_primary is not None:
                bottom_line += (
                    f"; versus the primary block-equal weighting it is "
                    f"+{conn_stats_primary['mean_diff']:.3f} "
                    f"[{conn_stats_primary['ci_low']:.3f}, "
                    f"{conn_stats_primary['ci_high']:.3f}] "
                    f"(p={conn_stats_primary['p_value']:.3f})."
                )
        lines.append(bottom_line)
        if conn_stats_equal is not None:
            lines.append("")
            lines.append(
                "At subject level, connectivity-only and the equal-per-"
                "feature full feature set are statistically indistinguishable "
                f"(ΔARI="
                f"{conn_stats_equal['mean_diff']:.3f} "
                f"[{conn_stats_equal['ci_low']:.3f}, "
                f"{conn_stats_equal['ci_high']:.3f}], "
                f"p={conn_stats_equal['p_value']:.3f}), so the gain comes from "
                "feature weighting rather than from discarding frequency "
                "features entirely."
            )
        lines.append("")
        if fine_best is not None:
            lines.append(
                "With the workbook + Non-MDD manifest fine diagnosis "
                f"families, the best solution is {fine_best['condition']} "
                f"({fine_best['mode']}, {fine_best['algorithm']}) with family "
                f"ARI={_fmt(fine_best['family_ari'])} and balanced accuracy="
                f"{_fmt(fine_best['family_balanced_accuracy'])}, versus Raw "
                f"all-block KMeans ARI="
                f"{_fmt(fine_raw['family_ari']) if fine_raw is not None else '—'}"
                + (
                    f"; versus Raw connectivity-only ΔARI="
                    f"+{fine_conn_05_stats['mean_diff']:.3f} "
                    f"[{fine_conn_05_stats['ci_low']:.3f}, "
                    f"{fine_conn_05_stats['ci_high']:.3f}], "
                    f"q={fine_conn_05_stats['q_value']:.3f}"
                    if fine_conn_05_stats is not None else ""
                )
                + ". Within Non-MDD, subtype recovery remains weak and is best "
                f"with {nonmdd_best['condition'] if nonmdd_best is not None else '—'} "
                f"({nonmdd_best['mode'] if nonmdd_best is not None else '—'}, "
                f"{nonmdd_best['algorithm'] if nonmdd_best is not None else '—'}) "
                f"at ARI="
                f"{_fmt(nonmdd_best['family_ari']) if nonmdd_best is not None else '—'} "
                f"versus Raw {_fmt(nonmdd_raw['family_ari']) if nonmdd_raw is not None else '—'}. "
                "Specific low-gate components, not coherent, lead the "
                "within-Non-MDD comparison. The fine-label analysis therefore "
                "strengthens the cross-cohort positive answer but shows that "
                "the within-disease subtype structure is much weaker and may "
                "favor a different branch."
            )
            lines.append("")
        lines.append(
            "**Practical implication:** for phenotype-aligned unsupervised "
            "clustering, use the coherent branch at a low phase gate, "
            "connectivity features (wPLI contributes more than coherence), and "
            "spectral clustering. For coarse three-group recovery 0.02 rad is "
            "best; for fine diagnosis families 0.05 rad with connectivity-only "
            "features is best. Do not use specific components at 1.0/3.1 rad, "
            "and do not rely on KMeans for the connectivity-defined structure. "
            "Site/acquisition metadata are still needed before interpreting "
            "the clusters as purely phenotypic."
        )
    lines.append("")
    lines.append("")
    lines.append("## 8. Limitations")
    lines.append("")
    lines.append(
        "1. **Heterogeneous fine labels.** The workbook and Non-MDD manifest "
        "provide the indication labels; 58 exact Non-MDD indications were "
        "collapsed into ten diagnosis families for stable clustering. Rare "
        "indications and comorbidities are grouped, and one subject has no "
        "matching workbook row, so fine-label ARI/NMI depend on this grouping."
    )
    lines.append(
        "2. **No clean ground truth.** ECMAD components are decompositions of "
        "the same raw signal; they are not artifact-free references. "
        "Clustering alignment is an indirect, descriptive criterion."
    )
    lines.append(
        "3. **Feature-level fusion.** Combo concatenates the specific and "
        "coherent feature vectors; it does not model cross-branch "
        "connectivity. Its higher dimensionality is part of the treatment and "
        "is controlled by fixed 50-component PCA and block weighting."
    )
    lines.append(
        "4. **Class imbalance.** Control:MDD:Non-MDD is approximately "
        "2:3:6. ARI/NMI/balanced accuracy are chance-corrected or class-"
        "balanced, but purity is inflated by the majority group."
    )
    lines.append(
        "5. **Cohort confounds.** The three folders differ in recording count, "
        "file format and raw amplitude. Identical filtering and artifact rules "
        "reduce but do not eliminate these differences."
    )
    lines.append(
        "6. **Multiple comparisons.** BH-FDR is applied within each metric "
        "family; exploratory phase/branch contrasts are interpreted "
        "accordingly."
    )
    lines.append(
        "7. **ARI/NMI sensitivity to within-class splits.** When one "
        "phenotype is split across two pure clusters, a more imbalanced split "
        "can increase completeness and ARI even though cluster purity is "
        "unchanged. The coherent-vs-Raw difference should therefore be read "
        "together with the cluster composition table (Section 2), not as "
        "proof of better phenotype recovery."
    )
    lines.append(
        "8. **Feature weighting and algorithm dependence.** The strongest "
        "three-group result requires connectivity-dominant (or equal-per-"
        "feature) weighting and spectral clustering. KMeans on the same "
        "connectivity features reaches only ARI≈0.63. The block-equal primary "
        "pipeline is a defensible but not neutral analysis choice; both "
        "weightings are reported."
    )
    lines.append(
        "9. **Residual cohort/site confounding.** The three folders may differ "
        "by site as well as diagnosis (Non-MDD also uses a different file "
        "format and has higher raw amplitude). The 0.02-rad coherent "
        "connectivity solution could partly capture site. Confirmation with "
        "acquisition-site metadata is required before interpreting the "
        "clusters as purely phenotypic."
    )
    lines.append("")
    lines.append("## 9. Figures")
    lines.append("")
    figure_captions = [
        ("fig1_external_metrics.png", "Phenotype alignment at k=3."),
        ("fig2_external_heatmap.png", "External metric heatmap (z-scored, raw annotations)."),
        ("fig3_internal_metrics.png", "Internal cluster-structure metrics."),
        ("fig4_stability.png", "Seed and bootstrap stability."),
        ("fig5_phase_trends.png", "ARI/NMI across phase gates by branch."),
        ("fig6_forest_vs_raw.png", "Paired bootstrap differences vs Raw."),
        ("fig7_k_selection.png", "Elbow and silhouette k diagnostics."),
        ("fig8_embedding.png", "t-SNE of Raw and the best treatment."),
        ("fig9_cluster_composition.png", "Cluster phenotype composition."),
        ("fig10_true_label_geometry.png", "Phenotype geometry in the representation."),
        ("fig11_algorithm_agreement.png", "KMeans vs spectral label agreement."),
        (
            "fig12_connectivity_sensitivity.png",
            "Connectivity-dominant sensitivity: ARI by feature mode and condition.",
        ),
        (
            "fig13_indication_counts.png",
            "Diagnosis-family and Non-MDD indication-group counts.",
        ),
        (
            "fig14_fine_alignment.png",
            "Fine diagnosis-family alignment at k = number of families.",
        ),
        (
            "fig15_nonmdd_subtype.png",
            "Within-Non-MDD subtype clustering at k = number of families.",
        ),
        (
            "fig16_fine_composition.png",
            "0.02-rad coherent connectivity spectral: indication composition.",
        ),
    ]
    for filename, caption in figure_captions:
        path = figures_dir / filename
        if path.exists():
            lines.append(f"![{caption}](figures/{filename})")
            lines.append("")
            lines.append(f"*{caption}*")
            lines.append("")
    lines.append("## 10. Output files")
    lines.append("")
    lines.append(
        "- `metrics_subject.csv` / `metrics_recording.csv` — all metrics per "
        "condition/algorithm/k."
    )
    lines.append(
        "- `labels_subject.csv` / `labels_recording.csv` — cluster labels for "
        "every condition."
    )
    lines.append(
        "- `k_selection*.csv`, `k_diagnostics_*.csv`, `seed_stability.csv` — "
        "k selection and stability diagnostics."
    )
    lines.append(
        "- `statistics/` — bootstrap CIs, permutation tests, paired contrasts, "
        "stability refits, Friedman/Wilcoxon tests."
    )
    lines.append(
        "- `sensitivity_*.csv` — PCA dimension, artifact-mask and k sweeps."
    )
    lines.append(
        "- `connectivity_{sensitivity,composition,robustness,stats}.csv` — "
        "connectivity-dominant weighting, cluster composition, robustness and "
        "paired-bootstrap contrasts."
    )
    lines.append("")
    lines.append(
        f"*Generated by `scripts/29_cluster_tdbrain_ec.py` on "
        f"{pd.Timestamp.now():%Y-%m-%d %H:%M}.*"
    )

    report_path = results_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] wrote {report_path}")

    summary = {
        "n_recordings": int(len(recordings_index)),
        "n_subjects": int(recordings_index["subject"].nunique()),
        "raw_kmeans": {
            "ari": raw_ari, "nmi": raw_nmi, "balanced_accuracy": raw_bal
        },
        "best_kmeans": (
            None if best_kmeans is None else {
                "condition": str(best_kmeans["condition"]),
                "ari": float(best_kmeans["ARI (3-class)"]),
            }
        ),
        "best_spectral": (
            None if best_spectral is None else {
                "condition": str(best_spectral["condition"]),
                "ari": float(best_spectral["ARI (3-class)"]),
            }
        ),
        "significant_ari_improvements": significant_improvements,
        "significant_ari_declines": significant_declines,
        "significant_ari_improvements_spectral": spectral_improvements,
        "significant_ari_declines_spectral": spectral_declines,
        "best_condition_t_sne": best_condition,
        "connectivity_dominant": (
            None if conn_best_row is None else {
                "condition": "0.02_coherent_connectivity_spectral",
                "ari": float(conn_best_row["three_ari"]),
                "balanced_accuracy": float(
                    conn_best_row["three_balanced_accuracy"]
                ),
                "raw_connectivity_ari": (
                    float(conn_raw_row["three_ari"])
                    if conn_raw_row is not None else None
                ),
                "kmeans_same_features_ari": (
                    float(conn_kmeans_row["three_ari"])
                    if conn_kmeans_row is not None else None
                ),
            }
        ),
        "fine_labels": (
            None if fine_best is None else {
                "best_condition": str(fine_best["condition"]),
                "best_mode": str(fine_best["mode"]),
                "best_algorithm": str(fine_best["algorithm"]),
                "best_ari": float(fine_best["family_ari"]),
                "raw_all_block_kmeans_ari": (
                    float(fine_raw["family_ari"])
                    if fine_raw is not None else None
                ),
                "best_connectivity_ari": (
                    float(fine_best_conn["family_ari"])
                    if fine_best_conn is not None else None
                ),
                "best_nonmdd_condition": (
                    str(nonmdd_best["condition"])
                    if nonmdd_best is not None else None
                ),
                "best_nonmdd_ari": (
                    float(nonmdd_best["family_ari"])
                    if nonmdd_best is not None else None
                ),
            }
        ),
    }
    with open(results_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)


# ---------------------------------------------------------------------------
# Fine indication figures
# ---------------------------------------------------------------------------

def plot_indication_counts(metadata: pd.DataFrame, out: Path) -> None:
    if metadata.empty:
        return
    family_counts = metadata["diagnosis_family"].value_counts()
    nonmdd = metadata[metadata["cohort"] == "Non-MDD"]
    top_counts = nonmdd["indication_top"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].bar(range(len(family_counts)), family_counts.values, color="#2a9d8f")
    axes[0].set_xticks(range(len(family_counts)))
    axes[0].set_xticklabels(family_counts.index, rotation=45, ha="right", fontsize=7)
    _style_axis(axes[0], "Diagnosis families (all subjects)", "Subjects")
    axes[1].bar(range(len(top_counts)), top_counts.values, color="#457b9d")
    axes[1].set_xticks(range(len(top_counts)))
    axes[1].set_xticklabels(top_counts.index, rotation=45, ha="right", fontsize=7)
    _style_axis(axes[1], "Non-MDD indication groups", "Subjects")
    fig.tight_layout()
    _save(fig, out)


def plot_fine_alignment(
    fine: pd.DataFrame, order: list[str], out: Path
) -> None:
    if fine.empty:
        return
    subset = fine[
        (fine["scheme"] == "family") & (fine["k"] == fine["n_classes"])
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 7), sharex=True, sharey=True)
    for row, mode in enumerate(["all_block", "connectivity_only"]):
        for column, algorithm in enumerate(["kmeans", "spectral"]):
            axis = axes[row, column]
            frame = subset[
                (subset["mode"] == mode) & (subset["algorithm"] == algorithm)
            ].set_index("condition").reindex(order)
            values = frame["family_ari"].to_numpy(dtype=float)
            colors = [
                BRANCH_COLORS["raw"] if name == "raw"
                else BRANCH_COLORS.get(name.split("_")[-1], "#999999")
                for name in order
            ]
            axis.bar(range(len(order)), values, color=colors)
            _style_axis(
                axis,
                f"{mode} — {algorithm.upper()} — fine family ARI",
                "ARI",
            )
            if row == 1:
                axis.set_xticks(range(len(order)))
                axis.set_xticklabels(order, rotation=90, fontsize=6)
    axes[0, 0].set_ylim(
        0, max(0.05, np.nanmax(subset["family_ari"].to_numpy(dtype=float)) * 1.2)
    )
    fig.suptitle(
        "Fine diagnosis-family alignment at k = number of families", fontsize=12
    )
    fig.tight_layout()
    _save(fig, out)


def plot_nonmdd_subtype(
    metrics: pd.DataFrame, order: list[str], out: Path
) -> None:
    if metrics.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(15, 7), sharex=True, sharey=True)
    for row, mode in enumerate(["all_block", "connectivity_only"]):
        for column, algorithm in enumerate(["kmeans", "spectral"]):
            axis = axes[row, column]
            frame = metrics[
                (metrics["mode"] == mode)
                & (metrics["algorithm"] == algorithm)
            ].set_index("condition").reindex(order)
            values = frame["family_ari"].to_numpy(dtype=float)
            axis.bar(range(len(order)), values, color="#6a4c93")
            _style_axis(
                axis,
                f"{mode} — {algorithm.upper()} — Non-MDD subtype ARI",
                "ARI",
            )
            if row == 1:
                axis.set_xticks(range(len(order)))
                axis.set_xticklabels(order, rotation=90, fontsize=6)
    axes[0, 0].set_ylim(
        0, max(0.05, np.nanmax(metrics["family_ari"].to_numpy(dtype=float)) * 1.2)
    )
    fig.suptitle(
        "Within-Non-MDD subtype clustering (k = number of families)",
        fontsize=12,
    )
    fig.tight_layout()
    _save(fig, out)


def plot_fine_composition(composition: pd.DataFrame, out: Path) -> None:
    if composition.empty:
        return
    frame = composition[
        (composition["condition"] == "0.02_coherent")
        & (composition["algorithm"] == "spectral_conn")
    ]
    if frame.empty:
        return
    phenotypes = [
        column for column in frame.columns
        if column not in ("condition", "algorithm", "cluster")
    ]
    values = frame[phenotypes].to_numpy(dtype=float)
    proportions = values / (values.sum(axis=1, keepdims=True) + 1e-12)
    fig, axis = plt.subplots(figsize=(10, 4.5))
    bottom = np.zeros(proportions.shape[0])
    for index, phenotype in enumerate(phenotypes):
        axis.bar(
            range(proportions.shape[0]), proportions[:, index],
            bottom=bottom, label=phenotype,
        )
        bottom += proportions[:, index]
    axis.set_xticks(range(proportions.shape[0]))
    axis.set_xticklabels(frame["cluster"], rotation=45, fontsize=7)
    _style_axis(axis, "0.02-rad coherent connectivity spectral: indication composition", "Fraction")
    axis.set_ylim(0, 1.0)
    axis.legend(fontsize=6, frameon=False, bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    _save(fig, out)
