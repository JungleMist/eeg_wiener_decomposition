#!/usr/bin/env python3
"""Figures and Markdown report for the ds004584 ECMAD classifier experiment.

Runs ``analyze_ds004584_ecmad_classifier.run_analysis`` (no model is
retrained), draws the figures and writes ``report.md``.  The ``power`` and
``connectivity`` lines are reported side by side with a separate fusion
table. Optional sensitivity sections are added when the XGBoost
library-default predictions or the other channel layout are available.

Usage
-----
    conda run -n eeg_pipeline python scripts/build_ds004584_ecmad_report.py \
        [--output results/ds004584_ecmad_classifier_mdd18]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAMILIES = ("power", "connectivity")
BASELINES = ("raw", "ica", "mwf", "xdawn")
METHODS = (*BASELINES, "ecmad")
METHOD_LABELS = {"raw": "Raw", "ica": "常规 ICA", "mwf": "常规 MWF",
                 "xdawn": "xDAWN（同 ECMAD 分组）",
                 "ecmad": "ECMAD（自动选择）"}
FAMILY_TITLES = {"power": "power 线（每导联相对功率与对数功率）",
                 "connectivity": "connectivity 线（同源电极对的相干与 PLV）"}
PHASE_TAGS = ("0.02", "0.05", "0.1", "0.3", "0.5", "1.0", "pi")
PHASE_VALUES = (0.02, 0.05, 0.1, 0.3, 0.5, 1.0, float(np.pi))
PHASE_LABEL = {"pi": "π"}
BRANCHES = ("specific", "coherent")
LAYOUT_NAMES = {"auto": "60 导公共导联 + 自动区域分组",
                "std18": "MDD 四组方案（19 导联减 Pz，共 18 导）"}
LAYOUT_ROLES = {"auto": "布局敏感性分析", "std18": "主分析"}
LAYOUT_LABELS = {name: f"{LAYOUT_NAMES[name]}（{LAYOUT_ROLES[name]}）"
                 for name in LAYOUT_NAMES}
COLORS = {"raw": "#6b7280", "ica": "#2563eb", "mwf": "#059669",
          "xdawn": "#d97706", "ecmad": "#dc2626"}


def analysis_module():
    spec = importlib.util.spec_from_file_location(
        "_ds004584_analysis", ROOT / "scripts" / "analyze_ds004584_ecmad_classifier.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def fmt(value, digits: int = 4) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{value:.{digits}f}" if np.isfinite(value) else "NA"


def pfmt(value) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(value):
        return "NA"
    return "<0.0001" if value < 1e-4 else f"{value:.4f}"


def ci_text(low, high, digits: int = 4) -> str:
    return f"{fmt(low, digits)}–{fmt(high, digits)}"


def signed(value, digits: int = 4) -> str:
    text = fmt(value, digits)
    return text if text in ("NA", "-") or text.startswith("-") else f"+{text}"


def md_table(headers, rows) -> str:
    lines = ["| " + " | ".join(str(h) for h in headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def phase_label(tag: str) -> str:
    return PHASE_LABEL.get(tag, tag)


def candidate_label(candidate: str) -> str:
    if candidate.startswith("ecmad"):
        _, tag, branch = candidate.split("_", 2)
        return f"{phase_label(tag)} rad / {branch}"
    return candidate


def protected_band_text(band) -> str:
    """Configured protected band as ``低–高 Hz``, or ``无`` when disabled."""
    if band is None:
        return "无"
    low, high = band
    return f"{low:g}–{high:g} Hz"


def filter_magnitude_text(threshold) -> str:
    """Configured filter-magnitude cap, or ``无`` when disabled."""
    return "无" if threshold is None else f"{threshold:g}"


def guards_text(config: dict) -> str:
    """The settings of a run that restrain over-assignment to the coherent branch."""
    guards = ["相位门"]
    band = config["wiener_ecmad"]["protected_band_hz"]
    if band is not None:
        guards.append(f"保护带（{protected_band_text(band)}）")
    if config["wiener_ecmad"]["filter_magnitude_threshold"] is not None:
        guards.append("相干/幅值门限")
    if len(guards) == 1:
        return f"只有{guards[0]}"
    return "、".join(guards[:-1]) + "与" + guards[-1]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    return plt


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_roc(plt, results, path):
    from sklearn.metrics import roc_auc_score, roc_curve

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
    for axis, family in zip(axes, FAMILIES):
        result = results[family]
        for method in METHODS:
            probability = result["probabilities"][method]
            fpr, tpr, _ = roc_curve(result["labels"], probability)
            axis.plot(fpr, tpr, color=COLORS[method], lw=1.8,
                      label=f"{method} (AUC {roc_auc_score(result['labels'], probability):.3f})")
        axis.plot([0, 1], [0, 1], color="#9ca3af", lw=0.8, ls="--")
        axis.set_xlabel("False positive rate (Control predicted as PD)")
        axis.set_ylabel("True positive rate (PD predicted as PD)")
        axis.set_title(f"{family} line: locked test set (n={len(result['labels'])})")
        axis.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_auroc_summary(plt, results, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.3, wspace=0.22)
    positions = np.arange(len(METHODS))
    for axis, family in zip(axes, FAMILIES):
        result = results[family]
        test = result["test"].set_index("method").loc[list(METHODS)]
        confidence = result["confidence"]
        bounds = confidence[confidence.metric.eq("auroc")].set_index("method").loc[list(METHODS)]
        development = result["development"].set_index("candidate")
        dev_values = [development.loc[result["mapping"][method], "auroc"] for method in METHODS]
        colors = [COLORS[method] for method in METHODS]
        axis.bar(positions - 0.19, test.auroc, width=0.38, color=colors,
                 label="locked test (mean of 5 fold models)")
        axis.bar(positions + 0.19, dev_values, width=0.38, color=colors, alpha=0.4,
                 label="development out-of-fold")
        axis.errorbar(positions - 0.19, test.auroc,
                      yerr=np.vstack([test.auroc - bounds.ci95_low, bounds.ci95_high - test.auroc]),
                      fmt="none", ecolor="#111827", capsize=3, lw=1)
        for position, value in zip(positions + 0.19, dev_values):
            axis.text(position, value + 0.012, f"{value:.3f}", ha="center", fontsize=7)
        for position, value in zip(positions - 0.19, test.auroc):
            axis.text(position, value + 0.012, f"{value:.3f}", ha="center", fontsize=7)
        axis.axhline(0.5, color="#9ca3af", lw=0.8, ls="--")
        axis.set_xticks(positions, list(METHODS))
        axis.set_ylim(0.3, 1.06)
        axis.set_ylabel("AUROC")
        axis.set_title(f"{family} line")
        if axis is axes[0]:
            handles = [plt.Rectangle((0, 0), 1, 1, facecolor="#6b7280"),
                       plt.Rectangle((0, 0), 1, 1, facecolor="#6b7280", alpha=0.4)]
            fig.legend(handles, ["locked test, mean of 5 fold models (95% bootstrap CI)",
                                "development, out-of-fold"], frameon=False,
                       fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _candidate_matrix(table: dict, family: str, column: str):
    matrix = np.full((len(PHASE_TAGS), len(BRANCHES)), np.nan)
    for row in table.itertuples():
        if row.family == family and str(row.candidate).startswith("ecmad"):
            _, tag, branch = str(row.candidate).split("_", 2)
            matrix[PHASE_TAGS.index(tag), BRANCHES.index(branch)] = getattr(row, column)
    return matrix


def plot_candidates(plt, candidates, results, path):
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 8.2))
    for row_index, family in enumerate(FAMILIES):
        matrices = [_candidate_matrix(candidates, family, "oof_auroc"),
                    _candidate_matrix(candidates, family, "test_ensemble_auroc")]
        low = np.nanmin(matrices[0])
        high = max(np.nanmax(matrices), 0.85)
        for column_index, (matrix, title) in enumerate(zip(
                matrices, ("development OOF AUROC", "locked test AUROC (5-fold mean)"))):
            axis = axes[row_index, column_index]
            image = axis.imshow(matrix, cmap="viridis", aspect="auto", vmin=low, vmax=high)
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    axis.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center",
                              color="white", fontsize=8)
                    if f"ecmad_{PHASE_TAGS[i]}_{BRANCHES[j]}" == results[family]["selected"]:
                        axis.text(j + 0.38, i - 0.3, "★", ha="center", va="center",
                                  color="#fde68a", fontsize=12)
            axis.set_xticks(range(len(BRANCHES)), list(BRANCHES))
            axis.set_yticks(range(len(PHASE_TAGS)),
                            [phase_label(tag) for tag in PHASE_TAGS])
            axis.set_xlabel("branch")
            axis.set_ylabel("phase gate (rad)")
            axis.set_title(f"{family}: {title}", fontsize=9)
            fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_phase_curves(plt, results, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for axis, family in zip(axes, FAMILIES):
        development = results[family]["development"].set_index("candidate")
        for branch, color in (("specific", "#dc2626"), ("coherent", "#7c3aed")):
            values = [development.loc[f"ecmad_{tag}_{branch}", "auroc"] for tag in PHASE_TAGS]
            axis.plot(PHASE_VALUES, values, marker="o", color=color, label=f"ECMAD {branch}")
        for method in BASELINES:
            axis.axhline(development.loc[method, "auroc"], color=COLORS[method], lw=1.0,
                         ls="--", label=method)
        axis.set_xscale("log")
        axis.set_xticks(PHASE_VALUES, [phase_label(tag) for tag in PHASE_TAGS])
        axis.set_xticks([], minor=True)
        axis.set_xlabel("Phase gate (rad, log scale)")
        axis.set_ylabel("Development OOF AUROC")
        axis.set_title(f"{family} line: ECMAD candidates versus fixed baselines")
        axis.grid(alpha=0.3)
        axis.legend(frameon=False, fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_fold_auroc(plt, results, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
    for axis, family in zip(axes, FAMILIES):
        table = results[family]["fold_auc"]
        for method in METHODS:
            axis.plot(table.index, table[method].to_numpy(), marker="o",
                      color=COLORS[method], label=method)
        axis.axhline(0.5, color="#9ca3af", lw=0.8, ls="--")
        axis.set_xticks(table.index, [f"fold {int(fold)}" for fold in table.index])
        axis.set_ylabel("Locked test AUROC of one fold model")
        axis.set_title(f"{family} line: per-fold test AUROC")
        # Room below the curves so the legend never covers the chance line.
        values = table[list(METHODS)].to_numpy()
        axis.set_ylim(min(0.5, float(values.min())) - 0.085 * (float(values.max()) - 0.5),
                      float(values.max()) + 0.025 * (float(values.max()) - 0.5))
        axis.legend(frameon=False, fontsize=7, ncol=5, loc="lower center")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_calibration(plt, results, path):
    from sklearn.calibration import calibration_curve

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for axis, family in zip(axes, FAMILIES):
        result = results[family]
        for method in METHODS:
            observed, predicted = calibration_curve(
                result["dev_labels"], result["dev_probabilities"][method],
                n_bins=6, strategy="quantile")
            axis.plot(predicted, observed, marker="o", color=COLORS[method], label=method)
        axis.plot([0, 1], [0, 1], color="#9ca3af", lw=0.8, ls="--")
        axis.set_xlabel("Mean predicted probability (development OOF)")
        axis.set_ylabel("Observed PD fraction")
        axis.set_title(f"{family} line: reliability, development OOF")
        axis.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_qc(plt, status, path):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
    groups = ("Control", "PD")
    for index, group in enumerate(groups):
        values = status.loc[status.GROUP.eq(group), "n_windows"].to_numpy(dtype=float)
        axes[0].scatter(np.full(len(values), index) + np.random.default_rng(0).uniform(-.15, .15, len(values)),
                        values, s=12, alpha=0.6, color="#2563eb" if group == "PD" else "#6b7280")
        axes[0].hlines(np.median(values), index - .25, index + .25, color="black", lw=2)
    axes[0].set_xticks(range(len(groups)), groups)
    axes[0].set_ylabel("Kept 4-s windows per subject")
    axes[0].set_title("Artifact-free windows (Raw-derived mask)")
    names = [f"removed_frac_{tag}" for tag in PHASE_TAGS]
    values = status[names].to_numpy(dtype=float)
    means, errors = values.mean(axis=0), values.std(axis=0)
    axes[1].errorbar(PHASE_VALUES, means, yerr=errors, marker="o", capsize=3, color="#dc2626",
                     label="ECMAD coherent share")
    for name, label, color in (("removed_frac_mwf", "conventional MWF", "#059669"),
                               ("removed_frac_ica", "conventional ICA (removed)", "#2563eb")):
        column = status[name].to_numpy(dtype=float)
        axes[1].axhline(column.mean(), color=color, ls="--",
                        label=f"{label}: {column.mean():.2f} (sd {column.std():.2f})")
    axes[1].set_xscale("log")
    axes[1].set_xticks(PHASE_VALUES, [phase_label(tag) for tag in PHASE_TAGS])
    axes[1].set_xticks([], minor=True)
    axes[1].set_xlabel("Phase gate (rad)")
    axes[1].set_ylabel("Share of Raw window power")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Power assigned to the coherent/removed component")
    axes[1].legend(frameon=False, fontsize=7)
    removed = status.n_ica.to_numpy(dtype=int)
    counts = np.bincount(removed, minlength=int(removed.max()) + 1)
    axes[2].bar(np.arange(len(counts)), counts, color="#2563eb")
    axes[2].set_xlabel("ICA components removed per recording")
    axes[2].set_ylabel("Recordings")
    axes[2].set_title("Conventional ICA: frontal-proxy components")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def make_figures(output: Path, data: dict, candidates: pd.DataFrame) -> None:
    plt = _plt()
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    results = data["results"]
    plot_roc(plt, results, figures / "roc_test.png")
    plot_auroc_summary(plt, results, figures / "auroc_summary.png")
    plot_candidates(plt, candidates, results, figures / "ecmad_candidates.png")
    plot_phase_curves(plt, results, figures / "ecmad_phase_curves.png")
    plot_fold_auroc(plt, results, figures / "fold_auroc.png")
    plot_calibration(plt, results, figures / "calibration.png")
    if data.get("status") is not None and len(data["status"]):
        plot_qc(plt, data["status"], figures / "qc_preprocessing.png")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def method_table(result, features: dict) -> str:
    rows = []
    development = result["development"].set_index("candidate")
    confidence = result["confidence"]
    for method in METHODS:
        row = result["test"].set_index("method").loc[method]
        candidate = result["mapping"][method]
        bounds = confidence[confidence.method.eq(method) & confidence.metric.eq("auroc")].iloc[0]
        nested = fmt(result["nested_auroc"]) if method == "ecmad" else "—"
        rows.append([METHOD_LABELS[method], candidate_label(candidate) if method == "ecmad" else "—",
                     int(features[method]),
                     fmt(development.loc[candidate, "auroc"]), nested,
                     f"{fmt(row.auroc)} [{ci_text(bounds.ci95_low, bounds.ci95_high)}]",
                     fmt(row.auprc), fmt(row.balanced_accuracy), fmt(row.sensitivity),
                     fmt(row.specificity), fmt(row.f1), fmt(row.accuracy)])
    return md_table(["模型", "ECMAD 候选", "特征数", "开发集 OOF AUROC", "留一折选择 AUROC",
                     "锁定测试集 AUROC [95% CI]", "测试 AUPRC", "平衡准确率", "灵敏度 (PD)",
                     "特异度 (Control)", "F1", "准确率"], rows)


def contrast_table(result) -> str:
    contrasts = result["contrasts"]
    auroc = contrasts[contrasts.metric.eq("auroc")].set_index("method")
    delong = result["delong"].set_index("method")
    mcnemar = result["mcnemar"].set_index("method")
    rows = []
    for baseline in BASELINES:
        row, test, mtest = auroc.loc[baseline], delong.loc[baseline], mcnemar.loc[baseline]
        rows.append([METHOD_LABELS[baseline], signed(row.delta),
                     ci_text(row.ci95_low, row.ci95_high), pfmt(row.p), pfmt(row.p_holm),
                     signed(test.delta), pfmt(test.p_holm),
                     f"{int(mtest.ecmad_only_correct)} / {int(mtest.baseline_only_correct)}",
                     pfmt(mtest.p_holm)])
    return md_table(["对比基线（ECMAD − 基线）", "ΔAUROC", "bootstrap 95% CI", "bootstrap p",
                     "Holm p", "DeLong ΔAUROC", "DeLong Holm p", "McNemar 不一致 (ECMAD 对 / 基线对)",
                     "McNemar Holm p"], rows)


def candidate_table(result, candidates) -> str:
    table = candidates[candidates.family.eq(result["family"])]
    selected = result["selected"]
    development = result["development"].set_index("candidate")
    rows = []
    for tag in PHASE_TAGS:
        cells = [phase_label(tag)]
        for branch in BRANCHES:
            name = f"ecmad_{tag}_{branch}"
            row = table[table.candidate.eq(name)].iloc[0]
            mark = " ★" if name == selected else ""
            cells.append(f"{fmt(development.loc[name, 'auroc'])}{mark} / {fmt(row.test_ensemble_auroc)}")
        rows.append(cells)
    return md_table(["相位门 (rad)", "specific：开发集 OOF / 测试集 AUROC",
                     "coherent：开发集 OOF / 测试集 AUROC"], rows)


def fold_table_text(result) -> str:
    frame = result["fold_table"]
    rows = []
    for method in METHODS:
        part = frame[frame.method.eq(method)]
        rows.append([METHOD_LABELS[method], int(part.fold.nunique()),
                     fmt(part.auroc.mean()), fmt(part.auroc.std(ddof=1)),
                     fmt(part.auroc.min()), fmt(part.auroc.max()),
                     fmt(part.balanced_accuracy.mean()),
                     fmt(part.balanced_accuracy.std(ddof=1))])
    return md_table(["模型", "折数", "测试 AUROC 均值", "标准差", "最小", "最大",
                     "平衡准确率均值", "标准差"], rows)


def selection_counts(result) -> str:
    counts = result["stability"].candidate.value_counts()
    return "、".join(f"{candidate_label(name)}（{int(number)} 折）"
                    for name, number in counts.items())


def tied_names(auroc: pd.Series, value: float) -> str:
    """Names of every method at an AUROC value; ties are reported as ties."""
    names = [METHOD_LABELS[method] for method in METHODS if abs(float(auroc[method]) - float(value)) <= 1e-12]
    return "、".join(names) + ("" if len(names) == 1 else "（并列）")


def leaders_text(auroc: pd.Series) -> str:
    """Names of every method sharing the highest AUROC."""
    best = float(auroc.max())
    leaders = [METHOD_LABELS[method] for method in METHODS
               if float(auroc[method]) >= best - 1e-12]
    return "、".join(leaders) + (f"（并列，{fmt(best)}）" if len(leaders) > 1 else f"（{fmt(best)}）")


def comparison_lines(result) -> list[str]:
    test = result["test"].set_index("method")
    contrasts = result["contrasts"]
    auroc = contrasts[contrasts.metric.eq("auroc")].set_index("method")
    lines = [f"- 锁定测试集 AUROC 最高的是 **{leaders_text(test.auroc)}**；"
             f"ECMAD（{candidate_label(result['selected'])}）为 {fmt(test.loc['ecmad', 'auroc'])}。"]
    for baseline in BASELINES:
        row = auroc.loc[baseline]
        verdict = "显著" if row.p_holm < 0.05 else "不显著"
        lines.append(f"- 相对 {METHOD_LABELS[baseline]}：ΔAUROC {signed(row.delta)} "
                     f"[{ci_text(row.ci95_low, row.ci95_high)}]，"
                     f"Holm 校正 p = {pfmt(row.p_holm)}（{verdict}）。")
    return lines


def wide_summary(table: pd.DataFrame) -> str:
    rows = []
    for method in METHODS:
        row = [METHOD_LABELS[method]]
        for family in FAMILIES:
            part = table[(table.line == family) & (table.method == method)].iloc[0]
            row += [fmt(part.dev_oof_auroc), fmt(part.test_auroc),
                    ci_text(part.test_auroc_ci95_low, part.test_auroc_ci95_high),
                    fmt(part.test_auprc), fmt(part.test_balanced_accuracy),
                    fmt(part.test_sensitivity), fmt(part.test_specificity)]
        rows.append(row)
    header = ["模型"] + [f"{family} 线：{name}" for family in FAMILIES for name in
                        ("开发集 OOF AUROC", "测试 AUROC", "测试 AUROC 95% CI",
                         "测试 AUPRC", "测试平衡准确率", "测试灵敏度", "测试特异度")]
    return md_table(header, rows)


def sensitivity_table(main: pd.DataFrame, other: pd.DataFrame, other_label: str,
                      other_selected: dict, main_label: str = "默认分类器参数") -> str:
    rows = []
    for family in FAMILIES:
        other_pick = other_selected.get(family)
        rows.append([f"**{family} 线**：ECMAD 选择",
                     candidate_label(_selected(main, family)),
                     candidate_label(other_pick) if other_pick else "—"])
        for method in METHODS:
            here = main[(main.line == family) & (main.method == method)].iloc[0]
            there = other[(other.line == family) & (other.method == method)].iloc[0]
            rows.append([f"{family} 线 / {METHOD_LABELS[method]}",
                         f"{fmt(here.dev_oof_auroc)} / {fmt(here.test_auroc)} "
                         f"[{ci_text(here.test_auroc_ci95_low, here.test_auroc_ci95_high)}]",
                         f"{fmt(there.dev_oof_auroc)} / {fmt(there.test_auroc)} "
                         f"[{ci_text(there.test_auroc_ci95_low, there.test_auroc_ci95_high)}]"])
    return md_table(["线 / 模型", f"{main_label}：开发集 OOF / 测试 AUROC [95% CI]",
                     f"{other_label}：开发集 OOF / 测试 AUROC [95% CI]"], rows)


def _selected(table: pd.DataFrame, family: str) -> str:
    return str(table[(table.line == family) & (table.method == "ecmad")].iloc[0].candidate)


def montage_text(inventory: dict) -> str:
    """Recording montage paragraph derived from analysis/montage_inventory.json."""
    counts = "、".join(f"{count} 条记录 {channels} 导"
                      for channels, count in inventory["channel_counts"].items())
    sfreq = "、".join(f"{float(key):g}" for key in inventory["sfreq_hz"])
    reference = "、".join(inventory["reference"])
    rows = [[", ".join(variant["extra_channels"]) or "（无额外导联）",
             int(variant["n_recordings"])] for variant in inventory["montage_variants"]]
    return (f"共 {inventory['n_recordings']} 条记录（{counts}；采样率 {sfreq} Hz；"
            f"参考电极 {reference}）。{len(inventory['common_channels'])} 个导联在全部记录中一致存在；"
            "各记录在公共导联之外的导联如下，它们不进入分析：\n\n"
            + md_table(["公共导联之外的导联", "记录数"], rows))


def friedman_text(friedman: dict) -> str:
    if np.isnan(friedman["statistic"]):
        return "—（五种方法逐折 AUROC 完全相同），p = —"
    return f"{fmt(friedman['statistic'], 2)}，p = {pfmt(friedman['p'])}"


def age_direction(balance: pd.DataFrame) -> str:
    """Which group is older in each partition; a reversal matters for transfer."""
    development = balance[balance.partition.eq("development")].iloc[0]
    locked = balance[balance.partition.eq("test")].iloc[0]
    text = (f"开发集中 {'PD' if development.age_pd_mean > development.age_control_mean else 'Control'} 偏年长"
            f"（{development.age_pd_mean:.1f} vs {development.age_control_mean:.1f} 岁，Mann-Whitney p = "
            f"{pfmt(development.age_p)}），锁定测试集中 {'PD' if locked.age_pd_mean > locked.age_control_mean else 'Control'} 偏年长"
            f"（{locked.age_pd_mean:.1f} vs {locked.age_control_mean:.1f} 岁，p = {pfmt(locked.age_p)}）。"
            "仅年龄一行的 AUROC 以 PD 为阳性类，小于 0.5 表示 Control 偏年长。")
    if (development.age_pd_mean > development.age_control_mean) != (locked.age_pd_mean > locked.age_control_mean):
        text += "两个集合的年龄差方向相反：若特征与年龄相关，在开发集上学到的关系在锁定测试集上会减弱甚至反向。"
    return text


def confound_table(scores: pd.DataFrame) -> str:
    rows = []
    for family in FAMILIES:
        for scope, scope_label in (("development", "开发集（out-of-fold）"), ("test", "锁定测试集")):
            part = scores[(scores.line == family) & (scores.scope == scope)]
            cells = [f"{family} 线 / {scope_label} / n={int(part.iloc[0].n)}"]
            cells += [fmt(part[part.score.eq(name)].iloc[0].auroc)
                      for name in ("age", "sex (male=1)", "age + sex (logistic)")]
            rows.append(cells)
    return md_table(["人群", "仅年龄 AUROC", "仅性别 AUROC", "年龄 + 性别（logistic）AUROC"], rows)


def within_sex_table(within_sex: pd.DataFrame) -> str:
    rows = []
    order = [*METHODS, "ecmad_nested"]
    for family in FAMILIES:
        for method in order:
            part = within_sex[(within_sex.line == family) & (within_sex.scope == "development")
                              & (within_sex.method == method)]
            if part.empty:
                continue
            male = part[part.sex.eq("male")].iloc[0]
            female = part[part.sex.eq("female")].iloc[0]
            rows.append([f"{family} 线 / {'ECMAD（留一折选择）' if method == 'ecmad_nested' else METHOD_LABELS[method]}",
                         f"{int(male.n)}（PD {int(male.pd)}）", fmt(male.auroc),
                         f"{int(female.n)}（PD {int(female.pd)}）", fmt(female.auroc)])
    return md_table(["开发集 OOF", "男性 n（PD）", "男性内 AUROC", "女性 n（PD）", "女性内 AUROC"], rows)


def build_report(output: Path, data: dict, candidates: pd.DataFrame, config: dict,
                 extras: dict) -> str:
    results, metrics = data["results"], data["metrics"]
    fusion_config = data.get("fusion_config") or {
        "strategy": "gated_power_law", "tau": 0.1, "gamma": 2.0}
    fusion_label = ("固定等权" if fusion_config["strategy"] == "equal"
                    else "按开发集表现加权")
    cohort, balance = data["cohort"], data["balance"]
    excluded, status = data["excluded"], data.get("status")
    records = pd.read_csv(output / "recordings.csv")
    discovered = records.groupby("GROUP").size().to_dict()

    def feature_count(family: str, method: str) -> int:
        return int(metrics[(metrics.line == family) & (metrics.method == method)]
                   .iloc[0].n_features)

    def feature_counts(family: str) -> dict:
        part = metrics[metrics.line.eq(family)].set_index("method").n_features
        return {method: int(part[method]) for method in METHODS}

    def group_row(partition: str, group: str):
        return cohort[(cohort.partition == partition) & (cohort.group == group)].iloc[0]

    n_dev = int(group_row("development", "PD").n + group_row("development", "Control").n)
    n_test = int(group_row("test", "PD").n + group_row("test", "Control").n)
    n_windows = int(cohort.windows_total.sum())
    groups = [len(group) for group in config["channel_groups"]]
    prep = config["preprocessing"]
    params = config["xgboost"]
    montage = (montage_text(extras["montage"]) if extras.get("montage")
               else "通道组成见 `analysis/montage_inventory.json`（旧版输出未生成该文件）。")
    n_channels = len(config["channels"])
    inventory_total = (f"{extras['montage']['n_recordings']} 名被试（每人 1 条记录）"
                       if extras.get("montage") else "149 名被试")
    test = {family: results[family]["test"].set_index("method") for family in FAMILIES}
    n_excluded = 0 if excluded.empty else int(len(excluded))
    xgb_text = (f"{params['n_estimators']} 棵树、max_depth {params['max_depth']}、"
                f"learning_rate {params['learning_rate']}、subsample {params['subsample']}、"
                f"colsample_bytree {params['colsample_bytree']}、reg_lambda {params['reg_lambda']}、"
                f"tree_method {params['tree_method']}")

    rule_path = output / "analysis" / "window_rule_qc.csv"
    window_rule = "按 20 s 窗、200 µV、至少 3 窗的规则统计的可保留人数见 `analysis/window_rule_qc.csv`。"
    if rule_path.is_file():
        rule = pd.read_csv(rule_path)
        fail_20 = rule.loc[~rule.pass_20s_rule, "label"].sum()
        fail_all = int((~rule.pass_20s_rule).sum())
        fail_4 = int((~rule.pass_4s_rule).sum())
        fail_4_pd = int(rule.loc[~rule.pass_4s_rule, "label"].sum())
        window_rule = (
            f"在 {len(rule)} 名被试上比较：20 s 窗、200 µV、至少 3 窗的规则只保留 "
            f"{int(rule.pass_20s_rule.sum())} 人（剔除 {fail_all} 人，其中 PD {int(fail_20)}、"
            f"Control {fail_all - int(fail_20)}）；本分析采用的 4 s 窗规则剔除 {fail_4} 人"
            f"（PD {fail_4_pd}、Control {fail_4 - fail_4_pd}）。逐人计数见 `analysis/window_rule_qc.csv`。")

    def quality_control() -> str:
        if status is None or not len(status):
            return ""
        removed = {phase_label(tag): float(status[f"removed_frac_{tag}"].mean())
                   for tag in PHASE_TAGS}
        ica_note = ""
        if "ica_converged" in status:
            converged = int(status.ica_converged.sum())
            ica_note = f"- {converged}/{len(status)} 名被试的 FastICA 在 {config['ica']['max_iter']} 次迭代内收敛"
            ica_note += ("。" if converged == len(status) else
                         f"；其余 {len(status) - converged} 名取第 {config['ica']['max_iter']} 次迭代处的解"
                         "（随机种子固定，结果可复现）。")
        return f"""- {len(status)} 名被试通过伪迹窗要求（至少 {prep['min_windows']} 个 {prep['window_sec']:g} s 窗），共 {int(status.n_windows.sum())} 个窗，平均 {status.n_windows.mean():.1f} 个/人（最少 {int(status.n_windows.min())}，最多 {int(status.n_windows.max())}）。
- 常规 ICA 每人删除 {int(status.n_ica.min())}–{int(status.n_ica.max())} 个与 Fp1/Fp2 前置代理相关（|r| > {config['ica']['corr_threshold']}）的成分（均值 {status.n_ica.mean():.2f}），平均移除 {100 * status.removed_frac_ica.mean():.0f}% 的 Raw 窗功率。
- 常规 MWF（全部 {len(config['channels'])} 导作为一个 Wiener 组、无保护带）平均移除 {100 * status.removed_frac_mwf.mean():.0f}% 的 Raw 窗功率（标准差 {100 * status.removed_frac_mwf.std():.0f}%）。
- ECMAD 相干分支占 Raw 窗功率的平均比例：{'、'.join(f"{tag} rad 为 {100 * value:.0f}%" for tag, value in removed.items())}。
{ica_note}
""".rstrip() + "\n"

    split_rows = []
    for partition, label in (("development", "开发集"), ("test", "锁定测试集")):
        for group in ("PD", "Control"):
            row = group_row(partition, group)
            split_rows.append([label, group, int(row.n), f"{row.age_mean:.1f} ± {row.age_sd:.1f}",
                               f"{int(row.male_n)}（{100 * row.male_pct:.0f}%）",
                               fmt(row.windows_mean, 1)])
    balance_rows = [[{"development": "开发集", "test": "锁定测试集", "all": "分析集全体"}[row.partition],
                     f"{row.age_pd_mean:.1f} vs {row.age_control_mean:.1f}", pfmt(row.age_p),
                     f"{int(row.male_pd)} vs {int(row.male_control)}", pfmt(row.sex_p)]
                    for row in balance.itertuples()]

    all_row = balance[balance.partition.eq("all")].iloc[0]
    fold_rows = [[f"第 {int(row.fold)} 折", int(row.train_n), int(row.train_pd), int(row.train_control),
                  int(row.validation_n), int(row.validation_pd), int(row.validation_control)]
                 for row in data["fold_split"].itertuples()]

    summary_lines = []
    for family in FAMILIES:
        result = results[family]
        row = test[family].loc["ecmad"]
        bounds = result["confidence"]
        bounds = bounds[bounds.method.eq("ecmad") & bounds.metric.eq("auroc")].iloc[0]
        auroc = result["contrasts"]
        auroc = auroc[auroc.metric.eq("auroc")].set_index("method")
        significant = [METHOD_LABELS[name] for name in BASELINES if auroc.loc[name, "p_holm"] < 0.05]
        summary_lines.append(
            f"- **{family} 线**：ECMAD 自动选择 {candidate_label(result['selected'])}"
            f"（{feature_count(family, 'ecmad')} 维）。锁定测试集 AUROC "
            f"{fmt(row.auroc)} [{ci_text(bounds.ci95_low, bounds.ci95_high)}]"
            f"（Raw {fmt(test[family].loc['raw', 'auroc'])}、ICA {fmt(test[family].loc['ica', 'auroc'])}、"
            f"MWF {fmt(test[family].loc['mwf', 'auroc'])}、xDAWN {fmt(test[family].loc['xdawn', 'auroc'])}）；"
            f"开发集 OOF AUROC {fmt(metrics[(metrics.line == family) & (metrics.method == 'ecmad')].iloc[0].dev_oof_auroc)}"
            f"（留一折选择后 {fmt(result['nested_auroc'])}）。"
            + ("与 " + "、".join(significant) + " 的差异经 Holm 校正后显著。"
               if significant else "与四个基线的差异经 Holm 校正后均不显著。"))

    smoke_note = ""
    if output.name.endswith("_smoke"):
        smoke_note = (f"> **冒烟测试输出，不是分析结果。** 本目录只跑了 {n_dev + n_test} 名被试的分层子集，"
                      f"XGBoost 仅 {params['n_estimators']} 棵树，用来验证流程能否端到端跑通；"
                      f"完整队列的结果见主分析目录。\n\n")
    other_layout = "std18" if config["layout"] == "auto" else "auto"
    reproduction = []
    for name in ("std18", "auto"):
        role = LAYOUT_ROLES[name]
        command = ("conda run --no-capture-output -n eeg_pipeline python scripts/run_ds004584_ecmad_classifier.py "
                   f"--stage all --workers 40 --layout {name}")
        target = ROOT / "results" / ("ds004584_ecmad_classifier" +
                                     ("_mdd18" if name == "std18" else ""))
        if output.name.endswith("_smoke"):
            command += " --smoke"
            target = target.with_name(target.name + "_smoke")
        reproduction.append(f"# {role}（{LAYOUT_NAMES[name]}）\n{command}  # → "
                            f"{target.relative_to(ROOT) if target.is_relative_to(ROOT) else target}")

    sections = []
    sections.append(f"""# ds004584（帕金森病静息态 EEG）：ECMAD 分类器与四种 XGBoost 基线

{smoke_note}报告生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}。所有数字由
`scripts/analyze_ds004584_ecmad_classifier.py` 从逐折预测文件重新计算，未重新训练任何模型。

## 1. 摘要

本报告把 ECMAD 分类器应用于 ds004584（睁眼静息态，PD vs Control），在同一划分上比较
Raw、常规 ICA、常规 MWF 与 xDAWN 四种 XGBoost 基线。power 线与 connectivity 线
各自独立建模并分别报告。第 6 节另列{fusion_label}的概率融合结果。

- 数据：{discovered.get('PD', 0) + discovered.get('Control', 0)} 名被试（PD {discovered.get('PD', 0)} / Control {discovered.get('Control', 0)}），
  剔除 {n_excluded} 人后分析 {n_dev + n_test} 人（开发集 {n_dev}、锁定测试集 {n_test}），共 {n_windows} 个 {prep['window_sec']:g} s 窗。
- 通道布局：{LAYOUT_NAMES[config['layout']]}，{n_channels} 导，ECMAD 分组规模 {groups}。
- ECMAD 搜索空间：{len(PHASE_TAGS)} 个相位门 × {{specific, coherent}}（不含 raw 与 combo），每条线独立选择。

{chr(10).join(summary_lines)}
""" + ("\n- 通道布局敏感性：同一流程在另一布局上的结果见第 9.2 节。\n" if "layout" in extras else ""))

    sections.append(f"""## 2. 数据与划分

**来源**：`{config['data_root']}`，BIDS 布局，EEGLAB `.set/.fdt`（64 导 BrainVision 帽，睁眼静息态）。
通道组成由 `analysis/montage_inventory.json` 汇总（只读文件头，不读信号）：

{montage}

数据集共 {inventory_total}；标签取自 `participants.tsv` 的 `GROUP`：**PD = 1（阳性），Control = 0**。

**划分**（与之前的 ECMAD 分类器一致）：被试级分层随机划分，20% 作为锁定测试集；
其余为开发集，做 5 折分层交叉验证。每折训练集为开发集的 4/5、验证集 1/5；测试集在所有折中保持锁定，
每个被试只在一种角色中出现。

{md_table(["划分", "组别", "人数", "年龄（均值 ± 标准差）", "男性 n（比例）", "人均保留窗数"], split_rows)}

{md_table(["人群", "年龄 PD vs Control", "Mann-Whitney p", "男性人数 PD vs Control", "Fisher p"], balance_rows)}

{md_table(["折", "训练 n", "训练 PD", "训练 Control", "验证 n", "验证 PD", "验证 Control"], fold_rows)}

每折的测试集均为上面 {n_test} 人的锁定测试集。
""")
    if n_excluded:
        rows = [[row.participant_id, row.GROUP, row.error] for row in excluded.itertuples()]
        sections.append("**被剔除的被试**（预处理阶段未达到窗数要求或处理失败）：\n\n"
                        + md_table(["被试", "组别", "原因"], rows) + "\n")
        by_group = excluded.GROUP.value_counts()
        sections.append(
            f"剔除比例：PD {by_group.get('PD', 0)}/{discovered.get('PD', 0)}，"
            f"Control {by_group.get('Control', 0)}/{discovered.get('Control', 0)}。"
            "按伪迹负荷剔除被试可能与组别相关，详见“解释与局限”。\n")

    sections.append(f"""## 3. 方法

**预处理**：按布局选取导联 → 布局通道平均参考 → 0.5–40 Hz（5 阶 Butterworth IIR）→ 125 Hz。
特征窗为 {prep['window_sec']:g} s 非重叠窗；只有 Raw 峰值在所有导联上都不超过 ±{prep['artifact_uv']:g} µV 的窗才保留，
该掩码由 Raw 导出并对所有方法共享。窗长取 {prep['window_sec']:g} s（与 TDbrain 版分类器一致）而非 TUAB/TUEP 的 20 s：
本数据集为老年人睁眼静息，眨眼、眼动等高幅慢变活动使“20 s 内所有导联峰值都不超过门限”的窗很少。{window_rule}
Wiener 类方法（ECMAD、MWF）的滤波器在 20 s 窗上估计，不依赖特征窗长度。

**两条独立的特征线**（定义与分类器一致，互不聚合）：
- **power 线**：每导联 × 5 频带（δ 0.5–4、θ 4–8、α 8–13、β 13–30、γ 30–40 Hz）× {{相对功率, log10 功率}}，
  boxcar Welch，nperseg {prep['power_nperseg']}；{n_channels} 导共 {feature_count('power', 'raw')} 维。
- **connectivity 线**：{len(config['homotopic_pairs'])} 对同源电极 × 5 频带 × {{相干, PLV}}，
  Hann 窗 nperseg {prep['connectivity_nperseg']}，共 {feature_count('connectivity', 'raw')} 维。

**ECMAD**：相位门控通道组 Wiener 分解，在连续记录上以 {prep.get('ecmad_epoch_sec', prep['wiener_window_sec']):g} s 窗、{prep.get('ecmad_overlap', prep.get('wiener_overlap', '50% Hann-weighted overlap-add'))} 执行。Wiener 参数：nperseg {config['wiener_ecmad']['nperseg']}、
相干门限 {config['wiener_ecmad']['coherence_threshold']}、保护带 {protected_band_text(config['wiener_ecmad']['protected_band_hz'])}、
滤波器幅值门限 {filter_magnitude_text(config['wiener_ecmad']['filter_magnitude_threshold'])}、重叠候选按相干性加权融合。
搜索空间为 {len(PHASE_TAGS)} 个相位门（{', '.join(phase_label(tag) for tag in PHASE_TAGS)} rad）× {{specific, coherent}}，
每条线按开发集 out-of-fold（OOF）AUROC 各自选择一个候选；**raw 与 combo 不参与搜索**。

**四种基线**（每条线各自训练，与 ECMAD 使用相同的窗、相同的 XGBoost 参数和被试等权样本权重）：

| 模型 | 输入表示 |
|---|---|
| Raw | 不做去噪的原始 EEG |
| 常规 ICA | FastICA（{config['ica']['n_components']} 成分，即平均参考后的数据秩；逐记录在保留的干净窗上拟合），删除与 Fp1/Fp2 均值前置代理 \\|r\\| > {config['ica']['corr_threshold']} 的成分后重建 |
| 常规 MWF | 全部 {n_channels} 导作为一个 Wiener 组，frequency 模式，无相位门与保护带，取 specific 输出（定义与 TUAB/TUEP/TDbrain 版 ECMAD 分类器的 MWF 基线一致） |
| xDAWN | 按 ECMAD 的 {len(config['channel_groups'])} 个 channel group 分别拟合监督空间滤波（每组每类 1 个成分，共 {2 * len(config['channel_groups'])} 个成分），只用训练折的干净窗拟合（被试等权），验证/测试折仅做变换；在成分信号上提取与 ECMAD 相同的两条特征线 |

**XGBoost**：使用分类器默认参数，不做任何调参：{xgb_text}；样本权重使每位被试的训练总权重相同。
被试级概率为窗概率的均值；测试集概率为 {config['split']['folds']} 个折模型概率的均值；分类阈值在开发集 OOF 上按平衡准确率选取后冻结。

**流程定稿说明**：以下两项是在查看任何全队列模型指标之前，依据信号层面的质控确定并冻结的，
没有用分类指标做取舍。(1) ICA 在干净窗上拟合 {config['ica']['n_components']} 个成分：在整段记录上拟合时，
一条含 168 mV 伪迹爆发的记录在干净窗内的“移除功率”达到 Raw 功率的 200 倍。(2) 特征窗取
{prep['window_sec']:g} s 而非 20 s（原因见上）。锁定测试集的全队列指标只在流程定稿后评估。
""")
    sections.append(f"""## 4. 预处理质控

![QC](figures/qc_preprocessing.png)

{quality_control()}
""")
    sections.append("## 5. ECMAD 候选搜索\n")
    for family in FAMILIES:
        result = results[family]
        sections.append(f"### {family} 线\n\n自动选择：**{candidate_label(result['selected'])}**"
                        f"（★，开发集 OOF AUROC {fmt(result['development'].set_index('candidate').loc[result['selected'], 'auroc'])}）。\n\n"
                        + candidate_table(result, candidates) + "\n")
    sections.append("![ECMAD candidates](figures/ecmad_candidates.png)\n\n"
                    "![ECMAD phase curves](figures/ecmad_phase_curves.png)\n\n"
                    "表内为“开发集 OOF AUROC / 锁定测试集集成 AUROC”。测试集未参与选择；"
                    "开发集 OOF 一列来自选出最优候选的同一张表，因此对被选候选偏乐观。\n")

    sections.append("## 6. 主要结果\n")
    for family in FAMILIES:
        result = results[family]
        sections.append(f"### {FAMILY_TITLES[family]}\n\n"
                        + method_table(result, feature_counts(family)) + "\n\n"
                        + "\n".join(comparison_lines(result)) + "\n")
    sections.append("### 两条线的指标汇总（并排，不聚合）\n\n" + wide_summary(metrics) + "\n\n"
                    "![ROC](figures/roc_test.png)\n\n![AUROC](figures/auroc_summary.png)\n")

    if fusion_config["strategy"] == "equal":
        fusion_note = ("每种方法分别使用开发集受试者的折外预测确定阈值。"
                       "功率与连接性的概率按固定等权 0.5:0.5 融合。")
        fused_label = "融合测试 AUROC"
    else:
        fusion_note = ("每种方法分别使用开发集受试者的折外预测确定权重和分类阈值。"
                       "功率与连接性的 AUROC 差值绝对值 d 达到 "
                       f"{float(fusion_config.get('tau', 0.1)):g}，"
                       "或配对 bootstrap 95% 区间排除零时，只使用较强管线。"
                       "其余情况下较弱管线权重为 0.5 × (1 − (d/"
                       f"{float(fusion_config.get('tau', 0.1)):g})"
                       f"^{float(fusion_config.get('gamma', 2.0)):g})。")
        fused_label = "加权测试 AUROC"
    sections.append(
        "### 概率融合\n\n" + fusion_note +
        "区间用于选择权重，未校正候选搜索偏差。测试集比较仅作描述。\n\n"
        + md_table(["方法", "开发集 ΔAUROC（功率 − 连接性）", "95% 区间", "功率权重",
                    "连接性权重", "等权测试 AUROC", fused_label],
                   [[METHOD_LABELS[r.method], fmt(r.auc_difference),
                     f"[{fmt(r.ci_low)}, {fmt(r.ci_high)}]", fmt(r.power), fmt(r.connectivity),
                     fmt(r.equal_test_auroc), fmt(r.auroc)] for r in data["fusion"].itertuples()])
        + "\n\n详见 `summary/fusion_metrics.csv` 和 `predictions/test_fusion.csv`。\n")
    sections.append("## 7. 逐折稳定性与选择稳定性\n")
    for family in FAMILIES:
        result = results[family]
        sections.append(f"### {family} 线\n\n" + fold_table_text(result) + "\n\n"
                        f"留一折选择（每次用其余 4 折的 OOF 重新选候选，再评价被留出的一折）："
                        f"{selection_counts(result)}；由此得到的不含选择偏乐观的开发集 AUROC 为 "
                        f"{fmt(result['nested_auroc'])}。\n")
    sections.append("![Fold AUROC](figures/fold_auroc.png)\n")

    sections.append("## 8. 统计检验\n")
    for family in FAMILIES:
        result = results[family]
        friedman = result["friedman"]
        sections.append(f"### {family} 线\n\n锁定测试集上以 ECMAD 为参照的配对比较"
                        f"（n = {len(result['labels'])}，按类别分层的 {data['n_boot']:,} 次配对 bootstrap；"
                        f"Holm 校正覆盖 {len(BASELINES)} 个对比）：\n\n" + contrast_table(result) + "\n\n"
                        f"{config['split']['folds']} 折测试 AUROC 的 Friedman 检验：χ² = {friedman_text(friedman)}。"
                        + ("五种方法的逐折 AUROC 存在差异，属描述性结果。" if friedman["p"] < 0.05
                           else "未检出五种方法之间的差异。")
                        + f"{config['split']['folds']} 折时 Wilcoxon 符号秩检验的最小双侧 p 为 "
                        f"{2 / 2 ** config['split']['folds']:.4f}，不可能达到 0.05，仅作描述；"
                        f"逐基线结果见 `analysis/wilcoxon_fold_auroc.csv`。\n")
    sections.append("![Calibration](figures/calibration.png)\n")

    if "xgb_default" in extras:
        other = extras["xgb_default"]
        sections.append("## 9. 敏感性分析\n\n### 9.1 XGBoost 库默认超参数\n\n"
                        f"主分析使用分类器的固定默认参数（{params['n_estimators']} 棵树、max_depth "
                        f"{params['max_depth']}、learning_rate {params['learning_rate']}）。“默认参数”存在两种理解，"
                        f"为排除口径影响，另用 XGBoost 库默认超参数（100 棵树、max_depth 6、learning_rate 0.3）"
                        f"在同一划分上重跑全流程（特征缓存不变）：\n\n"
                        + sensitivity_table(metrics, other["metrics"], "XGBoost 库默认参数",
                                            {family: other["results"][family]["selected"]
                                             for family in FAMILIES}) + "\n")
    if "layout" in extras:
        layout_name, table, selected, state = extras["layout"]
        sections.append(("### 9.2 通道布局\n\n" if "xgb_default" in extras else
                         "## 9. 敏感性分析\n\n### 9.2 通道布局\n\n")
                        + f"同一流程改用另一布局（{LAYOUT_NAMES[layout_name]}；"
                        f"分析 {state['n_subjects']} 人、锁定测试集 {state['n_test']} 人）：\n\n"
                        + sensitivity_table(metrics, table, "另一布局", selected,
                                            "本布局") + "\n")

    if "confound_scores" in extras:
        sections.append(
            "## 10. 混杂因素检查（年龄、性别）\n\n"
            + ("PD 与 Control 的性别构成存在显著差异" if all_row.sex_p < 0.05 else
               "PD 与 Control 的性别构成不完全一致")
            + f"（Fisher p = {pfmt(all_row.sex_p)}；年龄 Mann-Whitney p = {pfmt(all_row.age_p)}）。"
            "下表给出仅用人口学变量的可分性；"
            "年龄 + 性别的 logistic 模型与 EEG 模型使用相同的折（训练折拟合、验证折 out-of-fold、"
            "测试集取 5 折均值）。两条线的被试相同，因此人口学分数逐线重复列出。\n\n"
            + confound_table(extras["confound_scores"]) + "\n\n"
            + age_direction(balance) + "\n\n"
            "按性别分层的开发集 OOF AUROC，用于判断同一性别内的 PD–Control 可分性；"
            "ECMAD（留一折选择）一行使用第 7 节留一折选择的预测，不含选择偏乐观：\n\n"
            + within_sex_table(extras["within_sex"]) + "\n")

    n_pd = int(group_row("development", "PD").n + group_row("test", "PD").n)
    n_control = int(group_row("development", "Control").n + group_row("test", "Control").n)
    if n_excluded:
        excluded_pd, excluded_control = int((excluded.GROUP == "PD").sum()), int((excluded.GROUP == "Control").sum())
        exclusion_note = (
            f"**按伪迹负荷剔除被试**。干净窗不足或处理失败的 {n_excluded} 名被试被整体剔除"
            f"（PD {excluded_pd}/{discovered.get('PD', 0)}，Control {excluded_control}/{discovered.get('Control', 0)}）；"
            "留下的分析队列是“伪迹较少”的被试，剔除比例在两组间的差异会影响外推。")
    else:
        exclusion_note = ("**分析队列与数据集一致**。没有被试因干净窗不足或处理失败而被剔除，"
                          "但 4 s 窗、200 µV 的掩码仍会丢弃高伪迹时段，各组被丢弃的窗比例可能不同。")
    nperseg = int(config["wiener_ecmad"]["nperseg"])
    ecmad_win_sec = float(prep.get("ecmad_epoch_sec", prep["wiener_window_sec"]))
    window_samples = int(round(ecmad_win_sec * prep["sfreq"]))
    segments = (window_samples - nperseg) // (nperseg // 2) + 1
    group_text = "/".join(str(size) for size in sorted(groups))
    if max(groups) - 1 > segments:
        full_pass = (f"{100 * status.removed_frac_pi.mean():.0f}%"
                     if status is not None and "removed_frac_pi" in status else "较高比例")
        snapshot_note = (
            f"**大分组的快照数限制**。本布局的 ECMAD 通道组为 {group_text} 导，而 {ecmad_win_sec:g} s 窗、"
            f"nperseg {nperseg} 的交叉谱估计在每个频点只有 {segments} 个独立分段；参考道数多于分段数时，"
            f"Wiener 解会把目标道的大部分功率归为相干成分。{guards_text(config)}限制了这一倾向，"
            f"但全通（π rad）下仍平均把 {full_pass} 的 Raw 窗功率归入相干分支（第 4 节）。"
            f"分组较小的另一布局见第 9.2 节。")
    else:
        snapshot_note = (
            f"**ECMAD 分组的可辨识性**。本布局的 ECMAD 通道组为 {group_text} 导，参考道数不超过 "
            f"{max(groups) - 1}，少于 {ecmad_win_sec:g} s 窗内每个频点的 {segments} 个独立分段，"
            f"Wiener 解不会因快照不足而系统性相消。")
    sections.append("## 11. 解释与局限\n\n"
                    + conclusion(results, test, metrics, extras.get("confound_scores"))
                    + "\n" + interpretation(results, test)
                    + "\n**通用局限**\n" + LIMITATIONS.format(
                        n_test=n_test, n_dev=n_dev, window_sec=f"{prep['window_sec']:g}",
                        n_phases=len(PHASE_TAGS), exclusion_note=exclusion_note,
                        snapshot_note=snapshot_note,
                        sex_note=(f"PD 中男性占 {100 * all_row.male_pd / n_pd:.0f}%"
                                  f"（{int(all_row.male_pd)}/{n_pd}），Control 中占 "
                                  f"{100 * all_row.male_control / n_control:.0f}%"
                                  f"（{int(all_row.male_control)}/{n_control}；Fisher p = {pfmt(all_row.sex_p)}）")))


    relative_output = output.relative_to(ROOT) if output.is_relative_to(ROOT) else output
    sections.append(f"""## 12. 复现与产物

```bash
# 两个布局各自：通道清单 → 特征缓存 → 训练（含 XGBoost 库默认参数敏感性）→ 统计 → 图表与报告
{chr(10).join(reproduction)}
# 两个布局都完成后，仅重做统计与报告（不重新训练；主报告会并入另一布局的敏感性分析）
conda run --no-capture-output -n eeg_pipeline python scripts/build_ds004584_ecmad_report.py --output {relative_output}
```

| 产物 | 内容 |
|---|---|
| `summary/metrics_by_line.csv` | 验收指标表（长表）：每条线 × 每个方法的开发集 OOF 与锁定测试集指标、bootstrap 95% CI |
| `summary/metrics_summary.csv` | 同一指标的宽表：两条线并排（不聚合） |
| `summary/all_runs_metrics_by_line.csv` | 并表：本布局与另一布局 × 分类器默认参数与 XGBoost 库默认参数，每条线、每个方法一行（`layout`、`xgboost` 两列标识来源） |
| `summary/development_candidates_by_line.csv` | 每条线全部候选（4 基线 + 14 个 ECMAD 候选）的开发集 OOF 指标 |
| `summary/ecmad_candidates_by_line.csv` | ECMAD 候选的相位/分支、开发集 OOF 与测试集集成 AUROC、是否被选中 |
| `summary/paired_contrasts_by_line.csv` | ECMAD 相对四个基线的配对 bootstrap 差值（多指标）与 Holm p |
| `summary/fold_metrics_by_line.csv`、`fold_stability_by_line.csv` | 逐折测试指标与汇总 |
| `summary/selection_stability_by_line.csv` | 留一折的候选选择结果 |
| `analysis/` | bootstrap CI、DeLong、McNemar、Wilcoxon、Friedman、校准、队列表、混杂检查等明细 |
| `predictions/validation_oof.csv`、`test_folds.csv` | 逐被试逐折的验证与测试概率（两条线、全部候选） |
| `predictions/xgb_library_default/`、`summary/xgb_library_default/` | XGBoost 库默认超参数的敏感性分析 |
| `figures/` | ROC、AUROC 汇总、候选热图、相位曲线、逐折 AUROC、校准、预处理质控 |
| `run_config.json`、`splits.csv`、`recordings.csv`、`prepare_status.csv` | 冻结的实验配置、划分、记录清单与预处理状态 |
""")
    return "\n".join(sections)


LIMITATIONS = """
- **样本量小，检验效能有限**。锁定测试集只有 {n_test} 人，AUROC 的 bootstrap 95% CI 很宽；
  “差异不显著”不等于“没有差异”，也不应把点估计的小幅领先当作稳定优势。开发集（{n_dev} 人）的
  OOF 结果样本更大，但 ECMAD 一列含选择偏乐观，应以留一折选择后的数值为准。
- **单次划分**。全部结论来自一个固定随机种子的划分；不同划分下测试集成员会变，AUROC 也会波动。
- {exclusion_note}
- **ECMAD 的搜索空间为 {n_phases} 个相位门 × 2 个分支**，在开发集上取最优；基线均为单一模型，没有同等的
  选择机会。测试集未参与选择，因此测试集指标不含选择带来的偏乐观；开发集 OOF 一列对被选候选偏乐观，
  报告同时给出留一折选择的数值。
- {snapshot_note}
- **常规 MWF 在本设置下过度相消**：把全部导联作为一个 Wiener 组时，20 s 窗内的独立快照数少于
  参考道数，Wiener 解会把大部分功率都归为相干成分（见第 4 节）。这是“全导联单组 MWF”在短窗上的固有行为，
  不是实现错误，但它使 MWF 基线弱于其在长记录、少导联场景下的典型表现。
- **ICA 的拟合范围与成分数**：ICA 只在通过伪迹掩码的窗上拟合（与脚本 01–07 把剔除伪迹后的 epoch 交给
  `fit_ica` 的做法一致），成分数取平均参考后的数据秩；整段记录上拟合时，个别记录中的大幅伪迹爆发会
  使分解在干净窗内失效。**ICA 没有 EOG 导联**，用 Fp1/Fp2 均值作眼动代理。
- **阈值化指标依赖开发集 OOF 阈值**；样本小时平衡准确率、灵敏度、特异度的波动远大于 AUROC。
- **下游分类性能是间接指标**。AUROC 的差异说明去噪后任务相关信息的保留程度，不能单独证明
  生理去噪的正确性；功率与连接性特征也不能区分“去除了伪迹”与“去除了脑源信号”。
- **年龄与性别构成**：{sex_note}。人口学变量本身可能贡献部分可分性，见第 10 节的分性别结果。
- **临床信息有限**。数据集的 README 与 `participants.tsv` 未注明 PD 患者的用药状态、病程分型，
  无法评估这些因素对结果的影响；本研究也没有重复测量或外部验证队列。
"""


def conclusion(results, test, metrics, confound=None) -> str:
    """Overall reading across both lines; every number comes from the tables."""
    lines = ["**总体结论**\n"]
    gaps = []
    for family in FAMILIES:
        result = results[family]
        auroc = test[family].auroc
        dev = metrics[metrics.line == family].set_index("method").dev_oof_auroc
        raw_dev = float(dev["raw"])
        nested = result["nested_auroc"]
        gaps.append((family, float((dev.reindex(METHODS) - auroc.reindex(METHODS)).mean()),
                     float(dev.reindex(METHODS).min()), float(dev.reindex(METHODS).max()),
                     float(auroc.min()), float(auroc.max())))
        lines.append(
            f"- **{family} 线**：锁定测试集上五种方法的 AUROC 介于 {fmt(auroc.min())}（{tied_names(auroc, auroc.min())}）与 "
            f"{fmt(auroc.max())}（{tied_names(auroc, auroc.max())}）之间，ECMAD 为 {fmt(auroc['ecmad'])}。开发集上，经留一折选择后的 "
            f"ECMAD AUROC 为 {fmt(nested)}，Raw 为 {fmt(raw_dev)}（差 {signed(nested - raw_dev)}）。")
    def significant(contrasts, column="p_holm"):
        found = []
        for family in FAMILIES:
            part = contrasts[family]
            for row in part[part[column] < 0.05].itertuples():
                found.append(f"{family} 线 相对 {METHOD_LABELS[row.method]}（ΔAUROC "
                             f"{signed(getattr(row, 'delta'))}，Holm p = {pfmt(getattr(row, column))}）")
        return found
    test_found = significant({family: results[family]["contrasts"].query("metric == 'auroc'")
                              for family in FAMILIES})
    dev_found = significant({family: results[family]["dev_contrasts"] for family in FAMILIES})
    text = (f"- 锁定测试集上 ECMAD 相对四个基线的 {4 * len(FAMILIES)} 个 AUROC 对比中，经 Holm 校正后显著的为 "
            f"{len(test_found)} 个" + ("：" + "、".join(test_found) if test_found else "") + "。")
    if not test_found:
        text += "在本队列的检验效能下，没有检出 ECMAD 与四种基线之间稳定的分类性能差异。"
    text += (f"开发集 OOF 的 DeLong 对比中显著的为 {len(dev_found)} 个"
             + ("：" + "、".join(dev_found) if dev_found else "")
             + "；其中 ECMAD 一列含选择偏乐观，应以锁定测试集为准。")
    lines.append(text)
    lines.append("- 开发集 OOF 与锁定测试集的差距（开发集减测试集，五种方法平均）：" + "；".join(
        f"{family} 线 {signed(gap)}（开发集 {fmt(low)}–{fmt(high)}，测试集 {fmt(t_low)}–{fmt(t_high)}）"
        for family, gap, low, high, t_low, t_high in gaps) + "。"
        + ("connectivity 线在开发集上的表现在锁定测试集上没有保持，五种方法都接近随机水平。"
           if any(family == "connectivity" and t_high < 0.6 for family, _, _, _, _, t_high in gaps) else ""))
    lines.append("- 留一折选择得到的候选：" + "；".join(
        f"{family} 线 {results[family]['stability'].candidate.nunique()} 个"
        for family in FAMILIES) + "（见下）。")
    if confound is not None:
        cells = []
        for scope, label in (("development", "开发集 OOF"), ("test", "锁定测试集")):
            part = confound[(confound.line == "power") & (confound.scope == scope)
                            & confound.score.eq("age + sex (logistic)")]
            if len(part):
                cells.append(f"{label} {fmt(part.iloc[0].auroc)}")
        if cells:
            lines.append("- 仅用年龄与性别的 logistic 模型：" + "，".join(cells)
                         + "；它与 EEG 模型使用相同的划分与折（第 10 节）。")
    lines.append("")
    return "\n".join(lines)


def interpretation(results, test) -> str:
    """Data-dependent reading of the results; every number comes from the tables."""
    lines = []
    for family in FAMILIES:
        result = results[family]
        auroc = result["contrasts"]
        auroc = auroc[auroc.metric.eq("auroc")].set_index("method")
        dev = result["dev_contrasts"].set_index("method")
        selected = result["selected"]
        _, tag, branch = selected.split("_", 2)
        delta = auroc.delta
        higher = [METHOD_LABELS[name] for name in BASELINES if delta[name] > 1e-12]
        lower = [METHOD_LABELS[name] for name in BASELINES if delta[name] < -1e-12]
        tied = [METHOD_LABELS[name] for name in BASELINES if abs(delta[name]) <= 1e-12]
        auroc_test = test[family].auroc
        best = float(auroc_test.max())
        leaders = [METHOD_LABELS[method] for method in METHODS
                   if float(auroc_test[method]) >= best - 1e-12]
        if "ECMAD（自动选择）" in leaders:
            best_text = ("在五个方法中最高" if len(leaders) == 1 else
                         "与 " + "、".join(name for name in leaders if name != "ECMAD（自动选择）")
                         + " 并列最高")
        else:
            best_text = "低于 " + "、".join(leaders) + f"（{fmt(best)}）"
        raw_dev = dev.loc["raw", "auc_a"] - dev.loc["raw", "delta"]
        lines.append(f"**{family} 线**\n")
        comparison = []
        if higher:
            comparison.append("高于 " + "、".join(higher))
        if lower:
            comparison.append("低于 " + "、".join(lower))
        if tied:
            comparison.append("持平于 " + "、".join(tied))
        lines.append(
            f"- ECMAD 选中 **{candidate_label(selected)}**。锁定测试集 AUROC "
            f"{fmt(auroc_test['ecmad'])}，{best_text}；"
            + "相对各基线" + "，".join(comparison) + "。")
        lines.append(
            f"- 相对 Raw：测试集 ΔAUROC {signed(auroc.loc['raw', 'delta'])} "
            f"[{ci_text(auroc.loc['raw', 'ci95_low'], auroc.loc['raw', 'ci95_high'])}]，"
            f"Holm p = {pfmt(auroc.loc['raw', 'p_holm'])}；开发集 OOF 的 DeLong ΔAUROC "
            f"{signed(dev.loc['raw', 'delta'])}（Holm p = {pfmt(dev.loc['raw', 'p_holm'])}）。"
            f"留一折选择后的开发集 AUROC 为 {fmt(result['nested_auroc'])}"
            f"（相对 Raw 的开发集 OOF {fmt(raw_dev)} 为 {signed(result['nested_auroc'] - raw_dev)}）。")
        gate = PHASE_VALUES[PHASE_TAGS.index(tag)]
        development = result["development"].set_index("candidate")
        span = [float(development.loc[f"ecmad_{other}_{branch}", "auroc"]) for other in PHASE_TAGS]
        span_text = f"开发集 OOF 上，{branch} 分支 7 个相位门的 AUROC 介于 {fmt(min(span))}–{fmt(max(span))}"
        if gate == float(np.pi):
            lines.append("- 相位门落在 π：等价于不加相位约束的通道组 Wiener 滤波。" + span_text
                         + ("；各相位门之间差别不大，没有证据表明更严格的相位筛选带来分类增益。"
                            if max(span) - min(span) < 0.05 else
                            "；开发集上以不加相位约束的端点最高。"))
        elif gate <= 0.1:
            lines.append("- 相位门落在严格区间（≤ 0.1 rad）：只把近似同相的相干成分判为 coherent，"
                         "属于强相位筛选。" + span_text + "。")
        else:
            lines.append(f"- 相位门落在 {phase_label(tag)} rad，介于严格筛选与全通之间。" + span_text + "。")
        if branch == "coherent":
            lines.append("- 被选中的是 coherent 分支：在本线上，被 ECMAD 判为“通道间相干共享”的成分"
                         "保留了可被分类器利用的组间差异；这不说明这些成分是伪迹还是脑源活动。")
        else:
            lines.append("- 被选中的是 specific 分支：在本线上，去除相干共享成分后保留的局部独立成分"
                         "保留了可被分类器利用的组间差异。")
        lines.append(f"- 留一折选择的候选分布：{selection_counts(result)}"
                     + ("。" if result["stability"].candidate.nunique() == 1
                        else "；候选随折变化，说明相位/分支选择并不稳定。"))
        lines.append("")
    return "\n".join(lines)


def build(output: Path, fusion_config: dict | None = None) -> Path:
    from eeg_bg.classifier_protocol import resolve_fusion_config

    analysis = analysis_module()
    config = json.loads((output / "run_config.json").read_text())
    fusion_config = fusion_config or resolve_fusion_config(output)
    data = analysis.run_analysis(
        output, strategy=fusion_config["strategy"],
        tau=float(fusion_config.get("tau", 0.1)),
        gamma=float(fusion_config.get("gamma", 2.0)))
    data["n_boot"] = analysis.N_BOOT
    data["fusion_config"] = fusion_config
    candidates = pd.read_csv(output / "summary" / "ecmad_candidates_by_line.csv")
    extras = {
        "confound_scores": pd.read_csv(output / "analysis" / "confound_scores.csv"),
        "within_sex": pd.read_csv(output / "analysis" / "within_sex_auroc.csv"),
    }
    if (output / "analysis" / "montage_inventory.json").is_file():
        extras["montage"] = json.loads((output / "analysis" / "montage_inventory.json").read_text())
    if (output / "predictions" / "xgb_library_default" / "test_folds.csv").is_file():
        extras["xgb_default"] = analysis.run_analysis(
            output, "xgb_library_default",
            strategy=fusion_config["strategy"],
            tau=float(fusion_config.get("tau", 0.1)),
            gamma=float(fusion_config.get("gamma", 2.0)))
    smoke = output.name.endswith("_smoke")
    stem = output.name.removesuffix("_smoke")
    if stem.endswith("_mdd18"):
        siblings = [stem.removesuffix("_mdd18")]
    elif stem.endswith("_std18"):
        siblings = [stem.removesuffix("_std18")]
    else:
        siblings = [stem + "_mdd18", stem + "_std18"]
    suffix = "_smoke" if smoke else ""
    sibling = output.with_name(siblings[0] + suffix)
    for name in siblings:
        candidate = output.with_name(name + suffix)
        if (candidate / "summary" / "metrics_by_line.csv").is_file():
            sibling = candidate
            break
    if (sibling / "summary" / "metrics_by_line.csv").is_file():
        state = json.loads((sibling / "summary" / "state.json").read_text())
        extras["layout"] = (
            json.loads((sibling / "run_config.json").read_text())["layout"],
            pd.read_csv(sibling / "summary" / "metrics_by_line.csv"),
            state["selected"], state)
    # One table over every finished run: this layout, the XGBoost library-default
    # pass and the sibling layout (each with its own pass when present).
    runs = [(config["layout"], "classifier_defaults", data["metrics"])]
    if "xgb_default" in extras:
        runs.append((config["layout"], "xgboost_library_defaults",
                     extras["xgb_default"]["metrics"]))
    if "layout" in extras:
        runs.append((extras["layout"][0], "classifier_defaults", extras["layout"][1]))
        sibling_default = sibling / "summary" / "xgb_library_default" / "metrics_by_line.csv"
        if sibling_default.is_file():
            runs.append((extras["layout"][0], "xgboost_library_defaults",
                         pd.read_csv(sibling_default)))
    combined = pd.concat([table.assign(layout=layout, xgboost=setting)
                          for layout, setting, table in runs], ignore_index=True)
    combined = combined[["layout", "xgboost", *combined.columns.drop(["layout", "xgboost"])]]
    combined.to_csv(output / "summary" / "all_runs_metrics_by_line.csv", index=False)
    make_figures(output, data, candidates)
    report = build_report(output, data, candidates, config, extras)
    path = output / "report.md"
    path.write_text(report, encoding="utf-8")
    print(f"Report written to {path}", flush=True)
    return path


def main(output: Path | None = None) -> None:
    if output is None:
        from eeg_bg.classifier_protocol import FUSION_STRATEGIES

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path,
                            default=ROOT / "results" / "ds004584_ecmad_classifier_mdd18")
        parser.add_argument("--fusion-strategy", choices=FUSION_STRATEGIES, default=None,
                            help="Override the fusion strategy frozen in run_config.json")
        args = parser.parse_args()
        output, strategy = args.output, args.fusion_strategy
    else:
        strategy = None
    output = output.expanduser().resolve()
    if strategy is None:
        build(output)
    else:
        from eeg_bg.classifier_protocol import resolve_fusion_config

        build(output, resolve_fusion_config(output, strategy))


if __name__ == "__main__":
    main()
