#!/usr/bin/env python3
"""Group differences in homotopic coherence behind fig7 (MDD - Healthy).

Reads the participant-level connectivity features cached by
``scripts/analyze_mdd_ec_cv.py`` and quantifies, for every phase gate and
branch, the MDD minus Healthy difference in band-averaged homotopic coherence.
Raw is used as the reference condition.

Outputs (under ``<analysis-dir>/branch_coherence_group_delta/``):
  branch_coherence_group_delta.csv          band-level group statistics
  branch_coherence_delta_vs_raw.csv         branch-minus-raw contrast
  branch_coherence_pair_group_delta.csv     per homotopic pair statistics
  fig1_group_delta_heatmap.png              band x condition heatmap
  fig2_delta_vs_raw_heatmap.png             branch-minus-raw heatmap
  fig3_pair_group_delta_heatmap.png         3 x 3 per-pair heatmaps
  report.md                                 Chinese interpretation
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Sans CJK SC",
                                          "Droid Sans Fallback", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_mdd_ec_cv import benjamini_hochberg, cohens_d, md_table

BANDS = ("delta", "theta", "alpha", "beta", "gamma")
PHASES = ("g0.02", "g0.05", "g0.1", "g1")
BRANCHES = ("specific", "coherent")
PAIRS = ("Fp1-Fp2", "F3-F4", "F7-F8", "FC3-FC4", "C3-C4",
         "T7-T8", "CP3-CP4", "P3-P4", "O1-O2")
CONDITIONS = [("raw", "Raw", "raw", "")]
for branch in BRANCHES:
    for phase in PHASES:
        CONDITIONS.append((f"{phase}_{branch}", f"{phase} {branch}", branch, phase))
PHASE_LABELS = {"g0.02": "0.02", "g0.05": "0.05", "g0.1": "0.1", "g1": "1.0"}


def stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def band_values(participants: pd.DataFrame, key: str, band: str) -> np.ndarray:
    cols = [f"coh_{key}_{pair}_{band}" for pair in PAIRS]
    return participants[cols].to_numpy(float).mean(axis=1)


def bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int, rng: np.random.Generator):
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    values = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return tuple(np.percentile(values, [2.5, 97.5]))


def group_rows(participants, n_boot, rng):
    """Band-level MDD - Healthy coherence differences for all conditions."""
    mdd_mask = participants.cohort.eq("MDD").to_numpy()
    rows = []
    for key, label, branch, phase in CONDITIONS:
        for band in BANDS:
            values = band_values(participants, key, band)
            mdd, healthy = values[mdd_mask], values[~mdd_mask]
            d, d_lo, d_hi, p = cohens_d(mdd, healthy)
            lo, hi = bootstrap_ci(mdd, healthy, n_boot, rng)
            rows.append({
                "condition": key, "condition_label": label, "branch": branch,
                "phase": phase, "band": band,
                "n_mdd": int(len(mdd)), "n_healthy": int(len(healthy)),
                "mean_mdd": float(mdd.mean()), "mean_healthy": float(healthy.mean()),
                "delta": float(mdd.mean() - healthy.mean()),
                "delta_ci_lo": lo, "delta_ci_hi": hi,
                "cohens_d": d, "d_ci_lo": d_lo, "d_ci_hi": d_hi,
                "welch_p": p,
            })
    table = pd.DataFrame(rows)
    table["p_fdr_bh"] = benjamini_hochberg(table.welch_p.to_numpy())
    table["significant_fdr"] = table.p_fdr_bh < 0.05
    return table


def vs_raw_rows(participants, group_table, n_boot, rng):
    """Branch-minus-raw group difference (difference of differences)."""
    mdd_mask = participants.cohort.eq("MDD").to_numpy()
    raw_delta = group_table[group_table.condition.eq("raw")].set_index("band").delta
    branch_delta = group_table.set_index(["condition", "band"]).delta
    rows = []
    for key, label, branch, phase in CONDITIONS:
        if key == "raw":
            continue
        for band in BANDS:
            branch_values = band_values(participants, key, band)
            change = branch_values - band_values(participants, "raw", band)
            mdd, healthy = change[mdd_mask], change[~mdd_mask]
            d, d_lo, d_hi, p = cohens_d(mdd, healthy)
            lo, hi = bootstrap_ci(mdd, healthy, n_boot, rng)
            rows.append({
                "condition": key, "condition_label": label, "branch": branch,
                "phase": phase, "band": band,
                "delta_branch": float(branch_delta.loc[(key, band)]),
                "delta_raw": float(raw_delta.loc[band]),
                "delta_vs_raw": float(branch_delta.loc[(key, band)] - raw_delta.loc[band]),
                "delta_vs_raw_ci_lo": lo, "delta_vs_raw_ci_hi": hi,
                "cohens_d_change": d, "d_change_ci_lo": d_lo, "d_change_ci_hi": d_hi,
                "welch_p_change": p,
            })
    table = pd.DataFrame(rows)
    table["p_fdr_bh"] = benjamini_hochberg(table.welch_p_change.to_numpy())
    table["significant_fdr"] = table.p_fdr_bh < 0.05
    return table


def pair_rows(participants):
    """Per homotopic pair group differences (exploratory, BH within pair)."""
    mdd_mask = participants.cohort.eq("MDD").to_numpy()
    rows = []
    for pair in PAIRS:
        for key, label, branch, phase in CONDITIONS:
            for band in BANDS:
                values = participants[f"coh_{key}_{pair}_{band}"].to_numpy(float)
                mdd, healthy = values[mdd_mask], values[~mdd_mask]
                d, _, _, p = cohens_d(mdd, healthy)
                rows.append({"pair": pair, "condition": key, "condition_label": label,
                             "branch": branch, "phase": phase, "band": band,
                             "mean_mdd": float(mdd.mean()),
                             "mean_healthy": float(healthy.mean()),
                             "delta": float(mdd.mean() - healthy.mean()),
                             "cohens_d": d, "welch_p": p})
    table = pd.DataFrame(rows)
    table["p_fdr_bh_within_pair"] = np.nan
    for pair, group in table.groupby("pair"):
        table.loc[group.index, "p_fdr_bh_within_pair"] = benjamini_hochberg(
            group.welch_p.to_numpy())
    table["p_fdr_bh_global"] = benjamini_hochberg(table.welch_p.to_numpy())
    return table


def draw_matrix(ax, matrix, columns, rows, vmax, pvalues=None, annotate=True,
                fontsize=8, title=""):
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels(columns, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=8)
    ax.set_title(title, fontsize=10)
    for i in range(len(rows)):
        for j in range(len(columns)):
            value = matrix[i, j]
            if not np.isfinite(value):
                continue
            text = f"{value:+.3f}" if annotate else ""
            if pvalues is not None and np.isfinite(pvalues[i, j]):
                text += stars(pvalues[i, j])
            if annotate:
                ax.text(j, i, text, ha="center", va="center", fontsize=fontsize,
                        color="white" if abs(value) > 0.58 * vmax else "black")
    ax.set_xticks(np.arange(-0.5, len(columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    return image


def plot_group_delta(table: pd.DataFrame, path: Path):
    columns = [label for _, label, _, _ in CONDITIONS]
    matrix = np.full((len(BANDS), len(columns)), np.nan)
    pvalues = np.full_like(matrix, np.nan)
    for j, (key, _, _, _) in enumerate(CONDITIONS):
        subset = table[table.condition.eq(key)].set_index("band")
        for i, band in enumerate(BANDS):
            matrix[i, j] = subset.loc[band, "delta"]
            pvalues[i, j] = subset.loc[band, "p_fdr_bh"]
    vmax = float(np.nanmax(np.abs(matrix)))
    vmax = np.ceil(vmax * 100) / 100
    fig, ax = plt.subplots(figsize=(13.2, 4.8))
    image = draw_matrix(ax, matrix, columns, list(BANDS), vmax, pvalues,
                        title="同伦电极相干组间差值 (MDD − Healthy):频段 × 相位/分支")
    ax.axvline(0.5, color="black", lw=1.6)
    ax.axvline(4.5, color="black", lw=1.6)
    fig.colorbar(image, ax=ax, shrink=0.85, label="Δ coherence (MDD − Healthy)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_delta_vs_raw(table: pd.DataFrame, path: Path):
    branch_conditions = [entry for entry in CONDITIONS if entry[0] != "raw"]
    columns = [label for _, label, _, _ in branch_conditions]
    matrix = np.full((len(BANDS), len(columns)), np.nan)
    pvalues = np.full_like(matrix, np.nan)
    for j, (key, _, _, _) in enumerate(branch_conditions):
        subset = table[table.condition.eq(key)].set_index("band")
        for i, band in enumerate(BANDS):
            matrix[i, j] = subset.loc[band, "delta_vs_raw"]
            pvalues[i, j] = subset.loc[band, "p_fdr_bh"]
    vmax = float(np.nanmax(np.abs(matrix)))
    vmax = np.ceil(vmax * 100) / 100
    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    image = draw_matrix(ax, matrix, columns, list(BANDS), vmax, pvalues,
                        title="分支相对 Raw 的组间差值增益:(MDD−Healthy)分支 − (MDD−Healthy)Raw")
    ax.axvline(3.5, color="black", lw=1.6)
    fig.colorbar(image, ax=ax, shrink=0.85, label="ΔΔ coherence vs Raw")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_pairs(table: pd.DataFrame, path: Path):
    columns = [label for _, label, _, _ in CONDITIONS]
    vmax = float(np.nanmax(np.abs(table.delta)))
    vmax = np.ceil(vmax * 10) / 10
    fig, axes = plt.subplots(3, 3, figsize=(20, 10.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.05, right=0.9, top=0.92, bottom=0.1,
                        wspace=0.12, hspace=0.28)
    image = None
    for ax, pair in zip(axes.ravel(), PAIRS):
        subset = table[table.pair.eq(pair)]
        matrix = np.full((len(BANDS), len(columns)), np.nan)
        pvalues = np.full_like(matrix, np.nan)
        for j, (key, _, _, _) in enumerate(CONDITIONS):
            block = subset[subset.condition.eq(key)].set_index("band")
            for i, band in enumerate(BANDS):
                matrix[i, j] = block.loc[band, "delta"]
                pvalues[i, j] = block.loc[band, "p_fdr_bh_within_pair"]
        image = draw_matrix(ax, matrix, columns if pair in PAIRS[-3:] else [],
                            list(BANDS) if pair in ("Fp1-Fp2", "FC3-FC4", "CP3-CP4") else [],
                            vmax, pvalues, annotate=False, title=pair)
    cax = fig.add_axes([0.915, 0.18, 0.012, 0.64])
    fig.colorbar(image, cax=cax, label="Δ coherence (MDD − Healthy)")
    fig.suptitle("各同伦电极对的组间相干差值 (MDD − Healthy; 白线分隔 Raw|specific|coherent)",
                 fontsize=13)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def write_report(directory: Path, table: pd.DataFrame, vs_raw: pd.DataFrame,
                 pairs: pd.DataFrame):
    def pivot(frame, column):
        return frame.pivot(index="band", columns="condition_label", values=column).loc[
            list(BANDS), [label for _, label, _, _ in CONDITIONS]]

    main = pivot(table, "delta")
    fdr = pivot(table, "p_fdr_bh")
    main_md = main.astype(object).copy()
    for band in BANDS:
        for label in main.columns:
            main_md.loc[band, label] = f"{main.loc[band, label]:+.3f}{stars(fdr.loc[band, label])}"
    vs = vs_raw.pivot(index="band", columns="condition_label", values="delta_vs_raw").loc[
        list(BANDS), [label for _, label, _, _ in CONDITIONS if label != "Raw"]]
    top = table.reindex(table.delta.abs().sort_values(ascending=False).index).head(12)
    top_vs = vs_raw.reindex(vs_raw.delta_vs_raw.abs().sort_values(ascending=False).index).head(10)
    raw = table[table.condition.eq("raw")].set_index("band")
    n_sig = int(table.significant_fdr.sum())
    n_sig_vs = int(vs_raw.significant_fdr.sum())
    pair_sig = int((pairs.p_fdr_bh_within_pair < 0.05).sum())

    lines = []
    add = lines.append
    add("# 图 7 延伸:分支同伦相干的 MDD − Healthy 差值(以 Raw 为对照)")
    add("")
    add("- 数据:`results/mdd_eo_cv/analysis/participant_metrics.pkl`(489 名被试:"
        "MDD 314,Healthy 175)。")
    add("- 每个条件 `key` 的 coherence 取 9 对同伦电极在该频段的均值,得到每名被试一个值;"
        "组间差值为 `mean(MDD) − mean(Healthy)`,正数表示 MDD 更高。")
    add("- 统计:Welch t 检验 + Cohen's d(合并 SD);Δ 的 95% CI 为被试级 bootstrap;"
        "主表在 45 个“频段×条件”检验内做 BH-FDR 校正。")
    add("- 本报告是观察性描述,不构成因果或机制结论。")
    add("")
    add("## 1. 主热图:各条件自身的组间差值")
    add("")
    add("![主热图](fig1_group_delta_heatmap.png)")
    add("")
    add("数值表(Δ coherence,`*` 为 BH-FDR p<0.05,`**` p<0.01,`***` p<0.001):")
    add("")
    add(md_table(main_md.reset_index().rename(columns={"band": "频段"})))
    add("")
    add(f"45 个检验中 **{n_sig}** 个 BH-FDR 显著。Raw 自身的组间差很小:"
        + "、".join(f"{band} {raw.loc[band, 'delta']:+.3f}" for band in BANDS)
        + "。")
    add("")
    add("绝对差值最大的 12 个“频段×条件”:")
    add("")
    add(md_table(top[["condition_label", "band", "mean_mdd", "mean_healthy", "delta",
                       "delta_ci_lo", "delta_ci_hi", "cohens_d", "p_fdr_bh"]]
                 .rename(columns={"condition_label": "条件", "band": "频段",
                                  "mean_mdd": "MDD", "mean_healthy": "Healthy",
                                  "delta": "Δ", "delta_ci_lo": "Δ CI 低",
                                  "delta_ci_hi": "Δ CI 高", "cohens_d": "d",
                                  "p_fdr_bh": "p_FDR"}).round(3)))
    add("")
    add("**主要规律**")
    add("")
    add("1. **coherent 分支在严格/中门限下出现最大的 MDD 升高**:"
        "g0.02 的 gamma +0.273(d=1.82)、beta +0.232、alpha +0.209、theta +0.205、delta +0.194;"
        "随门限放宽单调收窄,g1 时接近 0 甚至略负(alpha −0.025)。")
    add("2. **specific 分支的组间差普遍小得多**:严格门限下仅 +0.01–+0.05;"
        "但在 g1 反而升高,delta 达 +0.164(d=1.21),theta +0.111,alpha +0.089。")
    add("3. 因此 MDD 的“超额同伦相干”主要存在于**严格门限下的共享/传导分支**,"
        "而 g1 的 specific 残差仍保留一部分 delta/theta 组间差。")
    add("")
    add("## 2. 以 Raw 为对照:分支相对 Raw 的差值增益")
    add("")
    add("![raw 对照热图](fig2_delta_vs_raw_heatmap.png)")
    add("")
    add("定义为 `(MDD−Healthy)_branch − (MDD−Healthy)_Raw`;"
        "显著性来自对每名被试的 `branch − raw` 变化量做组间 Welch 检验(40 个检验内 BH-FDR)。"
        f"40 个检验中 **{n_sig_vs}** 个显著。")
    add("")
    add(md_table(vs.round(3).reset_index().rename(columns={"band": "频段"})))
    add("")
    add("相对 Raw 增益最大的 10 个“频段×条件”:")
    add("")
    add(md_table(top_vs[["condition_label", "band", "delta_branch", "delta_raw",
                         "delta_vs_raw", "delta_vs_raw_ci_lo", "delta_vs_raw_ci_hi",
                         "cohens_d_change", "p_fdr_bh"]]
                 .rename(columns={"condition_label": "条件", "band": "频段",
                                  "delta_branch": "分支Δ", "delta_raw": "RawΔ",
                                  "delta_vs_raw": "ΔΔ", "delta_vs_raw_ci_lo": "ΔΔ CI 低",
                                  "delta_vs_raw_ci_hi": "ΔΔ CI 高",
                                  "cohens_d_change": "d(变化)",
                                  "p_fdr_bh": "p_FDR"}).round(3)))
    add("")
    add("**解读**")
    add("")
    add("- 严格门限的 coherent 分支相对 Raw 显著放大组间差:g0.02 gamma +0.256、beta +0.217、"
        "alpha +0.193;g0.05 仍为 +0.193/+0.150/+0.114。说明 MDD 的超额相干并不是 Raw 的"
        "全局差异,而是集中在该分支。")
    add("- specific 分支相对 Raw 基本为 0(g0.02–g0.1),只有 g1 delta 为 +0.071,"
        "提示宽门限残差中的 delta 组间差略高于 Raw。")
    add("- g1 coherent 相对 Raw 为负(alpha −0.040、theta −0.047、delta −0.039),"
        "因为 g1 的 coherent 已接近 Raw,分支化反而压缩了组间差。")
    add("")
    add("## 3. 同伦电极对的异质性")
    add("")
    add("![分电极对热图](fig3_pair_group_delta_heatmap.png)")
    add("")
    add(f"每对电极单独看时,9×45=405 个检验中有 **{pair_sig}** 个在“对内侧 BH-FDR”下显著。"
        "除 O1-O2 外,其余 8 对在严格门限 coherent 分支均为 MDD 更高"
        "(g0.02 coherent 的峰值约 +0.23 至 +0.40;O1-O2 峰值为 +0.18);"
        "**O1-O2 是明显例外**:其 specific 分支出现 MDD 更低的相干"
        "(g0.02 theta −0.152, d=−1.03;g0.02 alpha −0.101;g0.05 theta −0.105),"
        "Fp1-Fp2 的 g0.02 specific theta 也为 −0.100。"
        "这说明组间差异存在明显的电极对异质性,全脑平均会掩盖局部反向效应。"
        "完整数值见 `branch_coherence_pair_group_delta.csv`。")
    add("")
    add("## 4. 与前序结果的关系")
    add("")
    add("- 与图 7:图 7 的全被试平均掩盖了组间差异;本分析显示严格门限 coherent 分支的"
        "组间差可达 0.2–0.27,远大于 Raw 的 0.01–0.09。")
    add("- 与分支占比(`branch_share_by_phase_band.csv`):MDD 在严格门限下 coherent 功率占比"
        "显著更高(如 g0.02 alpha:Control 0.148 vs MDD 0.419),与这里 coherent 分支 coherence"
        "的组间升高方向一致。")
    add("- 与分类结果无直接因果联系:这些是信号层面的组间差异,不是模型利用方式的证明。")
    add("")
    add("## 5. 输出文件")
    add("")
    add("- `branch_coherence_group_delta.csv`:主表(均值、Δ、bootstrap CI、d、Welch p、FDR)。")
    add("- `branch_coherence_delta_vs_raw.csv`:分支−Raw 的组间差值增益。")
    add("- `branch_coherence_pair_group_delta.csv`:9 对电极的逐项统计。")
    add("- `fig1_group_delta_heatmap.png` / `fig2_delta_vs_raw_heatmap.png` / "
        "`fig3_pair_group_delta_heatmap.png`。")
    add("")
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path,
                        default=Path("results/mdd_eo_cv/analysis"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--n-boot", type=int, default=5000)
    args = parser.parse_args()
    analysis = args.analysis_dir.expanduser().resolve()
    output = (args.output_dir or analysis / "branch_coherence_group_delta").resolve()
    output.mkdir(parents=True, exist_ok=True)
    participants = pd.read_pickle(analysis / "participant_metrics.pkl")
    missing = [f"coh_{key}_{pair}_{band}"
               for key, _, _, _ in CONDITIONS for pair in PAIRS for band in BANDS
               if f"coh_{key}_{pair}_{band}" not in participants.columns]
    if missing:
        raise ValueError(f"Missing coherence columns, e.g. {missing[:3]}")
    rng = np.random.default_rng(42)

    table = group_rows(participants, args.n_boot, rng)
    table.to_csv(output / "branch_coherence_group_delta.csv", index=False)
    vs_raw = vs_raw_rows(participants, table, args.n_boot, rng)
    vs_raw.to_csv(output / "branch_coherence_delta_vs_raw.csv", index=False)
    pairs = pair_rows(participants)
    pairs.to_csv(output / "branch_coherence_pair_group_delta.csv", index=False)

    plot_group_delta(table, output / "fig1_group_delta_heatmap.png")
    plot_delta_vs_raw(vs_raw, output / "fig2_delta_vs_raw_heatmap.png")
    plot_pairs(pairs, output / "fig3_pair_group_delta_heatmap.png")
    write_report(output, table, vs_raw, pairs)
    print(f"Done. Wrote {output}")


if __name__ == "__main__":
    main()
