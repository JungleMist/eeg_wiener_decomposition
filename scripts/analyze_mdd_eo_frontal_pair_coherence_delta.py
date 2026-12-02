#!/usr/bin/env python3
"""Dedicated group-difference analysis for two frontal homotopic pairs.

For FC3-FC4 and F3-F4 **separately** (no averaging across pairs), quantifies
the MDD - Healthy difference in homotopic coherence for the specific and
coherent branches at every phase gate, using Raw as the reference condition.

Each pair produces one figure with two panels:
  panel A  MDD - Healthy coherence difference, band x (Raw + 8 branch conditions)
  panel B  branch-minus-raw contrast: (MDD-Healthy)_branch - (MDD-Healthy)_Raw

Outputs (under ``<analysis-dir>/frontal_pair_coherence_delta/``):
  fig1_FC3-FC4_heatmaps.png / fig2_F3-F4_heatmaps.png
  frontal_pair_coherence_group_delta.csv
  frontal_pair_coherence_delta_vs_raw.csv
  report.md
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
PHASE_LABELS = {"g0.02": "0.02", "g0.05": "0.05", "g0.1": "0.1", "g1": "1.0"}
PAIRS = ("FC3-FC4", "F3-F4")
BRANCHES = ("specific", "coherent")
CONDITIONS = [("raw", "Raw", "raw", "")]
for branch in BRANCHES:
    for phase in PHASES:
        CONDITIONS.append((f"{phase}_{branch}", f"{phase} {branch}", branch, phase))


def stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def pair_band_values(participants: pd.DataFrame, key: str, pair: str,
                     band: str) -> np.ndarray:
    return participants[f"coh_{key}_{pair}_{band}"].to_numpy(float)


def bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int,
                 rng: np.random.Generator):
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    values = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return tuple(np.percentile(values, [2.5, 97.5]))


def group_rows(participants, pair, n_boot, rng):
    """Band-level MDD - Healthy coherence differences for one pair."""
    mdd_mask = participants.cohort.eq("MDD").to_numpy()
    rows = []
    for key, label, branch, phase in CONDITIONS:
        for band in BANDS:
            values = pair_band_values(participants, key, pair, band)
            mdd, healthy = values[mdd_mask], values[~mdd_mask]
            d, d_lo, d_hi, p = cohens_d(mdd, healthy)
            lo, hi = bootstrap_ci(mdd, healthy, n_boot, rng)
            rows.append({
                "pair": pair, "condition": key, "condition_label": label,
                "branch": branch, "phase": phase, "band": band,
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


def vs_raw_rows(participants, pair, group_table, n_boot, rng):
    """Branch-minus-raw group difference (difference of differences)."""
    mdd_mask = participants.cohort.eq("MDD").to_numpy()
    raw_delta = group_table[group_table.condition.eq("raw")].set_index("band").delta
    branch_delta = group_table.set_index(["condition", "band"]).delta
    rows = []
    for key, label, branch, phase in CONDITIONS:
        if key == "raw":
            continue
        for band in BANDS:
            change = (pair_band_values(participants, key, pair, band)
                      - pair_band_values(participants, "raw", pair, band))
            mdd, healthy = change[mdd_mask], change[~mdd_mask]
            d, d_lo, d_hi, p = cohens_d(mdd, healthy)
            lo, hi = bootstrap_ci(mdd, healthy, n_boot, rng)
            rows.append({
                "pair": pair, "condition": key, "condition_label": label,
                "branch": branch, "phase": phase, "band": band,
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


def condition_matrix(table: pd.DataFrame, pair: str, column: str, pcolumn: str):
    columns = [label for _, label, _, _ in CONDITIONS]
    matrix = np.full((len(BANDS), len(columns)), np.nan)
    pvalues = np.full_like(matrix, np.nan)
    subset = table[table.pair.eq(pair)]
    for j, (key, _, _, _) in enumerate(CONDITIONS):
        block = subset[subset.condition.eq(key)].set_index("band")
        for i, band in enumerate(BANDS):
            matrix[i, j] = block.loc[band, column]
            pvalues[i, j] = block.loc[band, pcolumn]
    return matrix, pvalues, columns


def branch_matrix(table: pd.DataFrame, pair: str, column: str, pcolumn: str):
    columns = [label for key, label, _, _ in CONDITIONS if key != "raw"]
    matrix = np.full((len(BANDS), len(columns)), np.nan)
    pvalues = np.full_like(matrix, np.nan)
    subset = table[table.pair.eq(pair)]
    for j, (key, _, _, _) in enumerate([c for c in CONDITIONS if c[0] != "raw"]):
        block = subset[subset.condition.eq(key)].set_index("band")
        for i, band in enumerate(BANDS):
            matrix[i, j] = block.loc[band, column]
            pvalues[i, j] = block.loc[band, pcolumn]
    return matrix, pvalues, columns


def ceil2(value: float) -> float:
    return np.ceil(value * 100) / 100 if np.isfinite(value) and value > 0 else 0.01


def plot_pair(group: pd.DataFrame, vs_raw: pd.DataFrame, pair: str, path: Path,
              vmax_main: float, vmax_vs: float):
    matrix, pvalues, columns = condition_matrix(group, pair, "delta", "p_fdr_bh")
    vs_matrix, vs_pvalues, vs_columns = branch_matrix(vs_raw, pair, "delta_vs_raw",
                                                      "p_fdr_bh")
    fig, axes = plt.subplots(2, 1, figsize=(13.2, 9.6))
    image = draw_matrix(axes[0], matrix, columns, list(BANDS), vmax_main, pvalues,
                        title=f"{pair}:同伦相干组间差值 (MDD − Healthy)")
    axes[0].axvline(0.5, color="black", lw=1.6)
    axes[0].axvline(4.5, color="black", lw=1.6)
    image = draw_matrix(axes[1], vs_matrix, vs_columns, list(BANDS), vmax_vs, vs_pvalues,
                        title=f"{pair}:相对 Raw 的差值增益 =(MDD−Healthy)分支 − (MDD−Healthy)Raw")
    axes[1].axvline(3.5, color="black", lw=1.6)
    fig.colorbar(image, ax=list(axes), shrink=0.85, label="Δ coherence")
    fig.suptitle(f"{pair} 同伦相干:MDD − Healthy(星号为 BH-FDR 校正)", fontsize=13)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_report(directory: Path, group: pd.DataFrame, vs_raw: pd.DataFrame,
                 vmax_main: float, vmax_vs: float):
    conditions = [label for _, label, _, _ in CONDITIONS]
    branch_conditions = [label for key, label, _, _ in CONDITIONS if key != "raw"]

    def pivot(frame, pair, column, columns):
        return frame[frame.pair.eq(pair)].pivot(
            index="band", columns="condition_label", values=column).loc[
            list(BANDS), columns]

    lines = []
    add = lines.append
    add("# 额叶两对同伦电极的分支相干组间差值(MDD − Healthy,以 Raw 为对照)")
    add("")
    add("- 数据:`results/mdd_eo_cv/analysis/participant_metrics.pkl`"
        "(MDD 314,Healthy 175)。")
    add("- 与“9 对电极混合平均”的分析不同,本分析**逐对单独计算**,不混合任何其他电极对:"
        "每名被试的值就是该对电极在该频段的 coherence 本身。")
    add("- 统计:Welch t + Cohen's d(合并 SD);Δ 的 95% CI 为被试级 bootstrap;"
        "每对电极在 45 个“频段×条件”检验内做 BH-FDR 校正。")
    add("- 两幅热图共享同一色标(上排面板 vmax=%.2f,下排 vmax=%.2f),可直接对比。" % (vmax_main, vmax_vs))
    add("")
    for pair in PAIRS:
        add(f"## {pair}")
        add("")
        add(f"![{pair}](fig{'1' if pair == PAIRS[0] else '2'}_{pair}_heatmaps.png)")
        add("")
        main = pivot(group, pair, "delta", conditions)
        fdr = pivot(group, pair, "p_fdr_bh", conditions)
        main_md = main.astype(object).copy()
        for band in BANDS:
            for label in main.columns:
                main_md.loc[band, label] = (f"{main.loc[band, label]:+.3f}"
                                            f"{stars(fdr.loc[band, label])}")
        add("面板 A:各条件自身的组间差值(`*` p<0.05,`**` p<0.01,`***` p<0.001):")
        add("")
        add(md_table(main_md.reset_index().rename(columns={"band": "频段"})))
        add("")
        sub = group[group.pair.eq(pair)]
        raw = sub[sub.condition.eq("raw")].set_index("band")
        add(f"45 个检验中 **{int(sub.significant_fdr.sum())}** 个 BH-FDR 显著;"
            "Raw 自身的组间差为 "
            + "、".join(f"{band} {raw.loc[band, 'delta']:+.3f}" for band in BANDS)
            + "。")
        add("")
        vs = pivot(vs_raw, pair, "delta_vs_raw", branch_conditions)
        add("面板 B:相对 Raw 的差值增益 (ΔΔ):")
        add("")
        add(md_table(vs.round(3).reset_index().rename(columns={"band": "频段"})))
        add("")
        top = sub.reindex(sub.delta.abs().sort_values(ascending=False).index).head(6)
        add("按 |Δ| 排序的前 6 项:")
        add("")
        add(md_table(top[["condition_label", "band", "mean_mdd", "mean_healthy",
                           "delta", "delta_ci_lo", "delta_ci_hi", "cohens_d", "p_fdr_bh"]]
                     .rename(columns={"condition_label": "条件", "band": "频段",
                                      "mean_mdd": "MDD", "mean_healthy": "Healthy",
                                      "delta": "Δ", "delta_ci_lo": "Δ CI 低",
                                      "delta_ci_hi": "Δ CI 高", "cohens_d": "d",
                                      "p_fdr_bh": "p_FDR"}).round(3)))
        add("")
        top_vs = (vs_raw[vs_raw.pair.eq(pair)]
                  .reindex(vs_raw[vs_raw.pair.eq(pair)].delta_vs_raw.abs()
                           .sort_values(ascending=False).index).head(6))
        add("按 |ΔΔ| 排序的前 6 项(相对 Raw 的增益):")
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
    add("## 汇总")
    add("")
    comparison = []
    for pair in PAIRS:
        sub = group[group.pair.eq(pair)]
        comparison.append({
            "pair": pair,
            "max|Δ|": sub.delta.abs().max(),
            "max Δ (+)": sub.delta.max(),
            "min Δ (−)": sub.delta.min(),
            "median|Δ| coherent (g0.02–g0.1)": sub[sub.condition.str.endswith("_coherent")
                                                   & sub.phase.isin(("g0.02", "g0.05", "g0.1"))]
            .delta.abs().median(),
            "median|Δ| specific (g0.02–g0.1)": sub[sub.condition.str.endswith("_specific")
                                                   & sub.phase.isin(("g0.02", "g0.05", "g0.1"))]
            .delta.abs().median(),
            "n significant": int(sub.significant_fdr.sum()),
        })
    add(md_table(pd.DataFrame(comparison).round(3)))
    add("")
    add("- 逐对结果与全脑混合平均方向一致(严格门限 coherent 分支的 MDD 升高占主导),"
        "但幅度和显著性格局因电极对而异;不做混合平均可以避免其它电极对"
        "稀释或反向效应掩盖额区效应。")
    add("- 观察性描述,不构成因果或机制结论;coherence 对容积传导与参考方式敏感。")
    add("")
    add("## 输出文件")
    add("")
    add("- `fig1_FC3-FC4_heatmaps.png`、`fig2_F3-F4_heatmaps.png`。")
    add("- `frontal_pair_coherence_group_delta.csv`:主表。")
    add("- `frontal_pair_coherence_delta_vs_raw.csv`:分支−Raw 对比。")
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
    output = (args.output_dir or analysis / "frontal_pair_coherence_delta").resolve()
    output.mkdir(parents=True, exist_ok=True)
    participants = pd.read_pickle(analysis / "participant_metrics.pkl")
    missing = [f"coh_{key}_{pair}_{band}"
               for key, _, _, _ in CONDITIONS for pair in PAIRS for band in BANDS
               if f"coh_{key}_{pair}_{band}" not in participants.columns]
    if missing:
        raise ValueError(f"Missing coherence columns, e.g. {missing[:3]}")

    groups, vs_raws = [], []
    for pair in PAIRS:
        rng = np.random.default_rng(42)
        group = group_rows(participants, pair, args.n_boot, rng)
        vs_raw = vs_raw_rows(participants, pair, group, args.n_boot, rng)
        groups.append(group)
        vs_raws.append(vs_raw)
    group = pd.concat(groups, ignore_index=True)
    vs_raw = pd.concat(vs_raws, ignore_index=True)
    group.to_csv(output / "frontal_pair_coherence_group_delta.csv", index=False)
    vs_raw.to_csv(output / "frontal_pair_coherence_delta_vs_raw.csv", index=False)

    vmax_main = ceil2(float(group.delta.abs().max()))
    vmax_vs = ceil2(float(vs_raw.delta_vs_raw.abs().max()))
    for index, pair in enumerate(PAIRS, start=1):
        plot_pair(group, vs_raw, pair, output / f"fig{index}_{pair}_heatmaps.png",
                  vmax_main, vmax_vs)
    write_report(output, group, vs_raw, vmax_main, vmax_vs)
    print(f"Done. Wrote {output}")


if __name__ == "__main__":
    main()
