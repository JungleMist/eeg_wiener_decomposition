#!/usr/bin/env python3
"""Control vs MDD differences in ECMAD coherent-share for MDD_EC and MDD_EO.

For every accepted resting-state epoch this script recomputes the Welch band
power of the ``specific`` and ``coherent`` ECMAD branches at each cached phase
gate and the per-channel coherent share

    share = P_coherent / (P_specific + P_coherent).

Shares are averaged over the 22-channel montage within each recording and then
over recordings within each participant (the same participant-level aggregation
used by ``scripts/analyze_mdd_ec_cv.py``).  The two diagnostic groups are
compared at every phase threshold with two-sided Mann-Whitney U tests,
Benjamini-Hochberg FDR correction, Cohen's d and a standard-error 95% CI for the
mean difference Control - MDD.

Outputs (default ``results/mdd_coherent_share_delta``):

  participant_band_share.csv     participant x phase x band means
  coherent_share_summary.csv     cohort means/SE per dataset/phase/band
  coherent_share_class_tests.csv delta, CI, Mann-Whitney/FDR, Cohen's d
  fig1_mdd_coherent_share_class_difference.png
  fig2_mdd_delta_band_class_difference.png
  report.md                      methods, sample sizes, findings
  run_summary.json               inputs, phases, definitions

Example::

    python scripts/28_analyze_mdd_coherent_share_delta.py --workers 16

Only the four phase gates present in the MDD component banks are analysed
(0.02, 0.05, 0.1, 1.0 rad).  The TUAB/TUEP figure additionally shows 0.01,
0.5 and pi rad, which were never generated for the MDD cohorts.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import mannwhitneyu
from tqdm import tqdm

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = [
    "Noto Sans CJK JP", "Noto Sans CJK SC", "Droid Sans Fallback", "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC3", "T7", "C3", "Cz",
            "CP3", "FC4", "T8", "C4", "CPz", "CP4", "P3", "P4", "Pz", "O1", "O2")
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}
BAND_NAMES = tuple(BANDS)
PHASES = ("g0.02", "g0.05", "g0.1", "g1")
PHASE_LABELS = {"g0.02": "0.02", "g0.05": "0.05", "g0.1": "0.1", "g1": "1.0"}
PHASE_RADIANS = {"g0.02": 0.02, "g0.05": 0.05, "g0.1": 0.1, "g1": 1.0}
SFREQ = 125.0
NPERSEG = 500  # boxcar Welch, 4 s windows; matches analyze_mdd_ec_cv.py

DATASETS = {
    "ec": {
        "root": ROOT / "results/mdd_ec_cv",
        "title": "MDD_EC（闭眼）",
        "state": "闭眼静息态",
        "control": "Control",
        "mdd": "MDD",
    },
    "eo": {
        "root": ROOT / "results/mdd_eo_cv",
        "title": "MDD_EO（睁眼）",
        "state": "睁眼静息态",
        "control": "Control",
        "mdd": "MDD",
    },
}
BAND_COLORS = {
    "delta": "#1f77b4", "theta": "#ff7f0e", "alpha": "#2ca02c",
    "beta": "#d62728", "gamma": "#9467bd",
}


# ─────────────────────────────── computation ───────────────────────────────

def _bh_adjust(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR, monotone and clipped to 1."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, ranked)
    return adjusted


def _band_masks() -> tuple[dict[str, np.ndarray], np.ndarray]:
    freqs = np.fft.rfftfreq(NPERSEG, d=1.0 / SFREQ)
    masks = {
        band: (freqs >= low) & (freqs <= high)
        for band, (low, high) in BANDS.items()
    }
    return masks, freqs


def _recording_share(job: tuple[str, tuple[str, ...]]) -> np.ndarray | None:
    """Per-channel coherent share for one recording, shape (phase, channel, band)."""
    path_str, phases = job
    with np.load(path_str) as data:
        n_epochs = len(data["starts"])
        if n_epochs == 0:
            return None
        masks, freqs = _band_masks()
        shares = np.empty((len(phases), len(CHANNELS), len(BAND_NAMES)))
        for phase_index, phase in enumerate(phases):
            power = {}
            for bank in ("specific", "coherent"):
                key = f"{phase}_{bank}"
                if key not in data.files:
                    raise ValueError(f"Missing {key} in {path_str}")
                signal = data[key].astype(np.float64)
                _, psd = welch(
                    signal, fs=SFREQ, nperseg=NPERSEG, window="boxcar", axis=-1,
                )
                band_power = np.empty((len(CHANNELS), len(BAND_NAMES)))
                for band_index, band in enumerate(BAND_NAMES):
                    mask = masks[band]
                    band_power[:, band_index] = np.trapezoid(
                        psd[:, :, mask], freqs[mask], axis=-1,
                    ).mean(axis=0)
                power[bank] = band_power
            shares[phase_index] = (
                power["coherent"] / (power["specific"] + power["coherent"] + 1e-30)
            )
    return shares


def _load_participant_shares(
    dataset: str, workers: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Recompute shares and aggregate recordings to participant x phase x band."""
    info = DATASETS[dataset]
    recordings = pd.read_csv(info["root"] / "recordings.csv")
    recordings = recordings.loc[recordings["n_epochs"] > 0].reset_index(drop=True)
    if recordings.empty:
        raise ValueError(f"No accepted epochs in {info['root']}")
    missing = set(recordings["cohort"]) - {info["control"], info["mdd"]}
    if missing:
        raise ValueError(f"Unexpected cohorts in {info['root']}: {sorted(missing)}")

    jobs = [
        (str(info["root"] / "epochs" / f"{recording_id}.npz"), PHASES)
        for recording_id in recordings["recording_id"]
    ]
    results: list[np.ndarray | None] = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(
            tqdm(pool.map(_recording_share, jobs, chunksize=4),
                 total=len(jobs), desc=f"{dataset.upper()} recordings"),
        ):
            results[index] = result
    if any(result is None for result in results):
        raise ValueError(f"Zero-epoch recording slipped into {dataset}")

    # (recording, phase, channel, band) -> channel-mean (recording, phase, band)
    recording_share = np.stack(results).mean(axis=2)
    columns = [f"{phase}|{band}" for phase in PHASES for band in BAND_NAMES]
    frame = pd.DataFrame(
        recording_share.reshape(len(recordings), len(columns)), columns=columns,
    )
    frame.insert(0, "label", recordings["label"].to_numpy(int))
    frame.insert(0, "cohort", recordings["cohort"].to_numpy())
    frame.insert(0, "participant_id", recordings["participant_id"].to_numpy())
    participants = (
        frame.groupby(["participant_id", "cohort", "label"], as_index=False)[columns]
        .mean()
    )
    long = participants.melt(
        id_vars=["participant_id", "cohort", "label"],
        var_name="phase_band", value_name="share",
    )
    split = long["phase_band"].str.split("|", expand=True)
    long["phase"], long["band"] = split[0], split[1]
    long = long.drop(columns="phase_band")
    long["dataset"] = dataset
    long["phase_rad"] = long["phase"].map(PHASE_RADIANS)
    metadata = {
        "dataset": dataset,
        "title": info["title"],
        "state": info["state"],
        "n_recordings": int(len(recordings)),
        "n_participants": int(participants["participant_id"].nunique()),
        "n_control": int((participants["cohort"] == info["control"]).sum()),
        "n_mdd": int((participants["cohort"] == info["mdd"]).sum()),
        "multi_recording_participants": int(
            (recordings.groupby("participant_id").size() > 1).sum()
        ),
    }
    return long, metadata


# ─────────────────────────────── statistics ────────────────────────────────

def _class_summary(participants: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, phase, band, cohort), group in participants.groupby(
        ["dataset", "phase", "band", "cohort"], sort=True,
    ):
        values = group["share"].to_numpy(float)
        values = values[np.isfinite(values)]
        rows.append({
            "dataset": dataset,
            "phase": phase,
            "phase_rad": PHASE_RADIANS[phase],
            "band": band,
            "cohort": cohort,
            "n": int(len(values)),
            "share_mean": float(values.mean()),
            "share_sd": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
            "share_se": (
                float(values.std(ddof=1) / np.sqrt(len(values)))
                if len(values) > 1 else np.nan
            ),
        })
    return pd.DataFrame(rows)


def _class_tests(participants: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, phase, band), group in participants.groupby(
        ["dataset", "phase", "band"], sort=True,
    ):
        info = DATASETS[dataset]
        control = group.loc[group["cohort"] == info["control"], "share"].to_numpy(float)
        mdd = group.loc[group["cohort"] == info["mdd"], "share"].to_numpy(float)
        control = control[np.isfinite(control)]
        mdd = mdd[np.isfinite(mdd)]
        if len(control) < 2 or len(mdd) < 2:
            continue
        statistic, p_value = mannwhitneyu(control, mdd, alternative="two-sided")
        pooled = np.sqrt(
            ((len(control) - 1) * control.var(ddof=1) +
             (len(mdd) - 1) * mdd.var(ddof=1)) /
            max(1, len(control) + len(mdd) - 2)
        )
        delta = control.mean() - mdd.mean()
        se_delta = np.sqrt(
            control.var(ddof=1) / len(control) + mdd.var(ddof=1) / len(mdd)
        )
        rows.append({
            "dataset": dataset,
            "phase": phase,
            "phase_rad": PHASE_RADIANS[phase],
            "band": band,
            "n_control": len(control),
            "n_mdd": len(mdd),
            "mean_control": float(control.mean()),
            "mean_mdd": float(mdd.mean()),
            "delta_control_minus_mdd": float(delta),
            "se_delta": float(se_delta),
            "ci95_low": float(delta - 1.96 * se_delta),
            "ci95_high": float(delta + 1.96 * se_delta),
            "mannwhitney_u": float(statistic),
            "p_value": float(p_value),
            "cohens_d": float(delta / pooled) if pooled > 0 else np.nan,
            "rank_biserial_control_gt_mdd": float(
                2.0 * statistic / (len(control) * len(mdd)) - 1.0
            ),
        })
    tests = pd.DataFrame(rows)
    if tests.empty:
        return tests
    # Primary family: all band x phase tests within a dataset.
    for dataset in tests["dataset"].unique():
        mask = tests["dataset"] == dataset
        tests.loc[mask, "p_fdr_all_bands"] = _bh_adjust(
            tests.loc[mask, "p_value"].to_numpy(float)
        )
    # Focused family: the four thresholds of one band within a dataset.
    for (dataset, band), group in tests.groupby(["dataset", "band"]):
        indices = group.index
        tests.loc[indices, "p_fdr_within_band"] = _bh_adjust(
            tests.loc[indices, "p_value"].to_numpy(float)
        )
    return tests


# ──────────────────────────────── figures ──────────────────────────────────

def _phase_tick_labels() -> list[str]:
    return [f"{PHASE_LABELS[phase]} rad" for phase in PHASES]


def _plot_class_difference(
    summary: pd.DataFrame, tests: pd.DataFrame, dataset: str, ax: Any,
    *, bands: tuple[str, ...], annotate: bool,
) -> None:
    info = DATASETS[dataset]
    x = np.arange(len(PHASES))
    for band in bands:
        control = (
            summary[(summary["dataset"] == dataset) &
                    (summary["cohort"] == info["control"]) &
                    (summary["band"] == band)]
            .set_index("phase").loc[list(PHASES)]
        )
        mdd = (
            summary[(summary["dataset"] == dataset) &
                    (summary["cohort"] == info["mdd"]) &
                    (summary["band"] == band)]
            .set_index("phase").loc[list(PHASES)]
        )
        delta = control["share_mean"].to_numpy(float) - mdd["share_mean"].to_numpy(float)
        se = np.sqrt(
            control["share_se"].to_numpy(float) ** 2 +
            mdd["share_se"].to_numpy(float) ** 2
        )
        color = BAND_COLORS[band]
        ax.fill_between(x, delta - 1.96 * se, delta + 1.96 * se,
                        color=color, alpha=0.12, linewidth=0)
        ax.plot(x, delta, color=color, marker="o", markersize=4.0,
                linewidth=1.6, label=band)
        if annotate:
            subset = tests[(tests["dataset"] == dataset) &
                           (tests["band"] == band)].set_index("phase").loc[list(PHASES)]
            for xpos, value, p_value in zip(
                x, delta, subset["p_fdr_within_band"].to_numpy(float),
            ):
                stars = ("***" if p_value < 0.001 else "**" if p_value < 0.01
                         else "*" if p_value < 0.05 else "n.s.")
                ax.annotate(
                    stars, (xpos, value), textcoords="offset points",
                    xytext=(0, 9 if value <= 0 else -14), ha="center",
                    fontsize=8, color=color,
                )
    ax.axhline(0, color="#444444", linewidth=0.9, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels(_phase_tick_labels())
    ax.set_xlabel("phase gate 阈值")
    ax.grid(alpha=0.3)
    ax.margins(y=0.12)


def _figure_all_bands(
    summary: pd.DataFrame, tests: pd.DataFrame, output: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, dataset in zip(axes, ("ec", "eo")):
        _plot_class_difference(
            summary, tests, dataset, ax, bands=BAND_NAMES, annotate=False,
        )
        info = DATASETS[dataset]
        n_control = int(summary[(summary["dataset"] == dataset) &
                                (summary["cohort"] == info["control"])]["n"].max())
        n_mdd = int(summary[(summary["dataset"] == dataset) &
                            (summary["cohort"] == info["mdd"])]["n"].max())
        ax.set_title(
            f"{info['title']}：{info['control']} − {info['mdd']}"
            f"（95% CI，基于标准误；n={n_control}/{n_mdd}）"
        )
    axes[0].set_ylabel("Δ coherent 功率占比（Control − MDD）")
    axes[1].legend(fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(
        output / "fig1_mdd_coherent_share_class_difference.png", dpi=180,
    )
    plt.close(fig)


def _figure_delta_band(
    summary: pd.DataFrame, tests: pd.DataFrame, output: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, dataset in zip(axes, ("ec", "eo")):
        _plot_class_difference(
            summary, tests, dataset, ax, bands=("delta",), annotate=True,
        )
        ax.set_title(DATASETS[dataset]["title"])
        ax.set_ylabel("Δ coherent 占比（Control − MDD）")
    fig.suptitle(
        "delta 频段 coherent 占比差（Control − MDD，95% CI，基于标准误）",
        fontsize=12,
    )
    fig.text(
        0.5, -0.01, "显著性：Mann–Whitney U，BH-FDR 校正（每个数据集的 delta 频段内 4 个阈值）；"
        "* p<0.05，** p<0.01，*** p<0.001", ha="center", fontsize=8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(
        output / "fig2_mdd_delta_band_class_difference.png", dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


# ───────────────────────────────── report ──────────────────────────────────

def _format_p(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value < 1e-4:
        return f"{value:.1e}"
    return f"{value:.4f}"


def _write_report(
    summary: pd.DataFrame, tests: pd.DataFrame,
    metadata: list[dict[str, Any]], output: Path,
) -> None:
    lines: list[str] = []
    add = lines.append
    add("# MDD_EC / MDD_EO：Control 与 MDD 的 ECMAD coherent 占比差异\n")
    add("本报告由 `scripts/28_analyze_mdd_coherent_share_delta.py` 生成。"
        "该分析是观察性描述：coherent 占比反映功率在 ECMAD 共享/局部成分之间的"
        "划分，不构成因果或机制解释，也不代表 coherent 分支就是纯伪迹。\n")

    add("## 1. 方法\n")
    add("- 数据：`results/mdd_ec_cv/epochs/` 与 `results/mdd_eo_cv/epochs/` 中的"
        "已接受 120 s 静息态 epoch；cohort 标签来自各数据集的 `recordings.csv`。")
    add("- 每个 recording 的每个通道、每个频段，用 Welch（`nperseg=500`, boxcar, "
        f"{SFREQ:.0f} Hz, 0.5–40 Hz）计算 specific 与 coherent 的绝对功率，"
        "coherent 占比 = P_coh / (P_spec + P_coh)。")
    add("- 先对同一 recording 的 22 个导联取均值，再对同一被试的多个 recording "
        "取均值，得到被试级占比；组间比较在被试级进行。")
    add("- 统计检验：双侧 Mann–Whitney U；BH-FDR 校正分别在"
        "（a）每个数据集的全部 5 频段 × 4 阈值（20 个检验，`p_fdr_all_bands`）"
        "与（b）每个数据集的单一频段 4 个阈值（`p_fdr_within_band`）内进行；"
        "效应量为 Cohen's d（Control − MDD）和 rank-biserial 相关；"
        "均值差的 95% CI 使用标准误（与参考图一致）。")
    add(f"- 可用相位门限：{', '.join(PHASE_LABELS[p] for p in PHASES)} rad。"
        "MDD 组件缓存未生成 0.01、0.5 和 π rad，因此图中只有四个阈值；"
        "这与 TUAB/TUEP 图的六个阈值不同。")
    add("")

    add("## 2. 样本\n")
    add("| 数据集 | 被试数 | Control | MDD | recordings | 多 recording 被试 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: |")
    for item in metadata:
        add(f"| {item['title']} | {item['n_participants']} | {item['n_control']} | "
            f"{item['n_mdd']} | {item['n_recordings']} | "
            f"{item['multi_recording_participants']} |")
    add("")

    add("## 3. Delta 频段结果\n")
    add("差值为 Control − MDD：负值表示 MDD 的 coherent 占比更高。")
    add("")
    add("| 数据集 | 阈值 | Control 均值 (SE) | MDD 均值 (SE) | Δ [95% CI] | d | "
        "U | p | p_FDR(频段内) | p_FDR(全频段) |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dataset in ("ec", "eo"):
        info = DATASETS[dataset]
        for phase in PHASES:
            row = tests[(tests["dataset"] == dataset) &
                        (tests["phase"] == phase) &
                        (tests["band"] == "delta")].iloc[0]
            ctl = summary[(summary["dataset"] == dataset) &
                          (summary["phase"] == phase) &
                          (summary["band"] == "delta") &
                          (summary["cohort"] == info["control"])].iloc[0]
            mdd = summary[(summary["dataset"] == dataset) &
                          (summary["phase"] == phase) &
                          (summary["band"] == "delta") &
                          (summary["cohort"] == info["mdd"])].iloc[0]
            add(f"| {info['title']} | {PHASE_LABELS[phase]} rad | "
                f"{ctl['share_mean']:.3f} ({ctl['share_se']:.3f}) | "
                f"{mdd['share_mean']:.3f} ({mdd['share_se']:.3f}) | "
                f"{row['delta_control_minus_mdd']:+.3f} "
                f"[{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}] | "
                f"{row['cohens_d']:+.2f} | {row['mannwhitney_u']:.0f} | "
                f"{_format_p(row['p_value'])} | "
                f"{_format_p(row['p_fdr_within_band'])} | "
                f"{_format_p(row['p_fdr_all_bands'])} |")
    add("")

    add("## 4. 全部频段的显著性概览\n")
    add("| 数据集 | 频段 | 显著阈值数 (p_FDR(全频段)<0.05) | Δ 范围 | Cohen's d 范围 |")
    add("| --- | --- | ---: | ---: | ---: |")
    for dataset in ("ec", "eo"):
        info = DATASETS[dataset]
        for band in BAND_NAMES:
            subset = tests[(tests["dataset"] == dataset) & (tests["band"] == band)]
            significant = int((subset["p_fdr_all_bands"] < 0.05).sum())
            add(f"| {info['title']} | {band} | {significant}/{len(subset)} | "
                f"{subset['delta_control_minus_mdd'].min():+.3f} 至 "
                f"{subset['delta_control_minus_mdd'].max():+.3f} | "
                f"{subset['cohens_d'].min():+.2f} 至 {subset['cohens_d'].max():+.2f} |")
    add("")

    add("## 5. 图\n")
    add("- `fig1_mdd_coherent_share_class_difference.png`："
        "五频段 × 四阈值的 Control − MDD 差异（参考 TUAB/TUEP 图的样式）。")
    add("- `fig2_mdd_delta_band_class_difference.png`："
        "仅 delta 频段，并标注频段内 BH-FDR 显著性。")
    add("")

    add("## 6. 解释注意事项\n")
    add("- **不是因果结论**：组间差异可能来自年龄、用药、记录质量或伪迹负荷等"
        "混杂因素；本分析未做这些协变量调整。")
    add("- **coherent 占比不是伪迹比例**：在严格相位门限下，零相位/近零相位的"
        "生理性共享活动也会进入 coherent 分支。")
    add("- **低阈值效应最大**：两组差异在 0.02/0.05/0.1 rad 很大，在 1.0 rad "
        "明显缩小甚至反向；因此不能只报告单一阈值。")
    add("- **样本与数据子集**：分析使用本地可用的 MDD_EC/MDD_EO 组件缓存；"
        "结论仅针对这些数据与已生成的四个相位门限。")
    add("")
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ────────────────────────────────── main ───────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Control vs MDD ECMAD coherent-share class differences "
                    "for MDD_EC and MDD_EO.",
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=tuple(DATASETS), default=list(DATASETS),
        help="Datasets to analyse (default: ec eo).",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/mdd_coherent_share_delta",
        help="Output directory (default: results/mdd_coherent_share_delta).",
    )
    parser.add_argument(
        "--workers", type=int, default=min(16, os.cpu_count() or 1),
        help="Recording-level worker processes (default: min(16, CPU count)).",
    )
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    tables: list[pd.DataFrame] = []
    metadata: list[dict[str, Any]] = []
    for dataset in args.datasets:
        print(f"[{dataset}] recomputing participant coherent shares ...", flush=True)
        table, meta = _load_participant_shares(dataset, args.workers)
        table.to_csv(output / f"participant_band_share_{dataset}.csv", index=False)
        tables.append(table)
        metadata.append(meta)
        print(
            f"[{dataset}] {meta['n_participants']} participants "
            f"({meta['n_control']} Control, {meta['n_mdd']} MDD), "
            f"{meta['n_recordings']} recordings",
            flush=True,
        )
    participants = pd.concat(tables, ignore_index=True)
    participants.to_csv(output / "participant_band_share.csv", index=False)

    summary = _class_summary(participants)
    tests = _class_tests(participants)
    summary.to_csv(output / "coherent_share_summary.csv", index=False)
    tests.to_csv(output / "coherent_share_class_tests.csv", index=False)

    print("drawing figures ...", flush=True)
    _figure_all_bands(summary, tests, output)
    _figure_delta_band(summary, tests, output)
    _write_report(summary, tests, metadata, output)

    run_summary = {
        "script": str(Path(__file__).relative_to(ROOT)),
        "datasets": args.datasets,
        "phases": list(PHASES),
        "phase_radians": PHASE_RADIANS,
        "channels": list(CHANNELS),
        "bands_hz": {band: list(bounds) for band, bounds in BANDS.items()},
        "welch": {"sfreq": SFREQ, "nperseg": NPERSEG, "window": "boxcar"},
        "share_definition": "P_coherent / (P_specific + P_coherent)",
        "difference_definition": "Control - MDD, participant-level 22-channel mean",
        "statistics": {
            "test": "two-sided Mann-Whitney U",
            "fdr": "Benjamini-Hochberg",
            "ci": "mean difference +/- 1.96 * SE",
        },
        "n_workers": args.workers,
        "sample": metadata,
    }
    (output / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )

    print("\nKey delta-band tests (Control - MDD):", flush=True)
    for dataset in args.datasets:
        subset = tests[(tests["dataset"] == dataset) & (tests["band"] == "delta")]
        for row in subset.itertuples():
            print(
                f"  {dataset} {row.phase:>5s} rad: delta={row.delta_control_minus_mdd:+.3f} "
                f"[{row.ci95_low:+.3f}, {row.ci95_high:+.3f}], d={row.cohens_d:+.2f}, "
                f"p={row.p_value:.2e}, p_fdr={row.p_fdr_all_bands:.2e}",
                flush=True,
            )
    print(f"\nWrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
