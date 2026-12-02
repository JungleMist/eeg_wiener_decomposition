#!/usr/bin/env python3
"""Systematic analysis of the 10-fold MDD_EC ECMAD cross-validation.

Reads ``results/mdd_ec_cv`` (produced by ``scripts/run_mdd_ec_cv.py``) and
writes a self-contained analysis bundle to ``<output>/analysis/``:

  performance/  10-fold aggregation, global pooled OOF + holdout-ensemble
                metrics with bootstrap 95% CIs, paired bootstrap tests vs raw,
                Wilcoxon signed-rank + Mann-Whitney tests on per-fold AUROC.
  branches/     specific/coherent branch power share per phase threshold,
                band, region and cohort, plus branch coherence/wPLI purity
                and the model-side (SHAP) branch reliance of combo models.
  effects/      Cohen's d effect sizes (MDD vs Control) for relative band
                power, log absolute band power, coherence/PLV/wPLI, Hjorth
                and spectral-entropy channel statistics, and branch share.
  figures/      publication-style figures.
  report.md     systematic Chinese-language report tying everything together.

Waveform metrics are recomputed from the epochs cache so branch shares use
absolute band powers (the cached features carry only relative powers).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Sans CJK SC",
                                          "Droid Sans Fallback", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.signal.windows import hann
from scipy.stats import mannwhitneyu, rankdata, ttest_ind, wilcoxon
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]

PHASES_ALL = ("g0.02", "g0.05", "g0.1", "g1")
PHASES = PHASES_ALL
PHASE_LABELS = {"g0.02": "0.02", "g0.05": "0.05", "g0.1": "0.1", "g1": "1.0"}
BRANCH_KEYS = tuple(f"{phase}_{bank}" for phase in PHASES for bank in ("specific", "coherent"))
SIGNAL_KEYS = ("raw",) + BRANCH_KEYS
CONDITIONS = ("raw",) + tuple(
    f"{phase}_{bank}" for phase in PHASES for bank in ("specific", "coherent", "combo")
)
METHODS = ("eegnet", "xgboost")
METHOD_LABELS = {"eegnet": "EEGNet", "xgboost": "XGBoost"}
SPLIT_LABELS = {"validation": "开发集OOF", "test": "固定holdout"}
DATASET_INFO = {
    "ec": {"title": "MDD_EC 闭眼静息态", "state": "闭眼", "source": "results/mdd_ec_cv"},
    "eo": {"title": "MDD_EO 睁眼静息态", "state": "睁眼", "source": "results/mdd_eo_cv"},
}

CHANNELS = ("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC3", "T7", "C3", "Cz",
            "CP3", "FC4", "T8", "C4", "CPz", "CP4", "P3", "P4", "Pz", "O1", "O2")
PAIRS = (("Fp1", "Fp2"), ("F3", "F4"), ("F7", "F8"), ("FC3", "FC4"), ("C3", "C4"),
         ("T7", "T8"), ("CP3", "CP4"), ("P3", "P4"), ("O1", "O2"))
PAIR_LABELS = [f"{l}-{r}" for l, r in PAIRS]
REGIONS = {
    "frontal": ("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"),
    "central": ("FC3", "FC4", "C3", "C4", "Cz", "CPz"),
    "temporal": ("T7", "T8"),
    "parietal": ("CP3", "CP4", "P3", "P4", "Pz"),
    "occipital": ("O1", "O2"),
}
REGION_OF = {ch: region for region, channels in REGIONS.items() for ch in channels}
BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
         "beta": (13.0, 30.0), "gamma": (30.0, 40.0)}
BAND_NAMES = tuple(BANDS)
SFREQ = 125.0
NPERSEG_PW = 500        # absolute band power: boxcar Welch, pipeline-consistent
NPERSEG_CONN = 250      # wPLI segments: matches connectivity_features_for_layout
FREQ_BAND = (0.5, 40.0)

COLORS = {"raw": "#4d4d4d", "specific": "#2166ac", "coherent": "#b2182b", "combo": "#1b7837"}
COLORS_PHASE = {"g0.02": "#7f3b08", "g0.05": "#e08214", "g0.1": "#35978f", "g1": "#2166ac"}


def configure(run_config: dict, available: list[str]) -> tuple[tuple[str, ...], str]:
    """Restrict the analysis globals to the phases actually present in a run."""
    global PHASES, BRANCH_KEYS, SIGNAL_KEYS, CONDITIONS
    available = tuple(available)
    phases = tuple(phase for phase in PHASES_ALL
                   if any(condition.startswith(f"{phase}_") for condition in available))
    expected = ("raw",) + tuple(
        f"{phase}_{bank}" for phase in phases for bank in ("specific", "coherent", "combo"))
    if set(available) != set(expected):
        raise ValueError(
            f"Conditions are not a complete phase set. Expected {list(expected)}, "
            f"got {sorted(available)}")
    PHASES = phases
    BRANCH_KEYS = tuple(f"{phase}_{bank}" for phase in phases
                        for bank in ("specific", "coherent"))
    SIGNAL_KEYS = ("raw",) + BRANCH_KEYS
    CONDITIONS = expected
    dataset = run_config.get("dataset", "ec")
    return phases, dataset if dataset in DATASET_INFO else "ec"


# ────────────────────────────── small helpers ──────────────────────────────

def condition_color(condition: str) -> str:
    if condition == "raw":
        return COLORS["raw"]
    bank = condition.rsplit("_", 1)[1]
    return COLORS[bank]


def condition_label(condition: str) -> str:
    if condition == "raw":
        return "Raw"
    phase, bank = condition.rsplit("_", 1)
    return f"{PHASE_LABELS[phase]}rad {bank}"


def md_table(frame: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table without tabulate."""
    def fmt(value):
        if isinstance(value, float):
            if np.isnan(value):
                return "—"
            return floatfmt.format(value)
        return str(value)

    header = "| " + " | ".join(frame.columns) + " |"
    rule = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def stars(p: float) -> str:
    if np.isnan(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (order preserved)."""
    pvals = np.asarray(pvals, dtype=float)
    order = np.argsort(pvals)
    adjusted = np.empty_like(pvals)
    running = 0.0
    m = len(pvals)
    for rank, idx in enumerate(order):
        value = (m - rank) * pvals[idx]
        running = max(running, value)
        adjusted[idx] = min(1.0, running)
    return adjusted


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pvals)
    out[order] = np.clip(adjusted, 0, 1)
    return out


def auroc_score(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(score)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auprc_score(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y)
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    return float(average_precision_score(y, score))


def f1_score_binary(y: np.ndarray, pred: np.ndarray) -> float:
    tp = float(np.sum((y == 1) & (pred == 1)))
    fp = float(np.sum((y == 0) & (pred == 1)))
    fn = float(np.sum((y == 1) & (pred == 0)))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def cohens_d(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    """Cohen's d (pooled SD, MDD minus Control) with normal-approx 95% CI and Welch p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    n1, n0 = len(a), len(b)
    if n1 < 3 or n0 < 3:
        return np.nan, np.nan, np.nan, np.nan
    s = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n0 - 1) * b.var(ddof=1)) / (n1 + n0 - 2))
    if not np.isfinite(s) or s == 0:
        return np.nan, np.nan, np.nan, np.nan
    d = (a.mean() - b.mean()) / s
    se = np.sqrt((n1 + n0) / (n1 * n0) + d * d / (2 * (n1 + n0)))
    p = float(ttest_ind(a, b, equal_var=False).pvalue)
    return float(d), float(d - 1.96 * se), float(d + 1.96 * se), p


# ───────────────────────── Part 1: model performance ───────────────────────

def load_fold_metrics(summary_dir: Path) -> pd.DataFrame:
    folds = pd.read_csv(summary_dir / "fold_metrics.csv")
    folds["fold"] = folds["fold"].astype(int)
    return folds


def fold_summary_table(folds: pd.DataFrame) -> pd.DataFrame:
    metrics = ["auroc", "auprc", "f1", "balanced_accuracy", "accuracy"]
    rows = []
    for (method, condition, split), group in folds.groupby(["method", "condition", "split"]):
        row = {"method": method, "condition": condition, "split": split, "n_folds": len(group)}
        for metric in metrics:
            values = group[metric].to_numpy(float)
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_sd"] = values.std(ddof=1)
            row[f"{metric}_min"] = values.min()
            row[f"{metric}_max"] = values.max()
        rows.append(row)
    return pd.DataFrame(rows)


def global_metrics_table(aligned: dict, n_boot: int, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Point estimates + percentile bootstrap CIs for OOF and holdout-ensemble metrics."""
    rows = []
    boot_cache = {}
    for key, data in aligned.items():
        method, split = key
        y, proba, pred = data["y"], data["proba"], data["pred"]
        n = len(y)
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_cache[key] = idx
        for ci, condition in enumerate(CONDITIONS):
            s, p = proba[:, ci], pred[:, ci]
            point = {"auroc": auroc_score(y, s), "auprc": auprc_score(y, s),
                     "f1": f1_score_binary(y, p)}
            boot = {"auroc": np.empty(n_boot), "auprc": np.empty(n_boot), "f1": np.empty(n_boot)}
            for rep in range(n_boot):
                sample = idx[rep]
                ys, ss, ps = y[sample], s[sample], p[sample]
                boot["auroc"][rep] = auroc_score(ys, ss)
                boot["auprc"][rep] = auprc_score(ys, ss)
                boot["f1"][rep] = f1_score_binary(ys, ps)
            row = {"method": method, "split": split, "condition": condition, "n": n,
                   "n_mdd": int(y.sum()), "n_control": int(n - y.sum()),
                   "prevalence_mdd": float(y.mean())}
            for metric in ("auroc", "auprc", "f1"):
                vals = boot[metric][np.isfinite(boot[metric])]
                row[metric] = point[metric]
                row[f"{metric}_ci_lo"], row[f"{metric}_ci_hi"] = np.percentile(vals, [2.5, 97.5])
                row[f"{metric}_boot_sd"] = vals.std(ddof=1)
            rows.append(row)
    return pd.DataFrame(rows), boot_cache


def bootstrap_delta_vs_raw(aligned: dict, boot_cache: dict) -> pd.DataFrame:
    """Paired bootstrap of condition-minus-raw metric deltas on identical resamples."""
    rows = []
    for key, data in aligned.items():
        method, split = key
        y, proba, pred = data["y"], data["proba"], data["pred"]
        idx = boot_cache[key]
        raw_ci = CONDITIONS.index("raw")
        for ci, condition in enumerate(CONDITIONS):
            if condition == "raw":
                continue
            s, p = proba[:, ci], pred[:, ci]
            s0, p0 = proba[:, raw_ci], pred[:, raw_ci]
            deltas = {"auroc": np.empty(len(idx)), "auprc": np.empty(len(idx)), "f1": np.empty(len(idx))}
            for rep, sample in enumerate(idx):
                ys = y[sample]
                deltas["auroc"][rep] = auroc_score(ys, s[sample]) - auroc_score(ys, s0[sample])
                deltas["auprc"][rep] = auprc_score(ys, s[sample]) - auprc_score(ys, s0[sample])
                deltas["f1"][rep] = f1_score_binary(ys, p[sample]) - f1_score_binary(ys, p0[sample])
            row = {"method": method, "split": split, "condition": condition}
            for metric in ("auroc", "auprc", "f1"):
                point = (auroc_score(y, s) - auroc_score(y, s0)) if metric == "auroc" else (
                    (auprc_score(y, s) - auprc_score(y, s0)) if metric == "auprc" else
                    (f1_score_binary(y, p) - f1_score_binary(y, p0)))
                vals = deltas[metric]
                vals = vals[np.isfinite(vals)]
                lo, hi = np.percentile(vals, [2.5, 97.5])
                p_two = 2 * min((vals <= 0).mean(), (vals >= 0).mean())
                p_two = min(1.0, p_two)
                p_two = max(p_two, 1 / (len(vals) + 1))
                row[f"delta_{metric}"] = point
                row[f"delta_{metric}_ci_lo"] = lo
                row[f"delta_{metric}_ci_hi"] = hi
                row[f"delta_{metric}_p_boot"] = p_two
            rows.append(row)
    frame = pd.DataFrame(rows)
    for (method, split), group in frame.groupby(["method", "split"]):
        for metric in ("auroc", "auprc", "f1"):
            mask = (frame.method == method) & (frame.split == split)
            frame.loc[mask, f"delta_{metric}_p_holm"] = holm_adjust(
                frame.loc[mask, f"delta_{metric}_p_boot"].to_numpy())
    return frame


def wilcoxon_tables(folds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-fold AUROC: signed-rank (paired, primary) + Mann-Whitney (unpaired sensitivity)."""
    vs_raw, pairwise = [], []
    for method in METHODS:
        for split in ("validation", "test"):
            table = folds[(folds.method == method) & (folds.split == split)]
            matrix = table.pivot(index="fold", columns="condition", values="auroc")[list(CONDITIONS)]
            for condition in CONDITIONS:
                if condition == "raw":
                    continue
                diff = matrix[condition] - matrix["raw"]
                stat = wilcoxon(matrix[condition], matrix["raw"], alternative="two-sided")
                ranks = np.abs(diff.to_numpy()).argsort().argsort() + 1  # ties handled loosely
                pos = ranks[diff.to_numpy() > 0].sum()
                neg = ranks[diff.to_numpy() < 0].sum()
                r_rb = (pos - neg) / (pos + neg) if (pos + neg) else np.nan
                mw = mannwhitneyu(matrix[condition], matrix["raw"], alternative="two-sided")
                vs_raw.append({
                    "method": method, "split": split, "condition": condition,
                    "mean_delta_auroc": diff.mean(), "sd_delta_auroc": diff.std(ddof=1),
                    "wins_vs_raw": int((diff > 0).sum()), "n_folds": len(diff),
                    "wilcoxon_p": stat.pvalue, "rank_biserial_r": r_rb,
                    "mannwhitney_p": mw.pvalue,
                })
            for i, cond_a in enumerate(CONDITIONS):
                for cond_b in CONDITIONS[i + 1:]:
                    diff = matrix[cond_a] - matrix[cond_b]
                    stat = wilcoxon(matrix[cond_a], matrix[cond_b], alternative="two-sided")
                    pairwise.append({
                        "method": method, "split": split, "condition_a": cond_a,
                        "condition_b": cond_b, "mean_delta_auroc": diff.mean(),
                        "median_delta_auroc": diff.median(),
                        "wins_a": int((diff > 0).sum()), "n_folds": len(diff),
                        "wilcoxon_p": stat.pvalue,
                    })
    vs_raw = pd.DataFrame(vs_raw)
    for (method, split), group in vs_raw.groupby(["method", "split"]):
        mask = (vs_raw.method == method) & (vs_raw.split == split)
        vs_raw.loc[mask, "wilcoxon_p_holm"] = holm_adjust(vs_raw.loc[mask, "wilcoxon_p"].to_numpy())
        vs_raw.loc[mask, "mannwhitney_p_holm"] = holm_adjust(
            vs_raw.loc[mask, "mannwhitney_p"].to_numpy())
    pairwise = pd.DataFrame(pairwise)
    for (method, split), group in pairwise.groupby(["method", "split"]):
        mask = (pairwise.method == method) & (pairwise.split == split)
        pairwise.loc[mask, "wilcoxon_p_holm"] = holm_adjust(
            pairwise.loc[mask, "wilcoxon_p"].to_numpy())
    return vs_raw, pairwise


# ───────────────────── Part 2/3: waveform-derived metrics ──────────────────

def band_masks(freqs: np.ndarray) -> dict[str, np.ndarray]:
    lo, hi = FREQ_BAND
    inside = (freqs >= lo) & (freqs <= hi)
    return {name: ((freqs >= f_lo) & (freqs <= f_hi) & inside)
            for name, (f_lo, f_hi) in BANDS.items()}


def _waveform_metrics(job: tuple):
    """Absolute band power, branch share and wPLI for one recording cache file."""
    path, signal_keys = job
    with np.load(path) as data:
        n_epochs = len(data["starts"])
        signals = {key: data[key].astype(np.float64) for key in signal_keys if key in data.files}
        if any(signals[key].shape[0] != n_epochs for key in signal_keys if key in signals):
            raise ValueError(f"Epoch-count mismatch in {path}")

    # Absolute band power per signal: mean over epochs of Welch trapezoid power.
    pw = {key: np.zeros((len(CHANNELS), len(BANDS))) for key in signal_keys}
    # wPLI per signal: (pairs, bands), epoch-averaged.
    wpli = {key: np.zeros((len(PAIRS), len(BANDS))) for key in signal_keys}

    freqs_p = np.fft.rfftfreq(NPERSEG_PW, d=1 / SFREQ)
    pw_masks = band_masks(freqs_p)
    freqs_c = np.fft.rfftfreq(NPERSEG_CONN, d=1 / SFREQ)
    conn_masks = band_masks(freqs_c)
    step = NPERSEG_CONN // 2
    win = hann(NPERSEG_CONN, sym=False)
    left_idx = np.array([CHANNELS.index(l) for l, _ in PAIRS])
    right_idx = np.array([CHANNELS.index(r) for _, r in PAIRS])

    for epoch in range(n_epochs):
        for key, arr in signals.items():
            sig = arr[epoch]
            _, psd = welch(sig, fs=SFREQ, nperseg=NPERSEG_PW, window="boxcar", axis=-1)
            for bi, name in enumerate(BAND_NAMES):
                mask = pw_masks[name]
                pw[key][:, bi] += np.trapezoid(psd[:, mask], freqs_p[mask], axis=-1)
            starts = np.arange(0, sig.shape[1] - NPERSEG_CONN + 1, step)
            seg = sig[:, starts[:, None] + np.arange(NPERSEG_CONN)]
            seg = (seg - seg.mean(axis=-1, keepdims=True)) * win
            spec = np.fft.rfft(seg, axis=-1)  # (ch, seg, freq)
            cross = spec[left_idx] * np.conj(spec[right_idx])  # (pair, seg, freq)
            im = cross.imag
            for bi, name in enumerate(BAND_NAMES):
                mask = conn_masks[name]
                if not mask.any():
                    continue
                values = im[:, :, mask]
                # wPLI = |E[Im(Sxy)]| / E[|Im(Sxy)|] over all (segment, freq) in band.
                numerator = np.abs(values.sum(axis=(1, 2)))
                denominator = np.abs(values).sum(axis=(1, 2))
                wpli[key][:, bi] += numerator / (denominator + 1e-30)

    for key in signal_keys:
        pw[key] /= n_epochs
        wpli[key] /= n_epochs

    record = {"power": pw, "wpli": wpli}
    return record


def waveform_worker(args):
    path, recording_id, participant_id, cohort, label, signal_keys, phases = args
    try:
        record = _waveform_metrics((path, signal_keys))
    except Exception as error:  # pragma: no cover
        raise RuntimeError(f"Failed on {path}: {error}") from error
    flat = {"recording_id": recording_id, "participant_id": participant_id,
            "cohort": cohort, "label": label}
    for key, table in record["power"].items():
        for bi, band in enumerate(BAND_NAMES):
            for ci, channel in enumerate(CHANNELS):
                flat[f"lp_{key}_{channel}_{band}"] = np.log10(table[ci, bi] + 1e-30)
    for phase in phases:
        spec = record["power"][f"{phase}_specific"]
        coh = record["power"][f"{phase}_coherent"]
        share = coh / (spec + coh + 1e-30)
        for bi, band in enumerate(BAND_NAMES):
            for ci, channel in enumerate(CHANNELS):
                flat[f"share_{phase}_{channel}_{band}"] = share[ci, bi]
    for key, table in record["wpli"].items():
        for bi, band in enumerate(BAND_NAMES):
            for pi, pair in enumerate(PAIR_LABELS):
                flat[f"wpli_{key}_{pair}_{band}"] = table[pi, bi]
    return flat


def build_waveform_table(output: Path, workers: int, signal_keys: tuple[str, ...],
                         phases: tuple[str, ...]) -> pd.DataFrame:
    records = pd.read_csv(output / "recordings.csv")
    records = records.loc[records.n_epochs > 0]
    jobs = [(output / "epochs" / f"{row.recording_id}.npz", row.recording_id,
             row.participant_id, row.cohort, int(row.label), signal_keys, phases)
            for row in records.itertuples()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(waveform_worker, jobs, chunksize=4))
    return pd.DataFrame(rows)


def attach_feature_columns(wave: pd.DataFrame, output: Path, feature_names: list[str],
                           signal_keys: tuple[str, ...]) -> pd.DataFrame:
    """Append pipeline feature values (relative power, coh/plv, Hjorth, entropy)."""
    if len(feature_names) != 333:
        raise ValueError(f"Expected 333 feature names, got {len(feature_names)}")
    parsed = []
    for index, name in enumerate(feature_names):
        if name.startswith("asym_"):
            continue
        if name.endswith("_power"):
            channel, band, _ = name.split("_", 2)
            parsed.append((index, f"rel_{{key}}_{channel}_{band}"))
        elif name.startswith(("coh_", "plv_")):
            metric, left, right, band = name.split("_")
            parsed.append((index, f"{metric}_{{key}}_{left}-{right}_{band}"))
        elif "hjorth_" in name:
            channel, stat = name.split("_", 1)
            parsed.append((index, f"{stat}_{{key}}_{channel}"))
        elif name.endswith("spectral_entropy"):
            channel = name.split("_", 1)[0]
            parsed.append((index, f"sentropy_{{key}}_{channel}"))
        else:
            raise ValueError(f"Unrecognised feature name: {name}")

    feature_rows = {}
    for recording_id in wave.recording_id:
        with np.load(output / "features" / f"{recording_id}.npz") as data:
            flat = {}
            for key in signal_keys:
                values = data[key].mean(axis=0)  # epoch mean
                for index, template in parsed:
                    flat[template.format(key=key)] = values[index]
            feature_rows[recording_id] = flat
    features = pd.DataFrame.from_dict(feature_rows, orient="index")
    return wave.join(features, on="recording_id")


def participant_level(wave: pd.DataFrame) -> pd.DataFrame:
    prefixes = ("lp_", "share_", "wpli_", "rel_", "coh_", "plv_", "hjorth_", "sentropy_")
    metric_cols = [c for c in wave.columns if c.startswith(prefixes)]
    return (wave.groupby(["participant_id", "cohort", "label"], as_index=False)[metric_cols]
                .mean())


# ───────────────────────────── analysis drivers ────────────────────────────

def branch_tables(participants: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Branch power share aggregated by band, region and channel."""
    # by band
    rows = []
    for phase in PHASES:
        for band in BAND_NAMES:
            cols = [f"share_{phase}_{ch}_{band}" for ch in CHANNELS]
            for label, group in (("all", participants), ("Control", participants[participants.cohort == "Control"]),
                                 ("MDD", participants[participants.cohort == "MDD"])):
                values = group[cols].to_numpy(float)
                rows.append({"phase": phase, "band": band, "cohort": label,
                             "share_mean": float(np.nanmean(values)),
                             "share_sd": float(np.nanstd(values, ddof=1)),
                             "share_across_channels_sd": float(values.mean(axis=0).std(ddof=1))})
    by_band = pd.DataFrame(rows)

    # by region
    rows = []
    for phase in PHASES:
        for region, channels in REGIONS.items():
            for band in BAND_NAMES:
                cols = [f"share_{phase}_{ch}_{band}" for ch in channels]
                for label, group in (("all", participants),
                                     ("Control", participants[participants.cohort == "Control"]),
                                     ("MDD", participants[participants.cohort == "MDD"])):
                    values = group[cols].to_numpy(float)
                    rows.append({"phase": phase, "region": region, "band": band, "cohort": label,
                                 "share_mean": float(np.nanmean(values)),
                                 "share_sd": float(np.nanstd(values, ddof=1))})
    by_region = pd.DataFrame(rows)

    # by channel (pooled cohorts)
    rows = []
    for phase in PHASES:
        for channel in CHANNELS:
            for band in BAND_NAMES:
                values = participants[f"share_{phase}_{channel}_{band}"].to_numpy(float)
                rows.append({"phase": phase, "channel": channel, "region": REGION_OF[channel],
                             "band": band, "share_mean": float(np.nanmean(values)),
                             "share_sd": float(np.nanstd(values, ddof=1))})
    by_channel = pd.DataFrame(rows)
    return by_band, by_region, by_channel


def branch_coherence_tables(participants: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pipeline coherence/PLV of each branch signal: branch-purity check."""
    rows, rows_plv = [], []
    for key in SIGNAL_KEYS:
        for band in BAND_NAMES:
            for label, group in (("all", participants),
                                 ("Control", participants[participants.cohort == "Control"]),
                                 ("MDD", participants[participants.cohort == "MDD"])):
                cols = [f"coh_{key}_{pair}_{band}" for pair in PAIR_LABELS]
                values = group[cols].to_numpy(float)
                rows.append({"signal": key, "band": band, "cohort": label,
                             "coh_mean": float(np.nanmean(values)),
                             "coh_across_pairs_sd": float(np.nanmean(values, axis=0).std(ddof=1))})
                cols = [f"plv_{key}_{pair}_{band}" for pair in PAIR_LABELS]
                values = group[cols].to_numpy(float)
                rows_plv.append({"signal": key, "band": band, "cohort": label,
                                 "plv_mean": float(np.nanmean(values)),
                                 "plv_across_pairs_sd": float(np.nanmean(values, axis=0).std(ddof=1))})
    return pd.DataFrame(rows), pd.DataFrame(rows_plv)


def shap_branch_reliance(summary_dir: Path) -> pd.DataFrame:
    """Within each combo model, how much SHAP mass falls on each component bank."""
    items = pd.read_csv(summary_dir / "shap_item_comparison.csv")
    items = items[items.condition.str.endswith("_combo")]
    rows = []
    for (method, condition), group in items.groupby(["method", "condition"]):
        totals = group.groupby("component").mean_abs_shap.sum()
        grand = totals.sum()
        phase = condition.rsplit("_", 1)[0]
        for component in ("specific", "coherent"):
            if component not in totals:
                continue
            item_sd = group.loc[group.component == component, "sd_fold_mean_abs_shap"].to_numpy()
            total_sd = float(np.sqrt((item_sd ** 2).sum()))
            rows.append({"method": method, "condition": condition, "phase": phase,
                         "component": component, "shap_sum": float(totals[component]),
                         "shap_share": float(totals[component] / grand),
                         "shap_share_sd_approx": float(total_sd / grand),
                         "n_items": int((group.component == component).sum())})
    return pd.DataFrame(rows)


def parse_shap_item(method: str, item: str) -> tuple[str, str, str]:
    """Map a SHAP item name to (region, band, channel-or-pair)."""
    if method == "eegnet":
        return REGION_OF.get(item, "unknown"), "broadband", item
    if item.startswith("asym_"):
        _, left, right, band = item.split("_", 3)
        return "interhemispheric", band, f"{left}-{right}"
    if item.startswith(("coh_", "plv_")):
        _, pair, band = item.split("_", 2)
        return "interhemispheric", band, pair
    parts = item.split("_")
    channel = parts[0]
    band = next((name for name in BAND_NAMES if name in parts[1:]), "broadband")
    return REGION_OF.get(channel, "unknown"), band, channel


def shap_combo_region_band(summary_dir: Path) -> pd.DataFrame:
    """SHAP mass of combo models split by band / region / region x band."""
    items = pd.read_csv(summary_dir / "shap_item_comparison.csv")
    combo = items[items.condition.str.endswith("_combo")].copy()
    rows = []
    for (method, condition, component), group in combo.groupby(
            ["method", "condition", "component"], sort=False):
        phase = condition.rsplit("_", 1)[0]
        parsed = [parse_shap_item(method, item) for item in group.base_item]
        frame = group.assign(region=[p[0] for p in parsed],
                             band=[p[1] for p in parsed])
        total = frame.mean_abs_shap.sum()
        if not np.isfinite(total) or total <= 0:
            continue
        for dimension, keys in (("band", ["band"]), ("region", ["region"]),
                                ("region_band", ["region", "band"])):
            grouped = frame.groupby(keys, sort=False).mean_abs_shap.agg(["sum", "size"])
            for level, values in grouped.iterrows():
                level = level if isinstance(level, tuple) else (level,)
                region, band = (level[0], "") if dimension == "region" else (
                    ("", level[0]) if dimension == "band" else level)
                rows.append({"method": method, "condition": condition, "phase": phase,
                             "component": component, "dimension": dimension,
                             "region": region, "band": band,
                             "shap_sum": float(values["sum"]),
                             "shap_share": float(values["sum"] / total),
                             "n_items": int(values["size"])})
    return pd.DataFrame(rows)


def effect_size_table(participants: pd.DataFrame, columns: list[str], family: str) -> pd.DataFrame:
    rows = []
    mdd = participants[participants.cohort == "MDD"]
    ctl = participants[participants.cohort == "Control"]
    for column in columns:
        d, lo, hi, p = cohens_d(mdd[column].to_numpy(float), ctl[column].to_numpy(float))
        rows.append({"family": family, "metric": column, "cohens_d": d, "d_ci_lo": lo,
                     "d_ci_hi": hi, "welch_p": p,
                     "mean_mdd": float(mdd[column].mean()), "mean_control": float(ctl[column].mean()),
                     "sd_mdd": float(mdd[column].std()), "sd_control": float(ctl[column].std()),
                     "n_mdd": len(mdd), "n_control": len(ctl)})
    frame = pd.DataFrame(rows)
    frame["p_fdr_bh"] = benjamini_hochberg(frame.welch_p.to_numpy())
    return frame.sort_values("cohens_d", key=np.abs, ascending=False)


# ──────────────────────────────── figures ──────────────────────────────────

def fig_fold_auroc(folds: pd.DataFrame, figures: Path) -> None:
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, method in zip(axes, METHODS):
        subset = folds[(folds.method == method) & (folds.split == "test")]
        order = [c for c in CONDITIONS]
        data = [subset[subset.condition == c].auroc.to_numpy(float) for c in order]
        positions = np.arange(len(order))
        for pos, values, condition in zip(positions, data, order):
            ax.scatter(np.full(len(values), pos) + rng.uniform(-0.12, 0.12, len(values)),
                       values, s=18, color=condition_color(condition), alpha=0.75, zorder=3)
        bp = ax.boxplot(data, positions=positions, widths=0.55, showfliers=False,
                        patch_artist=True, medianprops={"color": "black", "lw": 1.4}, zorder=2)
        for patch in bp["boxes"]:
            patch.set(facecolor="none", edgecolor="#888888")
        raw_mean = data[0].mean()
        ax.axhline(raw_mean, color="#4d4d4d", ls="--", lw=1)
        ax.set_xticks(positions)
        ax.set_xticklabels([condition_label(c) for c in order], rotation=55, ha="right", fontsize=8)
        ax.set_title(f"{METHOD_LABELS[method]} — 每折固定 holdout AUROC (n=10 folds)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("AUROC")
    fig.tight_layout()
    fig.savefig(figures / "fig1_fold_test_auroc.png", dpi=160)
    plt.close(fig)


def fig_global_ci(global_metrics: pd.DataFrame, figures: Path) -> None:
    for split, name, title in (("test", "fig2_holdout_ensemble_ci", "固定 holdout(10折模型集成)"),
                               ("validation", "fig3_oof_ci", "开发集 pooled OOF")):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
        for ax, method in zip(axes, METHODS):
            subset = global_metrics[(global_metrics.method == method) &
                                    (global_metrics.split == split)].set_index("condition").loc[list(CONDITIONS)]
            y = np.arange(len(subset))
            for yi, (condition, row) in enumerate(subset.iterrows()):
                ax.errorbar(row.auroc, yi,
                            xerr=[[row.auroc - row.auroc_ci_lo], [row.auroc_ci_hi - row.auroc]],
                            fmt="o", ms=4.5, capsize=2.5, lw=1, ecolor="#555555",
                            color=condition_color(condition))
            raw = subset.loc["raw", "auroc"]
            ax.axvline(raw, color="#4d4d4d", ls="--", lw=1)
            ax.set_yticks(y)
            ax.set_yticklabels([condition_label(c) for c in subset.index], fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel("AUROC (bootstrap 95% CI)")
            ax.set_title(f"{METHOD_LABELS[method]} — {title}")
            ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures / f"{name}.png", dpi=160)
        plt.close(fig)


def fig_branch_share_band(by_band: pd.DataFrame, figures: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    x = np.arange(len(PHASES))
    for ax, cohort in zip(axes, ("Control", "MDD")):
        for band in BAND_NAMES:
            values = [by_band[(by_band.phase == p) & (by_band.band == band) &
                              (by_band.cohort == cohort)].share_mean.iloc[0] for p in PHASES]
            ax.plot(x, values, marker="o", ms=4, label=band)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{PHASE_LABELS[p]} rad" for p in PHASES])
        ax.set_title(f"coherent 分支功率占比 — {cohort}")
        ax.set_xlabel("phase gate 阈值")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("coherent share = P_coh/(P_spec+P_coh)")
    axes[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(figures / "fig4_branch_share_band.png", dpi=160)
    plt.close(fig)


def fig_branch_share_heatmap(by_channel: pd.DataFrame, figures: Path) -> None:
    fig, axes = plt.subplots(1, len(PHASES), figsize=(4.2 * len(PHASES), 7.5), sharey=True)
    cmap = "magma"
    for ax, phase in zip(np.atleast_1d(axes), PHASES):
        subset = by_channel[by_channel.phase == phase]
        matrix = subset.pivot(index="channel", columns="band", values="share_mean").loc[
            list(CHANNELS), list(BAND_NAMES)]
        im = ax.imshow(matrix.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(len(BAND_NAMES)))
        ax.set_xticklabels(BAND_NAMES, rotation=45, fontsize=8)
        ax.set_yticks(range(len(CHANNELS)))
        ax.set_yticklabels(CHANNELS, fontsize=7)
        ax.set_title(f"phase = {PHASE_LABELS[phase]} rad")
    fig.colorbar(im, ax=list(np.atleast_1d(axes)), shrink=0.75, label="coherent share")
    fig.suptitle("分支功率占比: 通道 × 频段 (全被试平均)")
    fig.savefig(figures / "fig5_branch_share_channel_band.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_branch_share_region(by_region: pd.DataFrame, figures: Path) -> None:
    regions = list(REGIONS)
    fig, axes = plt.subplots(1, len(PHASES), figsize=(4.2 * len(PHASES), 4.2), sharey=True)
    for ax, phase in zip(np.atleast_1d(axes), PHASES):
        subset = by_region[(by_region.phase == phase) & (by_region.cohort == "all")]
        matrix = subset.pivot(index="region", columns="band", values="share_mean").loc[
            regions, list(BAND_NAMES)]
        im = ax.imshow(matrix.to_numpy(), aspect="auto", cmap="magma", vmin=0, vmax=1)
        ax.set_xticks(range(len(BAND_NAMES)))
        ax.set_xticklabels(BAND_NAMES, rotation=45, fontsize=8)
        ax.set_yticks(range(len(regions)))
        ax.set_yticklabels(regions, fontsize=8)
        for i in range(len(regions)):
            for j in range(len(BAND_NAMES)):
                ax.text(j, i, f"{matrix.to_numpy()[i, j]:.2f}", ha="center", va="center",
                        color="white" if matrix.to_numpy()[i, j] < 0.6 else "black", fontsize=7)
        ax.set_title(f"phase = {PHASE_LABELS[phase]} rad")
    fig.colorbar(im, ax=list(np.atleast_1d(axes)), shrink=0.8)
    fig.suptitle("分支功率占比: 脑区 × 频段")
    fig.savefig(figures / "fig6_branch_share_region_band.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_branch_coherence(by_coh: pd.DataFrame, figures: Path) -> None:
    order = [("raw", "Raw")] + [(f"{p}_specific", f"{PHASE_LABELS[p]}rad specific") for p in PHASES] + \
            [(f"{p}_coherent", f"{PHASE_LABELS[p]}rad coherent") for p in PHASES]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(BAND_NAMES))
    width = 0.8 / len(order)
    for i, (key, label) in enumerate(order):
        values = [by_coh[(by_coh.signal == key) & (by_coh.band == b) &
                         (by_coh.cohort == "all")].coh_mean.iloc[0] for b in BAND_NAMES]
        color = "#4d4d4d" if key == "raw" else (
            COLORS["specific"] if key.endswith("specific") else COLORS["coherent"])
        alpha = 1.0 if key == "raw" else 0.35 + 0.65 * PHASES.index(
            key.split("_")[0]) / max(len(PHASES) - 1, 1)
        ax.bar(x + i * width - 0.4 + width / 2, values, width, label=label, color=color, alpha=alpha)
    ax.set_xticks(x)
    ax.set_xticklabels(BAND_NAMES)
    ax.set_ylabel("组内平均 homotopic coherence")
    ax.set_title("分支信号纯度: 各分支的同伦电极对 coherence (全被试平均)")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "fig7_branch_coherence.png", dpi=160)
    plt.close(fig)


def fig_d_heatmap(effects: pd.DataFrame, columns: list[str], rows: list[str], title: str,
                  path: Path, vmin: float = -0.8, vmax: float = 0.8, cmap: str = "RdBu_r"):
    values = np.full((len(rows), len(columns)), np.nan)
    lookup = effects.set_index("metric").cohens_d
    for j, column in enumerate(columns):
        for i, row in enumerate(rows):
            metric = f"{column}_{row}"
            if metric in lookup.index:
                values[i, j] = lookup.loc[metric]
    fig, ax = plt.subplots(figsize=(1.1 * len(columns) + 2.5, 0.35 * len(rows) + 2))
    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels(columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=8)
    for i in range(len(rows)):
        for j in range(len(columns)):
            if np.isfinite(values[i, j]):
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="black" if abs(values[i, j]) < vmax * 0.7 else "white")
    fig.colorbar(im, ax=ax, shrink=0.85, label="Cohen's d (MDD − Control)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_d_bandpower(d_power: pd.DataFrame, figures: Path) -> None:
    columns = [f"rel_raw_{ch}" for ch in CHANNELS]
    fig_d_heatmap(d_power, columns, list(BAND_NAMES),
                  "相对波段功率 Cohen's d (Raw) — 通道 × 频段",
                  figures / "fig8_d_bandpower_channels.png", vmin=-1.4, vmax=1.4)


def fig_d_connectivity(d_conn: pd.DataFrame, figures: Path) -> None:
    for metric, fname in (("wpli_raw", "fig9a_d_wpli_pairs.png"),
                          ("coh_raw", "fig9b_d_coh_pairs.png"),
                          ("plv_raw", "fig9c_d_plv_pairs.png")):
        columns = [f"{metric}_{pair}" for pair in PAIR_LABELS]
        fig_d_heatmap(d_conn, columns, list(BAND_NAMES),
                      f"{metric.split('_')[0].upper()} Cohen's d (Raw) — 同伦对 × 频段",
                      figures / fname, vmin=-0.8, vmax=0.8)


def fig_group_band_power(participants: pd.DataFrame, figures: Path) -> None:
    regions = list(REGIONS)
    fig, axes = plt.subplots(1, len(BAND_NAMES), figsize=(3.1 * len(BAND_NAMES), 4.2), sharey=True)
    width = 0.38
    for ax, band in zip(axes, BAND_NAMES):
        for offset, (cohort, color) in enumerate((("Control", "#4393c3"), ("MDD", "#d6604d"))):
            group = participants[participants.cohort == cohort]
            values = [np.nanmean(group[[f"rel_raw_{ch}_{band}" for ch in REGIONS[r]]].to_numpy(float))
                      for r in regions]
            ax.bar(np.arange(len(regions)) + (offset - 0.5) * width, values, width,
                   label=cohort, color=color)
        ax.set_xticks(np.arange(len(regions)))
        ax.set_xticklabels(regions, rotation=45, ha="right", fontsize=8)
        ax.set_title(band)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("相对波段功率 (组均值)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Raw 相对波段功率: 脑区 × 频段, Control vs MDD")
    fig.tight_layout()
    fig.savefig(figures / "fig10_group_band_power_region.png", dpi=160)
    plt.close(fig)


def fig_shap_branch_reliance(reliance: pd.DataFrame, figures: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    x = np.arange(len(PHASES))
    for ax, method in zip(axes, METHODS):
        for bank, color in (("specific", COLORS["specific"]), ("coherent", COLORS["coherent"])):
            values = []
            for phase in PHASES:
                row = reliance[(reliance.method == method) & (reliance.phase == phase) &
                               (reliance.component == bank)]
                values.append(row.shap_share.iloc[0] if len(row) else np.nan)
            ax.plot(x, values, marker="o", color=color, label=bank)
        ax.axhline(0.5, color="#999999", ls=":", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{PHASE_LABELS[p]} rad" for p in PHASES])
        ax.set_title(f"{METHOD_LABELS[method]} — combo 模型 SHAP 依赖占比")
        ax.set_xlabel("phase gate 阈值")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("分支 SHAP 占比")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(figures / "fig11_shap_branch_reliance.png", dpi=160)
    plt.close(fig)


def fig_shap_combo_region_band(reliance: pd.DataFrame, figures: Path) -> None:
    """Region x band SHAP share of the XGBoost combo models."""
    subset = reliance[(reliance.method == "xgboost") & (reliance.dimension == "region_band")]
    if subset.empty:
        return
    regions = [region for region in REGIONS] + ["interhemispheric", "unknown"]
    bands = list(BAND_NAMES) + ["broadband"]
    fig, axes = plt.subplots(2, len(PHASES), figsize=(4.1 * len(PHASES), 7.4),
                             sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for row, component in enumerate(("specific", "coherent")):
        for col, phase in enumerate(PHASES):
            ax = axes[row, col]
            matrix = np.zeros((len(regions), len(bands)))
            cells = subset[(subset.phase == phase) & (subset.component == component)]
            for cell in cells.itertuples():
                if cell.region in regions and cell.band in bands:
                    matrix[regions.index(cell.region), bands.index(cell.band)] = cell.shap_share
            im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0)
            ax.set_xticks(range(len(bands)))
            ax.set_xticklabels(bands, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(regions)))
            ax.set_yticklabels(regions if col == 0 else [], fontsize=7)
            ax.set_title(f"{component} — {PHASE_LABELS[phase]} rad", fontsize=8)
    fig.colorbar(im, ax=list(axes.ravel()), shrink=0.7, label="combo SHAP 占比")
    fig.suptitle("XGBoost combo 模型的 SHAP 质量:脑区 × 频段")
    fig.savefig(figures / "fig12_shap_combo_region_band.png", dpi=160,
                bbox_inches="tight")
    plt.close(fig)


# ──────────────────────────────── report ───────────────────────────────────

def write_report(analysis: Path, ctx: dict) -> None:
    folds: pd.DataFrame = ctx["folds"]
    fold_summary: pd.DataFrame = ctx["fold_summary"]
    global_metrics: pd.DataFrame = ctx["global_metrics"]
    deltas: pd.DataFrame = ctx["deltas"]
    vs_raw: pd.DataFrame = ctx["vs_raw"]
    pairwise: pd.DataFrame = ctx["pairwise"]
    by_band: pd.DataFrame = ctx["by_band"]
    by_region: pd.DataFrame = ctx["by_region"]
    by_channel: pd.DataFrame = ctx["by_channel"]
    branch_coh: pd.DataFrame = ctx["branch_coh"]
    branch_plv: pd.DataFrame = ctx["branch_plv"]
    reliance: pd.DataFrame = ctx["reliance"]
    shap_regions: pd.DataFrame = ctx["shap_regions"]
    d_power: pd.DataFrame = ctx["d_power"]
    d_logpower: pd.DataFrame = ctx["d_logpower"]
    d_conn: pd.DataFrame = ctx["d_conn"]
    d_stats: pd.DataFrame = ctx["d_stats"]
    d_share: pd.DataFrame = ctx["d_share"]
    participants: pd.DataFrame = ctx["participants"]
    run_config: dict = ctx["run_config"]
    dataset = ctx.get("dataset", "ec")
    info = DATASET_INFO[dataset]
    state = info["state"]

    phases = list(PHASES)
    first, last = phases[0], phases[-1]
    middle = phases[len(phases) // 2]
    selected_phases = [phase for phase in (first, middle, last)
                       if phase in phases]
    n_folds = int(folds.fold.nunique())
    n_total = len(participants)
    n_mdd = int((participants.cohort == "MDD").sum())
    n_ctl = n_total - n_mdd
    holdout_n = int(global_metrics[(global_metrics.method == "xgboost") &
                                   (global_metrics.split == "test")].n.iloc[0])
    n_conditions = len(CONDITIONS)
    n_vs_raw = n_conditions - 1
    n_pairs = n_conditions * (n_conditions - 1) // 2

    lines = []
    add = lines.append

    add(f"# {info['title']} 十折 ECMAD 交叉验证 — 系统性分析报告")
    add("")
    add(f"- 数据来源: `{info['source']}`(由 `scripts/run_mdd_ec_cv.py --dataset {dataset}` 生成),"
        f"配置种子 seed=42。")
    add(f"- 被试: 共 {n_total} 名({state}静息态 EEG,120 s @125 Hz,22 导联;"
        f"MDD {n_mdd} 名,Control {n_ctl} 名;标签 1=MDD,0=健康对照)。")
    add(f"- 评估设计: 分层抽取固定 holdout({holdout_n} 名),其余进入 {n_folds} 折分层交叉验证;"
        f"每折的 validation 为该折留出的开发集被试(pooled 后每个开发集被试恰好出现一次),"
        f"每折的 test 为同一个固定 holdout(衡量不同训练子集带来的模型方差)。")
    add(f"- 处理组(conditions): Raw,以及 {len(phases)} 个相位门限 "
        f"g∈{{{', '.join(PHASE_LABELS[p] for p in phases)}}} rad × "
        f"{{specific, coherent, combo(specific+coherent 拼接)}} 共 {n_conditions} 组;"
        f"两种模型: EEGNet(原始波形)与 XGBoost(333 维特征: 22×9 通道统计 + 9×5 不对称 + "
        f"9×5×2 coh/plv 连接)。")
    add("- ECMAD 分解: specific + coherent = raw(逐点成立);相位门限越大,越多非同相相干成分被划入 "
        "coherent 分支。样本水平预测为被试级(该被试全部 recording 的概率平均);"
        "分类阈值在各自验证数据上按 macro-F1 冻结。")
    add("")
    add("> 本报告由 `scripts/analyze_mdd_ec_cv.py` 自动生成;所有表格数值均来自输出的 CSV,可复现。")
    if len(phases) < len(PHASES_ALL):
        missing = [p for p in PHASES_ALL if p not in phases]
        add("")
        add(f"> 说明:本次汇总仅包含相位 {', '.join(phases)};相位 "
            f"{', '.join(missing)} 的数据尚未完整,未纳入比较。")
    add("")

    # ── 1. 十折汇总 ──
    add(f"## 1. {n_folds} 折训练性能汇总(Global AUROC / AUPRC / F1)")
    add("")
    add("### 1.1 术语约定")
    add("")
    add("- **Pooled OOF(开发集全局)**: 各折 validation 预测拼接后,每个开发集被试恰好有一个来自"
        "\"未见过该被试的模型\"的概率 → 最接近\"全局交叉验证性能\"的定义。")
    add("- **Holdout 集成(最终报告指标)**: 各折模型在同一固定 holdout 上的概率逐被试平均后计算 → "
        "方差最小、最稳健的泛化估计。")
    add("- **每折 test 均值±SD**: 各折在同一 holdout 上的指标波动,反映训练子集扰动敏感性。")
    add("- F1 为 MDD 类(标签 1)的二分类 F1,阈值沿用各折/集成在验证数据上冻结的 macro-F1 最优阈值。")
    add("")

    for split, name, sec in (("validation", "Pooled OOF(开发集)", "1.2"),
                             ("test", "Holdout 集成", "1.3")):
        add(f"### {sec} {name}: AUROC / AUPRC / F1 及 bootstrap 95% CI")
        add("")
        for method in METHODS:
            subset = global_metrics[(global_metrics.method == method) &
                                    (global_metrics.split == split)].set_index(
                                        "condition").loc[list(CONDITIONS)]
            table = pd.DataFrame({
                "condition": [condition_label(c) for c in subset.index],
                "AUROC": [f"{r.auroc:.3f} [{r.auroc_ci_lo:.3f}, {r.auroc_ci_hi:.3f}]"
                          for r in subset.itertuples()],
                "AUPRC": [f"{r.auprc:.3f} [{r.auprc_ci_lo:.3f}, {r.auprc_ci_hi:.3f}]"
                          for r in subset.itertuples()],
                "F1": [f"{r.f1:.3f} [{r.f1_ci_lo:.3f}, {r.f1_ci_hi:.3f}]"
                       for r in subset.itertuples()],
            })
            add(f"**{METHOD_LABELS[method]}**")
            add("")
            add(md_table(table))
            add("")
        add("完整数值(含 bootstrap SD)见 `performance/global_metrics.csv`。"
            f"CI 为被试级有放回重采样({ctx['n_boot']:,} 次)的百分位区间。")
        add("")
        fig_name = ("figures/fig2_holdout_ensemble_ci.png" if split == "test"
                    else "figures/fig3_oof_ci.png")
        add(f"![{name} AUROC CI]({fig_name})")
        add("")

    add("### 1.4 每折指标分布")
    add("")
    add(f"每折固定 holdout 上的均值±SD(完整表见 `performance/fold_summary.csv`;"
        f"n={n_folds} 折):")
    add("")
    rows = []
    for method in METHODS:
        for condition in CONDITIONS:
            subset = fold_summary[(fold_summary.method == method) &
                                  (fold_summary.condition == condition) &
                                  (fold_summary.split == "test")].iloc[0]
            rows.append({"model": METHOD_LABELS[method], "condition": condition_label(condition),
                         "AUROC": f"{subset.auroc_mean:.3f}±{subset.auroc_sd:.3f}",
                         "AUPRC": f"{subset.auprc_mean:.3f}±{subset.auprc_sd:.3f}",
                         "F1": f"{subset.f1_mean:.3f}±{subset.f1_sd:.3f}",
                         "bal-acc": f"{subset.balanced_accuracy_mean:.3f}"})
    add(md_table(pd.DataFrame(rows)))
    add("")
    add("![每折 holdout AUROC](figures/fig1_fold_test_auroc.png)")
    add("")

    # ── 2. bootstrap 检验 ──
    add("## 2. Bootstrap 检验: 各处理组 vs Raw(配对差值)")
    add("")
    add("对每个条件与 Raw 使用**同一批 bootstrap 重采样**(配对比较),对 ΔAUROC、ΔAUPRC、ΔF1 "
        f"给出 95% CI 与双侧 bootstrap p 值({ctx['n_boot']:,} 次);"
        f"每个指标族(方法×split×指标,{n_vs_raw} 组比较)内做 Holm 校正。")
    add("")
    for split, name, sec in (("test", "Holdout 集成", "2.1"),
                             ("validation", "Pooled OOF", "2.2")):
        add(f"### {sec} {name}")
        add("")
        for method in METHODS:
            subset = deltas[(deltas.method == method) & (deltas.split == split)].copy()
            subset = subset.set_index("condition").loc[
                [c for c in CONDITIONS if c != "raw"]]
            table = pd.DataFrame({
                "condition": [condition_label(c) for c in subset.index],
                "ΔAUROC [95% CI]": [
                    f"{r.delta_auroc:+.3f} [{r.delta_auroc_ci_lo:+.3f}, {r.delta_auroc_ci_hi:+.3f}]"
                    for r in subset.itertuples()],
                "p_boot": [f"{r.delta_auroc_p_boot:.4f}" for r in subset.itertuples()],
                "p_Holm": [f"{r.delta_auroc_p_holm:.4f}{stars(r.delta_auroc_p_holm)}"
                           for r in subset.itertuples()],
                "ΔAUPRC [95% CI]": [
                    f"{r.delta_auprc:+.3f} [{r.delta_auprc_ci_lo:+.3f}, {r.delta_auprc_ci_hi:+.3f}]"
                    for r in subset.itertuples()],
                "p_Holm.1": [f"{r.delta_auprc_p_holm:.4f}{stars(r.delta_auprc_p_holm)}"
                             for r in subset.itertuples()],
                "ΔF1 [95% CI]": [
                    f"{r.delta_f1:+.3f} [{r.delta_f1_ci_lo:+.3f}, {r.delta_f1_ci_hi:+.3f}]"
                    for r in subset.itertuples()],
                "p_Holm.2": [f"{r.delta_f1_p_holm:.4f}{stars(r.delta_f1_p_holm)}"
                             for r in subset.itertuples()],
            })
            table = table.rename(columns={"p_boot": "p_boot(AUROC)", "p_Holm": "p_Holm(AUROC)",
                                          "p_Holm.1": "p_Holm(AUPRC)",
                                          "p_Holm.2": "p_Holm(F1)"})
            add(f"**{METHOD_LABELS[method]}**")
            add("")
            add(md_table(table))
            add("")
    add("完整表见 `performance/bootstrap_delta_vs_raw.csv`。")
    add("")
    add(f"注意(EEGNet):第 2 章的被试级 bootstrap 检验的是\"{n_folds} 折模型**集成**在 "
        f"{holdout_n} 名 holdout 被试上的平均效应\",而第 3 章的符号秩检验的是"
        "\"各折模型是否**一致**优于 raw\"。EEGNet 在第 3 章胜折数很多、但第 2.1 章 ΔAUROC 的 CI "
        "含 0 的情形并不矛盾——这是 holdout 样本量下的被试级方差所致,两者应同时报告。")
    add("")

    # ── 3. Wilcoxon ──
    add(f"## 3. 每折 AUROC 的 Wilcoxon 检验({n_folds} 折配对)")
    add("")
    add(f"由于各折使用相同的 fold 划分与相同的固定 holdout,折间 AUROC 是**配对**数据。"
        "主检验采用 **Wilcoxon 符号秩检验**"
        f"(exact,n={n_folds}),效应量给配对秩双列相关 r;同时按用户要求报告非配对的 "
        "**Wilcoxon 秩和检验(Mann-Whitney U)** 作为敏感性分析"
        "(秩和检验忽略配对结构,在配对设计下功效更低,仅作参考)。两族检验均给出 Holm 校正 p 值。")
    add("")
    for split, sec in (("validation", "3.1"), ("test", "3.2")):
        add(f"### {sec} {SPLIT_LABELS[split]} 每折 AUROC:各条件 vs Raw")
        add("")
        for method in METHODS:
            subset = vs_raw[(vs_raw.method == method) &
                            (vs_raw.split == split)].set_index("condition").loc[
                [c for c in CONDITIONS if c != "raw"]]
            table = pd.DataFrame({
                "condition": [condition_label(c) for c in subset.index],
                "ΔAUROC均值±SD": [f"{r.mean_delta_auroc:+.4f}±{r.sd_delta_auroc:.4f}"
                                 for r in subset.itertuples()],
                "胜折数": [f"{r.wins_vs_raw}/{n_folds}" for r in subset.itertuples()],
                "符号秩 p(原始)": [f"{r.wilcoxon_p:.4f}" for r in subset.itertuples()],
                "p(Holm)": [f"{r.wilcoxon_p_holm:.4f}{stars(r.wilcoxon_p_holm)}"
                            for r in subset.itertuples()],
                "秩双列 r": [f"{r.rank_biserial_r:+.2f}" for r in subset.itertuples()],
                "秩和(MWU) p(Holm)": [f"{r.mannwhitney_p_holm:.4f}"
                                      f"{stars(r.mannwhitney_p_holm)}"
                                      for r in subset.itertuples()],
            })
            add(f"**{METHOD_LABELS[method]}**")
            add("")
            add(md_table(table))
            add("")
    add(f"全部 {n_pairs * len(METHODS) * 2} 个两两比较(每方法×split)见 "
        "`performance/wilcoxon_pairwise.csv`(含 Holm 校正)。")
    add("")

    # ── 4. 分支占比 ──
    add("## 4. 相位 combo 组的 specific/coherent 分支占比")
    add("")
    add("分支占比定义(信号层面):对每个 recording、每个通道、每个频段,以 Welch(nperseg=500, "
        "boxcar, 0.5–40 Hz)计算**绝对**功率 P_spec 与 P_coh,coherent 占比 = "
        "P_coh/(P_spec+P_coh)(specific 占比 = 1 − 该值)。"
        "由于 coherent = raw − specific 逐点成立,该占比衡量总分支功率中被划为"
        "\"共享/传导\"成分的比例。")
    add("")
    add("### 4.1 相位门限 × 频段")
    add("")
    add("![分支占比随相位门限变化](figures/fig4_branch_share_band.png)")
    add("")
    table = by_band[by_band.cohort == "all"].pivot(index="band", columns="phase",
                                                   values="share_mean")[phases]
    table = table.loc[list(BAND_NAMES)]
    add("全被试平均 coherent 占比(频段 × 相位门限):")
    add("")
    add(md_table(table.round(4).reset_index()))
    add("")
    change = table[last] - table[first]
    share_first = table[first]
    add(f"规律:相位门限从 {PHASE_LABELS[first]} rad 增至 {PHASE_LABELS[last]} rad 时,"
        f"coherent 占比在 {int((change > 0).sum())}/{len(BAND_NAMES)} 个频段上升,"
        f"平均变化 {change.mean():+.3f}(范围 {change.min():+.3f} 至 {change.max():+.3f})。"
        f"在 {PHASE_LABELS[first]} rad 下,coherent 占比最低的频段为 "
        f"{share_first.idxmin()}({share_first.min():.3f}),最高为 "
        f"{share_first.idxmax()}({share_first.max():.3f});"
        f"在 {PHASE_LABELS[last]} rad 下分别为 {table[last].idxmin()}"
        f"({table[last].min():.3f})与 {table[last].idxmax()}({table[last].max():.3f})。")
    add("")
    add("### 4.2 脑区 × 频段规律")
    add("")
    add("![分支占比: 脑区×频段](figures/fig6_branch_share_region_band.png)")
    add("")
    add("![分支占比: 通道×频段](figures/fig5_branch_share_channel_band.png)")
    add("")
    last_region = by_region[(by_region.phase == last) &
                            (by_region.cohort == "all")].pivot(
        index="region", columns="band", values="share_mean").loc[
        list(REGIONS), list(BAND_NAMES)]
    last_stacked = last_region.stack()
    first_region = by_region[(by_region.phase == first) &
                             (by_region.cohort == "all")].pivot(
        index="region", columns="band", values="share_mean").loc[
        list(REGIONS), list(BAND_NAMES)]
    first_stacked = first_region.stack()
    add(f"{PHASE_LABELS[last]} rad(本汇总最宽门限)时,coherent 占比最高的脑区×频段组合为 "
        f"{last_stacked.idxmax()[0]}-{last_stacked.idxmax()[1]}({last_stacked.max():.3f}),"
        f"最低为 {last_stacked.idxmin()[0]}-{last_stacked.idxmin()[1]}"
        f"({last_stacked.min():.3f})。{PHASE_LABELS[first]} rad 时最低的组合为 "
        f"{first_stacked.idxmin()[0]}-{first_stacked.idxmin()[1]}"
        f"({first_stacked.min():.3f})。完整数值见 "
        "`branches/branch_share_by_phase_region.csv`。")
    add("")
    add("### 4.3 两组(MDD/Control)间的分支占比差异")
    add("")
    share_d_max = d_share.cohens_d.abs().max()
    n_share_sig = int((d_share.p_fdr_bh < 0.05).sum())
    d_share = d_share.copy()
    d_share["phase"] = d_share.metric.str.split("_").str[1]
    d_share["band"] = d_share.metric.str.split("_").str[3]
    med_by_phase = d_share.groupby("phase").cohens_d.apply(lambda s: s.abs().median())
    med_by_band = d_share.groupby("band").cohens_d.median()
    top_share = d_share.iloc[0]
    share_band = by_band.pivot_table(index="band", columns=["phase", "cohort"],
                                     values="share_mean")
    share_band.columns = [f"{p}/{c}" for p, c in share_band.columns]
    add(f"全部相位×通道×频段组合中,BH-FDR 校正后 p<0.05 的有 {n_share_sig}/{len(d_share)} 个;"
        f"|d| 最大值为 {share_d_max:.2f}。按相位门限的 |d| 中位数为 "
        + ", ".join(f"{p}: {med_by_phase[p]:.2f}" for p in phases) +
        ";按频段(带符号 d,MDD−Control)中位数为 "
        + ", ".join(f"{b}: {med_by_band[b]:+.2f}" for b in BAND_NAMES) + "。")
    add("")
    add(f"效应量最大的组合是 {top_share.metric}(d={top_share.cohens_d:+.2f},95% CI "
        f"[{top_share.d_ci_lo:+.2f}, {top_share.d_ci_hi:+.2f}])。组均值对比"
        "(频段 × 相位门限,coherent 占比):")
    add("")
    add(md_table(share_band.round(3).reset_index()))
    add("")
    add("解读:分支占比的组间差异描述的是" + state + "静息态下两组功率在共享/局部成分之间的"
        "分配差异;这是观察性描述,不构成因果或机制解释。具体条目见 "
        "`effects/cohens_d_branch_share.csv`。")
    add("")
    add("### 4.4 分支纯度(分解质量核查)")
    add("")
    add("![分支 coherence](figures/fig7_branch_coherence.png)")
    add("")
    bc_all = branch_coh[branch_coh.cohort == "all"].pivot(
        index="band", columns="signal", values="coh_mean")
    spec_cols = [f"{p}_specific" for p in phases]
    coh_cols = [f"{p}_coherent" for p in phases]
    spec_below_raw = all((bc_all[c] < bc_all["raw"]).all() for c in spec_cols)
    coh_gt_spec = all((bc_all[c] > bc_all[s]).all() for c, s in zip(coh_cols, spec_cols))
    example = f"{last}_specific"
    add(f"同伦电极对 coherence 的核查结果(全被试平均):"
        f"{'所有' if spec_below_raw else '部分'}相位门限下 specific 分支的 coherence 均低于 raw"
        f"(例如 alpha: raw {bc_all['raw']['alpha']:.3f} → {PHASE_LABELS[last]} rad specific "
        f"{bc_all[example]['alpha']:.3f});"
        f"{'且在所有组合中' if coh_gt_spec else '并且在大多数组合中'} coherent 分支的 coherence "
        "高于同一门限的 specific 分支。"
        "需要说明:门限判据是 Wiener 滤波传递函数相对参考组相位(而非同伦对的相位差),"
        "且 raw = specific + coherent 的 coherence 含交叉项,因此严格门限下 coherent 分支的"
        "成对 coherence 并不必然高于 raw(数值见 `branches/branch_coherence.csv` / "
        "`branch_plv.csv`)。")
    add("")
    add("### 4.5 combo 模型的分支依赖(SHAP 占比,模型层面)")
    add("")
    add("![combo SHAP 依赖占比](figures/fig11_shap_branch_reliance.png)")
    add("")
    for method in METHODS:
        subset = reliance[reliance.method == method]
        if subset.empty:
            continue
        pivot = subset.pivot(index="phase", columns="component",
                             values="shap_share").loc[phases]
        add(f"{METHOD_LABELS[method]} combo 模型中各分支的 |SHAP| 质量占比:")
        add("")
        add(md_table(pivot.round(3).reset_index()))
        add("")
    add("SD 为跨折 item 方差和的近似传播(忽略 item 间协方差),见 "
        "`branches/shap_branch_reliance.csv`。")
    add("")
    add("### 4.6 combo 模型 SHAP 的脑区与频段规律")
    add("")
    if shap_regions.empty:
        add("当前结果没有可解析的 combo SHAP 条目。")
    else:
        add("![combo SHAP 脑区×频段](figures/fig12_shap_combo_region_band.png)")
        add("")
        for method in METHODS:
            band_rows = shap_regions[(shap_regions.method == method) &
                                     (shap_regions.dimension == "band")]
            if band_rows.empty:
                continue
            top = (band_rows.sort_values("shap_share", ascending=False)
                   .groupby(["phase", "component"], sort=False).head(1))
            add(f"**{METHOD_LABELS[method]}**:各相位/分支 SHAP 占比最高的频段:")
            add("")
            add(md_table(top[["phase", "component", "band", "shap_share"]]
                         .rename(columns={"phase": "相位", "component": "分支",
                                          "band": "频段", "shap_share": "SHAP占比"})
                         .round(3)))
            add("")
        region_rows = shap_regions[(shap_regions.method == "xgboost") &
                                   (shap_regions.dimension == "region")]
        if not region_rows.empty:
            top_region = (region_rows.sort_values("shap_share", ascending=False)
                          .groupby(["phase", "component"], sort=False).head(1))
            add("XGBoost 各相位/分支 SHAP 占比最高的脑区:")
            add("")
            add(md_table(top_region[["phase", "component", "region", "shap_share"]]
                         .rename(columns={"phase": "相位", "component": "分支",
                                          "region": "脑区", "shap_share": "SHAP占比"})
                         .round(3)))
            add("")
        add("完整分解(频段 / 脑区 / 脑区×频段)见 "
            "`branches/shap_combo_region_band.csv`。EEGNet 以通道为输入,频段一层记为 "
            "broadband。")
    add("")

    # ── 5. Cohen's d ──
    add("## 5. 组间基础脑电指标效应量(Cohen's d,MDD − Control)")
    add("")
    add(f"样本: MDD {n_mdd} vs Control {n_ctl}(被试级;多 session 被试先对 recording 取均值)。"
        "d 以合并 SD 计算,95% CI 用大样本正态近似;p 为 Welch t 检验,并给出同族内的 BH-FDR "
        "校正 p。注意 d 的符号:正 = MDD 更高。")
    add("")
    add("### 5.1 相对波段功率(通道 × 频段,Raw)")
    add("")
    add("![功率 d 热图](figures/fig8_d_bandpower_channels.png)")
    add("")
    top = d_power[d_power.metric.str.startswith("rel_raw_")].head(15)
    add("按 |d| 排序的前 15 项(Raw;完整表含全部分支条件,见 "
        "`effects/cohens_d_band_power.csv`):")
    add("")
    add(md_table(top[["metric_label", "cohens_d", "d_ci_lo", "d_ci_hi", "welch_p", "p_fdr_bh"]]
                 .rename(columns={"metric_label": "指标"})
                 .assign(**{"welch_p": lambda x: x.welch_p.map("{:.2e}".format),
                            "p_fdr_bh": lambda x: x.p_fdr_bh.map("{:.3f}".format)})))
    add("")
    add("### 5.2 组均值汇总:脑区 × 频段(Raw 相对功率)")
    add("")
    add("![组均功率](figures/fig10_group_band_power_region.png)")
    add("")
    region_rows = []
    for region, channels in REGIONS.items():
        for band in BAND_NAMES:
            cols = [f"rel_raw_{ch}_{band}" for ch in channels]
            mdd = participants.loc[participants.cohort == "MDD", cols].to_numpy(float).mean()
            ctl = participants.loc[participants.cohort == "Control", cols].to_numpy(float).mean()
            sub = d_power[d_power.metric.isin(cols)]
            region_rows.append({"region": region, "band": band,
                                "MDD": mdd, "Control": ctl, "ratio_MDD/CTL": mdd / ctl,
                                "mean_|d|": sub.cohens_d.abs().mean(),
                                "max_|d|": sub.cohens_d.abs().max()})
    add(md_table(pd.DataFrame(region_rows).round(3)))
    add("")
    add("### 5.3 连接性(coh / PLV / wPLI,同伦 9 对 × 5 频段,Raw)")
    add("")
    add("wPLI 由原始波形按 Hann-250 段 Welch 交叉谱直接计算(特征集中没有 wPLI,故由本分析补算);"
        "coh/PLV 直接取流水线特征值。d 热图:")
    add("")
    add("![wPLI d](figures/fig9a_d_wpli_pairs.png)")
    add("")
    add("![coherence d](figures/fig9b_d_coh_pairs.png)")
    add("")
    add("![PLV d](figures/fig9c_d_plv_pairs.png)")
    add("")
    top_conn = d_conn[d_conn.metric.str.contains("_raw_")].head(15)
    add("按 |d| 排序的前 15 项连接性效应量(完整表见 `effects/cohens_d_connectivity.csv`):")
    add("")
    add(md_table(top_conn[["metric", "cohens_d", "d_ci_lo", "d_ci_hi", "welch_p", "p_fdr_bh"]]
                 .assign(**{"welch_p": lambda x: x.welch_p.map("{:.2e}".format),
                            "p_fdr_bh": lambda x: x.p_fdr_bh.map("{:.3f}".format)})))
    add("")
    add("### 5.4 去噪(分支分解)对组间效应量的影响")
    add("")
    add("把同一套 d 分析用在 ECMAD 两个分支的特征上,可以观察\"去掉共享成分后,"
        "MDD/Control 的可分性转移到哪里\"。对比 Raw 与各分支的 |d| 水平:")
    add("")

    def effect_subset(frame, key, family):
        if family == "power":
            return frame[frame.metric.str.startswith(f"rel_{key}_")]
        return frame[frame.metric.str.match(r"^(coh|plv|wpli)_") &
                     frame.metric.str.contains(f"_{key}_", regex=False)]

    branch_keys = [f"{phase}_{bank}" for phase in selected_phases
                   for bank in ("specific", "coherent")]
    summary_rows = []
    for family, frame in (("相对功率", d_power), ("连接性(coh/plv/wPLI)", d_conn)):
        for key in ("raw", *branch_keys):
            sub = effect_subset(frame, key, "power" if family == "相对功率" else "conn")
            if len(sub):
                summary_rows.append({"指标族": family, "条件": key,
                                     "median|d|": float(sub.cohens_d.abs().median()),
                                     "p90|d|": float(sub.cohens_d.abs().quantile(0.9)),
                                     "max|d|": float(sub.cohens_d.abs().max()),
                                     "n": len(sub)})
    summary = pd.DataFrame(summary_rows).round(3)
    add(md_table(summary))
    add("")

    def med(family, key):
        row = summary[(summary.指标族 == family) & (summary["条件"] == key)]
        return float(row["median|d|"].iloc[0]) if len(row) else float("nan")

    raw_pow = med("相对功率", "raw")
    spec_pow_last = med("相对功率", f"{last}_specific")
    coh_pow_last = med("相对功率", f"{last}_coherent")
    raw_conn = med("连接性(coh/plv/wPLI)", "raw")
    spec_conn_last = med("连接性(coh/plv/wPLI)", f"{last}_specific")
    coh_conn_last = med("连接性(coh/plv/wPLI)", f"{last}_coherent")
    add("两个可核对的现象:")
    add("")
    add(f"1. **波段功率的组间效应量**:中位 |d| Raw {raw_pow:.2f} → "
        f"{PHASE_LABELS[last]} rad specific {spec_pow_last:.2f}、coherent "
        f"{coh_pow_last:.2f}。specific 分支"
        f"{'低于' if spec_pow_last < raw_pow else '不低于'} raw,"
        "说明 raw 功率中有一部分组间判别信息来自被划入 coherent 的共享成分;"
        "coherent 分支则保留剩余部分的功率差异。")
    add(f"2. **连接性的组间效应量**:中位 |d| Raw {raw_conn:.2f} → "
        f"{PHASE_LABELS[last]} rad specific {spec_conn_last:.2f}、coherent "
        f"{coh_conn_last:.2f}。specific 分支"
        f"{'高于' if spec_conn_last > raw_conn else '不高于'} raw,"
        "提示去除共享成分后残余的同伦对耦合差异可能更清晰;该差异的方向与幅度依赖数据,"
        "不宜外推。")
    add("")
    add("上述效应量重分布与第 2–3 章的分类结果不一定同向:功率类特征在 XGBoost 中占主导,"
        "而 EEGNet 直接从波形学习,两者对同一分支的利用效率可以不同;应结合两章共同解读。")
    add("")
    add("### 5.5 通道级统计量(Hjorth / 谱熵)")
    add("")
    top_stats = d_stats.head(10)
    add("按 |d| 排序的前 10 项(完整表见 `effects/cohens_d_channel_stats.csv`):")
    add("")
    add(md_table(top_stats[["metric", "cohens_d", "d_ci_lo", "d_ci_hi", "welch_p", "p_fdr_bh"]]
                 .assign(**{"welch_p": lambda x: x.welch_p.map("{:.2e}".format)})))
    add("")

    # ── 6. 结论 ──
    add("## 6. 结论")
    add("")
    holdout = global_metrics[global_metrics.split == "test"]
    oof = global_metrics[global_metrics.split == "validation"]

    def ranked(method, frame):
        return frame[frame.method == method].set_index("condition").loc[list(CONDITIONS)]

    eeg_hold = ranked("eegnet", holdout)
    eeg_best = eeg_hold.auroc.idxmax()
    eeg_test_vs = vs_raw[(vs_raw.method == "eegnet") & (vs_raw.split == "test")]
    eeg_sig_pos = eeg_test_vs[(eeg_test_vs.wilcoxon_p_holm < 0.05) &
                              (eeg_test_vs.mean_delta_auroc > 0)]
    eeg_sig_neg = eeg_test_vs[(eeg_test_vs.wilcoxon_p_holm < 0.05) &
                              (eeg_test_vs.mean_delta_auroc < 0)]
    eeg_delta = deltas[(deltas.method == "eegnet") & (deltas.split == "test") &
                       (deltas.condition == eeg_best)]
    eeg_delta_text = ""
    if len(eeg_delta):
        row = eeg_delta.iloc[0]
        eeg_delta_text = (f",配对 ΔAUROC {row.delta_auroc:+.4f}(bootstrap 95% CI "
                          f"[{row.delta_auroc_ci_lo:+.4f}, {row.delta_auroc_ci_hi:+.4f}],"
                          f"p_Holm={row.delta_auroc_p_holm:.4f})")
    add(f"1. **EEGNet 的最优条件**:固定 holdout 集成 AUROC 最高的是 "
        f"{condition_label(eeg_best)}({eeg_hold.loc[eeg_best, 'auroc']:.4f}{eeg_delta_text})。"
        f"在每折 holdout 上,{len(eeg_sig_pos)} 个条件显著优于 raw、"
        f"{len(eeg_sig_neg)} 个条件显著劣于 raw(Holm 校正后 p<0.05);"
        f"胜折数范围为 {int(eeg_test_vs.wins_vs_raw.min())}–"
        f"{int(eeg_test_vs.wins_vs_raw.max())}/{n_folds}。")

    xgb_hold = ranked("xgboost", holdout)
    xgb_best = xgb_hold.auroc.idxmax()
    xgb_oof = ranked("xgboost", oof)
    xgb_test_vs = vs_raw[(vs_raw.method == "xgboost") & (vs_raw.split == "test")]
    xgb_sig_pos = xgb_test_vs[(xgb_test_vs.wilcoxon_p_holm < 0.05) &
                              (xgb_test_vs.mean_delta_auroc > 0)]
    xgb_sig_neg = xgb_test_vs[(xgb_test_vs.wilcoxon_p_holm < 0.05) &
                              (xgb_test_vs.mean_delta_auroc < 0)]
    xgb_oof_vs = vs_raw[(vs_raw.method == "xgboost") & (vs_raw.split == "validation")]
    xgb_oof_sig = xgb_oof_vs[(xgb_oof_vs.wilcoxon_p_holm < 0.05) &
                             (xgb_oof_vs.mean_delta_auroc < 0)]
    xgb_text = (f"固定 holdout 上显著优于 raw 的条件 {len(xgb_sig_pos)} 个、"
                f"显著更差 {len(xgb_sig_neg)} 个")
    if len(xgb_sig_pos):
        row = xgb_sig_pos.iloc[0]
        xgb_text += (f"(最优提升 {condition_label(row.condition)},"
                     f"ΔAUROC {row.mean_delta_auroc:+.4f},Holm p={row.wilcoxon_p_holm:.4f})")
    if len(xgb_sig_neg):
        row = xgb_sig_neg.iloc[0]
        xgb_text += (f"(最大下降 {condition_label(row.condition)},"
                     f"ΔAUROC {row.mean_delta_auroc:+.4f},Holm p={row.wilcoxon_p_holm:.4f})")
    add(f"2. **XGBoost 的结论**:{xgb_text};"
        f"holdout 集成 AUROC 最高的是 {condition_label(xgb_best)}"
        f"({xgb_hold.loc[xgb_best, 'auroc']:.4f})。开发集 pooled OOF 上"
        f"{len(xgb_oof_sig)} 个条件显著低于 raw。"
        "若 holdout 与 OOF 的排序不一致,说明结论对评估人群/训练子集敏感,"
        "应以固定 holdout 为主、OOF 为辅助证据。")

    table4 = by_band[by_band.cohort == "all"].pivot(index="band", columns="phase",
                                                    values="share_mean")[phases]
    mean_first = float(table4[first].mean())
    mean_last = float(table4[last].mean())
    relie_text = ""
    xgb_rel = reliance[reliance.method == "xgboost"]
    if not xgb_rel.empty:
        def reliance_share(phase, bank):
            row = xgb_rel[(xgb_rel.phase == phase) & (xgb_rel.component == bank)]
            return float(row.shap_share.iloc[0]) if len(row) else float("nan")
        relie_text = (f"XGBoost combo 模型的 SHAP 分支占比由 {PHASE_LABELS[first]} rad 的 "
                      f"specific {reliance_share(first, 'specific'):.2f} / coherent "
                      f"{reliance_share(first, 'coherent'):.2f},变化到 {PHASE_LABELS[last]} rad 的 "
                      f"specific {reliance_share(last, 'specific'):.2f} / coherent "
                      f"{reliance_share(last, 'coherent'):.2f}。")
    add(f"3. **分支结构由相位门限调制**:全频段平均 coherent 占比从 "
        f"{PHASE_LABELS[first]} rad 的 {mean_first:.3f} 变为 {PHASE_LABELS[last]} rad 的 "
        f"{mean_last:.3f}。{relie_text}")

    top_power = d_power[d_power.p_fdr_bh < 0.05].head(3)
    top_conn_sig = d_conn[(d_conn.metric.str.contains("_raw_")) &
                          (d_conn.p_fdr_bh < 0.05)].head(3)
    power_text = "、".join(
        f"{row.metric}(d={row.cohens_d:+.2f})" for row in top_power.itertuples()) or "无"
    conn_text = "、".join(
        f"{row.metric}(d={row.cohens_d:+.2f})" for row in top_conn_sig.itertuples()) or "无"
    add(f"4. **组间脑电表型**:Raw 特征中 BH-FDR 显著且 |d| 最大的功率项为 {power_text};"
        f"连接性项为 {conn_text}。ECMAD 去噪把功率类效应量从 Raw 的中位 |d| {raw_pow:.2f} "
        f"调整为 {PHASE_LABELS[last]} rad specific 的 {spec_pow_last:.2f}、coherent 的 "
        f"{coh_pow_last:.2f};连接性从 Raw 的 {raw_conn:.2f} 调整为 specific "
        f"{spec_conn_last:.2f}、coherent {coh_conn_last:.2f}。"
        "这描述的是判别信息在分支间的重新分布,不是去噪优劣的充分证据。")
    add("")
    add("## 7. 局限与注意事项")
    add("")
    add("- 每折 test 是同一个固定 holdout:第 1.3 节的\"每折 test\"波动反映训练子集扰动,"
        "而非不同的评估人群;pooled OOF 才是跨开发集的全局指标。")
    add("- Bootstrap CI 假设被试间独立;多 session 被试已按被试聚合。")
    add(f"- Wilcoxon n={n_folds} 配对检验的功效有限,Holm 校正后为阴性的结果不能等同于"
        "\"无差异\";秩和检验(MWU)作为敏感性分析在配对设计下功效更低,其显著性弱于符号秩属预期。")
    add("- Cohen's d 未对年龄/性别等协变量调整;连接性指标仅覆盖 9 个同伦电极对。")
    add("- 分支占比基于 Welch 绝对功率;P_spec 与 P_coh 之间存在交叉项,占比以两分支自身功率"
        "为分母定义;分支占比的组间差异是观察性描述,不构成因果或机制结论。")
    add("- 相位门限判据作用于 Wiener 滤波传递函数相对参考组的相位,而非同伦电极对的相位差;"
        "因此 4.4 的成对 coherence 核查只能作为一致性参考,不是纯度证明。")
    subset_note = (f"本次仅使用 {len(phases)} 个相位门限"
                   f"({', '.join(PHASE_LABELS[p] for p in phases)} rad)")
    add(f"- 本数据集为 {info['title']} 的本地处理子集({n_total} 名被试);{subset_note},"
        "不能外推为完整 released 数据集、其它静息态或独立样本的结论;"
        "单数据集的单次 CV 也不建立 ECMAD 的普适最优相位门限。")
    add("")

    (analysis / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ────────────────────────────────── main ───────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mdd_ec_cv"),
                        help="mdd_ec_cv result directory (contains summary/, epochs/, features/)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse", action="store_true",
                        help="Reuse cached bootstrap tables and participant metrics if present")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    analysis = output / "analysis"
    for sub in ("performance", "branches", "effects", "figures"):
        (analysis / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    summary_dir = output / "summary"
    run_config = json.loads((output / "run_config.json").read_text())
    comparison_path = summary_dir / "holdout_comparison.csv"
    if not comparison_path.exists():
        raise ValueError(f"Missing {comparison_path}; run the training summarise stage first")
    available_conditions = pd.read_csv(comparison_path).condition.drop_duplicates().tolist()
    phases, dataset = configure(run_config, available_conditions)
    print(f"Dataset: {DATASET_INFO[dataset]['title']}; phases: {', '.join(phases)}; "
          f"conditions: {len(CONDITIONS)}", flush=True)

    # Part 1 — performance
    print("[1/6] fold metrics ...", flush=True)
    folds = load_fold_metrics(summary_dir)
    fold_summary = fold_summary_table(folds)
    fold_summary.to_csv(analysis / "performance/fold_summary.csv", index=False)

    # participant → fold index for OOF thresholds
    splits = pd.read_csv(output / "splits.csv")
    dev = splits[splits.split.isin(["train", "validation"])]
    fold_of = (dev[dev.split == "validation"].set_index("participant_id").fold.astype(int)
               .to_dict())
    # pooled OOF with per-fold thresholds
    oof_frames = []
    for method in METHODS:
        for condition in CONDITIONS:
            frame = pd.read_csv(summary_dir / f"{method}_{condition}_validation_oof.csv")
            frame["fold"] = frame.participant_id.map(fold_of)
            if frame.fold.isna().any():
                raise ValueError(f"OOF participant missing from validation folds: {method}/{condition}")
            thr = frame.fold.map(
                {int(f): t for f, t in folds[(folds.method == method) & (folds.condition == condition) &
                                             (folds.split == "validation")]
                 .set_index("fold").threshold.items()})
            frame["threshold"] = thr.to_numpy()
            frame["pred"] = (frame.pred_proba.to_numpy() >= frame.threshold.to_numpy()).astype(int)
            frame["condition"] = condition
            frame["method"] = method
            oof_frames.append(frame)
    oof_all = pd.concat(oof_frames, ignore_index=True)
    oof_all.to_csv(analysis / "performance/oof_predictions_with_thresholds.csv", index=False)

    holdout_all = []
    comparison = pd.read_csv(summary_dir / "holdout_comparison.csv")
    holdout_thr = comparison.set_index(["method", "condition"]).threshold
    for method in METHODS:
        for condition in CONDITIONS:
            frame = pd.read_csv(summary_dir / f"{method}_{condition}_holdout.csv")
            thr = float(holdout_thr.loc[(method, condition)])
            frame["threshold"] = thr
            frame["pred"] = (frame.pred_proba.to_numpy() >= thr).astype(int)
            frame["condition"] = condition
            frame["method"] = method
            holdout_all.append(frame)
    holdout_all = pd.concat(holdout_all, ignore_index=True)

    aligned = {}
    for split, frame_all in (("validation", oof_all), ("test", holdout_all)):
        for method in METHODS:
            subset = frame_all[frame_all.method == method]
            probas, preds, participants_order = [], [], None
            for condition in CONDITIONS:
                table = subset[subset.condition == condition].sort_values("participant_id")
                if participants_order is None:
                    participants_order = table.participant_id.to_numpy()
                    y = table.true_label.to_numpy(int)
                elif not np.array_equal(table.participant_id.to_numpy(), participants_order):
                    raise ValueError(f"Participant order mismatch: {method}/{condition}/{split}")
                probas.append(table.pred_proba.to_numpy(float))
                preds.append(table.pred.to_numpy(int))
            aligned[(method, split)] = {
                "participants": participants_order, "y": y,
                "proba": np.column_stack(probas), "pred": np.column_stack(preds),
            }

    print("[2/6] bootstrap CIs and deltas ...", flush=True)
    bootstrap_meta_path = analysis / "performance/bootstrap_meta.json"
    cache_valid = False
    if args.reuse and bootstrap_meta_path.exists() and (analysis / "performance/global_metrics.csv").exists() \
            and (analysis / "performance/bootstrap_delta_vs_raw.csv").exists():
        meta = json.loads(bootstrap_meta_path.read_text())
        cache_valid = meta.get("n_boot") == args.n_boot and meta.get("seed") == args.seed
    if cache_valid:
        print("      reusing cached bootstrap tables (--reuse)", flush=True)
        global_metrics = pd.read_csv(analysis / "performance/global_metrics.csv")
        deltas = pd.read_csv(analysis / "performance/bootstrap_delta_vs_raw.csv")
    else:
        global_metrics, boot_cache = global_metrics_table(aligned, args.n_boot, rng)
        global_metrics.to_csv(analysis / "performance/global_metrics.csv", index=False)
        deltas = bootstrap_delta_vs_raw(aligned, boot_cache)
        deltas.to_csv(analysis / "performance/bootstrap_delta_vs_raw.csv", index=False)
        bootstrap_meta_path.write_text(json.dumps({"n_boot": args.n_boot, "seed": args.seed}))

    print("[3/6] Wilcoxon on per-fold AUROC ...", flush=True)
    vs_raw, pairwise = wilcoxon_tables(folds)
    vs_raw.to_csv(analysis / "performance/wilcoxon_vs_raw.csv", index=False)
    pairwise.to_csv(analysis / "performance/wilcoxon_pairwise.csv", index=False)

    # Part 2/3 — waveform metrics
    participants_path = analysis / "participant_metrics.pkl"
    if args.reuse and participants_path.exists():
        print("[4/6] reusing cached participant metrics (--reuse)", flush=True)
        participants = pd.read_pickle(participants_path)
    else:
        print("[4/6] waveform metrics (abs power / branch share / wPLI) ...", flush=True)
        wave = build_waveform_table(output, args.workers, SIGNAL_KEYS, PHASES)
        print("      attaching pipeline features ...", flush=True)
        wave = attach_feature_columns(wave, output, run_config["features"], SIGNAL_KEYS)
        participants = participant_level(wave)
        participants.to_pickle(participants_path)

    branch_dir = analysis / "branches"
    by_band, by_region, by_channel = branch_tables(participants)
    by_band.to_csv(branch_dir / "branch_share_by_phase_band.csv", index=False)
    by_region.to_csv(branch_dir / "branch_share_by_phase_region.csv", index=False)
    by_channel.to_csv(branch_dir / "branch_share_channel_band.csv", index=False)
    branch_coh, branch_plv = branch_coherence_tables(participants)
    branch_coh.to_csv(branch_dir / "branch_coherence.csv", index=False)
    branch_plv.to_csv(branch_dir / "branch_plv.csv", index=False)
    reliance = shap_branch_reliance(summary_dir)
    reliance.to_csv(branch_dir / "shap_branch_reliance.csv", index=False)
    shap_regions = shap_combo_region_band(summary_dir)
    shap_regions.to_csv(branch_dir / "shap_combo_region_band.csv", index=False)

    print("[5/6] Cohen's d effect sizes ...", flush=True)
    effects_dir = analysis / "effects"
    d_power = effect_size_table(
        participants,
        [f"rel_{key}_{ch}_{band}" for key in SIGNAL_KEYS for ch in CHANNELS for band in BAND_NAMES],
        "relative band power")
    d_power["metric_label"] = d_power.metric.map(
        lambda m: m.replace("rel_", "").replace("_", " ")) 
    d_power.to_csv(effects_dir / "cohens_d_band_power.csv", index=False)

    d_logpower = effect_size_table(
        participants,
        [f"lp_{key}_{ch}_{band}" for key in SIGNAL_KEYS for ch in CHANNELS for band in BAND_NAMES],
        "log10 absolute band power")
    d_logpower.to_csv(effects_dir / "cohens_d_log_band_power.csv", index=False)

    conn_cols = [f"{metric}_{key}_{pair}_{band}" for key in SIGNAL_KEYS
                 for metric in ("coh", "plv") for pair in PAIR_LABELS for band in BAND_NAMES]
    conn_cols += [f"wpli_{key}_{pair}_{band}" for key in SIGNAL_KEYS
                  for pair in PAIR_LABELS for band in BAND_NAMES]
    conn_cols = [c for c in conn_cols if c in participants.columns]
    d_conn = effect_size_table(participants, conn_cols, "connectivity")
    d_conn.to_csv(effects_dir / "cohens_d_connectivity.csv", index=False)

    stat_cols = [f"hjorth_{stat}_raw_{ch}" for stat in ("activity", "mobility", "complexity")
                 for ch in CHANNELS] + [f"sentropy_raw_{ch}" for ch in CHANNELS]
    stat_cols = [c for c in stat_cols if c in participants.columns]
    d_stats = effect_size_table(participants, stat_cols, "channel statistics")
    d_stats.to_csv(effects_dir / "cohens_d_channel_stats.csv", index=False)

    share_cols = [f"share_{phase}_{ch}_{band}" for phase in PHASES for ch in CHANNELS
                  for band in BAND_NAMES]
    d_share = effect_size_table(participants, share_cols, "branch share")
    d_share.to_csv(effects_dir / "cohens_d_branch_share.csv", index=False)

    print("[6/6] figures + report ...", flush=True)
    figures = analysis / "figures"
    fig_fold_auroc(folds, figures)
    fig_global_ci(global_metrics, figures)
    fig_branch_share_band(by_band, figures)
    fig_branch_share_heatmap(by_channel, figures)
    fig_branch_share_region(by_region, figures)
    fig_branch_coherence(branch_coh, figures)
    fig_d_bandpower(d_power, figures)
    fig_d_connectivity(d_conn, figures)
    fig_group_band_power(participants, figures)
    fig_shap_branch_reliance(reliance, figures)
    fig_shap_combo_region_band(shap_regions, figures)

    ctx = {"folds": folds, "fold_summary": fold_summary, "global_metrics": global_metrics,
           "deltas": deltas, "vs_raw": vs_raw, "pairwise": pairwise, "by_band": by_band,
           "by_region": by_region, "by_channel": by_channel, "branch_coh": branch_coh,
           "branch_plv": branch_plv, "reliance": reliance, "shap_regions": shap_regions,
           "d_power": d_power,
           "d_logpower": d_logpower, "d_conn": d_conn, "d_stats": d_stats,
           "d_share": d_share, "participants": participants, "run_config": run_config,
           "dataset": dataset, "n_boot": args.n_boot}
    write_report(analysis, ctx)
    print(f"Done. Analysis written to {analysis}", flush=True)


if __name__ == "__main__":
    main()
