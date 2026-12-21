#!/usr/bin/env python3
"""Cross-dataset comparison of the ECMAD classifiers and four baselines.

Reads the per-run summary tables of the four classifier experiments, maps the
slightly different column names onto one schema and writes a single analysis
document plus the combined metric tables:

    results/ecmad_classifier_benchmark/
        metrics_all.csv              per line / method / dataset
        fusion_all.csv               per method / dataset (gated_power_law fusion)
        fusion_equal_all.csv         per method / dataset (equal 0.5:0.5 fusion)
        contrasts_all.csv            ECMAD - baseline paired contrasts
        fusion_equal_contrasts_all.csv  ECMAD - baseline equal-fusion contrasts
        report.md                    analysis document

The script does not retrain anything.  It reads the saved development/test
predictions to compute the equal-weight fusion metrics with the updated fusion
support (``equal`` strategy; thresholds frozen on development OOF predictions)
alongside the gated significance-weighted fusion already written by the runs.
Run it after the four dataset runners have written their ``summary/`` tables.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eeg_bg.classifier_analysis import binary_metrics, holm
from eeg_bg.input_selection.statistics import paired_subject_bootstrap
DEFAULT_RUNS = {
    "erp_core_flanker": ROOT / "results" / "erpcore_flanker_ecmad_classifier_mdd",
    "ds004584": ROOT / "results" / "ds004584_ecmad_classifier_mdd18",
    "tuep": ROOT / "results" / "tuep_ecmad_classifier_mdd",
    "tuab": ROOT / "results" / "tuab_ecmad_classifier_mdd",
}
METHOD_ORDER = ("raw", "ica", "mwf", "xdawn", "ecmad")
BASELINES = METHOD_ORDER[:-1]
FAMILIES = ("power", "connectivity")
METHOD_LABELS = {"raw": "Raw", "ica": "常规 ICA", "mwf": "常规 MWF",
                 "xdawn": "xDAWN（同 ECMAD 分组）", "ecmad": "ECMAD"}
DATASET_LABELS = {
    "erp_core_flanker": "ERP-CORE Flankers（congruent vs incongruent，试次级）",
    "ds004584": "ds004584（PD vs Control，被试级）",
    "tuep": "TUEP（epilepsy vs control，患者级）",
    "tuab": "TUAB（abnormal vs normal，患者级）",
}
CLASS_TEXT = {
    "erp_core_flanker": "congruent=0 / incongruent=1",
    "ds004584": "Control=0 / PD=1",
    "tuep": "epilepsy=0 / control=1",
    "tuab": "abnormal=0 / normal=1",
}
N_BOOT = 2000
SEED = 42


def _value(row, *names, default=np.nan):
    for name in names:
        if name in row and pd.notna(row[name]):
            return row[name]
    return default


def normalise_metrics(dataset: str, frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in frame.to_dict("records"):
        rows.append({
            "dataset": dataset,
            "line": _value(row, "line", "family"),
            "method": row["method"],
            "candidate": row.get("candidate", ""),
            "n_features": _value(row, "n_features"),
            "dev_oof_auroc": _value(row, "dev_oof_auroc", "oof_auroc"),
            "auroc": _value(row, "test_auroc", "auroc"),
            "auroc_ci95_low": _value(row, "test_auroc_ci95_low",
                                     "auroc_ci95_low"),
            "auroc_ci95_high": _value(row, "test_auroc_ci95_high",
                                      "auroc_ci95_high"),
            "auprc": _value(row, "test_auprc", "auprc"),
            "balanced_accuracy": _value(row, "test_balanced_accuracy",
                                        "balanced_accuracy"),
            "sensitivity": _value(row, "test_sensitivity", "sensitivity"),
            "specificity": _value(row, "test_specificity", "specificity"),
            "f1": _value(row, "test_f1", "f1"),
            "accuracy": _value(row, "test_accuracy", "accuracy"),
        })
    table = pd.DataFrame(rows)
    table["method"] = pd.Categorical(table.method, METHOD_ORDER, ordered=True)
    table["line"] = pd.Categorical(table.line, FAMILIES, ordered=True)
    return table.sort_values(["line", "method"]).reset_index(drop=True)


def normalise_fusion(dataset: str, frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in frame.to_dict("records"):
        rows.append({
            "dataset": dataset,
            "method": row["method"],
            "power_weight": _value(row, "power_weight", "power"),
            "connectivity_weight": _value(row, "connectivity_weight",
                                          "connectivity"),
            "strategy": row.get("strategy", ""),
            "equal_test_auroc": _value(row, "equal_test_auroc"),
            "auroc": _value(row, "auroc", "fused_test_auroc"),
            "auroc_ci95_low": _value(row, "auroc_ci95_low"),
            "auroc_ci95_high": _value(row, "auroc_ci95_high"),
            "auprc": _value(row, "auprc"),
            "balanced_accuracy": _value(row, "balanced_accuracy"),
            "sensitivity": _value(row, "sensitivity"),
            "specificity": _value(row, "specificity"),
            "f1": _value(row, "f1"),
            "accuracy": _value(row, "accuracy"),
        })
    table = pd.DataFrame(rows)
    table["method"] = pd.Categorical(table.method, METHOD_ORDER, ordered=True)
    return table.sort_values("method").reset_index(drop=True)


def normalise_contrasts(dataset: str, frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if "metric" in frame:
        frame = frame[frame.metric.eq("auroc")]
    rows = []
    for row in frame.to_dict("records"):
        baseline = row.get("method", row.get("baseline"))
        rows.append({
            "dataset": dataset,
            "line": _value(row, "line", "family", default="fusion"),
            "baseline": baseline,
            "delta_auroc": _value(row, "delta", "delta_auroc"),
            "ci95_low": _value(row, "ci95_low"),
            "ci95_high": _value(row, "ci95_high"),
            "p": _value(row, "p", "p_value"),
            "p_holm": _value(row, "p_holm"),
        })
    table = pd.DataFrame(rows)
    table["baseline"] = pd.Categorical(table.baseline, BASELINES, ordered=True)
    return table.sort_values(["line", "baseline"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Equal-weight two-line fusion (computed from saved predictions)
# ---------------------------------------------------------------------------
def fast_threshold(labels, probability):
    """Vectorized equivalent of ``eeg_bg.input_selection.model.threshold``.

    The original helper scans every candidate threshold with
    ``balanced_accuracy_score``; for the 10k-trial development sets that is
    slow.  Sorting the class-specific probabilities gives the same balanced
    accuracy at every candidate and keeps the original tie rule
    (maximize balanced accuracy, then distance to 0.5, then smaller value).
    """
    labels = np.asarray(labels, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if labels.ndim != 1 or probability.shape != labels.shape:
        raise ValueError("Labels and probabilities must align")
    if not np.unique(labels).size == 2:
        raise ValueError("Threshold selection needs both classes")
    candidates = np.unique(np.r_[
        0.5, probability, np.nextafter(probability.max(), np.inf)])
    positive = np.sort(probability[labels == 1])
    negative = np.sort(probability[labels == 0])
    tp = positive.size - np.searchsorted(positive, candidates, side="left")
    fp = negative.size - np.searchsorted(negative, candidates, side="left")
    balanced = 0.5 * (tp / positive.size
                      + (negative.size - fp) / negative.size)
    order = np.lexsort((candidates, np.abs(candidates - 0.5), -balanced))
    return float(candidates[order[0]])


def _selected_candidates(path: Path) -> dict[str, str]:
    selection = pd.read_csv(path / "summary" / "ecmad_candidates_by_line.csv")
    chosen = selection[selection.selected]
    if set(chosen.family) != set(FAMILIES) or len(chosen) != len(FAMILIES):
        raise ValueError(f"Expected one selected ECMAD candidate per line in {path}")
    return {row.family: row.candidate for row in chosen.itertuples()}


def _grouped_participant_table(frame):
    grouped = frame.groupby(
        ["family", "candidate", "participant_id"], as_index=False).agg(
        label=("label", "first"), labels=("label", "nunique"),
        pred_proba=("pred_proba", "mean"))
    if (grouped["labels"] > 1).any():
        raise ValueError("Conflicting labels within a participant/candidate")
    return (grouped.drop(columns="labels")
            .sort_values(["family", "candidate", "participant_id"])
            .reset_index(drop=True))


def _grouped_trial_table(frame):
    grouped = frame.groupby(
        ["family", "candidate", "trial_id"], as_index=False).agg(
        subject_id=("subject_id", "first"),
        label=("label", "first"), labels=("label", "nunique"),
        pred_proba=("pred_proba", "mean"))
    if (grouped["labels"] > 1).any():
        raise ValueError("Conflicting labels within a trial/candidate")
    return (grouped.drop(columns="labels")
            .sort_values(["family", "candidate", "trial_id"])
            .reset_index(drop=True))


def _line_rows(table, family, candidate):
    part = table[table.family.eq(family) & table.candidate.eq(candidate)]
    if part.empty:
        raise ValueError(f"No predictions for {family}/{candidate}")
    return part.reset_index(drop=True)


def _bootstrap_samples(labels, probabilities, groups, *, participant,
                       n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap AUROC samples for all methods at once.

    Participant-level datasets resample within each label stratum (matching
    the per-run class-stratified bootstrap); trial-level Flankers resamples
    whole subjects (matching the Flankers runner).  All methods share the
    same replicate, so contrast deltas align with the per-method intervals.
    """
    labels = np.asarray(labels, dtype=int)
    rng = np.random.default_rng(seed)
    samples = {method: [] for method in METHOD_ORDER}
    if participant:
        positive = np.flatnonzero(labels == 1)
        negative = np.flatnonzero(labels == 0)
        for _ in range(n_boot):
            sample = np.r_[
                rng.choice(positive, len(positive), replace=True),
                rng.choice(negative, len(negative), replace=True)]
            for method in METHOD_ORDER:
                samples[method].append(roc_auc_score(
                    labels[sample], probabilities[method][sample]))
    else:
        _, indices = _subject_indices(np.asarray(groups))
        for _ in range(n_boot):
            chosen = rng.integers(0, len(indices), len(indices))
            sample = np.concatenate([indices[index] for index in chosen])
            if np.unique(labels[sample]).size < 2:
                continue
            for method in METHOD_ORDER:
                samples[method].append(roc_auc_score(
                    labels[sample], probabilities[method][sample]))
    return {method: np.asarray(values) for method, values in samples.items()}


def _subject_indices(groups):
    subjects = np.asarray(sorted(set(groups)), dtype=object)
    indices = [np.flatnonzero(groups == subject) for subject in subjects]
    return subjects, indices


def _participant_contrasts(labels, probabilities):
    rows = []
    for baseline in BASELINES:
        paired = paired_subject_bootstrap(
            labels, probabilities["ecmad"], probabilities[baseline],
            np.arange(len(labels)), n_boot=N_BOOT, seed=SEED, strata=labels)
        rows.append({
            "baseline": baseline, "delta_auroc": float(paired.delta),
            "ci95_low": float(paired.ci_low), "ci95_high": float(paired.ci_high),
            "p": float(paired.p_value),
        })
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p.to_numpy())
    return table


def _cluster_contrasts(samples):
    rows = []
    for baseline in BASELINES:
        deltas = samples["ecmad"] - samples[baseline]
        low, high = np.quantile(deltas, [0.025, 0.975])
        p_value = 2 * min(float((deltas <= 0).mean()),
                          float((deltas >= 0).mean()))
        rows.append({
            "baseline": baseline, "delta_auroc": float(deltas.mean()),
            "ci95_low": float(low), "ci95_high": float(high),
            "p": float(min(1.0, p_value)),
        })
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p.to_numpy())
    return table


def _equal_fusion_rows(dataset, method, dev_fused, test_fused, test_labels,
                       ci_low, ci_high, dev_labels):
    cut = fast_threshold(dev_labels, dev_fused)
    metrics = binary_metrics(test_labels, test_fused, cut)
    return {
        "dataset": dataset, "method": method,
        "power_weight": 0.5, "connectivity_weight": 0.5, "strategy": "equal",
        "dev_oof_auroc": float(roc_auc_score(dev_labels, dev_fused)),
        "dev_oof_auprc": float(average_precision_score(dev_labels, dev_fused)),
        "auroc": float(metrics["auroc"]),
        "auroc_ci95_low": float(ci_low), "auroc_ci95_high": float(ci_high),
        "auprc": float(metrics["auprc"]),
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "sensitivity": float(metrics["sensitivity"]),
        "specificity": float(metrics["specificity"]),
        "f1": float(metrics["f1"]),
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "mcc": float(metrics["mcc"]),
        "kappa": float(metrics["kappa"]),
        "brier": float(metrics["brier"]),
        "threshold": float(cut),
        "n": int(metrics["n"]), "positives": int(metrics["positives"]),
    }


def compute_equal_fusion(dataset: str, path: Path):
    """Return equal-weight fusion metrics and contrasts for one run."""
    selected = _selected_candidates(path)
    validation = pd.read_csv(path / "predictions" / "validation_oof.csv")
    testing = pd.read_csv(path / "predictions" / "test_folds.csv")
    trial = dataset == "erp_core_flanker"
    if trial:
        dev_table = _grouped_trial_table(validation)
        test_table = _grouped_trial_table(testing)
        id_col = "trial_id"
    else:
        dev_table = _grouped_participant_table(validation)
        test_table = _grouped_participant_table(testing)
        id_col = "participant_id"
    dev_probs = {family: {} for family in FAMILIES}
    test_probs = {family: {} for family in FAMILIES}
    dev_ids = dev_labels = test_ids = test_labels = None
    dev_subjects = test_subjects = None
    for family in FAMILIES:
        for method in METHOD_ORDER:
            candidate = selected[family] if method == "ecmad" else method
            dev = _line_rows(dev_table, family, candidate)
            test = _line_rows(test_table, family, candidate)
            if dev_ids is None:
                dev_ids = dev[id_col].to_numpy()
                dev_labels = dev.label.to_numpy(dtype=int)
                test_ids = test[id_col].to_numpy()
                test_labels = test.label.to_numpy(dtype=int)
                if trial:
                    dev_subjects = dev.subject_id.to_numpy()
                    test_subjects = test.subject_id.to_numpy()
            else:
                for frame, ids, labels, name in (
                        (dev, dev_ids, dev_labels, "Development"),
                        (test, test_ids, test_labels, "Test")):
                    if not np.array_equal(frame[id_col].to_numpy(), ids) \
                            or not np.array_equal(
                                frame.label.to_numpy(dtype=int), labels):
                        raise ValueError(
                            f"{name} rows differ between methods/families")
                if trial:
                    if not np.array_equal(dev.subject_id.to_numpy(),
                                          dev_subjects) \
                            or not np.array_equal(test.subject_id.to_numpy(),
                                                 test_subjects):
                        raise ValueError("Subjects differ between methods/families")
            dev_probs[family][method] = dev.pred_proba.to_numpy(dtype=float)
            test_probs[family][method] = test.pred_proba.to_numpy(dtype=float)
    dev_fused = {
        method: 0.5 * dev_probs["power"][method]
        + 0.5 * dev_probs["connectivity"][method]
        for method in METHOD_ORDER}
    test_fused = {
        method: 0.5 * test_probs["power"][method]
        + 0.5 * test_probs["connectivity"][method]
        for method in METHOD_ORDER}
    samples = _bootstrap_samples(
        test_labels, test_fused, test_subjects, participant=not trial)
    rows = []
    for method in METHOD_ORDER:
        low, high = np.quantile(samples[method], [0.025, 0.975])
        rows.append(_equal_fusion_rows(
            dataset, method, dev_fused[method], test_fused[method],
            test_labels, float(low), float(high), dev_labels))
    table = pd.DataFrame(rows)
    table["method"] = pd.Categorical(table.method, METHOD_ORDER, ordered=True)
    table = table.sort_values("method").reset_index(drop=True)
    contrasts = (_cluster_contrasts(samples) if trial
                 else _participant_contrasts(test_labels, test_fused))
    contrasts["line"] = "fusion"
    contrasts["strategy"] = "equal"
    contrasts["dataset"] = dataset
    contrasts["baseline"] = pd.Categorical(contrasts.baseline, BASELINES,
                                            ordered=True)
    contrasts = contrasts.sort_values("baseline").reset_index(drop=True)
    columns = ["dataset", "line", "strategy", "baseline", "delta_auroc",
               "ci95_low", "ci95_high", "p", "p_holm"]
    return table, contrasts[columns]


def fmt(value, digits=3):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(number):
        return "NA"
    return f"{number:.{digits}f}"


def md_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |",
             "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def metric_table(table: pd.DataFrame, dataset: str) -> str:
    part = table[table.dataset.eq(dataset)]
    rows = []
    for line in FAMILIES:
        for method in METHOD_ORDER:
            item = part[part.line.eq(line) & part.method.eq(method)]
            if item.empty:
                continue
            row = item.iloc[0]
            rows.append({
                "特征线": line, "模型": METHOD_LABELS[method],
                "特征数": int(row.n_features) if pd.notna(row.n_features) else "NA",
                "开发集 OOF AUROC": fmt(row.dev_oof_auroc),
                "测试 AUROC [95% CI]": f"{fmt(row.auroc)} "
                                     f"[{fmt(row.auroc_ci95_low)}, "
                                     f"{fmt(row.auroc_ci95_high)}]",
                "AUPRC": fmt(row.auprc),
                "平衡准确率": fmt(row.balanced_accuracy),
                "F1": fmt(row.f1),
            })
    return md_table(pd.DataFrame(rows))


def fusion_table(table: pd.DataFrame, dataset: str) -> str:
    """Gated (significance-weighted) fusion metrics."""
    part = table[table.dataset.eq(dataset)]
    rows = []
    for method in METHOD_ORDER:
        item = part[part.method.eq(method)]
        if item.empty:
            continue
        row = item.iloc[0]
        rows.append({
            "模型": METHOD_LABELS[method],
            "power/conn 权重": f"{fmt(row.power_weight, 2)} / "
                             f"{fmt(row.connectivity_weight, 2)}",
            "测试 AUROC [95% CI]": f"{fmt(row.auroc)} "
                                 f"[{fmt(row.auroc_ci95_low)}, "
                                 f"{fmt(row.auroc_ci95_high)}]",
            "AUPRC": fmt(row.auprc),
            "平衡准确率": fmt(row.balanced_accuracy),
            "灵敏度": fmt(row.sensitivity),
            "特异度": fmt(row.specificity),
            "F1": fmt(row.f1),
        })
    return md_table(pd.DataFrame(rows))


def equal_fusion_table(table: pd.DataFrame, dataset: str) -> str:
    """Equal-weight (0.5:0.5) fusion metrics."""
    part = table[table.dataset.eq(dataset)]
    rows = []
    for method in METHOD_ORDER:
        item = part[part.method.eq(method)]
        if item.empty:
            continue
        row = item.iloc[0]
        rows.append({
            "模型": METHOD_LABELS[method],
            "power/conn 权重": f"{fmt(row.power_weight, 2)} / "
                             f"{fmt(row.connectivity_weight, 2)}",
            "开发集 OOF AUROC": fmt(row.dev_oof_auroc),
            "测试 AUROC [95% CI]": f"{fmt(row.auroc)} "
                                 f"[{fmt(row.auroc_ci95_low)}, "
                                 f"{fmt(row.auroc_ci95_high)}]",
            "AUPRC": fmt(row.auprc),
            "平衡准确率": fmt(row.balanced_accuracy),
            "灵敏度": fmt(row.sensitivity),
            "特异度": fmt(row.specificity),
            "F1": fmt(row.f1),
            "准确率": fmt(row.accuracy),
        })
    return md_table(pd.DataFrame(rows))


def contrast_table(table: pd.DataFrame, dataset: str) -> str:
    part = table[table.dataset.eq(dataset)]
    rows = []
    for line in ("power", "connectivity", "fusion"):
        for baseline in BASELINES:
            item = part[part.line.eq(line) & part.baseline.eq(baseline)]
            if item.empty:
                continue
            row = item.iloc[0]
            rows.append({
                "特征线": line, "对比": METHOD_LABELS[baseline],
                "ΔAUROC（ECMAD−基线）": fmt(row.delta_auroc),
                "95% CI": f"[{fmt(row.ci95_low)}, {fmt(row.ci95_high)}]",
                "p": fmt(row.p, 4), "Holm p": fmt(row.p_holm, 4),
            })
    return md_table(pd.DataFrame(rows))


def equal_contrast_table(table: pd.DataFrame, dataset: str) -> str:
    part = table[table.dataset.eq(dataset)]
    rows = []
    for baseline in BASELINES:
        item = part[part.baseline.eq(baseline)]
        if item.empty:
            continue
        row = item.iloc[0]
        rows.append({
            "对比": METHOD_LABELS[baseline],
            "ΔAUROC（ECMAD−基线）": fmt(row.delta_auroc),
            "95% CI": f"[{fmt(row.ci95_low)}, {fmt(row.ci95_high)}]",
            "p": fmt(row.p, 4), "Holm p": fmt(row.p_holm, 4),
        })
    return md_table(pd.DataFrame(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "ecmad_classifier_benchmark")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    metrics, fusion, contrasts, missing = [], [], [], []
    equal_fusion, equal_contrasts = [], []
    summaries = {}
    for dataset, path in DEFAULT_RUNS.items():
        summary = path / "summary"
        metrics_path = summary / "metrics_by_line.csv"
        fusion_path = summary / "fusion_metrics.csv"
        contrasts_path = summary / "paired_contrasts_by_line.csv"
        if not (metrics_path.is_file() and fusion_path.is_file()
                and contrasts_path.is_file()):
            missing.append(dataset)
            continue
        metrics.append(normalise_metrics(
            dataset, pd.read_csv(metrics_path)))
        fusion.append(normalise_fusion(dataset, pd.read_csv(fusion_path)))
        contrasts.append(normalise_contrasts(
            dataset, pd.read_csv(contrasts_path)))
        equal_table, equal_contrast = compute_equal_fusion(dataset, path)
        # Sanity check against the equal_test_auroc column written by the runs.
        stored = pd.read_csv(fusion_path)
        if "equal_test_auroc" in stored:
            merged = equal_table.merge(
                stored[["method", "equal_test_auroc"]], on="method",
                how="left", suffixes=("", "_stored"))
            difference = np.abs(merged.auroc.to_numpy(dtype=float)
                                - merged.equal_test_auroc.to_numpy(dtype=float))
            if np.nanmax(difference) > 1e-9:
                raise ValueError(
                    f"Equal-fusion AUROC differs from stored equal_test_auroc in {dataset}")
        equal_fusion.append(equal_table)
        equal_contrasts.append(equal_contrast)
        if (summary / "state.json").is_file():
            summaries[dataset] = json.loads(
                (summary / "state.json").read_text())
        # Fusion contrasts are optional but useful.
        fusion_contrast = summary / "fusion_paired_contrasts.csv"
        if fusion_contrast.is_file():
            frame = pd.read_csv(fusion_contrast)
            if "metric" in frame:
                frame = frame[frame.metric.eq("auroc")]
            frame = frame.assign(line="fusion")
            contrasts.append(normalise_contrasts(dataset, frame))
        else:
            # TUEP/TUAB write under summary/analysis/, ds004584 under analysis/.
            for alt in (summary / "analysis" / "fusion_contrasts.csv",
                        path / "analysis" / "fusion_contrasts.csv"):
                if not alt.is_file():
                    continue
                frame = pd.read_csv(alt).assign(line="fusion")
                if "method" not in frame and "baseline" in frame:
                    frame = frame.rename(columns={"baseline": "method"})
                contrasts.append(normalise_contrasts(dataset, frame))
                break

    if missing:
        raise SystemExit(
            "Missing completed runs: " + ", ".join(missing)
            + ". Finish the dataset runners before building the comparison.")

    metrics = pd.concat(metrics, ignore_index=True)
    fusion = pd.concat(fusion, ignore_index=True)
    contrasts = pd.concat(contrasts, ignore_index=True)
    equal_fusion = pd.concat(equal_fusion, ignore_index=True)
    equal_contrasts = pd.concat(equal_contrasts, ignore_index=True)
    metrics.to_csv(output / "metrics_all.csv", index=False)
    fusion.to_csv(output / "fusion_all.csv", index=False)
    equal_fusion.to_csv(output / "fusion_equal_all.csv", index=False)
    contrasts.to_csv(output / "contrasts_all.csv", index=False)
    equal_contrasts.to_csv(output / "fusion_equal_contrasts_all.csv", index=False)

    sections = [f"""# ECMAD 分类器与四种 XGBoost 基线：四数据集统一比较

> 注：本工作树（`origin/ecmad` 分支）在统一四数据集协议下，仅将 ECMAD 分解替换为 `origin/ecmad` 方案（`epoch_length_sec=12.0`、`nperseg_sec=3.0`、overlap-save + Hann 交叉淡化、`filter_magnitude_threshold=50.0`），其余预处理、划分、特征线、融合策略与四种基线均与 `master` 保持一致。

本文件由 `scripts/build_ecmad_classifier_comparison.py` 从各数据集
`summary/` 下的指标表以及保存的逐折预测生成，不重新训练模型。生成时间：
{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}。

## 1. 统一协议

四个数据集使用同一套协议（2026-12 重跑）：

1. **无保护频带与相干功率门**：ECMAD 与常规 MWF 都用
   `protected_band_hz=null`、`coherent_gate_enabled=false`；ECMAD 沿用
   `origin/ecmad` 方案的 `filter_magnitude_threshold=50.0`（12 s epoch、
   `nperseg_sec=3.0`、overlap-save + Hann 交叉淡化），常规 MWF 基线保持
   `filter_magnitude_threshold=null`、窗长与 `nperseg` 同 `master`；候选只由
   相干门限（0.15）与相位门决定。
2. **只搜索 coherent 与 specific**：ECMAD 候选为 7 个相位门
   （0.02、0.05、0.1、0.3、0.5、1.0、π rad）× {{specific, coherent}}；
   raw 与 combo 不参与搜索。
3. **MDD 导联组方案**：只保留出现在 ECMAD 四组中的导联；基线使用与 ECMAD
   完全相同的导联。ERP-CORE 把 P7/P8 映射为 T5/T6，T3/T4 未记录；
   ds004584 的 Pz 是参考电极，因此为 19−1=18 导。
4. **单线与两线融合**：power 线（每导联相对/对数频带功率）与
   connectivity 线（同源电极对相干/PLV）分别训练、分别报告。融合同时给出
   两种策略，阈值都在开发集 OOF 预测上冻结：
   - **统计学显著性加权融合**（`gated_power_law`，τ=0.1，γ=2）：根据开发集
     配对 bootstrap 的 AUROC 差及 95% CI 决定两线权重与硬门控；各 run 的
     `summary/fusion_metrics.csv` 和 `fusion_all.csv` 给出该策略。
   - **等权融合**（`equal`，固定 0.5:0.5）：两线概率直接等权平均；
     `fusion_equal_all.csv` 由保存的逐折预测按相同协议重新计算（不重新
     训练），阈值同样在开发集 OOF 等权融合预测上冻结。
5. **四种 XGBoost 基线**：Raw、常规 ICA、常规 MWF 与 xDAWN（按 ECMAD 的
   channel group 分别拟合监督空间滤波，只在训练折拟合）；四者在相同导联、
   相同窗/试次、相同划分和相同 XGBoost 参数上训练。
6. **划分**：每个数据集都是受试者/患者级分层 20% 锁定测试集 + 开发集
   5 折交叉验证（4/5 训练、1/5 验证）；测试集在所有折中保持锁定。
7. **比较**：以 ECMAD 为参照，对测试集做配对 bootstrap（按受试者/患者
   重采样），报告 ΔAUROC、95% CI、Holm 校正 p 值；单线、显著性加权融合
   与等权融合分别给出配对比较。

各组件的实现集中在 `eeg_bg/classifier_protocol.py` 与
`eeg_bg/classifier_analysis.py`。
"""]
    characteristics = []
    for dataset, path in DEFAULT_RUNS.items():
        if dataset not in set(metrics.dataset):
            continue
        state = summaries.get(dataset, {})
        config_path = path / "run_config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        characteristics.append({
            "数据集": DATASET_LABELS[dataset],
            "标签": CLASS_TEXT[dataset],
            "导联数": len(config.get("channels", [])),
            "ECMAD 组规模": config.get("channel_groups", []),
            "受试者/患者": state.get("n_subjects", "NA"),
            "测试规模": (f"{state.get('n_test', 'NA')} 试次"
                         if dataset == "erp_core_flanker"
                         else f"{state.get('n_test', 'NA')} 人"),
            "折数": state.get("folds", "NA"),
        })
    if characteristics:
        sections.append("## 2. 各数据集与划分\n\n"
                        + md_table(pd.DataFrame(characteristics)) + "\n")

    for dataset in DEFAULT_RUNS:
        if dataset not in set(metrics.dataset):
            continue
        state = summaries.get(dataset, {})
        try:
            run_text = DEFAULT_RUNS[dataset].relative_to(ROOT)
        except ValueError:
            run_text = DEFAULT_RUNS[dataset]
        sections.append(f"""## {DATASET_LABELS[dataset]}

- 运行目录：`{run_text}`；详细报告：`{run_text}/report.md`。
- 受试者/患者：{state.get('n_subjects', 'NA')}；
  开发集：{state.get('n_development', 'NA')}；
  测试集：{state.get('n_test', 'NA')}；
  折数：{state.get('folds', 'NA')}。
- ECMAD 自动选择：{state.get('selected', state.get('selected_ecmad', 'NA'))}。

### 单线指标

{metric_table(metrics, dataset)}

### 两线融合：统计学显著性加权（gated_power_law）

{fusion_table(fusion, dataset)}

### 两线融合：等权（equal，0.5:0.5）

{equal_fusion_table(equal_fusion, dataset)}

等权融合概率的配对比较（ECMAD − 基线）：

{equal_contrast_table(equal_contrasts, dataset)}

### 与 ECMAD 的配对比较

单线以及显著性加权融合概率的配对比较（表中 `fusion` 行对应
`gated_power_law`）：

{contrast_table(contrasts, dataset)}
""")

    # Cross-dataset summary: rank of ECMAD among the methods per
    # dataset/line and count of Holm-significant improvements.
    rows = []
    for (dataset, line), group in metrics.groupby(["dataset", "line"],
                                                  observed=True):
        group = group.dropna(subset=["auroc"])
        if group.empty:
            continue
        order = group.sort_values("auroc", ascending=False)
        rank = int(np.flatnonzero(order.method.astype(str).to_numpy()
                                  == "ecmad")[0]) + 1
        rows.append({"dataset": dataset, "line": line,
                     "ecmad_auroc": float(
                         group.loc[group.method.eq("ecmad"), "auroc"].iloc[0]),
                     "best_method": str(order.method.iloc[0]),
                     "ecmad_rank": rank})
    ranks = pd.DataFrame(rows)
    rank_table = ranks.copy()
    rank_table["dataset"] = rank_table.dataset.map(DATASET_LABELS)
    rank_table["ecmad_auroc"] = rank_table.ecmad_auroc.map(fmt)
    rank_table.columns = ["数据集", "特征线", "ECMAD AUROC", "最优模型",
                          "ECMAD 排名（1=最好）"]
    significant = contrasts[(contrasts.line.ne("fusion"))
                            & (contrasts.p_holm < 0.05)
                            & (contrasts.delta_auroc > 0)]
    significant_fusion = contrasts[(contrasts.line.eq("fusion"))
                                   & (contrasts.p_holm < 0.05)
                                   & (contrasts.delta_auroc > 0)]
    significant_equal = equal_contrasts[
        (equal_contrasts.p_holm < 0.05) & (equal_contrasts.delta_auroc > 0)]

    # Fusion strategy summary per dataset.
    strategy_rows = []
    for dataset in DEFAULT_RUNS:
        if dataset not in set(metrics.dataset):
            continue
        gated = fusion[fusion.dataset.eq(dataset) & fusion.method.eq("ecmad")]
        equal = equal_fusion[
            equal_fusion.dataset.eq(dataset) & equal_fusion.method.eq("ecmad")]
        power = metrics[metrics.dataset.eq(dataset)
                        & metrics.line.eq("power")
                        & metrics.method.eq("ecmad")]
        connectivity = metrics[metrics.dataset.eq(dataset)
                               & metrics.line.eq("connectivity")
                               & metrics.method.eq("ecmad")]
        dataset_equal = equal_fusion[equal_fusion.dataset.eq(dataset)]
        order = dataset_equal.sort_values("auroc", ascending=False)
        equal_rank = int(np.flatnonzero(
            order.method.astype(str).to_numpy() == "ecmad")[0]) + 1
        strategy_rows.append({
            "数据集": DATASET_LABELS[dataset],
            "power 单线": fmt(power.auroc.iloc[0]) if not power.empty else "NA",
            "connectivity 单线": (fmt(connectivity.auroc.iloc[0])
                                 if not connectivity.empty else "NA"),
            "显著性加权融合 ECMAD": (fmt(gated.auroc.iloc[0])
                                  if not gated.empty else "NA"),
            "等权融合 ECMAD": fmt(equal.auroc.iloc[0]) if not equal.empty else "NA",
            "等权融合最优模型": METHOD_LABELS[str(order.method.iloc[0])]
            if not order.empty else "NA",
            "ECMAD 等权排名": equal_rank,
        })
    strategy_table = md_table(pd.DataFrame(strategy_rows))
    sections.append(f"""## 跨数据集汇总

### 单线 ECMAD 排名

{md_table(rank_table)}

### ECMAD 融合策略对比

{strategy_table}

- 单线指标中，ECMAD 在 Holm 校正后显著优于基线的组合数：
  {len(significant)}（全部为 {len(contrasts[contrasts.line.ne('fusion')])} 个单线对比）。
- 显著性加权融合（`gated_power_law`）中，ECMAD 在 Holm 校正后显著优于基线的
  组合数：{len(significant_fusion)}。
- 等权融合（`equal`）中，ECMAD 在 Holm 校正后显著优于基线的组合数：
  {len(significant_equal)}（共 {len(equal_contrasts)} 个对比）。
- 重要提醒：各数据集测试集规模有限（ERP-CORE 8 名测试受试者、
  ds004584 {summaries.get('ds004584', {}).get('n_test', 29)} 人、
  TUEP {summaries.get('tuep', {}).get('n_test', 36)} 人、
  TUAB {summaries.get('tuab', {}).get('n_test', 453)} 人），
  AUROC 的 95% CI 很宽；“未显著”不等于“无差异”。
""")
    sections.append("""## 解读与局限

- 本比较衡量的是下游任务相关信息的保留/增益，是间接去噪指标；它不能单独
  证明 ECMAD 去除了伪迹而不是脑源信号。
- ECMAD 在开发集上搜索 14 个相位/分支候选，而基线是单一模型；测试集未参与
  选择，因此测试集指标不含选择偏乐观，但开发集 OOF 一列对被选候选偏乐观。
  每个 run 另给出留一折选择后的 nested OOF AUROC 供参考。
- ERP-CORE Flankers 的标签是试次级 congruent/incongruent，其余三个数据集是
  受试者/患者级疾病标签；两类任务的 AUROC 不可直接横向比较，只能分别在
  各自数据集内比较方法与基线。
- ICA 没有 EOG 导联，用 FP1/FP2 均值作眼动代理；常规 MWF 在短窗、多导联时
  可能过度相消；这些基线实现与仓库既有分类器一致。
- xDAWN 是监督基线：空间滤波器用训练折标签拟合，再在成分信号上提取两条
  特征线。它衡量“有监督空间滤波能保留多少任务信息”，不是无监督去噪的
  对照；其 connectivity 线在 TUEP/TUAB 上最强，说明结论依赖数据集。
- 两种融合策略对两条线的强弱更敏感：`gated_power_law` 在开发集上根据 AUROC
  差及置信区间降低或剔除弱线，`equal` 固定 0.5:0.5，在线间差距大时会保留
  弱线的影响；本 benchmark 的等权融合指标由保存的逐折预测重新计算，测试集
  阈值固定于开发集 OOF 等权融合预测，未重新训练任何模型。
- 所有结果来自单一固定划分；不同随机划分下测试集成员会变化。
""")
    (output / "report.md").write_text("\n".join(sections), encoding="utf-8")
    print(f"Wrote {output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
