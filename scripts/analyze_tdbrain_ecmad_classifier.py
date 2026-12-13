#!/usr/bin/env python3
"""Detailed statistical analysis for the TDbrain MDD_EC ECMAD classifier experiment.

Reads the saved fold predictions under ``results/tdbrain_ec_ecmad_classifier``
and writes exhaustive statistical tables plus a JSON payload consumed by the
HTML report.  No model is retrained.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, friedmanchisquare, mannwhitneyu, norm, spearmanr, wilcoxon
from scipy.stats import binomtest
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tdbrain_ec_ecmad_classifier"
ANALYSIS = OUT / "analysis"
METHODS = ("raw", "ica", "mwf", "xdawn", "ecmad")
METHOD_LABELS = {
    "raw": "Raw",
    "ica": "常规 ICA",
    "mwf": "常规 MWF",
    "xdawn": "xDAWN（同 ECMAD 分组）",
    "ecmad": "ECMAD（自动选择）",
}
SEED = 42
N_BOOT = 2000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def as_float(value):
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def logit(probability):
    probability = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(probability / (1 - probability))


def holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.ones_like(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, p_values[index] * (len(p_values) - rank))
        adjusted[index] = min(1.0, running)
    return adjusted


def binary_metrics(labels, probability, cut):
    labels = np.asarray(labels, dtype=int)
    probability = np.asarray(probability, dtype=float)
    prediction = (probability >= cut).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    lr_pos = sensitivity / (1 - specificity) if (1 - specificity) > 0 else float("inf")
    lr_neg = (1 - sensitivity) / specificity if specificity > 0 else float("inf")
    return {
        "auroc": float(roc_auc_score(labels, probability)),
        "auprc": float(average_precision_score(labels, probability)),
        "accuracy": float((prediction == labels).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, prediction)),
        "kappa": float(cohen_kappa_score(labels, prediction)),
        "brier": float(brier_score_loss(labels, probability)),
        "lr_pos": float(lr_pos),
        "lr_neg": float(lr_neg),
        "youden": float(sensitivity + specificity - 1),
        "threshold": float(cut),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n": int(len(labels)),
    }


def stratified_indices(labels, rng, n_boot=N_BOOT):
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    for _ in range(n_boot):
        yield np.r_[rng.choice(positive, len(positive), replace=True),
                    rng.choice(negative, len(negative), replace=True)]


def methods_order(probabilities):
    return [method for method in METHODS if method in probabilities]


def delong_components(labels, scores):
    """Paired DeLong placement values and covariance matrix."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 1:
        scores = scores[:, None]
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    m, n = len(positive), len(negative)
    comparison = (positive[:, None, :] > negative[None, :, :]).astype(float) \
        + 0.5 * (positive[:, None, :] == negative[None, :, :]).astype(float)
    v10 = comparison.mean(axis=1)
    v01 = comparison.mean(axis=0)
    auc = v10.mean(axis=0)
    s10 = np.atleast_2d(np.cov(v10, rowvar=False, ddof=1))
    s01 = np.atleast_2d(np.cov(v01, rowvar=False, ddof=1))
    covariance = s10 / m + s01 / n
    return auc, covariance


def delong_test(labels, score_a, score_b):
    auc, covariance = delong_components(labels, np.c_[score_a, score_b])
    delta = float(auc[0] - auc[1])
    variance = float(covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1])
    standard_error = float(np.sqrt(max(variance, 0.0)))
    if standard_error == 0:
        z_value, p_value = float("nan"), 1.0
    else:
        z_value = delta / standard_error
        p_value = float(2 * (1 - norm.cdf(abs(z_value))))
    return {
        "delta": delta,
        "se": standard_error,
        "z": float(z_value),
        "p": p_value,
        "ci_low": float(delta - 1.96 * standard_error),
        "ci_high": float(delta + 1.96 * standard_error),
        "auc_a": float(auc[0]),
        "auc_b": float(auc[1]),
    }


def calibration_fit(labels, probability):
    """Logistic recalibration: y ~ intercept + slope * logit(p)."""
    x = np.c_[np.ones(len(probability)), logit(probability)]
    beta = np.zeros(2)
    for _ in range(100):
        eta = x @ beta
        mu = 1 / (1 + np.exp(-eta))
        weight = np.clip(mu * (1 - mu), 1e-9, None)
        hessian = x.T @ (weight[:, None] * x) + 1e-8 * np.eye(2)
        gradient = x.T @ (labels - mu)
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(beta[0]), float(beta[1])


def expected_calibration_error(labels, probability, n_bins=10):
    order = np.argsort(probability)
    bins = np.array_split(order, n_bins)
    error = 0.0
    maximum = 0.0
    rows = []
    for indices in bins:
        if not len(indices):
            continue
        mean_probability = float(np.mean(probability[indices]))
        mean_label = float(np.mean(labels[indices]))
        weight = len(indices) / len(labels)
        gap = abs(mean_probability - mean_label)
        error += weight * gap
        maximum = max(maximum, gap)
        rows.append({"mean_probability": mean_probability,
                     "observed_rate": mean_label, "n": int(len(indices))})
    return float(error), float(maximum), rows


def load_metadata():
    path = Path("~/Data/TDbrain_EC/TDBRAIN_participants_V3.1.xlsx").expanduser()
    if not path.is_file():
        return None
    frame = pd.read_excel(path, sheet_name="TDBRAIN-V3.1")
    frame = frame.sort_values(["TDBRAIN_ID", "sessID"]).drop_duplicates("TDBRAIN_ID")
    return frame.set_index("TDBRAIN_ID")


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def main():
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    ensemble = pd.read_csv(OUT / "predictions" / "test_ensemble.csv")
    validation = pd.read_csv(OUT / "predictions" / "validation_oof.csv")
    test_folds = pd.read_csv(OUT / "predictions" / "test_folds.csv")
    metrics_table = pd.read_csv(OUT / "summary" / "metrics.csv")
    fold_metrics = pd.read_csv(OUT / "summary" / "fold_metrics.csv")
    candidates = pd.read_csv(OUT / "summary" / "ecmad_candidates.csv")
    state = json.loads((OUT / "summary" / "state.json").read_text())
    split_table = pd.read_csv(OUT / "splits.csv")
    recordings = pd.read_csv(OUT / "recordings.csv")
    prepare_status = pd.read_csv(OUT / "prepare_status.csv")
    prepare_failures = pd.read_csv(OUT / "prepare_failures.csv") \
        if (OUT / "prepare_failures.csv").is_file() else pd.DataFrame()

    labels = ensemble.label.to_numpy(dtype=int)
    probabilities = {method: ensemble[method].to_numpy(dtype=float)
                     for method in METHODS}
    thresholds = metrics_table.set_index("method").threshold.to_dict()

    # ---- Main metrics with bootstrap CIs --------------------------------
    main_rows = []
    for method in METHODS:
        point = binary_metrics(labels, probabilities[method], thresholds[method])
        point["method"] = method
        point["label"] = METHOD_LABELS[method]
        main_rows.append(point)
    main = pd.DataFrame(main_rows)

    metric_names = ("auroc", "auprc", "balanced_accuracy", "sensitivity",
                    "specificity", "ppv", "npv", "f1", "accuracy", "mcc",
                    "kappa", "brier")
    metrics_of_interest = ("auroc", "auprc", "balanced_accuracy",
                           "sensitivity", "specificity")
    rng = np.random.default_rng(SEED)
    bootstrap_values = {method: {metric: [] for metric in metric_names}
                        for method in METHODS}
    delta_samples = {metric: {method: [] for method in ("raw", "ica", "mwf", "xdawn")}
                     for metric in metrics_of_interest}
    for sample in stratified_indices(labels, rng, N_BOOT):
        sampled_labels = labels[sample]
        sampled = {}
        for method in METHODS:
            metrics = binary_metrics(sampled_labels, probabilities[method][sample],
                                     thresholds[method])
            sampled[method] = metrics
            for metric in metric_names:
                bootstrap_values[method][metric].append(metrics[metric])
        for metric in metrics_of_interest:
            for baseline in delta_samples[metric]:
                delta_samples[metric][baseline].append(
                    sampled["ecmad"][metric] - sampled[baseline][metric])

    ci_rows = []
    for method in METHODS:
        for metric in metric_names:
            values = np.asarray(bootstrap_values[method][metric], dtype=float)
            ci_rows.append({
                "method": method, "metric": metric,
                "ci_low": as_float(np.quantile(values, 0.025)),
                "ci_high": as_float(np.quantile(values, 0.975)),
            })
    ci_table = pd.DataFrame(ci_rows)
    ci_table.to_csv(ANALYSIS / "metric_bootstrap_ci.csv", index=False)

    # ---- ROC / PR curves -------------------------------------------------
    roc_data, pr_data = {}, {}
    for method in METHODS:
        fpr, tpr, _ = roc_curve(labels, probabilities[method])
        precision, recall, _ = precision_recall_curve(labels, probabilities[method])
        roc_data[method] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                            "auc": float(roc_auc_score(labels, probabilities[method]))}
        pr_data[method] = {"precision": precision.tolist(),
                           "recall": recall.tolist(),
                           "ap": float(average_precision_score(labels, probabilities[method]))}

    # ---- DeLong tests -----------------------------------------------------
    delong_rows = []
    for method in ("raw", "ica", "mwf", "xdawn"):
        result = delong_test(labels, probabilities["ecmad"], probabilities[method])
        delong_rows.append({"method": method, **result})
    delong_table = pd.DataFrame(delong_rows)
    delong_table["p_holm"] = holm(delong_table.p.values)
    delong_table.to_csv(ANALYSIS / "delong_tests.csv", index=False)

    # ---- Paired bootstrap deltas -----------------------------------------
    bootstrap_rows = []
    for metric in metrics_of_interest:
        for method in ("raw", "ica", "mwf", "xdawn"):
            values = np.asarray(delta_samples[metric][method], dtype=float)
            p_value = 2 * min((values <= 0).mean(), (values >= 0).mean())
            bootstrap_rows.append({
                "metric": metric, "method": method,
                "delta": float(values.mean()),
                "ci_low": float(np.quantile(values, 0.025)),
                "ci_high": float(np.quantile(values, 0.975)),
                "p": float(min(1.0, p_value)),
            })
    bootstrap_table = pd.DataFrame(bootstrap_rows)
    for metric, group in bootstrap_table.groupby("metric"):
        bootstrap_table.loc[group.index, "p_holm"] = holm(group.p.values)
    bootstrap_table.to_csv(ANALYSIS / "paired_bootstrap_deltas.csv", index=False)

    # ---- McNemar tests ----------------------------------------------------
    ecmad_correct = (probabilities["ecmad"] >= thresholds["ecmad"]) == labels
    mcnemar_rows = []
    for method in ("raw", "ica", "mwf", "xdawn"):
        baseline_correct = (probabilities[method] >= thresholds[method]) == labels
        b = int(np.sum(ecmad_correct & ~baseline_correct))
        c = int(np.sum(~ecmad_correct & baseline_correct))
        p_value = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
        mcnemar_rows.append({"method": method, "ecmad_correct_baseline_wrong": b,
                             "ecmad_wrong_baseline_correct": c,
                             "discordant": b + c, "p": p_value})
    mcnemar_table = pd.DataFrame(mcnemar_rows)
    mcnemar_table["p_holm"] = holm(mcnemar_table.p.values)
    mcnemar_table.to_csv(ANALYSIS / "mcnemar_tests.csv", index=False)

    # ---- Wilcoxon signed-rank on per-fold AUROC ---------------------------
    fold_auc = fold_metrics.pivot(index="fold", columns="method", values="auroc")
    fold_ba = fold_metrics.pivot(index="fold", columns="method", values="balanced_accuracy")
    wilcoxon_rows = []
    for method in ("raw", "ica", "mwf", "xdawn"):
        difference = fold_auc["ecmad"] - fold_auc[method]
        statistic, p_value = wilcoxon(fold_auc["ecmad"], fold_auc[method],
                                      zero_method="wilcox", alternative="two-sided")
        wilcoxon_rows.append({"method": method, "statistic": float(statistic),
                              "p": float(p_value),
                              "median_delta": float(difference.median())})
    wilcoxon_table = pd.DataFrame(wilcoxon_rows)
    wilcoxon_table["p_holm"] = holm(wilcoxon_table.p.values)
    wilcoxon_table.to_csv(ANALYSIS / "wilcoxon_fold_auroc.csv", index=False)

    # ---- Friedman test across methods ------------------------------------
    friedman_stat, friedman_p = friedmanchisquare(
        *[fold_auc[method].to_numpy() for method in METHODS])
    friedman = {"statistic": float(friedman_stat), "p": float(friedman_p),
                "methods": list(METHODS),
                "fold_auroc": fold_auc.to_dict(orient="index")}
    if friedman_p < 0.05:
        posthoc = []
        for left in METHODS:
            for right in METHODS:
                if left >= right:
                    continue
                statistic, p_value = wilcoxon(fold_auc[left], fold_auc[right],
                                              zero_method="wilcox",
                                              alternative="two-sided")
                posthoc.append({"left": left, "right": right,
                                "statistic": float(statistic), "p": float(p_value)})
        posthoc = pd.DataFrame(posthoc)
        posthoc["p_holm"] = holm(posthoc.p.values)
        posthoc.to_csv(ANALYSIS / "friedman_posthoc.csv", index=False)
        friedman["posthoc"] = posthoc.to_dict(orient="records")

    # ---- Calibration ------------------------------------------------------
    calibration_rows, calibration_curves = [], {}
    for method in METHODS:
        probability = probabilities[method]
        fraction_positive, mean_predicted = calibration_curve(
            labels, probability, n_bins=10, strategy="quantile")
        intercept, slope = calibration_fit(labels, probability)
        ece, mce, bins = expected_calibration_error(labels, probability)
        calibration_curves[method] = {
            "mean_predicted": mean_predicted.tolist(),
            "fraction_positive": fraction_positive.tolist(),
        }
        calibration_rows.append({
            "method": method, "brier": float(brier_score_loss(labels, probability)),
            "intercept": intercept, "slope": slope,
            "ece": ece, "mce": mce,
        })
    calibration_table = pd.DataFrame(calibration_rows)
    calibration_table.to_csv(ANALYSIS / "calibration.csv", index=False)

    # ---- Decision curve analysis -----------------------------------------
    prevalence = float(labels.mean())
    grid = np.round(np.arange(0.01, 0.99, 0.01), 2)
    decision = {"threshold": grid.tolist(),
                "treat_all": [], "treat_none": [0.0] * len(grid),
                "methods": {method: [] for method in METHODS}}
    for threshold in grid:
        decision["treat_all"].append(
            prevalence - (1 - prevalence) * threshold / (1 - threshold))
        for method in METHODS:
            prediction = probabilities[method] >= threshold
            tp = int(np.sum(prediction & (labels == 1)))
            fp = int(np.sum(prediction & (labels == 0)))
            net_benefit = tp / len(labels) - fp / len(labels) * threshold / (1 - threshold)
            decision["methods"][method].append(float(net_benefit))
    decision_points = [0.2, 0.4, 0.6, 0.8]
    decision_summary = {
        "thresholds": decision_points,
        "methods": {
            method: [float(decision["methods"][method][
                int(np.argmin(np.abs(grid - point)))]) for point in decision_points]
            for method in METHODS
        },
        "treat_all": [float(decision["treat_all"][
            int(np.argmin(np.abs(grid - point)))]) for point in decision_points],
        "treat_none": [0.0] * len(decision_points),
    }

    # ---- Score distributions ---------------------------------------------
    box_data = {"methods": list(METHODS), "control": [], "mdd": [], "outliers": []}
    for method in METHODS:
        for class_label, key in ((0, "control"), (1, "mdd")):
            values = probabilities[method][labels == class_label]
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            iqr = q3 - q1
            low = max(values.min(), q1 - 1.5 * iqr)
            high = min(values.max(), q3 + 1.5 * iqr)
            box_data[key].append([float(low), float(q1), float(median),
                                  float(q3), float(high)])
            outliers = values[(values < low) | (values > high)]
            for value in outliers:
                box_data["outliers"].append([METHODS.index(method), float(value),
                                             class_label])

    # ---- Method correlation ----------------------------------------------
    correlation = ensemble[list(METHODS)].corr(method="spearman")
    correlation_data = {
        "methods": list(METHODS),
        "matrix": correlation.to_numpy().tolist(),
    }

    # ---- ECMAD candidate analysis ----------------------------------------
    phase_order = ["g0.02", "g0.05", "g0.1", "g1", "g3.1"]
    branch_order = ["specific", "coherent", "combo"]
    oof_matrix = np.full((len(phase_order), len(branch_order)), np.nan)
    test_matrix = np.full_like(oof_matrix, np.nan)
    for row in candidates.itertuples():
        i = phase_order.index(row.phase_tag)
        j = branch_order.index(row.branch)
        oof_matrix[i, j] = row.oof_auroc
        test_matrix[i, j] = row.test_ensemble_auroc
    candidate_scatter = [
        {"x": float(row.oof_auroc), "y": float(row.test_ensemble_auroc),
         "label": f"{row.phase_tag}/{row.branch}",
         "selected": row.candidate == state["selected_ecmad"]}
        for row in candidates.itertuples()
    ]
    candidate_rho, candidate_rho_p = spearmanr(candidates.oof_auroc,
                                               candidates.test_ensemble_auroc)

    # ---- Cohort characteristics ------------------------------------------
    participant_labels = split_table[["participant_id", "label"]].drop_duplicates()
    test_ids = set(ensemble.participant_id)
    metadata = load_metadata()
    demographics = {}
    if metadata is not None:
        merged = participant_labels.merge(
            metadata.reset_index()[["TDBRAIN_ID", "age", "gender", "BDI_pre",
                                    "indication"]],
            left_on="participant_id", right_on="TDBRAIN_ID", how="left")
        merged["test"] = merged.participant_id.isin(test_ids)
        age_groups = [merged.loc[(merged.label == 0) & merged.age.notna(), "age"],
                      merged.loc[(merged.label == 1) & merged.age.notna(), "age"]]
        age_p = float(mannwhitneyu(*age_groups, alternative="two-sided").pvalue)
        gender_table = pd.crosstab(merged.label, merged.gender)
        if gender_table.shape == (2, 2):
            chi2, gender_p, _, expected = chi2_contingency(gender_table)
            if (expected < 5).any():
                _, gender_p = fisher_exact(gender_table.to_numpy())
            gender_p = float(gender_p)
        else:
            chi2, gender_p = float("nan"), float("nan")

        def describe(frame, label):
            subset = frame[frame.label == label]
            age = subset.age.dropna()
            male = int((subset.gender == 1).sum())
            total = int(subset.gender.notna().sum())
            bdi = subset.BDI_pre.dropna()
            return {
                "n": int(len(subset)),
                "age_n": int(len(age)),
                "age_mean": float(age.mean()) if len(age) else None,
                "age_sd": float(age.std()) if len(age) > 1 else None,
                "age_median": float(age.median()) if len(age) else None,
                "age_q1": float(age.quantile(0.25)) if len(age) else None,
                "age_q3": float(age.quantile(0.75)) if len(age) else None,
                "male": male, "gender_n": total,
                "bdi_n": int(len(bdi)),
                "bdi_median": float(bdi.median()) if len(bdi) else None,
                "bdi_q1": float(bdi.quantile(0.25)) if len(bdi) else None,
                "bdi_q3": float(bdi.quantile(0.75)) if len(bdi) else None,
            }
        test_frame = merged[merged.test]
        test_age_groups = [
            test_frame.loc[(test_frame.label == 0) & test_frame.age.notna(), "age"],
            test_frame.loc[(test_frame.label == 1) & test_frame.age.notna(), "age"],
        ]
        test_age_p = float(mannwhitneyu(*test_age_groups, alternative="two-sided").pvalue)
        test_gender_table = pd.crosstab(test_frame.label, test_frame.gender)
        if test_gender_table.shape == (2, 2):
            _, test_gender_p, _, expected = chi2_contingency(test_gender_table)
            if (expected < 5).any():
                _, test_gender_p = fisher_exact(test_gender_table.to_numpy())
            test_gender_p = float(test_gender_p)
        else:
            test_gender_p = float("nan")
        demographics = {
            "overall": {"control": describe(merged, 0), "mdd": describe(merged, 1),
                        "age_p": age_p, "gender_p": gender_p},
            "test": {"control": describe(test_frame, 0),
                     "mdd": describe(test_frame, 1),
                     "age_p": test_age_p, "gender_p": test_gender_p},
            "matched": int(merged.age.notna().sum()),
            "total": int(len(merged)),
        }

    # ---- Preprocessing QC ------------------------------------------------
    status = prepare_status.merge(recordings[["recording_id", "cohort", "label"]],
                                  on="recording_id", how="left")
    failed = prepare_failures.merge(recordings[["recording_id", "cohort", "label"]],
                                    on="recording_id", how="left")
    qc = {
        "n_recordings": int(len(recordings)),
        "n_passed": int(len(status)),
        "n_failed": int(len(failed)),
        "failed_by_cohort": failed.cohort.value_counts().to_dict() if len(failed) else {},
        "failed_details": failed.to_dict(orient="records") if len(failed) else [],
        "windows_total": int(status.n_windows.sum()),
        "windows_mean": float(status.n_windows.mean()),
        "windows_sd": float(status.n_windows.std()),
        "windows_min": int(status.n_windows.min()),
        "windows_max": int(status.n_windows.max()),
        "ica_counts": status.n_ica.value_counts().sort_index().to_dict(),
        "ica_mean": float(status.n_ica.mean()),
        "ica_min": int(status.n_ica.min()),
        "ica_max": int(status.n_ica.max()),
        "mwf_active": status.n_mwf.value_counts().sort_index().to_dict(),
        "by_label": status.groupby("label").agg(
            recordings=("recording_id", "size"),
            windows=("n_windows", "sum"),
            windows_mean=("n_windows", "mean"),
            ica_mean=("n_ica", "mean")).to_dict(orient="index"),
    }

    # ---- Split summary ----------------------------------------------------
    split_summary = []
    for fold, group in split_table.groupby("fold"):
        row = {"fold": int(fold)}
        for role in ("train", "validation", "test"):
            subset = group[group.split == role]
            row[f"{role}_n"] = int(len(subset))
            row[f"{role}_mdd"] = int((subset.label == 1).sum())
            row[f"{role}_control"] = int((subset.label == 0).sum())
        split_summary.append(row)

    # ---- Assemble and write ----------------------------------------------
    payload = {
        "state": state,
        "methods": list(METHODS),
        "method_labels": METHOD_LABELS,
        "labels": labels.tolist(),
        "probabilities": {method: probabilities[method].tolist() for method in METHODS},
        "thresholds": thresholds,
        "metrics": main.to_dict(orient="records"),
        "metric_ci": ci_table.to_dict(orient="records"),
        "roc": roc_data,
        "pr": pr_data,
        "delong": delong_table.to_dict(orient="records"),
        "bootstrap": bootstrap_table.to_dict(orient="records"),
        "bootstrap_samples": {
            metric: {method: np.asarray(values, dtype=float).tolist()
                     for method, values in methods_dict.items()}
            for metric, methods_dict in delta_samples.items()
        },
        "mcnemar": mcnemar_table.to_dict(orient="records"),
        "wilcoxon": wilcoxon_table.to_dict(orient="records"),
        "friedman": friedman,
        "fold_metrics": fold_metrics.to_dict(orient="records"),
        "fold_auroc": fold_auc.to_dict(orient="index"),
        "fold_balanced_accuracy": fold_ba.to_dict(orient="index"),
        "calibration": calibration_table.to_dict(orient="records"),
        "calibration_curves": calibration_curves,
        "decision": decision,
        "decision_summary": decision_summary,
        "score_boxes": box_data,
        "correlation": correlation_data,
        "candidates": candidates.to_dict(orient="records"),
        "candidate_matrix": {
            "phases": phase_order, "branches": branch_order,
            "oof": oof_matrix.tolist(), "test": test_matrix.tolist(),
        },
        "candidate_scatter": candidate_scatter,
        "candidate_rank_correlation": {"rho": float(candidate_rho),
                                       "p": float(candidate_rho_p)},
        "demographics": demographics,
        "qc": qc,
        "splits": split_summary,
        "completed_test_subjects": int(len(ensemble)),
        "test_positives": int(labels.sum()),
        "test_negatives": int((1 - labels).sum()),
        "prevalence": prevalence,
    }
    (ANALYSIS / "report_data.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Markdown/CSV companions
    main.to_csv(ANALYSIS / "main_metrics.csv", index=False)
    pd.DataFrame(delong_table).to_csv(ANALYSIS / "delong_tests.csv", index=False)
    pd.DataFrame(mcnemar_table).to_csv(ANALYSIS / "mcnemar_tests.csv", index=False)
    pd.DataFrame(wilcoxon_table).to_csv(ANALYSIS / "wilcoxon_fold_auroc.csv",
                                        index=False)
    print("Wrote analysis to", ANALYSIS)
    print(main[["method", "auroc", "auprc", "balanced_accuracy",
                "sensitivity", "specificity"]].to_string(index=False))
    print("\nDeLong (ECMAD vs baseline):")
    print(delong_table[["method", "delta", "z", "p", "p_holm"]].to_string(index=False))
    print("\nMcNemar:")
    print(mcnemar_table.to_string(index=False))
    print("\nWilcoxon fold AUROC:")
    print(wilcoxon_table.to_string(index=False))
    print(f"\nFriedman: chi2={friedman_stat:.4f}, p={friedman_p:.6f}")
    print("Calibration:")
    print(calibration_table.to_string(index=False))
    print("Candidate rank correlation:", candidate_rho, candidate_rho_p)


if __name__ == "__main__":
    main()
