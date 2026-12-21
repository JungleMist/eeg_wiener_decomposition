"""Shared participant-level statistics for the dataset ECMAD classifiers.

Only the generic parts of the ds004584 analysis live here: per-line metric
tables, bootstrap intervals, paired tests, fold stability, selection stability,
calibration and the two-line probability fusion.  Dataset-specific cohort and
confound tables stay in the individual scripts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, friedmanchisquare, norm, wilcoxon
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             cohen_kappa_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, roc_auc_score)

from eeg_bg.input_selection.fusion import fuse_predictions
from eeg_bg.input_selection.model import threshold
from eeg_bg.input_selection.statistics import development_fusion_weights

FAMILIES = ("power", "connectivity")
BASELINES = ("raw", "ica", "mwf", "xdawn")
METHODS = (*BASELINES, "ecmad")
PHASES = ((0.02, "0.02"), (0.05, "0.05"), (0.1, "0.1"), (0.3, "0.3"),
          (0.5, "0.5"), (1.0, "1.0"), (float(np.pi), "pi"))
BRANCHES = ("specific", "coherent")
ECMAD_CANDIDATES = tuple(f"ecmad_{tag}_{branch}" for _, tag in PHASES
                         for branch in BRANCHES)
BOOT_METRICS = ("auroc", "auprc", "balanced_accuracy", "sensitivity",
                "specificity", "f1", "accuracy")
METHOD_LABELS = {"raw": "Raw", "ica": "常规 ICA", "mwf": "常规 MWF",
                 "xdawn": "xDAWN（同 ECMAD 分组）",
                 "ecmad": "ECMAD（自动选择）"}
SEED = 42
N_BOOT = 2000
FUSION_STRATEGIES = ("gated_power_law", "equal")
TAU = 0.1
GAMMA = 2.0


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else float("nan")


def binary_metrics(labels, probability, cut):
    """Participant-level binary metrics at a frozen threshold (label 1 = positive)."""
    labels = np.asarray(labels, dtype=int)
    probability = np.asarray(probability, dtype=float)
    prediction = (probability >= cut).astype(int)
    tn, fp, fn, tp = (int(value) for value in
                      confusion_matrix(labels, prediction, labels=[0, 1]).ravel())
    sensitivity, specificity = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = float(cohen_kappa_score(labels, prediction))
    return {
        "auroc": float(roc_auc_score(labels, probability)),
        "auprc": float(average_precision_score(labels, probability)),
        "balanced_accuracy": 0.5 * (sensitivity + specificity),
        "sensitivity": sensitivity, "specificity": specificity,
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "accuracy": _ratio(tp + tn, len(labels)),
        "precision": float(precision_score(labels, prediction, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, prediction)),
        "kappa": kappa,
        "brier": float(brier_score_loss(labels, np.clip(probability, 0.0, 1.0))),
        "threshold": float(cut),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "n": int(len(labels)), "positives": int(labels.sum()),
    }


def bootstrap_metrics(labels, probabilities, thresholds):
    """Class-stratified paired bootstrap: per-method values and ECMAD deltas."""
    rng = np.random.default_rng(SEED)
    labels = np.asarray(labels, dtype=int)
    positive, negative = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    values = {method: {metric: np.empty(N_BOOT) for metric in BOOT_METRICS}
              for method in probabilities}
    deltas = {metric: {baseline: np.empty(N_BOOT) for baseline in BASELINES}
              for metric in BOOT_METRICS}
    for index in range(N_BOOT):
        sample = np.r_[rng.choice(positive, len(positive), replace=True),
                       rng.choice(negative, len(negative), replace=True)]
        truth = labels[sample]
        for method, probability in probabilities.items():
            prediction = (probability[sample] >= thresholds[method]).astype(int)
            tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
            values[method]["auroc"][index] = roc_auc_score(truth, probability[sample])
            values[method]["auprc"][index] = average_precision_score(
                truth, probability[sample])
            values[method]["balanced_accuracy"][index] = 0.5 * (
                _ratio(tp, tp + fn) + _ratio(tn, tn + fp))
            values[method]["sensitivity"][index] = _ratio(tp, tp + fn)
            values[method]["specificity"][index] = _ratio(tn, tn + fp)
            values[method]["f1"][index] = _ratio(2 * tp, 2 * tp + fp + fn)
            values[method]["accuracy"][index] = _ratio(tp + tn, len(sample))
        for metric in BOOT_METRICS:
            for baseline in BASELINES:
                deltas[metric][baseline][index] = (
                    values["ecmad"][metric][index] - values[baseline][metric][index])
    return values, deltas


def _p_value(samples):
    """Two-sided bootstrap p; the +1 correction keeps it above 1 / (N_BOOT + 1)."""
    samples = np.asarray(samples, dtype=float)
    return float(min(1.0, 2 * min(((samples <= 0).sum() + 1) / (len(samples) + 1),
                                  ((samples >= 0).sum() + 1) / (len(samples) + 1))))


def holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.ones_like(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, p_values[index] * (len(p_values) - rank))
        adjusted[index] = min(1.0, running)
    return adjusted


def delong_test(labels, score_a, score_b):
    """Paired DeLong test for two correlated AUROCs."""
    labels = np.asarray(labels, dtype=int)
    scores = np.c_[np.asarray(score_a, dtype=float), np.asarray(score_b, dtype=float)]
    positive, negative = scores[labels == 1], scores[labels == 0]
    m, n = len(positive), len(negative)
    comparison = ((positive[:, None, :] > negative[None, :, :]).astype(float)
                  + 0.5 * (positive[:, None, :] == negative[None, :, :]).astype(float))
    v10, v01 = comparison.mean(axis=1), comparison.mean(axis=0)
    auc = v10.mean(axis=0)
    covariance = (np.atleast_2d(np.cov(v10, rowvar=False, ddof=1)) / m
                  + np.atleast_2d(np.cov(v01, rowvar=False, ddof=1)) / n)
    delta = float(auc[0] - auc[1])
    standard_error = float(np.sqrt(max(covariance[0, 0] + covariance[1, 1]
                                       - 2 * covariance[0, 1], 0.0)))
    if standard_error == 0:
        z, p = float("nan"), 1.0
    else:
        z = delta / standard_error
        p = float(2 * (1 - norm.cdf(abs(z))))
    return {"delta": delta, "se": standard_error, "z": z, "p": p,
            "auc_a": float(auc[0]), "auc_b": float(auc[1]),
            "ci95_low": float(delta - 1.96 * standard_error),
            "ci95_high": float(delta + 1.96 * standard_error)}


def calibration_fit(labels, probability):
    """Logistic recalibration: y ~ intercept + slope * logit(p)."""
    probability = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    x = np.c_[np.ones(len(probability)), np.log(probability / (1 - probability))]
    labels = np.asarray(labels, dtype=float)
    beta = np.zeros(2)
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(x @ beta)))
        weight = np.clip(mu * (1 - mu), 1e-9, None)
        step = np.linalg.solve(x.T @ (weight[:, None] * x) + 1e-8 * np.eye(2),
                               x.T @ (labels - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(beta[0]), float(beta[1])


def expected_calibration_error(labels, probability, n_bins=10):
    probability = np.asarray(probability, dtype=float)
    labels = np.asarray(labels, dtype=float)
    order = np.argsort(probability)
    error = 0.0
    for indices in np.array_split(order, n_bins):
        error += len(indices) / len(order) * abs(
            probability[indices].mean() - labels[indices].mean())
    return float(error)


def _subject_level(frame, with_fold=False):
    """Window-free subject rows: one label and the mean probability."""
    aggregation = {"label": ("label", "first"), "pred_proba": ("pred_proba", "mean")}
    if with_fold:
        aggregation["fold"] = ("fold", "first")
    return frame.groupby(["candidate", "participant_id"], as_index=False).agg(**aggregation)


def _first_within(scores):
    """First configured candidate within 1e-6 of the best score."""
    best = max(scores.values())
    return next(name for name, value in scores.items() if best - value <= 1e-6)


def analyse_family(family, validation, testing, candidates):
    """Return every statistic of one feature line as a dict of tables."""
    val = validation[validation.family.eq(family)]
    tst = testing[testing.family.eq(family)]
    if val.empty or tst.empty:
        raise ValueError(f"No predictions for the {family} line")
    oof, test = _subject_level(val, with_fold=True), _subject_level(tst)
    if len(oof) != len(val) or len(test) * tst.fold.nunique() != len(tst):
        raise ValueError("Unexpected repeated subject rows in the predictions")
    names = list(dict.fromkeys(val.candidate.tolist()))
    if {name for name in names if name.startswith("ecmad")} != set(ECMAD_CANDIDATES):
        raise ValueError("The ECMAD search space must be specific/coherent x phases")
    chosen_rows = candidates[candidates.family.eq(family) & candidates.selected]
    if len(chosen_rows) != 1:
        raise ValueError("Exactly one ECMAD candidate must be selected per line")
    selected = str(chosen_rows.candidate.iloc[0])
    mapping = {method: (selected if method == "ecmad" else method) for method in METHODS}

    # Development out-of-fold metrics of every candidate, each at the threshold
    # frozen on its own pooled out-of-fold predictions.
    development = []
    for candidate in names:
        group = oof[oof.candidate.eq(candidate)]
        cut = threshold(group.label.to_numpy(), group.pred_proba.to_numpy())
        development.append({"line": family, "candidate": candidate,
                            "selected": candidate == selected,
                            **binary_metrics(group.label, group.pred_proba, cut)})
    development = pd.DataFrame(development)

    thresholds = {}
    for method, candidate in mapping.items():
        group = oof[oof.candidate.eq(candidate)]
        thresholds[method] = threshold(group.label.to_numpy(), group.pred_proba.to_numpy())

    # Locked test set: the subject probability is the mean of five fold models.
    reference = test[test.candidate.eq(mapping["raw"])] \
        .set_index("participant_id").sort_index()
    labels = reference.label.to_numpy(dtype=int)
    test_ids = list(reference.index)
    probabilities = {}
    for method, candidate in mapping.items():
        frame = test[test.candidate.eq(candidate)].set_index("participant_id").sort_index()
        if not frame.index.equals(reference.index) or \
                not np.array_equal(frame.label.to_numpy(dtype=int), labels):
            raise ValueError("Test subjects differ between methods")
        probabilities[method] = frame.pred_proba.to_numpy(dtype=float)
    test_table = pd.DataFrame([
        {"line": family, "method": method, "candidate": mapping[method],
         **binary_metrics(labels, probabilities[method], thresholds[method])}
        for method in METHODS])

    values, deltas = bootstrap_metrics(labels, probabilities, thresholds)
    confidence = pd.DataFrame([
        {"line": family, "method": method, "metric": metric,
         "ci95_low": float(np.quantile(values[method][metric], 0.025)),
         "ci95_high": float(np.quantile(values[method][metric], 0.975))}
        for method in METHODS for metric in BOOT_METRICS])
    contrasts = pd.DataFrame([
        {"line": family, "metric": metric, "method": baseline,
         "delta": float(deltas[metric][baseline].mean()),
         "ci95_low": float(np.quantile(deltas[metric][baseline], 0.025)),
         "ci95_high": float(np.quantile(deltas[metric][baseline], 0.975)),
         "p": _p_value(deltas[metric][baseline])}
        for metric in BOOT_METRICS for baseline in BASELINES])
    contrasts["p_holm"] = contrasts.groupby("metric").p.transform(
        lambda p: holm(p.to_numpy()))

    delong = pd.DataFrame([
        {"line": family, "method": baseline,
         **delong_test(labels, probabilities["ecmad"], probabilities[baseline])}
        for baseline in BASELINES])
    delong["p_holm"] = holm(delong.p.to_numpy())
    correct = {method: (probabilities[method] >= thresholds[method]).astype(int) == labels
               for method in METHODS}
    mcnemar_rows = []
    for baseline in BASELINES:
        discordant = int(np.sum(correct["ecmad"] ^ correct[baseline]))
        ecmad_only = int(np.sum(correct["ecmad"] & ~correct[baseline]))
        mcnemar_rows.append({
            "line": family, "method": baseline, "ecmad_only_correct": ecmad_only,
            "baseline_only_correct": discordant - ecmad_only,
            "discordant": discordant,
            "p": float(binomtest(ecmad_only, discordant, 0.5).pvalue) if discordant else 1.0})
    mcnemar = pd.DataFrame(mcnemar_rows)
    mcnemar["p_holm"] = holm(mcnemar.p.to_numpy())

    # Per-fold test metrics of each fold model at the method's frozen threshold.
    fold_rows = []
    for method, candidate in mapping.items():
        frame = tst[tst.candidate.eq(candidate)]
        for fold, group in frame.groupby("fold"):
            subject = _subject_level(group)
            fold_rows.append({"line": family, "method": method, "fold": int(fold),
                              **binary_metrics(subject.label, subject.pred_proba,
                                               thresholds[method])})
    fold_table = pd.DataFrame(fold_rows)
    fold_auc = fold_table.pivot(index="fold", columns="method", values="auroc")[list(METHODS)]
    wilcoxon_rows = []
    for baseline in BASELINES:
        statistic, p_value = signed_rank_test(fold_auc.ecmad, fold_auc[baseline])
        wilcoxon_rows.append({"line": family, "method": baseline,
                              "statistic": statistic, "p": p_value,
                              "folds_ecmad_higher": int((fold_auc.ecmad > fold_auc[baseline]).sum()),
                              "folds_tied": int((fold_auc.ecmad == fold_auc[baseline]).sum())})
    wilcoxon_table = pd.DataFrame(wilcoxon_rows)
    wilcoxon_table["p_holm"] = holm(wilcoxon_table.p.to_numpy())
    friedman_stat, friedman_p = friedman_test(fold_auc)

    # Leave-one-fold-out selection: each fold's subjects receive the candidate
    # chosen on the other folds' out-of-fold scores, so the pooled AUROC is
    # free of the optimism of scoring the winner on the table that chose it.
    ecmad_oof = oof[oof.candidate.isin(ECMAD_CANDIDATES)]
    subjects = ecmad_oof.drop_duplicates("participant_id").set_index("participant_id").sort_index()
    nested = pd.Series(np.nan, index=subjects.index, dtype=float)
    chosen = []
    for fold in sorted(ecmad_oof.fold.unique()):
        others = ecmad_oof[ecmad_oof.fold.ne(fold)]
        scores = {name: float(roc_auc_score(group.label, group.pred_proba))
                  for name, group in others.groupby("candidate")}
        winner = _first_within({name: scores[name] for name in ECMAD_CANDIDATES})
        part = ecmad_oof[ecmad_oof.fold.eq(fold) & ecmad_oof.candidate.eq(winner)]
        nested.loc[part.participant_id] = part.pred_proba.to_numpy()
        chosen.append({"line": family, "held_out_fold": int(fold), "candidate": winner,
                       "selection_auroc": scores[winner]})
    if nested.isna().any():
        raise ValueError("Incomplete nested out-of-fold predictions")
    nested_labels = subjects.label.to_numpy(dtype=int)
    nested_metrics = binary_metrics(
        nested_labels, nested.to_numpy(),
        threshold(nested_labels, nested.to_numpy()))

    dev_frame = oof.pivot(index="participant_id", columns="candidate",
                          values="pred_proba").sort_index()
    dev_labels = subjects.loc[dev_frame.index].label.to_numpy(dtype=int)
    dev_probabilities = {method: dev_frame[candidate].to_numpy(dtype=float)
                         for method, candidate in mapping.items()}
    dev_contrasts = pd.DataFrame([
        {"line": family, "method": baseline,
         **delong_test(dev_labels, dev_probabilities["ecmad"],
                       dev_probabilities[baseline])}
        for baseline in BASELINES])
    dev_contrasts["p_holm"] = holm(dev_contrasts.p.to_numpy())
    calibration = pd.DataFrame([
        {"line": family, "method": method,
         "intercept": calibration_fit(dev_labels, probability)[0],
         "slope": calibration_fit(dev_labels, probability)[1],
         "ece": expected_calibration_error(dev_labels, probability),
         "brier": float(brier_score_loss(dev_labels, probability))}
        for method, probability in dev_probabilities.items()])
    return {
        "family": family, "selected": selected, "mapping": mapping,
        "development": development, "test": test_table, "confidence": confidence,
        "contrasts": contrasts, "delong": delong, "mcnemar": mcnemar,
        "fold_table": fold_table, "fold_auc": fold_auc, "wilcoxon": wilcoxon_table,
        "friedman": {"line": family, "statistic": friedman_stat, "p": friedman_p},
        "stability": pd.DataFrame(chosen),
        "nested_auroc": float(nested_metrics["auroc"]),
        "nested_metrics": nested_metrics, "nested_probability": nested,
        "dev_ids": list(dev_frame.index), "dev_labels": dev_labels,
        "dev_probabilities": dev_probabilities, "dev_contrasts": dev_contrasts,
        "calibration": calibration, "test_ids": test_ids,
        "labels": labels, "probabilities": probabilities, "thresholds": thresholds,
    }


def signed_rank_test(first, second) -> tuple[float, float]:
    """Wilcoxon signed-rank statistic and two-sided p across folds.

    Identical vectors (every difference zero) have no sampling distribution;
    scipy returns NaN with a warning, so they are reported as p = 1.
    """
    difference = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    if np.all(difference == 0):
        return 0.0, 1.0
    result = wilcoxon(first, second)
    return float(result.statistic), float(result.pvalue)


def friedman_test(fold_auc: pd.DataFrame) -> tuple[float, float]:
    """Friedman statistic and p over methods; identical methods give NaN."""
    try:
        statistic, p_value = friedmanchisquare(
            *[fold_auc[method].to_numpy() for method in METHODS])
    except ValueError:                      # scipy: all numbers are identical
        return float("nan"), float("nan")
    return float(statistic), float(p_value)


def stability_table(fold_table):
    return fold_table.groupby("method", sort=False).agg(
        folds=("fold", "nunique"), auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        auroc_min=("auroc", "min"), auroc_max=("auroc", "max"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_sd=("balanced_accuracy", "std")).reindex(METHODS).reset_index()


def long_metrics(results, n_features):
    """One row per line and method: the metric summary of the experiment."""
    rows = []
    for family in FAMILIES:
        result = results[family]
        confidence = result["confidence"]
        development = result["development"].set_index("candidate")
        for row in result["test"].itertuples():
            dev = development.loc[row.candidate]
            record = {
                "line": family, "method": row.method, "candidate": row.candidate,
                "n_features": int(n_features[family][row.method]),
                "n_development": int(dev.n), "dev_oof_auroc": float(dev.auroc),
                "dev_oof_auprc": float(dev.auprc),
                "dev_oof_balanced_accuracy": float(dev.balanced_accuracy),
                "dev_oof_sensitivity": float(dev.sensitivity),
                "dev_oof_specificity": float(dev.specificity),
                "dev_oof_f1": float(dev.f1), "dev_oof_accuracy": float(dev.accuracy),
                "nested_oof_auroc": (result["nested_auroc"] if row.method == "ecmad"
                                     else float(dev.auroc)),
                "threshold": float(row.threshold),
                "n_test": int(row.n), "test_positives": int(row.positives),
            }
            for metric in ("auroc", "auprc", "balanced_accuracy", "sensitivity",
                           "specificity", "f1", "accuracy", "precision", "mcc", "kappa",
                           "brier"):
                record[f"test_{metric}"] = float(getattr(row, metric))
            for metric in BOOT_METRICS:
                bounds = confidence[confidence.method.eq(row.method)
                                    & confidence.metric.eq(metric)].iloc[0]
                record[f"test_{metric}_ci95_low"] = float(bounds.ci95_low)
                record[f"test_{metric}_ci95_high"] = float(bounds.ci95_high)
            record.update({key: int(getattr(row, key)) for key in ("tn", "fp", "fn", "tp")})
            rows.append(record)
    return pd.DataFrame(rows)


def analyse_fusion(results, strategy: str = "gated_power_law",
                   tau: float = TAU, gamma: float = GAMMA):
    """Keep the original line tables intact and pair each method by subject.

    ``strategy`` selects the development-frozen fusion scheme: ``equal`` uses
    fixed 0.5:0.5 weights while ``gated_power_law`` derives weights from the
    paired bootstrap AUROC difference.
    """
    power, connectivity = results["power"], results["connectivity"]
    for key in ("dev_ids", "dev_labels", "test_ids", "labels"):
        if not np.array_equal(power[key], connectivity[key]):
            raise ValueError(f"Power and connectivity differ in {key}")
    if set(power["dev_ids"]) & set(power["test_ids"]):
        raise ValueError("Development and test subjects overlap")
    rows = []
    predictions = pd.DataFrame({"participant_id": power["test_ids"], "label": power["labels"]})
    fusion_probabilities, fusion_thresholds = {}, {}
    for method in METHODS:
        dev = [results[f]["dev_probabilities"][method] for f in FAMILIES]
        vote = development_fusion_weights(
            strategy, power["dev_labels"], *dev,
            np.arange(len(power["dev_labels"])),
            strata=power["dev_labels"], n_boot=N_BOOT, seed=SEED,
            tau=tau, gamma=gamma,
        )
        cut = threshold(power["dev_labels"], fuse_predictions(*dev, vote))
        test = [results[f]["probabilities"][method] for f in FAMILIES]
        fused = fuse_predictions(*test, vote)
        predictions[method] = fused
        fusion_probabilities[method] = fused
        fusion_thresholds[method] = cut
        rows.append({
            "method": method, **vote.as_dict(),
            "equal_test_auroc": roc_auc_score(power["labels"], np.mean(test, axis=0)),
            **binary_metrics(power["labels"], fused, cut),
        })
    fused_values, _ = bootstrap_metrics(
        power["labels"], fusion_probabilities, fusion_thresholds)
    table = pd.DataFrame(rows)
    for method in METHODS:
        table.loc[table.method.eq(method), "auroc_ci95_low"] = float(
            np.quantile(fused_values[method]["auroc"], 0.025))
        table.loc[table.method.eq(method), "auroc_ci95_high"] = float(
            np.quantile(fused_values[method]["auroc"], 0.975))
    return table, predictions


def analyse_run(output: Path, prefix: str = ""):
    """Analyse one set of fold predictions (main or sensitivity)."""
    folder = output / "predictions" / prefix
    validation = pd.read_csv(folder / "validation_oof.csv")
    testing = pd.read_csv(folder / "test_folds.csv")
    candidates = pd.read_csv(output / "summary" / prefix / "ecmad_candidates_by_line.csv")
    results = {family: analyse_family(family, validation, testing, candidates)
               for family in FAMILIES}
    state_path = output / "summary" / "state.json"
    features = None
    if state_path.is_file():
        features = json.loads(state_path.read_text()).get("n_features")
    if not features:
        ecmad_dim = {family: int(candidates.loc[candidates.family.eq(family), "n_features"].max())
                     for family in FAMILIES}
        features = {family: {**{method: ecmad_dim[family] for method in METHODS}}
                    for family in FAMILIES}
    return results, long_metrics(results, features)


def wide_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per method with both lines' main metrics side by side."""
    wide = pd.DataFrame({"method": list(METHODS)})
    wide["label"] = wide.method.map(METHOD_LABELS)
    for family in FAMILIES:
        part = metrics[metrics.line.eq(family)].set_index("method")
        for column in ("n_features", "dev_oof_auroc", "nested_oof_auroc",
                       "test_auroc", "test_auroc_ci95_low",
                       "test_auroc_ci95_high", "test_auprc",
                       "test_balanced_accuracy", "test_sensitivity",
                       "test_specificity", "test_f1", "test_accuracy"):
            wide[f"{family}_{column}"] = part[column].reindex(METHODS).to_numpy()
    return wide


def write_core_tables(output: Path, results, metrics: pd.DataFrame,
                      fusion: pd.DataFrame | None = None,
                      predictions: pd.DataFrame | None = None,
                      prefix: str = "") -> None:
    """Write the shared per-line, bootstrap, paired-test and fusion tables."""
    summary = output / "summary" / prefix
    analysis = output / "analysis" / prefix
    summary.mkdir(parents=True, exist_ok=True)
    analysis.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(summary / "metrics_by_line.csv", index=False)
    wide_summary(metrics).to_csv(summary / "metrics_summary.csv", index=False)

    def frames(key):
        return pd.concat([results[family][key] for family in FAMILIES],
                         ignore_index=True)

    for key, name in (("development", "development_candidates_by_line.csv"),
                      ("fold_table", "fold_metrics_by_line.csv"),
                      ("contrasts", "paired_contrasts_by_line.csv"),
                      ("stability", "selection_stability_by_line.csv")):
        frames(key).to_csv(summary / name, index=False)
    pd.concat([stability_table(results[family]["fold_table"]).assign(line=family)
               for family in FAMILIES], ignore_index=True) \
        .to_csv(summary / "fold_stability_by_line.csv", index=False)
    frames("confidence").to_csv(analysis / "metric_bootstrap_ci.csv", index=False)
    frames("delong").to_csv(analysis / "delong_tests.csv", index=False)
    frames("mcnemar").to_csv(analysis / "mcnemar_tests.csv", index=False)
    frames("wilcoxon").to_csv(analysis / "wilcoxon_fold_auroc.csv", index=False)
    frames("dev_contrasts").to_csv(analysis / "development_delong.csv", index=False)
    frames("calibration").to_csv(analysis / "calibration.csv", index=False)
    pd.DataFrame([results[family]["friedman"] for family in FAMILIES]) \
        .to_csv(analysis / "friedman_test.csv", index=False)
    if fusion is not None:
        fusion.to_csv(summary / "fusion_metrics.csv", index=False)
    if predictions is not None:
        predictions.to_csv(analysis / "test_fusion.csv", index=False)
