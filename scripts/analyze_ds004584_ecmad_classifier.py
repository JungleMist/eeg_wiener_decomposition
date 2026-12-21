#!/usr/bin/env python3
"""Statistics for the ds004584 ECMAD classifier experiment.

Reads the fold predictions written by ``run_ds004584_ecmad_classifier.py`` and
writes per-line metric tables, bootstrap intervals, paired tests, fold
stability, selection stability and confound checks. A separate probability
fusion table uses development-frozen weights chosen by ``--fusion-strategy``
(equal or gated_power_law). No model is retrained.

Usage
-----
    conda run -n eeg_pipeline python scripts/analyze_ds004584_ecmad_classifier.py \
        [--output results/ds004584_ecmad_classifier_mdd18]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from eeg_bg.classifier_analysis import (
    BASELINES, BOOT_METRICS, BRANCHES, ECMAD_CANDIDATES, FAMILIES,
    METHOD_LABELS, METHODS, N_BOOT, PHASES, SEED,
    analyse_family, analyse_fusion, analyse_run, binary_metrics,
    bootstrap_metrics, calibration_fit, delong_test,
    expected_calibration_error, friedman_test, holm, long_metrics,
    signed_rank_test, stability_table,
)
from eeg_bg.classifier_protocol import FUSION_STRATEGIES, resolve_fusion_config



def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else float("nan")


# ---------------------------------------------------------------------------
# Cohort and confounds
# ---------------------------------------------------------------------------
def cohort_tables(records, splits, status, failures):
    """Analysed cohort by partition and label, balance tests and exclusions."""
    subjects = splits[["participant_id", "label"]].drop_duplicates("participant_id")
    test_ids = set(splits.loc[splits.split.eq("test"), "participant_id"])
    subjects["partition"] = np.where(subjects.participant_id.isin(test_ids),
                                     "test", "development")
    subjects = subjects.merge(
        records[["participant_id", "AGE", "male", "GROUP", "GENDER", "MOCA", "UPDRS"]],
        on="participant_id", validate="one_to_one")
    if status is not None and len(status):
        subjects = subjects.merge(status[["participant_id", "n_windows", "n_ica"]],
                                  on="participant_id", how="left", validate="one_to_one")
    rows = []
    for partition in ("development", "test"):
        for label, name in ((1, "PD"), (0, "Control")):
            part = subjects[subjects.partition.eq(partition) & subjects.label.eq(label)]
            rows.append({"partition": partition, "group": name, "n": len(part),
                         "age_mean": float(part.AGE.mean()), "age_sd": float(part.AGE.std()),
                         "male_n": int(part["male"].sum()),
                         "male_pct": _ratio(int(part["male"].sum()), len(part)),
                         "windows_mean": float(part.n_windows.mean()) if "n_windows" in part else np.nan,
                         "windows_total": int(part.n_windows.sum()) if "n_windows" in part else np.nan})
    table = pd.DataFrame(rows)

    tests = []
    for partition in ("development", "test", "all"):
        part = subjects if partition == "all" else subjects[subjects.partition.eq(partition)]
        pd_age = part.loc[part.label.eq(1), "AGE"].dropna()
        control_age = part.loc[part.label.eq(0), "AGE"].dropna()
        sex = pd.crosstab(part.label, part["male"])
        if sex.shape == (2, 2):
            sex_p = float(fisher_exact(sex.to_numpy())[1])
        else:
            sex_p = float("nan")
        tests.append({"partition": partition,
                      "age_pd_mean": float(pd_age.mean()), "age_control_mean": float(control_age.mean()),
                      "age_p": float(mannwhitneyu(pd_age, control_age).pvalue),
                      "male_pd": int(part.loc[part.label.eq(1), "male"].sum()),
                      "male_control": int(part.loc[part.label.eq(0), "male"].sum()),
                      "sex_p": sex_p})
    balance = pd.DataFrame(tests)

    fold_rows = []
    for fold, group in splits.groupby("fold"):
        row = {"fold": int(fold)}
        for role in ("train", "validation", "test"):
            part = group[group.split.eq(role)]
            row.update({f"{role}_n": len(part), f"{role}_pd": int(part.label.sum()),
                        f"{role}_control": int((1 - part.label).sum())})
        fold_rows.append(row)
    excluded = failures.merge(records[["participant_id", "GROUP", "AGE", "GENDER"]],
                              on="participant_id", how="left") \
        if failures is not None and len(failures) else pd.DataFrame()
    return subjects, table, balance, pd.DataFrame(fold_rows), excluded


def confound_tables(records, splits, results):
    """Age/sex-only separability and within-sex AUROC of every method.

    Both lines share the subjects, so the demographic-only scores are computed
    once and repeated per line.  The age + sex logistic model uses the same
    folds as the EEG models: fitted on a fold's training subjects, predicted
    for its validation subjects (pooled out-of-fold) and for the test set
    (five-fold mean).
    """
    demo = records.set_index("participant_id")
    design = demo[["AGE", "male"]].astype(float)
    design = design.apply(lambda column: column.fillna(column.median()))
    label = demo.label.astype(int)
    power = results["power"]
    dev_ids, test_ids, labels = power["dev_ids"], power["test_ids"], power["labels"]
    dev_labels = power["dev_labels"]
    development = pd.Series(np.nan, index=pd.Index(dev_ids, name="participant_id"), dtype=float)
    test_votes = []
    for fold, part in splits.groupby("fold"):
        train = part.loc[part.split.eq("train"), "participant_id"]
        validation = part.loc[part.split.eq("validation"), "participant_id"]
        test = part.loc[part.split.eq("test"), "participant_id"]
        centre, scale = design.loc[train].mean(), design.loc[train].std().replace(0.0, 1.0)
        model = LogisticRegression(max_iter=1000).fit(
            (design.loc[train] - centre) / scale, label.loc[train])
        development.loc[validation] = model.predict_proba(
            (design.loc[validation] - centre) / scale)[:, 1]
        test_votes.append(pd.Series(
            model.predict_proba((design.loc[test] - centre) / scale)[:, 1], index=test))
    if development.isna().any():
        raise ValueError("Incomplete demographic out-of-fold predictions")
    test_combined = pd.concat(test_votes, axis=1).mean(axis=1).loc[test_ids]

    score_rows = []
    for family in FAMILIES:
        for scope, ids, truth in (("development", dev_ids, dev_labels),
                                  ("test", test_ids, labels)):
            for name, score in (("age", design.loc[ids, "AGE"].to_numpy()),
                                ("sex (male=1)", design.loc[ids, "male"].to_numpy()),
                                ("age + sex (logistic)", (development if scope == "development"
                                                          else test_combined).loc[ids].to_numpy())):
                score_rows.append({"line": family, "scope": scope, "score": name,
                                   "n": len(ids), "auroc": float(roc_auc_score(truth, score))})
    scores = pd.DataFrame(score_rows)

    sex_rows = []
    male = design["male"].astype(bool)
    for family in FAMILIES:
        result = results[family]
        sources = [("development", result["dev_ids"], result["dev_labels"],
                    dict(result["dev_probabilities"], ecmad_nested=result["nested_probability"])),
                   ("test", result["test_ids"], result["labels"], result["probabilities"])]
        for scope, ids, truth, probability in sources:
            is_male = male.loc[ids].to_numpy()
            for method, values in probability.items():
                values = np.asarray(pd.Series(values).to_numpy(), dtype=float)
                for name, mask in (("male", is_male), ("female", ~is_male)):
                    both = len(np.unique(truth[mask])) == 2
                    sex_rows.append({
                        "line": family, "scope": scope, "method": method, "sex": name,
                        "n": int(mask.sum()), "pd": int(truth[mask].sum()),
                        "auroc": float(roc_auc_score(truth[mask], values[mask])) if both
                        else float("nan")})
    within_sex = pd.DataFrame(sex_rows)
    return scores, within_sex


def main(output: Path | None = None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "ds004584_ecmad_classifier_mdd18")
    parser.add_argument("--fusion-strategy", choices=FUSION_STRATEGIES, default=None,
                        help="Two-line fusion: gated_power_law (development-frozen "
                             "adaptive weights) or equal (fixed 0.5:0.5); default "
                             "reuses run_config.json")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    fusion = resolve_fusion_config(output, args.fusion_strategy)
    run_analysis(output, strategy=fusion["strategy"],
                 tau=fusion["tau"], gamma=fusion["gamma"])


def run_analysis(output: Path, prefix: str = "",
                 strategy: str = "gated_power_law",
                 tau: float = 0.1, gamma: float = 2.0) -> dict:
    """Write every table of one run and return the per-line results.

    ``prefix`` selects a sensitivity set of predictions (for example
    ``xgb_library_default``); those are returned without the cohort tables.
    ``strategy`` selects the development-frozen two-line fusion scheme.
    """
    results, table = analyse_run(output, prefix)
    fusion, predictions = analyse_fusion(
        results, strategy=strategy, tau=tau, gamma=gamma)
    fusion.to_csv(output / "summary" / prefix / "fusion_metrics.csv", index=False)
    predictions.to_csv(output / "predictions" / prefix / "test_fusion.csv", index=False)
    fusion_contrasts = pd.DataFrame([
        {"line": "fusion", "method": baseline,
         **delong_test(results["power"]["labels"], predictions["ecmad"],
                       predictions[baseline])}
        for baseline in BASELINES])
    fusion_contrasts["p_holm"] = holm(fusion_contrasts.p.to_numpy())
    (output / "analysis" / prefix).mkdir(parents=True, exist_ok=True)
    fusion_contrasts.to_csv(output / "analysis" / prefix / "fusion_contrasts.csv",
                            index=False)
    if prefix:
        table.to_csv(output / "summary" / prefix / "metrics_by_line.csv", index=False)
        return {"results": results, "metrics": table, "fusion": fusion}
    summary = output / "summary"
    analysis = output / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)

    records = pd.read_csv(output / "recordings.csv")
    splits = pd.read_csv(output / "splits.csv")
    status = pd.read_csv(output / "prepare_status.csv") \
        if (output / "prepare_status.csv").is_file() else None
    failures = pd.read_csv(output / "prepare_failures.csv") \
        if (output / "prepare_failures.csv").is_file() else None
    subjects, cohort, balance, fold_split, excluded = cohort_tables(
        records, splits, status, failures)
    scores, within_sex = confound_tables(records, splits, results)

    table.to_csv(summary / "metrics_by_line.csv", index=False)
    wide = pd.DataFrame({"method": list(METHODS)})
    wide["label"] = wide.method.map(METHOD_LABELS)
    for family in FAMILIES:
        part = table[table.line.eq(family)].set_index("method")
        for column in ("dev_oof_auroc", "nested_oof_auroc", "test_auroc",
                       "test_auroc_ci95_low", "test_auroc_ci95_high", "test_auprc",
                       "test_balanced_accuracy", "test_sensitivity", "test_specificity",
                       "test_f1", "test_accuracy"):
            wide[f"{family}_{column}"] = part[column].reindex(METHODS).to_numpy()
    wide.to_csv(summary / "metrics_summary.csv", index=False)

    def frames(key):
        return pd.concat([results[family][key] for family in FAMILIES], ignore_index=True)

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
    cohort.to_csv(analysis / "cohort_by_partition.csv", index=False)
    balance.to_csv(analysis / "cohort_balance_tests.csv", index=False)
    fold_split.to_csv(analysis / "split_by_fold.csv", index=False)
    excluded.to_csv(analysis / "excluded_subjects.csv", index=False)
    scores.to_csv(analysis / "confound_scores.csv", index=False)
    within_sex.to_csv(analysis / "within_sex_auroc.csv", index=False)
    merged_status = None
    if status is not None and len(status):
        merged_status = status.merge(
            records[["participant_id", "GROUP", "AGE", "male"]],
            on="participant_id", how="left", validate="one_to_one")
        merged_status.to_csv(analysis / "prepare_status_by_group.csv", index=False)
    return {"results": results, "metrics": table, "fusion": fusion, "cohort": cohort,
            "balance": balance, "fold_split": fold_split, "excluded": excluded,
            "status": merged_status}


if __name__ == "__main__":
    main()
