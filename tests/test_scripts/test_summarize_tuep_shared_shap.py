"""Check SHAP aggregation warns-free alignment and patient-equal weighting."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import summarize_tuep_shared_shap as summary


def test_grouping_splits_component_and_block():
    assert summary.grouping("specific::coh_FP1_FP2_alpha", "specific_coherent") == (
        "specific", "coh_FP1_FP2_alpha", "coherence")
    assert summary.grouping("coherent::plv_O1_O2_beta", "specific_coherent") == (
        "coherent", "plv_O1_O2_beta", "plv")
    assert summary.grouping("FP1_alpha_power", "raw") == ("raw", "FP1_alpha_power", "base211")


def test_fold_table_weights_patients_not_windows():
    # Patient B has three windows and no attribution; a window-level mean would
    # halve the importance of both features to 0.5.
    data = {
        "names": ["a_power", "b_power"], "n_windows": 4, "n_patients": 2,
        "counts": np.array([1.0, 3.0]),
        "patient_abs": np.array([[2.0, 2.0], [0.0, 0.0]]),
        "patient_signed": np.array([[2.0, -2.0], [0.0, 0.0]]),
        "window_abs": np.array([0.5, 0.5]),
    }
    frame = summary.fold_table(data, {"method": "xgboost", "phase": "0.1",
                                      "condition": "specific"}, 3)
    assert frame["mean_abs_shap"].tolist() == [1.0, 1.0]
    assert frame["mean_shap"].tolist() == [1.0, -1.0]
    assert frame["window_weighted_mean_abs_shap"].tolist() == [0.5, 0.5]
    assert frame["positive_fraction"].tolist() == [0.5, 0.0]
    assert frame["share"].sum() == 1.0
    assert frame["outer_fold"].tolist() == [3, 3]
    assert frame["component"].tolist() == ["specific", "specific"]
    assert frame["block"].tolist() == ["base211", "base211"]


def test_cross_phase_consensus_counts_phases_per_family():
    rows = []
    for phase, ranks in {"0.01": (1, 5), "0.05": (2, 9), "0.1": (3, 30)}.items():
        for feature, rank in zip(("FP1_alpha_power", "T5_theta_power"), ranks, strict=True):
            rows.append({"method": "xgboost", "phase": phase, "condition": "specific",
                         "component": "specific", "block": "base211", "feature": feature,
                         "mean_abs_shap": 1.0 / rank, "mean_shap": 0.0, "share": 0.5,
                         "rank": rank})
    table = summary.cross_phase_consensus(pd.DataFrame(rows))
    leader = table[table["feature"] == "FP1_alpha_power"].iloc[0]
    assert leader["family"] == "specific"
    assert leader["n_phases"] == 3
    assert leader["phases_in_top10"] == 3
    assert leader["mean_rank"] == 2.0
    assert leader["best_phase"] == "0.01"
    assert np.isnan(leader["rank_0.5"])  # a phase absent from the family stays missing


def test_full_shap_reports_use_manifest_positive_class(tmp_path):
    import json

    folds = range(1, 11)
    pd.DataFrame({"evaluation_id": [f"p{i}" for i in folds], "outer_fold": folds}).to_csv(
        tmp_path / "patient_folds.csv", index=False)
    for phase in summary.PHASES:
        for condition in (["raw"] if phase == "raw" else summary.SCALES[1:]):
            for i in folds:
                path = tmp_path / phase / "xgboost" / condition / f"fold_{i:02d}"
                path.mkdir(parents=True)
                pd.DataFrame({"evaluation_id": [f"p{i}"], "record_cache_id": [f"r{i}"],
                              "epoch_start_sample": [0]}).to_csv(
                    path / "test_epoch_predictions.csv", index=False)
                prefix = "specific::" if condition == "specific_coherent" else ""
                np.savez(path / "shap.npz", values=[[float(i), -float(i)]],
                         names=[prefix + "FP1_alpha_power", prefix + "coh_FP1_FP2_alpha"],
                         max_additivity_error=1e-6)
    for dataset, positive in (("tuab", "normal"), ("tuep", "control")):
        run = {"configs": {"raw": {"dataset": {"active": dataset}}}}
        (tmp_path / "run.json").write_text(json.dumps(run))
        summary.build_report(tmp_path)
        output = tmp_path / "shap_fold_summary"
        report = (output / "report.md").read_text()
        assert dataset.upper() in report and f"positive class: {positive}" in report
        top = pd.read_csv(output / "top_features_by_config.csv")
        assert set(top.direction) == {f"{verb} {positive} log-odds" for verb in ("raises", "lowers")}
        assert len(pd.read_csv(output / "fold_patient_index.csv")) == 190
