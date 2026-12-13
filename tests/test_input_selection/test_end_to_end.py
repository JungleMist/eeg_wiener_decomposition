"""End-to-end contract of the six-stage adaptive ECMAD pipeline.

The test uses a small synthetic participant-level dataset so it exercises the
real stage functions, artifact writers and statistics without reading EEG.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from eeg_bg.input_selection import flanker

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts"
if str(SCRIPT) not in sys.path:
    sys.path.insert(0, str(SCRIPT))

import run_ecmad_input_selection as pipeline  # noqa: E402


def _config():
    cfg = flanker.experiment_config(ROOT / "configs" / "adaptive_fusion.yaml")
    cfg["dataset"]["erp_core"]["phases"] = [0.1, 0.5]
    cfg["selection"]["folds"] = 2
    cfg["selection"]["bootstrap_samples"] = 50
    cfg["selection"]["search_phases"] = [0.1, 0.5]
    cfg["selection"]["search"] = "independent"
    cfg["selection"]["xgboost"] = {"n_estimators": 5, "max_depth": 2}
    cfg["selection"]["fusion"].update(
        grid_size=11, regularization=0.05
    )
    cfg["selection"]["joint"] = {
        "k": 2,
        "sensitivity_k": [1, 2],
        "regularization": 0.05,
        "grid_size": 11,
    }
    cfg["selection"]["nested"] = {
        "outer_folds": 2,
        "inner_folds": 2,
        "outer_seed": 7,
        "primary_method": "M9",
        "reference_method": "M3",
    }
    return cfg


def _synthetic_dataset(cfg, trials_per_subject=20, n_subjects=12):
    rng = np.random.default_rng(11)
    subjects = [f"s{index:02d}" for index in range(n_subjects)]
    holdout = set(subjects[:2])
    fold_of = {}
    for index, subject in enumerate(subjects[2:]):
        fold_of[subject] = 0 if index < 5 else 1
    rows = []
    for subject in subjects:
        labels = np.r_[
            np.zeros(trials_per_subject // 2, dtype=int),
            np.ones(trials_per_subject // 2, dtype=int),
        ]
        rng.shuffle(labels)
        for trial, label in enumerate(labels):
            rows.append(
                {
                    "subject_id": subject,
                    "sample": trial,
                    "label": int(label),
                    "split": "holdout" if subject in holdout else "development",
                    "fold": -1 if subject in holdout else fold_of[subject],
                }
            )
    frame = pd.DataFrame(rows)
    strengths = {
        "raw": 0.20,
        "specific_0.1": 0.45,
        "coherent_0.1": 0.15,
        "combo_0.1": 0.35,
        "specific_0.5": 0.30,
        "coherent_0.5": 0.12,
        "combo_0.5": 0.25,
    }
    candidates = flanker.candidate_names(cfg)
    banks = {}
    for family, dimensions in (("power", 6), ("connectivity", 4)):
        for candidate in candidates:
            signal = strengths[candidate]
            matrix = (
                signal * frame.label.to_numpy()[:, None]
                + rng.normal(0, 0.6, (len(frame), dimensions))
                + rng.normal(0, 0.2, (1, dimensions))
            )
            banks[(family, candidate)] = matrix
    splits = frame[["subject_id", "split", "fold"]].drop_duplicates(
        "subject_id"
    ).reset_index(drop=True)
    return flanker.FlankerData(
        frame=frame,
        banks=banks,
        candidates=candidates,
        splits=splits,
    )


def test_predict_from_features_uses_frozen_weights():
    from xgboost import XGBClassifier

    rng = np.random.default_rng(23)
    labels = rng.integers(0, 2, 200)
    power = rng.normal(size=(200, 4)) + labels[:, None] * 0.8
    connectivity = rng.normal(size=(200, 3)) + labels[:, None] * 0.3
    params = dict(
        objective="binary:logistic",
        n_estimators=5,
        max_depth=2,
        tree_method="hist",
        random_state=42,
        n_jobs=1,
        device="cpu",
    )
    model_power = XGBClassifier(**params).fit(power, labels)
    model_connectivity = XGBClassifier(**params).fit(connectivity, labels)
    bundle = {
        "selected": {"power": "raw", "connectivity": "raw"},
        "models": {
            ("power", "raw"): model_power,
            ("connectivity", "raw"): model_connectivity,
        },
        "fusion": {"power": 0.7, "connectivity": 0.3},
        "threshold": 0.5,
    }
    features = {
        "power/raw": power,
        "connectivity/raw": connectivity,
    }
    result = flanker.predict_from_features(bundle, features)
    expected_power = float(model_power.predict_proba(power)[:, 1].mean())
    expected_connectivity = float(
        model_connectivity.predict_proba(connectivity)[:, 1].mean()
    )
    assert result["power"] == pytest.approx(expected_power)
    assert result["connectivity"] == pytest.approx(expected_connectivity)
    assert result["probability"] == pytest.approx(
        0.7 * expected_power + 0.3 * expected_connectivity
    )
    assert result["fusion_weights"] == {
        "power": 0.7,
        "connectivity": 0.3,
    }
    assert result["prediction"] == int(result["probability"] >= 0.5)


def test_legacy_selector_fusion_defaults_to_equal():
    from eeg_bg.input_selection import model

    labels = pd.Series([0, 1, 0, 1, 0, 1])
    oof = {
        ("power", "p"): pd.Series([0.1, 0.9, 0.2, 0.8, 0.3, 0.7]),
        ("connectivity", "c"): pd.Series([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),
    }
    selected = {"power": "p", "connectivity": "c"}
    equal = model.selection_weights({"selection": {}}, labels, oof, selected)
    assert equal.power == 0.5
    assert equal.connectivity == 0.5
    fused = model.selection_weights(
        {
            "selection": {
                "fusion": {"strategy": "power_law", "tau": 0.1, "gamma": 2.0}
            }
        },
        labels,
        oof,
        selected,
    )
    assert fused.power == 1.0
    assert fused.connectivity == 0.0


def test_all_stages_produce_required_artifacts(tmp_path):
    cfg = _config()
    data = _synthetic_dataset(cfg)
    output = tmp_path / "adaptive"
    pipeline._mkdirs(output)
    args = SimpleNamespace(
        workers=1,
        threads=1,
        force=False,
        subjects=None,
        repro_check=False,
        output_dir=output,
    )
    pipeline.stage_baseline(cfg, data, output, args)
    pipeline.stage_search(cfg, data, output, args)
    pipeline.stage_fusion(cfg, data, output, args)
    pipeline.stage_joint(cfg, data, output, args)
    pipeline.stage_nested(cfg, data, output, args)
    pipeline.stage_report(cfg, output)

    baseline = output / "baseline"
    assert (baseline / "baseline_config.yaml").is_file()
    assert (baseline / "splits.csv").is_file()
    assert (baseline / "leaderboard.csv").is_file()
    assert (baseline / "development_oof.csv").is_file()
    assert (baseline / "baseline_metrics.json").is_file()
    assert (baseline / "baseline_report.md").is_file()

    phase1 = output / "phase1"
    assert (phase1 / "selection.json").is_file()
    assert (phase1 / "phase_performance.csv").is_file()
    assert (phase1 / "phase_performance.png").is_file()
    assert (phase1 / "branch_heatmap.png").is_file()
    assert len(pd.read_csv(phase1 / "leaderboard.csv")) == 2 * (
        1 + 2 * 3
    )

    phase2 = output / "phase2"
    assert (phase2 / "fusion_weights.json").is_file()
    assert (phase2 / "fusion_curve.png").is_file()
    assert (phase2 / "fusion_comparison.csv").is_file()
    assert (phase2 / "model.joblib").is_file()
    votes = json.loads((phase2 / "fusion_weights.json").read_text())
    assert votes["chosen_strategy"] == "gated_power_law"
    assert votes["chosen"]["ci_low"] == votes["development"]["delta"]["ci95_low"]
    assert votes["chosen"]["auc_power"] == votes["development"]["power_auroc"]
    assert (output / "phase3" / "paired_auc_statistics.json").is_file()
    assert (output / "phase3" / "bootstrap_weights.csv").is_file()
    assert (output / "phase3" / "weight_uncertainty.png").is_file()
    assert (output / "phase3" / "sensitivity_analysis.csv").is_file()
    assert (output / "phase4" / "weight_search.csv").is_file()
    assert (output / "phase4" / "weight_auroc_curve.png").is_file()
    assert (output / "phase4" / "complementarity.json").is_file()
    assert (output / "phase4" / "calibration_metrics.json").is_file()
    assert (output / "phase4" / "fusion_ablation.csv").is_file()

    phase5 = output / "phase5"
    assert (phase5 / "joint_leaderboard.csv").is_file()
    assert (phase5 / "joint_heatmap.png").is_file()
    assert (phase5 / "topk_sensitivity.csv").is_file()
    assert (phase5 / "joint_selection.json").is_file()

    phase6 = output / "phase6"
    assert (phase6 / "nested_cv_results.csv").is_file()
    assert (phase6 / "outer_oof_predictions.csv").is_file()
    assert (phase6 / "ablation_results.csv").is_file()
    assert (phase6 / "selection_stability.csv").is_file()
    assert (phase6 / "weight_stability.csv").is_file()
    assert (phase6 / "statistical_comparison.csv").is_file()
    assert (phase6 / "final_metrics.json").is_file()
    assert (phase6 / "final_report.md").is_file()
    assert (phase6 / "cross_dataset_results.csv").is_file()

    # Every outer OOF trial belongs to development only.
    outer = pd.read_csv(phase6 / "outer_oof_predictions.csv")
    development = set(
        data.frame.loc[data.frame.split.eq("development"), "subject_id"]
    )
    assert set(outer.subject_id) == development
    assert not np.isnan(outer["M9"]).any()
    assert np.isfinite(outer["M10"]).all()

    # K=1 joint search must reproduce the independent regularised selection.
    sensitivity = pd.read_csv(phase5 / "topk_sensitivity.csv")
    assert bool(
        sensitivity.loc[sensitivity.k.eq(1), "matches_independent"].iloc[0]
    )

    # equal fusion must reproduce the Phase 0 baseline's equal-fusion logic.
    fusion_table = pd.read_csv(phase2 / "fusion_comparison.csv")
    equal_row = fusion_table.loc[
        fusion_table.scope.eq("ecmad") & fusion_table.strategy.eq("equal")
    ].iloc[0]
    assert equal_row["weight_power"] == 0.5
    assert equal_row["weight_connectivity"] == 0.5

    final = json.loads((phase6 / "final_metrics.json").read_text())
    assert final["final_method"] == "M9"
    assert "nested_estimate" in final
