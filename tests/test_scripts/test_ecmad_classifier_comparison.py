"""Contracts of the cross-dataset ECMAD comparison and equal fusion helpers."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from eeg_bg.classifier_protocol import trial_fusion_tables
from eeg_bg.input_selection.model import threshold as reference_threshold

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "build_ecmad_classifier_comparison.py"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def comparison():
    return _load(SCRIPT, "_ecmad_comparison_under_test")


def test_fast_threshold_matches_reference_threshold(comparison):
    rng = np.random.default_rng(0)
    for size in (8, 31, 100):
        for _ in range(10):
            labels = rng.integers(0, 2, size)
            if np.unique(labels).size < 2:
                continue
            probability = rng.random(size)
            assert comparison.fast_threshold(labels, probability) == \
                reference_threshold(labels, probability)
    labels = np.array([0, 0, 1, 1, 1, 0])
    probability = np.array([0.5, 0.2, 0.8, 0.4, 0.5, 0.5])
    assert comparison.fast_threshold(labels, probability) == \
        reference_threshold(labels, probability)


def test_trial_fusion_uses_each_line_selected_candidate():
    trials = [f"trial-{index:02d}" for index in range(12)]
    labels = np.array([0, 1] * 6)
    subjects = np.array([f"sub-{index // 3}" for index in range(12)])
    candidates = {
        "power": ["raw", "ica", "mwf", "xdawn",
                  "ecmad_0.02_specific", "ecmad_1.0_coherent"],
        "connectivity": ["raw", "ica", "mwf", "xdawn",
                         "ecmad_0.02_specific", "ecmad_1.0_coherent"],
    }

    def make_frame():
        rows = []
        for family in ("power", "connectivity"):
            for candidate in candidates[family]:
                for index, trial in enumerate(trials):
                    base = 0.2 + 0.5 * labels[index]
                    offset = {
                        ("power", "ecmad_0.02_specific"): 0.25,
                        ("power", "ecmad_1.0_coherent"): -0.20,
                        ("connectivity", "ecmad_0.02_specific"): 0.05,
                        ("connectivity", "ecmad_1.0_coherent"): 0.30,
                    }.get((family, candidate), 0.02 * (index % 3))
                    rows.append({
                        "subject_id": subjects[index],
                        "trial_id": trial,
                        "label": int(labels[index]),
                        "fold": 1,
                        "family": family,
                        "candidate": candidate,
                        "pred_proba": float(np.clip(base + offset, 0.01, 0.99)),
                    })
        return pd.DataFrame(rows)

    validation = make_frame()
    testing = make_frame()
    selection = pd.DataFrame([
        {"family": "power", "candidate": "raw", "selected": False},
        {"family": "power", "candidate": "ecmad_0.02_specific", "selected": True},
        {"family": "power", "candidate": "ecmad_1.0_coherent", "selected": False},
        {"family": "connectivity", "candidate": "raw", "selected": False},
        {"family": "connectivity", "candidate": "ecmad_0.02_specific", "selected": False},
        {"family": "connectivity", "candidate": "ecmad_1.0_coherent", "selected": True},
    ])
    fusion, fused = trial_fusion_tables(
        validation.sort_values(["family", "candidate", "trial_id"]),
        testing.sort_values(["family", "candidate", "trial_id"]),
        selection, strategy="equal", n_boot=10)

    power_selected = validation[
        validation.family.eq("power")
        & validation.candidate.eq("ecmad_0.02_specific")
    ].sort_values("trial_id").pred_proba.to_numpy()
    connectivity_selected = validation[
        validation.family.eq("connectivity")
        & validation.candidate.eq("ecmad_1.0_coherent")
    ].sort_values("trial_id").pred_proba.to_numpy()
    test_power = testing[
        testing.family.eq("power")
        & testing.candidate.eq("ecmad_0.02_specific")
    ].sort_values("trial_id").pred_proba.to_numpy()
    test_connectivity = testing[
        testing.family.eq("connectivity")
        & testing.candidate.eq("ecmad_1.0_coherent")
    ].sort_values("trial_id").pred_proba.to_numpy()
    expected = roc_auc_score(
        labels, 0.5 * test_power + 0.5 * test_connectivity)
    row = fusion.set_index("method").loc["ecmad"]
    assert row.power == pytest.approx(0.5)
    assert row.connectivity == pytest.approx(0.5)
    assert row.equal_test_auroc == pytest.approx(expected)
    assert fused["ecmad"].to_numpy() == pytest.approx(
        0.5 * test_power + 0.5 * test_connectivity)


def _participant_predictions(participants, labels, families, candidates,
                             fold_rows=1):
    rows = []
    for index, (participant, label) in enumerate(zip(participants, labels)):
        base = 0.15 + 0.5 * int(label) + 0.02 * ((index % 5) - 2)
        for family in families:
            for method, candidate in candidates[family].items():
                offset = {
                    ("power", "ecmad"): 0.20,
                    ("connectivity", "ecmad"): 0.30,
                    ("power", "raw"): 0.01,
                    ("connectivity", "raw"): -0.01,
                }.get((family, method), 0.03)
                value = float(np.clip(base + offset, 0.01, 0.99))
                for fold in range(1, fold_rows + 1):
                    rows.append({
                        "participant_id": participant, "label": int(label),
                        "pred_proba": value, "family": family,
                        "candidate": candidate, "fold": fold,
                    })
    return pd.DataFrame(rows)


def test_equal_fusion_table_uses_per_line_selected_candidates(
        comparison, tmp_path):
    development = [f"dev-{index:02d}" for index in range(20)]
    testing_ids = [f"test-{index:02d}" for index in range(10)]
    dev_labels = np.array([0, 1] * 10)
    test_labels = np.array([0, 1] * 5)
    families = ("power", "connectivity")
    selected = {"power": "ecmad_0.5_coherent",
                "connectivity": "ecmad_1.0_specific"}
    candidates = {
        family: {
            method: (selected[family] if method == "ecmad" else method)
            for method in ("raw", "ica", "mwf", "xdawn", "ecmad")
        } for family in families
    }
    validation = _participant_predictions(
        development, dev_labels, families, candidates)
    testing = _participant_predictions(
        testing_ids, test_labels, families, candidates, fold_rows=5)
    (tmp_path / "summary").mkdir()
    (tmp_path / "predictions").mkdir()
    selection = pd.DataFrame([
        {"family": "power", "candidate": "ecmad_0.5_coherent", "selected": True},
        {"family": "power", "candidate": "ecmad_0.5_specific", "selected": False},
        {"family": "connectivity", "candidate": "ecmad_1.0_specific", "selected": True},
        {"family": "connectivity", "candidate": "ecmad_0.5_coherent", "selected": False},
    ])
    selection.to_csv(tmp_path / "summary" / "ecmad_candidates_by_line.csv",
                     index=False)
    validation.to_csv(tmp_path / "predictions" / "validation_oof.csv", index=False)
    testing.to_csv(tmp_path / "predictions" / "test_folds.csv", index=False)

    table, contrasts = comparison.compute_equal_fusion("tuep", tmp_path)
    assert list(table.method.astype(str)) == ["raw", "ica", "mwf", "xdawn", "ecmad"]
    assert (table.power_weight == 0.5).all()
    assert (table.connectivity_weight == 0.5).all()
    assert (table.strategy == "equal").all()
    assert set(contrasts.baseline.astype(str)) == {"raw", "ica", "mwf", "xdawn"}
    assert contrasts.p_holm.between(0, 1).all()

    for method in ("raw", "ica", "mwf", "xdawn", "ecmad"):
        p = validation[
            validation.family.eq("power")
            & validation.candidate.eq(candidates["power"][method])
        ].sort_values("participant_id")
        c = validation[
            validation.family.eq("connectivity")
            & validation.candidate.eq(candidates["connectivity"][method])
        ].sort_values("participant_id")
        dev_fused = 0.5 * p.pred_proba.to_numpy() + 0.5 * c.pred_proba.to_numpy()
        tp = testing[
            testing.family.eq("power")
            & testing.candidate.eq(candidates["power"][method])
        ].groupby("participant_id").pred_proba.mean().sort_index()
        tc = testing[
            testing.family.eq("connectivity")
            & testing.candidate.eq(candidates["connectivity"][method])
        ].groupby("participant_id").pred_proba.mean().sort_index()
        test_fused = 0.5 * tp.to_numpy() + 0.5 * tc.to_numpy()
        row = table.set_index("method").loc[method]
        assert row.dev_oof_auroc == pytest.approx(
            roc_auc_score(dev_labels, dev_fused))
        assert row.auroc == pytest.approx(
            roc_auc_score(test_labels, test_fused))
