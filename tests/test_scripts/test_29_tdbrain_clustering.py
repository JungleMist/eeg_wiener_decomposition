"""Unit tests for the TDbrain ECMAD clustering pipeline (script 29)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "29_cluster_tdbrain_ec.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location(
        "script29_under_test", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_condition_list_and_block_slices(module):
    from eeg_bg.clustering.pipeline import (
        condition_block_slices,
        condition_list,
    )

    conditions = condition_list(["0.1", "1"])
    assert len(conditions) == 7  # raw + 2 phases x 3 branches
    assert conditions[0].name == "raw"
    assert [c.name for c in conditions[1:4]] == [
        "0.1_specific", "0.1_coherent", "0.1_combo"
    ]
    raw_blocks = condition_block_slices(conditions[0])
    assert len(raw_blocks) == 2
    combo_blocks = condition_block_slices(conditions[3])
    assert len(combo_blocks) == 4


def test_label_schemes(module):
    meta = pd.DataFrame(
        {
            "subject": [f"s{i}" for i in range(6)],
            "cohort": ["Control", "Control", "MDD", "MDD", "Non-MDD", "Non-MDD"],
        }
    )
    schemes = module._label_schemes(meta)
    assert list(schemes["three"][0]) == [0, 0, 1, 1, 2, 2]
    assert list(schemes["binary"][0]) == [0, 0, 1, 1, 1, 1]
    mask = schemes["mdd"][1]
    assert mask.tolist() == [False, False, True, True, True, True]
    assert list(schemes["mdd"][0][mask]) == [1, 1, 0, 0]


def test_feature_extraction_shapes_and_mask():
    from eeg_bg.clustering.features import (
        FEATURE_NAMES,
        extract_recording_features,
    )

    rng = np.random.default_rng(0)
    n_channels = 22
    n_times = 8 * 250
    common = rng.normal(0, 10, (n_channels, n_times))
    specific = rng.normal(0, 8, (n_channels, n_times))
    signals = {
        "raw": common + specific,
        "0.1_specific": specific,
        "0.1_coherent": common,
    }
    # A large artifact in the first epoch must be rejected.
    signals["raw"][:, :250] += 1000.0
    result = extract_recording_features(
        signals,
        sfreq=250,
        epoch_samples=250,
        artifact_threshold_uv=200,
        min_good_epochs=2,
        nperseg=125,
        noverlap=62,
    )
    assert result["n_epochs"] == 8
    assert result["n_good"] == 7
    assert result["bad_epochs"][0]
    for name in signals:
        assert result[f"{name}__all"].shape == (len(FEATURE_NAMES),)
        assert result[f"{name}__good"].shape == (len(FEATURE_NAMES),)
        assert np.isfinite(result[f"{name}__good"]).all()


def test_external_metrics_perfect_and_random():
    from eeg_bg.clustering.evaluation import external_metrics

    y_true = np.array([0] * 40 + [1] * 40 + [2] * 40)
    perfect = external_metrics(y_true, y_true.copy())
    assert perfect["ari"] == pytest.approx(1.0)
    assert perfect["balanced_accuracy"] == pytest.approx(1.0)
    assert perfect["purity"] == pytest.approx(1.0)
    assert perfect["cohen_kappa"] == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    random_labels = rng.integers(0, 3, size=len(y_true))
    random_metrics = external_metrics(y_true, random_labels)
    assert -1.0 <= random_metrics["ari"] <= 1.0
    assert 0.0 <= random_metrics["balanced_accuracy"] <= 1.0


def test_eigengap_recovers_three_clusters():
    from eeg_bg.clustering.pipeline import spectral_eigengap

    rng = np.random.default_rng(1)
    Z = np.vstack(
        [
            rng.normal(0, 1, (80, 8)),
            rng.normal(8, 1, (80, 8)),
            rng.normal(-8, 1, (80, 8)),
        ]
    )
    k, _ = spectral_eigengap(Z, k_max=6, n_neighbors=10)
    assert k == 3


def test_knee_point():
    from eeg_bg.clustering.pipeline import knee_point

    x = np.arange(2, 9)
    y = np.array([10.0, 6.0, 4.5, 4.0, 3.8, 3.7, 3.65])
    knee = knee_point(x, y)
    assert 2 <= knee <= 5


def test_bh_and_bootstrap_helpers():
    from eeg_bg.clustering.stats import (
        benjamini_hochberg,
        bootstrap_ci_metric,
        paired_bootstrap_diff,
        permutation_test,
    )
    from sklearn.metrics import adjusted_rand_score

    adjusted = benjamini_hochberg(np.array([0.01, 0.02, 0.5]))
    np.testing.assert_allclose(adjusted, [0.03, 0.03, 0.5])
    y = np.array([0] * 30 + [1] * 30)
    labels = y.copy()
    ci = bootstrap_ci_metric(y, labels, adjusted_rand_score, n_boot=20)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    diff = paired_bootstrap_diff(
        y, labels, np.roll(labels, 1), adjusted_rand_score, n_boot=20
    )
    assert "p_value" in diff
    perm = permutation_test(
        y, np.roll(labels, 1), adjusted_rand_score, n_perm=20
    )
    assert 0.0 < perm["p_value"] <= 1.0


def test_markdown_table_renders():
    from eeg_bg.clustering.reporting import _md_table

    frame = pd.DataFrame({"a": [1, 2], "b": [0.12345, np.nan]})
    text = _md_table(frame)
    assert "| a | b |" in text
    assert "0.123" in text
    assert "—" in text


def test_metadata_normalisation_and_families():
    from eeg_bg.clustering.metadata import (
        canonical_indication,
        indication_family,
    )

    assert canonical_indication(" ADHD ") == "ADHD"
    assert canonical_indication("Tinnitus") == "TINNITUS"
    assert canonical_indication("Dyslexia") == "DYSLEXIA"
    assert canonical_indication("MDD/bipolar") == "MDD/BIPOLAR"
    assert canonical_indication("<NOT_IN_XLSX>") == "Unknown"
    assert indication_family("HEALTHY") == "Healthy"
    assert indication_family("MDD") == "MDD"
    assert indication_family("ADHD/PDD NOS") == "ADHD"
    assert indication_family("MDD/ANXIETY") == "MDD-comorbid"
    assert indication_family("SMC") == "SMC/Fatigue"
    assert indication_family("INSOMNIA") == "Sleep/Tinnitus"
    assert indication_family("PARKINSON") == "Neurological"
    assert indication_family("CHRONIC PAIN") == "Pain"
    assert indication_family("DYSLEXIA") == "Developmental"
    assert indication_family("Unknown") == "Unknown"
