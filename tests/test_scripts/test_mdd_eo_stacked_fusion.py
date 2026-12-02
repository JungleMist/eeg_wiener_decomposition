from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "run_mdd_eo_stacked_fusion.py"
)
SPEC = importlib.util.spec_from_file_location("mdd_eo_stacked_fusion", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_feature_blocks_and_main_groups() -> None:
    assert MODULE.POWER_SIZE == 243
    assert MODULE.CONNECTIVITY_SIZE == 90
    assert MODULE.TOTAL_SIZE == 333
    assert [group.name for group in MODULE.MAIN_GROUPS] == [
        "fusion_specific",
        "fusion_coherent",
        "raw_power",
        "specific_power",
        "raw_conn",
        "coherent_conn",
        "raw_power_conn",
    ]
    assert {group.family for group in MODULE.MAIN_GROUPS[:2]} == {"main"}
    assert {group.family for group in MODULE.MAIN_GROUPS[2:6]} == {"control"}
    assert MODULE.MAIN_GROUPS[6].family == "baseline"
    assert MODULE.MAIN_GROUPS[6].kind == "concat"
    assert MODULE.MAIN_GROUPS[6].power_bank == "raw"
    assert MODULE.MAIN_GROUPS[6].conn_bank == "raw"


def test_bh_adjust_preserves_order_and_clips() -> None:
    adjusted = MODULE.bh_adjust([0.01, 0.02, 0.03, 0.04])
    np.testing.assert_allclose(adjusted, [0.04, 0.04, 0.04, 0.04])

    adjusted = MODULE.bh_adjust([0.001, 0.01, 0.05])
    np.testing.assert_allclose(adjusted, [0.003, 0.015, 0.05])

    adjusted = MODULE.bh_adjust([0.5, 0.9, 0.99])
    assert np.all(adjusted <= 1.0)


def test_stratified_bootstrap_preserves_class_balance() -> None:
    y = np.array([1] * 30 + [0] * 20)
    indices = MODULE.stratified_bootstrap_indices(y, n_boot=10, seed=0)
    assert len(indices) == 10
    for index in indices:
        assert np.count_nonzero(y[index] == 1) == 30
        assert np.count_nonzero(y[index] == 0) == 20


def test_participant_frame_averages_sessions() -> None:
    predictions = pd.DataFrame({
        "participant_id": ["p1", "p1", "p2"],
        "recording_id": ["r1", "r2", "r3"],
        "true_label": [1, 1, 0],
        "pred_proba": [0.2, 0.4, 0.8],
    })
    aggregated = MODULE.participant_frame(predictions).set_index("participant_id")
    assert aggregated.loc["p1", "pred_proba"] == pytest.approx(0.3)
    assert aggregated.loc["p1", "n_recordings"] == 2
    assert aggregated.loc["p2", "pred_proba"] == pytest.approx(0.8)


def test_align_split_rejects_label_mismatch() -> None:
    frame = pd.DataFrame({
        "group": ["a", "a", "b", "b"],
        "participant_id": ["p1", "p2", "p1", "p2"],
        "true_label": [1, 0, 1, 1],
        "pred_proba": [0.9, 0.1, 0.8, 0.2],
    })
    with pytest.raises(ValueError, match="labels differ"):
        MODULE.align_split(frame, ["a", "b"])


def test_inner_folds_are_participant_grouped_and_stratified() -> None:
    participants = [f"p{index:03d}" for index in range(60)]
    labels = {
        participant: index % 2
        for index, participant in enumerate(participants)
    }
    folds = MODULE.build_inner_folds(participants, labels, n_splits=5, seed=42)
    assert len(folds) == 5
    validation_sets = [set(validation) for _, validation in folds]
    assert len(set().union(*validation_sets)) == len(participants)
    assert sum(len(values) for values in validation_sets) == len(participants)
    for train, validation in folds:
        assert not set(train) & set(validation)
        assert {labels[participant] for participant in validation} == {0, 1}
        assert {labels[participant] for participant in train} == {0, 1}


def test_group_signature_is_sensitive_to_meta_mode() -> None:
    group = MODULE.MAIN_GROUPS[0]
    first = MODULE.group_signature(group, 1, "proba", 42, 5, "dataset", "splits")
    second = MODULE.group_signature(group, 1, "leaf", 42, 5, "dataset", "splits")
    assert first != second
    assert first["group"]["name"] == "fusion_specific"
