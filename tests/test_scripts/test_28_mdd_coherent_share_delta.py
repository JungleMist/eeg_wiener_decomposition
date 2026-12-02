"""Unit tests for the MDD coherent-share class-difference analysis (script 28)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "28_analyze_mdd_coherent_share_delta.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("script28_under_test", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bh_adjust_matches_manual_values(module):
    p_values = np.array([0.001, 0.01, 0.04, 0.03])
    adjusted = module._bh_adjust(p_values)
    # sorted ranks 1..4 -> [0.004, 0.02, 0.04, 0.04]
    np.testing.assert_allclose(adjusted, [0.004, 0.02, 0.04, 0.04])


def test_bh_adjust_handles_empty(module):
    assert module._bh_adjust(np.array([], dtype=float)).size == 0


def _synthetic_participants(module):
    rng = np.random.default_rng(0)
    rows = []
    for cohort, offset in (("Control", 0.2), ("MDD", 0.0)):
        for index in range(25):
            participant = f"{cohort}-{index:03d}"
            for phase in module.PHASES:
                for band in module.BAND_NAMES:
                    rows.append({
                        "dataset": "ec",
                        "participant_id": participant,
                        "cohort": cohort,
                        "label": 0 if cohort == "Control" else 1,
                        "phase": phase,
                        "phase_rad": module.PHASE_RADIANS[phase],
                        "band": band,
                        "share": 0.5 + offset + rng.normal(0.0, 0.05),
                    })
    return pd.DataFrame(rows)


def test_class_tests_direction_ci_and_fdr(module):
    frame = _synthetic_participants(module)
    tests = module._class_tests(frame)
    assert len(tests) == len(module.PHASES) * len(module.BAND_NAMES)
    assert set(tests["band"]) == set(module.BAND_NAMES)

    assert (tests["mean_control"] > tests["mean_mdd"]).all()
    assert (tests["delta_control_minus_mdd"] > 0).all()
    assert (tests["ci95_low"] < tests["delta_control_minus_mdd"]).all()
    assert (tests["delta_control_minus_mdd"] < tests["ci95_high"]).all()
    assert (tests["cohens_d"] > 0).all()
    assert (tests["p_fdr_all_bands"] >= tests["p_value"]).all()
    assert (tests["p_fdr_all_bands"] <= 1.0).all()

    for _, group in tests.groupby("band"):
        assert (group["p_fdr_within_band"] >= group["p_value"]).all()
        assert (group["p_fdr_within_band"] <= 1.0).all()

    summary = module._class_summary(frame)
    assert set(summary["cohort"]) == {"Control", "MDD"}
    assert (summary["n"] == 25).all()


def test_recording_share_equal_power_gives_half(module, tmp_path):
    rng = np.random.default_rng(1)
    n_times = 4000
    specific = rng.normal(scale=1.0, size=(1, len(module.CHANNELS), n_times))
    coherent = rng.normal(scale=1.0, size=(1, len(module.CHANNELS), n_times))
    payload = {"starts": np.array([0], dtype=np.int64)}
    for phase in module.PHASES:
        payload[f"{phase}_specific"] = specific.astype(np.float32)
        payload[f"{phase}_coherent"] = coherent.astype(np.float32)
    path = tmp_path / "recording.npz"
    np.savez(path, **payload)

    shares = module._recording_share((str(path), module.PHASES))
    assert shares.shape == (
        len(module.PHASES), len(module.CHANNELS), len(module.BAND_NAMES),
    )
    # Equal-power independent noise: coherent share is near 0.5 in every band.
    assert np.all(np.isfinite(shares))
    assert np.all((shares > 0.3) & (shares < 0.7))


def test_recording_share_rejects_missing_bank(module, tmp_path):
    path = tmp_path / "truncated.npz"
    np.savez(path, starts=np.array([0], dtype=np.int64))
    with pytest.raises(ValueError, match="Missing"):
        module._recording_share((str(path), module.PHASES))


def test_recording_share_skips_empty_recording(module, tmp_path):
    path = tmp_path / "empty.npz"
    np.savez(path, starts=np.array([], dtype=np.int64))
    assert module._recording_share((str(path), module.PHASES)) is None
