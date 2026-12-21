"""Verification tests for the origin/ecmad four-dataset classifier benchmark."""
from __future__ import annotations

import importlib.util
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eeg_bg
from eeg_bg.decomposition.multi_phase import (
    ecmad_overlap_save_epoch_runs,
    ecmad_overlap_save_multi,
    wiener_config,
)
from eeg_bg.decomposition.wiener_phasegated import decompose_epoch as decompose_phasegated

NAMES = ["FP1", "FP2", "F7", "F3", "Fz", "F4", "F8", "C3", "C4", "P3", "P4"]
GROUPS = [
    ["FP1", "FP2", "F7", "F3", "Fz", "F4", "F8"],
    ["C3", "C4", "P3", "P4"],
]


def _synthetic(rng: np.random.Generator, n_times: int) -> np.ndarray:
    t = np.arange(n_times, dtype=np.float64) / 125.0
    shared_a = np.sin(2.0 * np.pi * 8.0 * t) + 0.6 * np.cos(2.0 * np.pi * 2.5 * t)
    shared_b = np.sin(2.0 * np.pi * 14.0 * t + 0.4)
    data = 0.5 * rng.normal(size=(len(NAMES), n_times))
    for i in range(len(NAMES)):
        data[i] += 3.0 * shared_a + (1.5 if i >= 7 else 0.3) * shared_b
    return data


def _reference_ecmad_py_loop(
    data: np.ndarray, ch_names: list[str], cfg: dict, phase_rad: float
) -> tuple[np.ndarray, np.ndarray]:
    """Literal reference implementation of origin/ecmad:scripts/ECMAD.py lines 136-211."""
    local = deepcopy(cfg)
    sfreq = float(local["preprocessing"]["target_sfreq"])
    n_times = int(round(float(local["preprocessing"]["epoch_length_sec"]) * sfreq))
    nperseg = int(round(float(local["wiener"]["nperseg_sec"]) * sfreq))
    local["wiener"]["nperseg"] = nperseg
    local["wiener"]["phase_gate_threshold_rad"] = float(phase_rad)

    n_total = data.shape[1]
    assert n_total % n_times == 0
    n_epochs = n_total // n_times
    epochs = [data[:, i * n_times:(i + 1) * n_times] for i in range(n_epochs)]
    half = min(nperseg // 2, n_times)

    coh_blocks = []
    for i, epoch in enumerate(epochs):
        parts = []
        if i > 0 and half > 0:
            parts.append(epochs[i - 1][:, -half:])
        parts.append(epoch)
        if i < n_epochs - 1 and half > 0:
            parts.append(epochs[i + 1][:, :half])
        ext = np.concatenate(parts, axis=1) if len(parts) > 1 else epoch
        lead_len = half if (i > 0 and half > 0) else 0
        r = decompose_phasegated(ext, ch_names, local, epoch_idx=i)
        out_len = n_times + (half if i < n_epochs - 1 else 0)
        coh_blocks.append(r.coherent[:, lead_len:lead_len + out_len])

    n_ch = data.shape[0]
    coherent_cont = np.zeros((n_ch, n_total), dtype=np.float64)
    coherent_cont[:, :n_times] = coh_blocks[0][:, :n_times]
    for b in range(1, n_epochs):
        start = b * n_times
        prev_blk = coh_blocks[b - 1]
        cur_blk = coh_blocks[b]
        ov = min(half, n_total - start)
        if ov > 0:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ov)))
            coherent_cont[:, start:start + ov] = (
                (1.0 - ramp) * prev_blk[:, n_times:n_times + ov]
                + ramp * cur_blk[:, :ov]
            )
        coherent_cont[:, start + ov:start + n_times] = cur_blk[:, ov:n_times]
    specific_cont = data - coherent_cont
    return specific_cont, coherent_cont


def _load_runner(name: str):
    path = ROOT / "scripts" / f"run_{name}_ecmad_classifier.py"
    spec = importlib.util.spec_from_file_location(f"_branch_test_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_eeg_bg_resolves_inside_ecmad_worktree():
    assert Path(eeg_bg.__file__).resolve().is_relative_to(ROOT.resolve())


@pytest.mark.parametrize("duration_sec", [24.0, 36.0])
def test_ecmad_overlap_save_multi_matches_ecmad_py_reference(duration_sec):
    rng = np.random.default_rng(7)
    sfreq = 125.0
    data = _synthetic(rng, int(round(duration_sec * sfreq)))
    cfg = wiener_config(
        GROUPS,
        phasegated=True,
        sfreq=sfreq,
        epoch_length_sec=12.0,
        nperseg_sec=3.0,
        freq_band=(0.5, 40.0),
        filter_magnitude_threshold=50.0,
    )
    gates = {"0.02": 0.02, "0.1": 0.1, "pi": float(np.pi)}
    parts = ecmad_overlap_save_multi(data, NAMES, cfg, gates)
    for tag, phase in gates.items():
        ref_spec, ref_coh = _reference_ecmad_py_loop(data, NAMES, cfg, phase)
        spec, coh = parts[tag]
        np.testing.assert_allclose(spec, ref_spec, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(coh, ref_coh, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(spec + coh, data, rtol=0, atol=1e-12)


@pytest.mark.parametrize("duration_sec", [8.0, 20.0, 29.0])
def test_ecmad_overlap_save_multi_preserves_shape_and_reconstruction(duration_sec):
    rng = np.random.default_rng(13)
    sfreq = 125.0
    n_total = int(round(duration_sec * sfreq))
    data = _synthetic(rng, n_total)
    cfg = wiener_config(
        GROUPS,
        phasegated=True,
        sfreq=sfreq,
        epoch_length_sec=12.0,
        nperseg_sec=3.0,
        freq_band=(0.5, 40.0),
        filter_magnitude_threshold=50.0,
    )
    parts = ecmad_overlap_save_multi(data, NAMES, cfg, {"0.1": 0.1, "pi": float(np.pi)})
    for spec, coh in parts.values():
        assert spec.shape == data.shape
        assert coh.shape == data.shape
        assert np.isfinite(spec).all()
        assert np.isfinite(coh).all()
        np.testing.assert_allclose(spec + coh, data, rtol=0, atol=1e-12)


def test_ecmad_overlap_save_epoch_runs_isolates_gaps_and_stitches_contiguous():
    rng = np.random.default_rng(19)
    sfreq = 125.0
    epoch_samples = 2500  # 20s
    epochs = _synthetic(rng, 4 * epoch_samples).reshape(len(NAMES), 4, epoch_samples).transpose(1, 0, 2)
    starts = np.array([0, 2500, 7500, 10000], dtype=np.int64)  # gap between idx 1 and 2
    cfg = wiener_config(
        GROUPS,
        phasegated=True,
        sfreq=sfreq,
        epoch_length_sec=12.0,
        nperseg_sec=3.0,
        freq_band=(0.5, 40.0),
        filter_magnitude_threshold=50.0,
    )
    gates = {"0.1": 0.1, "pi": float(np.pi)}
    baseline = ecmad_overlap_save_epoch_runs(epochs, starts, epoch_samples, NAMES, cfg, gates)

    # Corrupting run 2 (idx 2..3) must leave run 1 (idx 0..1) bit-identical.
    mutated = epochs.copy()
    mutated[2] += 5e4
    after = ecmad_overlap_save_epoch_runs(mutated, starts, epoch_samples, NAMES, cfg, gates)
    for tag in gates:
        assert np.array_equal(baseline[tag][0][:2], after[tag][0][:2])
        assert np.array_equal(baseline[tag][1][:2], after[tag][1][:2])

    # Run 1 (40s contiguous) must equal ecmad_overlap_save_multi on concatenated 40s.
    cont_40s = epochs[:2].transpose(1, 0, 2).reshape(len(NAMES), 2 * epoch_samples)
    direct = ecmad_overlap_save_multi(cont_40s, NAMES, cfg, gates)
    for tag in gates:
        expected_spec = direct[tag][0].reshape(len(NAMES), 2, epoch_samples).transpose(1, 0, 2).astype(np.float32)
        np.testing.assert_allclose(baseline[tag][0][:2], expected_spec, rtol=0, atol=1e-6)


def test_all_four_runners_use_ecmad_branch_protocol_and_uncapped_mwf(monkeypatch):
    # ds004584
    ds = _load_runner("ds004584")
    ds_ecmad = ds.wiener_config(ds.resolve_layout("std18")[1], phasegated=True)
    ds_mwf = ds.wiener_config([list(ds.resolve_layout("std18")[0])], phasegated=False)
    assert ds_ecmad["preprocessing"]["epoch_length_sec"] == 12.0
    assert ds_ecmad["wiener"]["nperseg_sec"] == 3.0
    assert ds_ecmad["wiener"]["nperseg"] == 375
    assert ds_ecmad["wiener"]["filter_magnitude_threshold"] == 50.0
    assert ds_mwf["preprocessing"]["epoch_length_sec"] == 20.0
    assert ds_mwf["wiener"]["filter_magnitude_threshold"] is None
    assert "ecmad-branch-v1" in ds.cache_version("std18")

    # ERP-CORE Flankers
    fl = _load_runner("erpcore_flanker")
    fl_cfg = fl.experiment_config()
    assert fl_cfg["preprocessing"]["epoch_length_sec"] == 12.0
    assert fl_cfg["wiener"]["nperseg_sec"] == 3.0
    assert fl_cfg["wiener"]["nperseg"] == 750
    assert fl_cfg["wiener"]["filter_magnitude_threshold"] == 50.0
    assert "ecmad-branch-v1" in fl.CACHE_VERSION

    # TUEP & TUAB
    for name in ("tuep", "tuab"):
        mod = _load_runner(name)
        cfg = mod.prepare_config()
        ecmad_cfg = mod.ecmad_wiener_config(cfg)
        assert ecmad_cfg["preprocessing"]["epoch_length_sec"] == 12.0
        assert ecmad_cfg["wiener"]["nperseg_sec"] == 3.0
        assert ecmad_cfg["wiener"]["nperseg"] == 375
        assert ecmad_cfg["wiener"]["filter_magnitude_threshold"] == 50.0
        assert mod.EPOCH_SEC == 20.0
        assert "ecmad-branch-v1" in mod.CACHE_VERSION

        seen = []
        monkeypatch.setattr(mod, "mwf_epoch", lambda ep, mcfg: seen.append(mcfg) or (ep, 0))
        mod.mwf_clean(np.zeros((1, len(mod.CHANNELS), mod.EPOCH_SAMPLES)), cfg)
        assert seen[0]["wiener"]["filter_magnitude_threshold"] is None
        assert "nperseg_sec" not in seen[0]["wiener"]
