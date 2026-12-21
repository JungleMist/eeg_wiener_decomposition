"""The ECMAD classifiers admit candidates by coherence alone.

No classifier entry point may configure a protected band, a coherent power
gate or a filter-magnitude cap, for ECMAD or for the MWF baseline.
"""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

from eeg_bg.config.settings import load_config

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
_MODULES = {}


def _load(name):
    if name not in _MODULES:
        spec = importlib.util.spec_from_file_location(
            f"_ecmad_gates_{name}", SCRIPTS / f"run_{name}_ecmad_classifier.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _MODULES[name] = module
    return _MODULES[name]


def _assert_ungated(wiener):
    assert wiener["protected_band_hz"] is None
    assert wiener["filter_magnitude_threshold"] is None
    assert wiener["coherent_gate_enabled"] is False
    assert wiener["coherence_threshold"] == 0.15


def _assert_ecmad_branch(wiener):
    assert wiener["protected_band_hz"] is None
    assert wiener["filter_magnitude_threshold"] == 50.0
    assert wiener["coherent_gate_enabled"] is False
    assert wiener["coherence_threshold"] == 0.15
    assert wiener["nperseg_sec"] == 3.0


@pytest.mark.parametrize("dataset", ["tuep", "tuab"])
def test_tuep_tuab_ecmad_and_mwf_are_ungated(dataset, monkeypatch):
    runner = _load(dataset)
    cfg = runner.prepare_config()
    _assert_ecmad_branch(cfg["wiener"])
    assert cfg["wiener"]["mode"] == "phasegated"

    # MWF builds its own settings; keep what it hands to the decomposition.
    seen = []

    def fake_mwf(epoch, mwf_cfg):
        seen.append(mwf_cfg)
        return epoch, 0

    monkeypatch.setattr(runner, "mwf_epoch", fake_mwf)
    runner.mwf_clean(np.zeros((1, len(runner.CHANNELS), runner.EPOCH_SAMPLES)), cfg)
    assert len(seen) == 1
    _assert_ungated(seen[0]["wiener"])
    assert seen[0]["wiener"]["mode"] == "frequency"
    assert seen[0]["channels"]["channel_groups"] == [list(runner.CHANNELS)]


@pytest.mark.parametrize("dataset", ["tuep", "tuab"])
def test_ecmad_components_extract_the_former_protected_band(dataset):
    """A 10 Hz source shared by the montage is no longer left in every channel."""
    runner = _load(dataset)
    cfg = runner.prepare_config()
    sfreq = cfg["preprocessing"]["target_sfreq"]
    n_times = runner.EPOCH_SAMPLES
    times = np.arange(n_times) / sfreq
    rng = np.random.default_rng(0)
    shared = np.sin(2 * np.pi * 10.0 * times)
    epoch = shared[None, :] + 0.05 * rng.standard_normal((len(runner.CHANNELS), n_times))

    specific, coherent = runner.ecmad_components(epoch, cfg, 1.0)

    frequencies = np.fft.rfftfreq(n_times, 1 / sfreq)
    bin_10hz = int(np.argmin(np.abs(frequencies - 10.0)))
    raw = abs(np.fft.rfft(epoch.astype(np.float32)[0])[bin_10hz])
    assert abs(np.fft.rfft(coherent[0])[bin_10hz]) > 0.95 * raw
    assert abs(np.fft.rfft(specific[0])[bin_10hz]) < 0.05 * raw
    np.testing.assert_allclose(specific + coherent, epoch, rtol=0, atol=1e-5)


def test_tdbrain_mwf_is_ungated(monkeypatch):
    runner = _load("tdbrain")
    seen = []

    class _Result:
        candidate_status = None

        def __init__(self, epoch):
            self.specific = epoch

    monkeypatch.setattr("eeg_bg.decomposition.wiener.decompose_epoch",
                        lambda epoch, names, cfg: seen.append(cfg) or _Result(epoch))
    runner.mwf_clean(np.zeros((len(runner.CHANNELS), runner.EPOCH_SAMPLES)))
    assert len(seen) == 1
    _assert_ungated(seen[0]["wiener"])
    assert seen[0]["wiener"]["mode"] == "frequency"


def test_erpcore_flanker_ecmad_is_ungated():
    runner = _load("erpcore_flanker")
    _assert_ecmad_branch(runner.experiment_config()["wiener"])


@pytest.mark.parametrize("name", [
    "ds003478_input_selection.yaml", "manifest_input_selection.yaml",
    "ds003478_classifier.yaml",
])
def test_input_selection_configs_are_ungated(name):
    _assert_ungated(load_config(ROOT / "configs" / name)["wiener"])
