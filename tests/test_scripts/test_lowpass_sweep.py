"""Unit tests for scripts/lowpass_sweep.py."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import mne
import numpy as np
import yaml


def _load_lowpass_sweep():
    spec = importlib.util.spec_from_file_location(
        "lowpass_sweep_script", Path("scripts/lowpass_sweep.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_two_tone_edf(path: Path, sfreq: float = 250.0, duration_sec: float = 8.0) -> None:
    n_times = int(round(sfreq * duration_sec))
    times = np.arange(n_times) / sfreq
    # 10 Hz low-frequency signal + 50 Hz line noise + 55 Hz high-frequency signal.
    sig = (
        20e-6 * np.sin(2 * np.pi * 10.0 * times)
        + 10e-6 * np.sin(2 * np.pi * 50.0 * times)
        + 15e-6 * np.sin(2 * np.pi * 55.0 * times)
    )
    data = np.vstack([sig, sig])
    info = mne.create_info(ch_names=["FP1", "FP2"], sfreq=sfreq, ch_types="eeg", verbose=False)
    raw = mne.io.RawArray(data, info, verbose=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.export.export_raw(str(path), raw, fmt="edf", overwrite=True, verbose=False)


def _tone_amp(signal: np.ndarray, sfreq: float, target_hz: float) -> float:
    freqs = np.fft.rfftfreq(signal.shape[-1], d=1.0 / sfreq)
    idx = int(np.argmin(np.abs(freqs - target_hz)))
    return float(np.abs(np.fft.rfft(signal))[idx])


def test_lowpass_sweep_attenuates_high_freq_and_uses_data_root(tmp_path):
    lp = _load_lowpass_sweep()
    data_root = tmp_path / "inputs"
    out_root = tmp_path / "outputs"
    edf_path = data_root / "nested" / "rec01.edf"
    _write_two_tone_edf(edf_path, sfreq=250.0, duration_sec=8.0)

    cfg_path = tmp_path / "lp.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "paths": {
                "data_root": str(data_root),
                "results_dir": str(out_root),
            },
            "lowpass": {
                "cutoffs": [30.0, 45.0],
                "order": 4,
                "pre_bandpass": [1.0, 80.0],
                "notch_freqs": [50.0],
            },
        }),
        encoding="utf-8",
    )

    lp.main(["--config", str(cfg_path)])

    out_30 = out_root / "sweep_lp30Hz" / "nested" / "rec01_lp30Hz.edf"
    out_45 = out_root / "sweep_lp45Hz" / "nested" / "rec01_lp45Hz.edf"
    assert out_30.is_file()
    assert out_45.is_file()

    d30 = mne.io.read_raw_edf(out_30, preload=True, verbose=False).get_data()[0]
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False).get_data()[0]

    assert _tone_amp(d30, 250.0, 10.0) > 0.85 * _tone_amp(raw, 250.0, 10.0)
    assert _tone_amp(d30, 250.0, 50.0) < 0.05 * _tone_amp(raw, 250.0, 50.0)
    assert _tone_amp(d30, 250.0, 55.0) < 0.05 * _tone_amp(raw, 250.0, 55.0)


def test_lowpass_sweep_skips_file_when_cutoff_exceeds_nyquist(tmp_path):
    lp = _load_lowpass_sweep()
    edf_path = tmp_path / "low_sfreq.edf"
    _write_two_tone_edf(edf_path, sfreq=100.0, duration_sec=4.0)

    cfg_path = tmp_path / "lp.yaml"
    out_root = tmp_path / "outputs"
    cfg_path.write_text(
        yaml.safe_dump({
            "paths": {"data_root": str(tmp_path), "results_dir": str(out_root)},
            "lowpass": {"cutoffs": [60.0], "order": 4, "pre_bandpass": None, "notch_freqs": []},
        }),
        encoding="utf-8",
    )

    lp.main(["--config", str(cfg_path), "-i", str(edf_path)])
    assert not (out_root / "sweep_lp60Hz").exists()
