"""Unit tests for scripts/ECMAD.py batch/sweep/other/npz workflows."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import mne
import numpy as np
import pytest
import yaml


def _load_ecmad():
    spec = importlib.util.spec_from_file_location(
        "ecmad_batch_script", Path("scripts/ECMAD.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_synthetic_edf(
    path: Path,
    *,
    sfreq: float = 125.0,
    duration_sec: float = 24.0,
    ch_names: list[str] | None = None,
    shared_hz: float = 10.0,
) -> tuple[np.ndarray, list[str]]:
    ch_names = ch_names or ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8"]
    n_times = int(round(duration_sec * sfreq))
    times = np.arange(n_times) / sfreq
    rng = np.random.default_rng(123)
    # Realistic Volt-scale MNE signal (~20 uV shared 10 Hz + ~2 uV noise).
    shared = 20e-6 * np.sin(2 * np.pi * shared_hz * times)
    data = shared[None, :] + 2e-6 * rng.standard_normal((len(ch_names), n_times))
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg", verbose=False)
    raw = mne.io.RawArray(data, info, verbose=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.export.export_raw(str(path), raw, fmt="edf", overwrite=True, verbose=False)
    return data, ch_names


def _write_config(
    path: Path,
    *,
    data_root: Path,
    cache_dir: Path,
    max_duration_sec: float | None = 300.0,
    epoch_length_sec: float = 12.0,
    nperseg_sec: float = 3.0,
) -> Path:
    cfg = {
        "paths": {
            "data_root": str(data_root),
            "cache_dir": str(cache_dir),
            "results_dir": str(cache_dir / "results"),
        },
        "preprocessing": {
            "epoch_length_sec": epoch_length_sec,
            "max_duration_sec": max_duration_sec,
            "artifact_threshold_uv": 200.0,
            "seizure_buffer_sec": 30.0,
        },
        "channels": {
            "channel_groups": [["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"]],
            "passthrough": ["A1", "A2"],
        },
        "wiener": {
            "mode": "phasegated",
            "nperseg_sec": nperseg_sec,
            "freq_band": [0.5, 45.0],
            "freq_resolution_hz": 0.5,
            "coherence_threshold": 0.15,
            "overlap_policy": "coherence_weighted",
            "filter_magnitude_threshold": 50.0,
            "phase_gate_threshold_rad": 3.1,
        },
        "sweep": {
            "enabled": False,
            "phase_gate_threshold_rad": [0.05, 1.0],
            "tag": None,
        },
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def test_raw_mode_volt_scale_case_insensitive_and_cache(tmp_path):
    ecmad = _load_ecmad()
    raw_dir = tmp_path / "raw"
    cache_dir = tmp_path / "cache"
    edf_path = raw_dir / "sub-01.edf"
    _write_synthetic_edf(edf_path, sfreq=125.0, duration_sec=24.0)
    cfg_path = _write_config(tmp_path / "ecmad.yaml", data_root=raw_dir, cache_dir=cache_dir)

    ecmad.main(str(cfg_path), mode="phasegated", source_mode="raw", max_workers=1)

    out_dir = cache_dir / "ECMAD_phasegated"
    spec_edf = out_dir / "sub-01_specific.edf"
    coh_edf = out_dir / "sub-01_coherent.edf"
    meta_npz = out_dir / "sub-01_meta.npz"
    assert spec_edf.is_file()
    assert coh_edf.is_file()
    assert meta_npz.is_file()

    raw_back = mne.io.read_raw_edf(edf_path, preload=True, verbose=False).get_data()
    spec_data = mne.io.read_raw_edf(spec_edf, preload=True, verbose=False).get_data()
    coh_data = mne.io.read_raw_edf(coh_edf, preload=True, verbose=False).get_data()

    # Volt-scale 10 Hz coherent signal must be extracted (not zeroed by gates).
    assert np.std(coh_data[0]) > 0.7 * np.std(raw_back[0])
    assert np.std(spec_data[0]) < 0.4 * np.std(raw_back[0])
    np.testing.assert_allclose(spec_data + coh_data, raw_back, atol=2e-6)

    with np.load(meta_npz, allow_pickle=True) as meta:
        assert int(meta["schema_version"]) == ecmad.ECMAD_CACHE_SCHEMA_VERSION
        assert str(meta["ECMAD_config_fingerprint"])

    # Second run without --force hits cache cleanly.
    res = ecmad._process_ECMAD_file(
        (str(edf_path), yaml.safe_load(cfg_path.read_text()), str(raw_dir), str(out_dir),
         "phasegated", False, "raw", None)
    )
    assert res == ("sub-01.edf", "cached", None)

    # Config change without --force raises ValueError.
    cfg_modified = _write_config(
        tmp_path / "ecmad_changed.yaml",
        data_root=raw_dir,
        cache_dir=cache_dir,
        nperseg_sec=2.0,
    )
    with pytest.raises(ValueError, match="configuration mismatch"):
        ecmad.main(str(cfg_modified), mode="phasegated", source_mode="raw", max_workers=1)


def test_sweep_creates_isolated_subdirs_and_fingerprints(tmp_path):
    ecmad = _load_ecmad()
    raw_dir = tmp_path / "raw"
    cache_dir = tmp_path / "cache"
    edf_path = raw_dir / "sub-01.edf"
    _write_synthetic_edf(edf_path, sfreq=125.0, duration_sec=24.0)
    cfg_path = _write_config(tmp_path / "ecmad.yaml", data_root=raw_dir, cache_dir=cache_dir)

    ecmad.main(
        str(cfg_path),
        mode="phasegated",
        source_mode="raw",
        sweep=True,
        cli_phase_gate=[0.05, 1.0],
        max_workers=1,
    )

    fp_005 = np.load(cache_dir / "ECMAD_phasegated" / "sweep_g0.05" / "sub-01_meta.npz")["ECMAD_config_fingerprint"]
    fp_1 = np.load(cache_dir / "ECMAD_phasegated" / "sweep_g1" / "sub-01_meta.npz")["ECMAD_config_fingerprint"]
    assert str(fp_005) != str(fp_1)
    assert (cache_dir / "ECMAD_phasegated" / "sweep_g0.05" / "sub-01_specific.edf").is_file()
    assert (cache_dir / "ECMAD_phasegated" / "sweep_g1" / "sub-01_specific.edf").is_file()


def test_other_mode_directory_and_single_file_flat_tags(tmp_path):
    ecmad = _load_ecmad()
    raw_dir = tmp_path / "raw"
    cache_dir = tmp_path / "cache"
    edf_path = raw_dir / "sub-003.edf"
    _write_synthetic_edf(edf_path, sfreq=125.0, duration_sec=12.0)
    cfg_path = _write_config(tmp_path / "ecmad.yaml", data_root=raw_dir, cache_dir=cache_dir)

    # Single-file -i combined with --source-mode other must keep flat _g<val> naming.
    ecmad.main(
        str(cfg_path),
        mode="phasegated",
        source_mode="other",
        input_file=str(edf_path),
        sweep=True,
        cli_phase_gate=[0.05],
        max_workers=1,
    )

    out_dir = cache_dir / "ECMAD_phasegated"
    assert (out_dir / "sub-003_g0.05_specific.edf").is_file()
    assert (out_dir / "sub-003_g0.05_coherent.edf").is_file()
    assert (out_dir / "sub-003_g0.05_meta.npz").is_file()


def test_npz_mode_and_max_duration_truncation(tmp_path):
    ecmad = _load_ecmad()
    raw_dir = tmp_path / "raw"
    cache_dir = tmp_path / "cache"
    epochs_dir = cache_dir / "epochs"
    epochs_dir.mkdir(parents=True)

    sfreq = 125.0
    n_times = int(12.0 * sfreq)
    ch_names = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8"]
    rng = np.random.default_rng(7)
    epochs = rng.standard_normal((2, len(ch_names), n_times)) * 10e-6
    np.savez(
        epochs_dir / "subj_a.npz",
        epochs=epochs,
        ch_names=np.array(ch_names, dtype=object),
        subject_id="subj_a",
        label=0,
        split="train",
    )

    cfg_path = _write_config(
        tmp_path / "ecmad.yaml",
        data_root=raw_dir,
        cache_dir=cache_dir,
        max_duration_sec=12.0,
    )
    ecmad.main(str(cfg_path), mode="frequency", source_mode="npz", max_workers=1)
    assert (cache_dir / "ECMAD_frequency" / "subj_a_specific.edf").is_file()
    assert (cache_dir / "ECMAD_frequency" / "subj_a_coherent.edf").is_file()

    # Check max_duration_sec truncates 36s recording down to 1 epoch (12s).
    edf_path = raw_dir / "long.edf"
    _write_synthetic_edf(edf_path, sfreq=125.0, duration_sec=36.0)
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    cfg = yaml.safe_load(cfg_path.read_text())
    sliced, _ = ecmad._raw_to_epochs(raw, cfg)
    assert sliced.shape == (1, 7, 1500)
