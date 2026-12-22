"""Check the reviewed stage-extension acceptance for shared 10-fold run manifests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import run_tuep_shared_10fold_cv as runner


def make_configs(stages=("raw", "0.01")):
    return {stage: {"wiener": {"mode": "phasegated", "threshold": 0.01}} for stage in stages}


def make_meta(configs, code):
    return {
        "cache": "/tmp/cache/run", "device": "cuda", "workers": 16,
        "expected_patients": 178, "profile": "profile-hash", "folds": 10, "seed": 42,
        "configs": configs, "versions": {"numpy": "2.4.6"}, "inputs": "inputs-digest",
        "methods": ["xgboost"], "code": code,
    }


def extension_case(new_stages=("raw", "0.01", "pi"), changed_shared=None):
    recorded = make_configs(("raw", "0.01"))
    legacy = make_meta(recorded, code="legacy-code")
    if changed_shared:
        legacy.update(changed_shared)
    existing = {**legacy, "fingerprint": runner.digest(legacy)}
    current = make_meta(make_configs(new_stages), code="current-code")
    return existing, current


def test_extension_accepts_new_stage_with_identical_recorded_configs():
    existing, current = extension_case()
    assert runner.stage_extension_approved(existing, current, ["legacy-code"])


def test_extension_rejects_changed_shared_field():
    for field, value in {"device": "cpu", "workers": 8, "versions": {"numpy": "2.5"},
                         "inputs": "other", "methods": ["eegnet", "xgboost"],
                         "expected_patients": 177, "seed": 1, "folds": 5,
                         "profile": "other", "cache": "/tmp/other"}.items():
        existing, current = extension_case(changed_shared={field: value})
        assert not runner.stage_extension_approved(existing, current, ["legacy-code"]), field


def test_extension_rejects_changed_recorded_config():
    existing, current = extension_case()
    current["configs"]["0.01"]["wiener"]["threshold"] = 0.05
    assert not runner.stage_extension_approved(existing, current, ["legacy-code"])


def test_extension_rejects_unknown_recorded_stage():
    existing, current = extension_case(new_stages=("0.01", "pi"))
    assert not runner.stage_extension_approved(existing, current, ["legacy-code"])


def test_extension_rejects_unapproved_code_drift():
    existing, current = extension_case()
    assert not runner.stage_extension_approved(existing, current, ["other-code"])


def test_extension_rejects_manifest_without_raw_config():
    recorded = make_configs(("0.01",))
    legacy = make_meta(recorded, code="legacy-code")
    existing = {**legacy, "fingerprint": runner.digest(legacy)}
    current = make_meta(make_configs(("raw", "0.01", "pi")), code="current-code")
    assert not runner.stage_extension_approved(existing, current, ["legacy-code"])
    assert not runner.stage_extension_approved({"configs": None}, current, ["legacy-code"])


def test_xgboost_launchers_resolve_all_stages_without_band_or_power_gate(tmp_path, monkeypatch):
    import math
    import os
    import subprocess

    # Exercise bash forwarding and the real CLI parser without loading EEG.
    stub = tmp_path / "conda"
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$PWD/args"\n')
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.chdir(tmp_path)
    observed = []

    def inspect(args, output, cache, status):
        configs = runner.stage_configs(args, output, cache)
        assert set(configs) == set(runner.STAGES)
        assert args.methods == ("xgboost",)
        for stage, cfg in configs.items():
            assert cfg["dataset"]["active"] == args.dataset
            assert cfg["wiener"]["protected_band_hz"] is None
            assert cfg["wiener"]["coherent_gate_enabled"] is False
            assert cfg["preprocessing"]["artifact_threshold_uv"] == 200
            expected = {"raw": 0.01, "pi": math.pi}.get(stage, stage)
            assert cfg["wiener"]["phase_gate_threshold_rad"] == float(expected)
        observed.append(args.dataset)

    monkeypatch.setattr(runner, "run", inspect)
    for dataset in ("tuab", "tuep"):
        script = runner.ROOT / "scripts" / f"run_{dataset}_shared_10fold_xgboost.sh"
        subprocess.run(["bash", str(script), dataset, "--data-dir", str(tmp_path),
                        "--cache-dir", str(tmp_path / "cache")], check=True)
        argv = (tmp_path / "args").read_text().splitlines()
        monkeypatch.setattr(sys, "argv", argv[argv.index("-u") + 1:])
        assert runner.main() == 0
    assert observed == ["tuab", "tuep"]


def test_all_phase_files_cover_canonical_targets():
    import pytest
    for path in runner.ROOT.glob("configs/tu*_phase*.yaml"):
        cfg = runner.load_config(path)
        runner.validate_layout(cfg)
        cfg["channels"]["channel_groups"][0][-1] = "FZ"
        with pytest.raises(ValueError, match="noncanonical"):
            runner.validate_layout(cfg)


def test_distinguish_missing_electrode_from_failed_lookup():
    import pytest
    import tuep_shared_cv_data as data
    cfg = runner.load_config(runner.ROOT / "configs/tuep_phase001.yaml")
    groups = ["-".join(g) for g in cfg["channels"]["channel_groups"]]
    channels = cfg["channels"]["standard_19"]
    window = dict(candidate_keys=[groups[0]+"::FP1"], group_gate_keys=groups,
                  candidate_status=[data.CANDIDATE_MISSING_CHANNEL])
    diagnostics = {"window_diagnostics": [window]}
    with pytest.raises(ValueError, match="unresolved ECMAD"):
        data.check_group_resolution(cfg, channels, diagnostics, "test")
    data.check_group_resolution(cfg, [ch for ch in channels if ch != "Fz"], diagnostics, "test")


def test_coverage_on_continuous_decomposition_and_resume(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    import pytest
    import tuep_shared_cv_data as data

    cfg = runner.load_config(runner.ROOT / "configs/tuep_phase01.yaml")
    cfg["wiener"].update(protected_band_hz=None, coherent_gate_enabled=False)
    channels = cfg["channels"]["standard_19"]
    rng = np.random.default_rng(42)
    x = rng.normal(size=(19, 2500)) + rng.normal(size=2500)
    monkeypatch.setattr(data, "load_edf", lambda *args: (x, channels, 125.))
    row = dict(record_cache_id="r", edf_path="r.edf", evaluation_id="e",
               patient_id="p", recording_id="r", label=0, class_name="epilepsy")
    def prepare(stage, frozen):
        return data.prepare_epochs([row], cfg, stage, tmp_path/stage, frozen, 1,
                                   coverage_path=tmp_path/(stage+".csv"))
    w = prepare("raw", None)
    for _ in range(2):
        pd.testing.assert_frame_equal(w, prepare("0.1", w))
        report = pd.read_csv(tmp_path/"0.1.csv")
        assert list(report.channel) == channels
        assert (report.nonflat_epochs == 1).all() and (report.active_recordings == 1).all()
    with np.load(tmp_path/"0.1/r.npz") as banks:
        np.testing.assert_allclose(banks["specific"][0]+banks["coherent"][0], x, atol=1e-6)
    x[0] = 0
    with pytest.raises(ValueError, match="flat.*FP1"):
        prepare("0.1-flat", w)
