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
