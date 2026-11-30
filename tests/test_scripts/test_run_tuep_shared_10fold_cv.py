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
