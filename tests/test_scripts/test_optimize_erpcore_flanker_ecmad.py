"""Contract of the optimized ECMAD ensemble experiment."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "scripts" / "optimize_erpcore_flanker_ecmad.py"
CANDIDATES = [
    f"ecmad_{tag}_{branch}"
    for tag in ("g002", "g005", "g01", "g1")
    for branch in ("specific", "coherent", "combo")
]


def _module():
    spec = importlib.util.spec_from_file_location(
        "_optimize_ecmad_under_test", SPEC
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_ensemble_indices_exclude_coherent():
    module = _module()
    indices = module._ensemble_indices(CANDIDATES)
    assert len(indices["specific"]) == 4
    assert len(indices["coherent"]) == 4
    assert len(indices["combo"]) == 4
    assert len(indices["non_coherent"]) == 8
    assert set(indices["non_coherent"]) == set(
        indices["specific"]
    ) | set(indices["combo"])
    assert not any(
        "_coherent" in CANDIDATES[i] for i in indices["non_coherent"]
    )


def test_build_ensembles_members_and_shapes():
    module = _module()
    rng = np.random.default_rng(7)
    n = 300
    labels = rng.integers(0, 2, n)
    validation, test_mean = {}, {}
    for index, candidate in enumerate(CANDIDATES):
        signal = 0.10 if "_coherent" in candidate else 0.20
        validation[candidate] = np.clip(
            0.5 + signal * labels + rng.normal(0, 0.3, n), 0, 1
        )
        test_mean[candidate] = np.clip(
            0.5 + signal * labels + rng.normal(0, 0.3, n), 0, 1
        )
    ensembles = module.build_ensembles(
        validation,
        test_mean,
        CANDIDATES,
        np.ones(n, dtype=bool),
        labels,
    )
    expected = {
        "mean_specific": 4,
        "mean_specific_combo": 8,
        "mean_all": 12,
        "mean_top5": 5,
    }
    for name, members in expected.items():
        assert ensembles[name]["members"] == members
        assert ensembles[name]["val"].shape == (n,)
        assert ensembles[name]["test"].shape == (n,)
        assert np.isfinite(ensembles[name]["val"]).all()
        assert np.isfinite(ensembles[name]["test"]).all()
