"""Contracts of the ds004584 ECMAD classifier runner and its analysis."""
import importlib.util
import json
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "run_ds004584_ecmad_classifier.py"
ANALYSIS = ROOT / "scripts" / "analyze_ds004584_ecmad_classifier.py"
REPORT = ROOT / "scripts" / "build_ds004584_ecmad_report.py"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():
    return _load(RUNNER, "_ds004584_runner_under_test")


@pytest.fixture(scope="module")
def analysis():
    return _load(ANALYSIS, "_ds004584_analysis_under_test")


# ---------------------------------------------------------------------------
# Decomposition equals the library bit for bit
# ---------------------------------------------------------------------------
NAMES = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4"]
GROUPS = [["FP1", "FP2", "F3", "F4"], ["C3", "C4", "P3", "P4"]]


def _synthetic(rng, n_times):
    shared = rng.normal(size=(2, n_times))
    data = rng.normal(size=(len(NAMES), n_times)) * 2.0
    for index in range(len(NAMES)):
        data[index] += 4.0 * shared[0] + 2.0 * shared[1] * np.cos(np.arange(n_times) / 60 + index)
    return data


def test_decompose_multi_bit_identical(runner):
    from eeg_bg.decomposition.wiener import decompose_epoch as decompose_frequency
    from eeg_bg.decomposition.wiener_phasegated import decompose_epoch as decompose_phasegated

    rng = np.random.default_rng(3)
    epoch = _synthetic(rng, 2500)
    cfg = runner.wiener_config(GROUPS, phasegated=True)
    gates = {tag: phase for phase, tag in runner.PHASES}
    parts = runner.decompose_multi(epoch, NAMES, cfg, gates)
    assert set(parts) == set(gates)
    for phase, tag in runner.PHASES:
        gated = deepcopy(cfg)
        gated["wiener"]["phase_gate_threshold_rad"] = phase
        reference = decompose_phasegated(epoch, NAMES, gated)
        assert np.array_equal(parts[tag][0], reference.specific)
        assert np.array_equal(parts[tag][1], reference.coherent)
        np.testing.assert_allclose(parts[tag][0] + parts[tag][1], epoch, rtol=0, atol=1e-9)


def test_decompose_multi_bit_identical_for_the_mwf_group(runner):
    from eeg_bg.decomposition.wiener import decompose_epoch

    rng = np.random.default_rng(5)
    epoch = _synthetic(rng, 2500)
    cfg = runner.wiener_config([list(NAMES)], phasegated=False)
    specific = runner.decompose_multi(epoch, NAMES, cfg, {"mwf": None})["mwf"][0]
    assert np.array_equal(specific, decompose_epoch(epoch, NAMES, cfg).specific)


def test_wiener_continuous_multi_bit_identical(runner):
    import mne

    from eeg_bg.preprocessing.continuous import wiener_continuous_raw

    rng = np.random.default_rng(11)
    data_v = _synthetic(rng, 7000) / 1e6
    raw = mne.io.RawArray(data_v, mne.create_info(NAMES, runner.SFREQ, ch_types="eeg"),
                          verbose="ERROR")
    cfg = runner.wiener_config(GROUPS, phasegated=True)
    gates = {tag: phase for phase, tag in runner.PHASES}
    output = runner.wiener_continuous_multi(raw.get_data(), NAMES, cfg, gates)
    for phase, tag in runner.PHASES:
        gated = deepcopy(cfg)
        gated["wiener"]["phase_gate_threshold_rad"] = phase
        reference, _ = wiener_continuous_raw(raw, gated, "subject")
        assert np.array_equal(output[tag], reference.get_data())
        specific = output[tag]
        coherent = data_v - specific
        spectrum = np.abs(np.fft.rfft(coherent, axis=-1)).max(axis=0)
        frequencies = np.fft.rfftfreq(data_v.shape[1], 1 / runner.SFREQ)
        # No protected band: the former 5-20 Hz guard band carries coherent power.
        within = spectrum[(frequencies >= 5) & (frequencies <= 20)].max()
        assert within > 1e-3 * spectrum.max() > 0.0
        np.testing.assert_allclose(specific + coherent, data_v, rtol=0, atol=1e-18)


def test_decompose_multi_rejects_the_coherent_gate(runner):
    cfg = runner.wiener_config(GROUPS, phasegated=True)
    cfg["wiener"]["coherent_gate_enabled"] = True
    with pytest.raises(ValueError):
        runner.decompose_multi(np.zeros((8, 2500)), NAMES, cfg, {"pi": np.pi})


def test_wiener_config_admits_candidates_by_coherence_alone(runner):
    """ECMAD uses origin/ecmad settings (12s, nperseg_sec=3.0, |h|<=50); MWF stays uncapped."""
    ecmad_cfg = runner.wiener_config(GROUPS, phasegated=True)
    assert ecmad_cfg["preprocessing"]["epoch_length_sec"] == 12.0
    assert ecmad_cfg["wiener"]["protected_band_hz"] is None
    assert ecmad_cfg["wiener"]["filter_magnitude_threshold"] == 50.0
    assert ecmad_cfg["wiener"]["nperseg_sec"] == 3.0
    assert ecmad_cfg["wiener"]["nperseg"] == 375
    assert ecmad_cfg["wiener"]["coherent_gate_enabled"] is False
    assert ecmad_cfg["wiener"]["coherence_threshold"] == 0.15
    assert ecmad_cfg["wiener"]["overlap_policy"] == "coherence_weighted"

    mwf_cfg = runner.wiener_config([list(NAMES)], phasegated=False)
    assert mwf_cfg["preprocessing"]["epoch_length_sec"] == 20.0
    assert mwf_cfg["wiener"]["protected_band_hz"] is None
    assert mwf_cfg["wiener"]["filter_magnitude_threshold"] is None
    assert mwf_cfg["wiener"]["nperseg"] == 500
    assert mwf_cfg["wiener"]["coherent_gate_enabled"] is False
    assert mwf_cfg["wiener"]["coherence_threshold"] == 0.15
    assert mwf_cfg["wiener"]["overlap_policy"] == "coherence_weighted"


def test_decompose_multi_keeps_filters_above_the_former_cap(runner, monkeypatch):
    rng = np.random.default_rng(3)
    epoch = _synthetic(rng, 2500)
    solve = runner._wiener_filter
    gains = []

    def inflated(S, target_idx):
        h = solve(S, target_idx) * 1000.0
        gains.append(float(np.max(np.abs(h))))
        return h

    monkeypatch.setattr("eeg_bg.decomposition.multi_phase._wiener_filter", inflated)
    cfg = runner.wiener_config(GROUPS, phasegated=True)
    uncapped = deepcopy(cfg)
    uncapped["wiener"]["filter_magnitude_threshold"] = None
    _, coherent = runner.decompose_multi(epoch, NAMES, uncapped, {"pi": np.pi})["pi"]
    assert gains and min(gains) > 50.0
    assert np.count_nonzero(coherent.any(axis=1)) > 0

    _, coherent = runner.decompose_multi(epoch, NAMES, cfg, {"pi": np.pi})["pi"]
    assert not coherent.any()


# ---------------------------------------------------------------------------
# Layouts, lines and search space
# ---------------------------------------------------------------------------
def test_layouts_cover_every_channel(runner):
    for layout in runner.LAYOUTS:
        channels, groups, pairs = runner.resolve_layout(layout)
        assert set(channels) == {name for group in groups for name in group}
        assert all(len(group) >= 2 for group in groups)
        assert all(left in channels and right in channels for left, right in pairs)
        assert len(set(channels)) == len(channels)
    channels, groups, pairs = runner.resolve_layout("auto")
    assert len(channels) == 60 and len(groups) == 4 and len(pairs) == 26
    assert [len(group) for group in groups] == [16, 22, 21, 19]
    channels, groups, pairs = runner.resolve_layout("std18")
    assert len(channels) == 18 and len(groups) == 4 and len(pairs) == 8
    with pytest.raises(ValueError):
        runner.resolve_layout("unknown")


def test_search_space_is_specific_and_coherent_only(runner):
    assert set(runner.BRANCHES) == {"specific", "coherent"}
    assert len(runner.ECMAD_CANDIDATES) == 7 * 2
    assert not any("combo" in name or name.endswith("_raw") for name in runner.ECMAD_CANDIDATES)
    assert set(runner.FAMILIES) == {"power", "connectivity"}
    assert runner.METHODS == ("raw", "ica", "mwf", "xdawn", "ecmad")
    for candidate in runner.ECMAD_CANDIDATES:
        bank = runner.candidate_bank(candidate)
        branch, tag = bank.split("_")
        assert branch in runner.BRANCHES
        meta = runner.candidate_meta(candidate)
        assert meta["branch"] == branch and meta["phase_tag"] == tag
        assert meta["phase_rad"] == pytest.approx(
            next(phase for phase, name_tag in runner.PHASES if name_tag == tag))
    assert runner.candidate_bank("ica") == "ica" and runner.candidate_bank("mwf") == "mwf"


def test_lines_are_separate_matrices(runner):
    channels, _, pairs = runner.resolve_layout("auto")
    rng = np.random.default_rng(1)
    windows = rng.normal(size=(6, len(channels), runner.WINDOW_SAMPLES)) * 10
    lines = runner.line_features(windows, channels, pairs)
    assert set(lines) == {"power", "connectivity"}
    assert lines["power"].shape == (6, 60 * 5 * 2)
    assert lines["connectivity"].shape == (6, 26 * 5 * 2)
    assert lines["power"].dtype == np.float32 and lines["connectivity"].dtype == np.float32
    assert np.isfinite(lines["power"]).all()
    assert runner.feature_names("power", channels, pairs)[:2] == [
        "FP1_delta_relative", "FP1_delta_log10_uv2"]
    assert runner.feature_names("connectivity", channels, pairs)[0] == "coh_FP1_FP2_delta"
    # xDAWN components: every pair of components, no homotopic restriction.
    _, groups, _ = runner.resolve_layout("auto")
    names, pairs_x = runner.xdawn_names(groups), runner.xdawn_pairs(groups)
    assert len(names) == 8 and len(pairs_x) == 28
    component_lines = runner.line_features(rng.normal(size=(3, 8, 500)), names, pairs_x)
    assert component_lines["power"].shape == (3, 80)
    assert component_lines["connectivity"].shape == (3, 280)


def test_xdawn_filters_have_one_component_per_class(runner):
    channels, groups, _ = runner.resolve_layout("std18")
    rng = np.random.default_rng(2)
    epochs = rng.normal(size=(20, len(channels), 500))
    epochs[epochs.shape[0] // 2:] += rng.normal(size=(1, len(channels), 500)) * 3
    labels = np.r_[np.zeros(10, dtype=int), np.ones(10, dtype=int)]
    subjects = np.arange(20) % 10 + 10 * labels          # two windows per subject
    filters = runner.fit_xdawn(epochs, labels, channels, groups, subjects)
    assert [matrix.shape for matrix, _ in filters] == [(2, len(group)) for group in groups]
    components = runner.apply_xdawn(epochs, filters)
    assert components.shape == (20, 2 * len(groups), 500)
    assert all(np.allclose(np.linalg.norm(matrix, axis=1), 1.0) for matrix, _ in filters)
    # A subject's weight does not grow with the number of windows it supplies.
    doubled = np.tile(np.arange(20), 5)
    repeated = runner.fit_xdawn(epochs[doubled], labels[doubled], channels, groups,
                                subjects[doubled])
    for (matrix, _), (again, _) in zip(filters, repeated):
        np.testing.assert_allclose(matrix, again, atol=1e-9)
    # Nor does a 200-fold multiplication of the class-0 windows alone.
    heavy = np.r_[np.arange(20), np.tile(np.arange(10), 200)]
    skewed = runner.fit_xdawn(epochs[heavy], labels[heavy], channels, groups, subjects[heavy])
    for (matrix, _), (again, _) in zip(repeated, skewed):
        np.testing.assert_allclose(matrix, again, atol=1e-9)
    with pytest.raises(ValueError):
        runner.fit_xdawn(epochs, np.zeros(20, dtype=int), channels, groups, subjects)


def test_artifact_mask_and_window_selection(runner):
    data = np.zeros((3, runner.WINDOW_SAMPLES * 3))
    data[1, runner.WINDOW_SAMPLES + 10] = 150.0
    data[2, 2 * runner.WINDOW_SAMPLES + 10] = 200.0       # equal to the limit: kept
    data[0, 20] = -201.0                                  # first window rejected
    np.testing.assert_array_equal(runner.kept_windows(data),
                                  [runner.WINDOW_SAMPLES, 2 * runner.WINDOW_SAMPLES])
    windows = runner.select_windows(data, runner.kept_windows(data))
    assert windows.shape == (2, 3, runner.WINDOW_SAMPLES) and windows.dtype == np.float32


def test_ica_fits_the_data_rank_and_removes_the_frontal_source(runner):
    """Average-referenced data have rank n-1; the baseline fits that many components."""
    channels, _, _ = runner.resolve_layout("std18")
    rng = np.random.default_rng(3)
    n_times = 6000
    frontal = np.array([1.0, 1.0, 0.4, 0.4] + [0.0] * (len(channels) - 4))
    blink = np.sign(np.sin(2 * np.pi * 2.0 * np.arange(n_times) / runner.SFREQ))
    data = rng.normal(size=(len(channels), len(channels) - 1)) @ rng.laplace(size=(len(channels) - 1, n_times))
    data += 40.0 * frontal[:, None] * blink[None]
    data -= data.mean(axis=0, keepdims=True)                    # average reference
    assert np.linalg.matrix_rank(data) == len(channels) - 1
    windows = data.reshape(len(channels), -1, runner.WINDOW_SAMPLES).transpose(1, 0, 2)

    clean, removed, iterations, converged = runner.ica_clean(windows, list(channels))

    assert clean.shape == windows.shape
    assert removed == 1
    assert iterations <= runner.ICA_MAX_ITER and converged == (iterations < runner.ICA_MAX_ITER)
    removed_power = float(np.sum((windows - clean) ** 2))
    assert 0.0 < removed_power < float(np.sum(windows ** 2))
    frontal = [channels.index("FP1"), channels.index("FP2")]
    assert clean[:, frontal].var() < 0.1 * windows[:, frontal].var()


def test_prepare_record_rebuilds_a_cache_from_earlier_settings(runner, tmp_path,
                                                               monkeypatch):
    """Caches written while the protected band existed are recomputed, not reused."""
    channels, _, _ = runner.resolve_layout("std18")
    rng = np.random.default_rng(5)
    signal = rng.normal(size=(len(channels), int(24 * runner.SFREQ))) * 20e-6
    monkeypatch.setattr(runner, "read_recording", lambda path, layout_channels: signal)
    record = {"participant_id": "sub-999", "raw_path": "unused", "raw_mtime_ns": 1,
              "raw_size": 2, "sidecar_size": 3}
    output = tmp_path / "out"

    first = runner.prepare_record((record, "std18", output, False))
    assert first["status"] == "done" and first["n_windows"] == 6
    with np.load(runner.cache_path(output, "sub-999")) as cache:
        fresh = {key: cache[key] for key in cache.files}
    assert str(fresh["cache_key"]) == runner.cache_version("std18")
    assert "ds004584-ecmad-branch-v1-" in runner.cache_version("std18")

    # Age the cache: the v3 key of the release that still had the protected
    # band and the magnitude cap, plus Wiener banks from those settings.
    stale = dict(fresh, **{"mwf/power": np.zeros_like(fresh["mwf/power"]),
                           "removed_frac_mwf": np.float64(99.0)})
    stale["cache_key"] = np.array("ds004584-ecmad-classifier-v3-std18")
    runner.save_npz(runner.cache_path(output, "sub-999"), **stale)

    rebuilt = runner.prepare_record((record, "std18", output, False))
    assert rebuilt["status"] == "done" and rebuilt["removed_frac_mwf"] < 1.0
    with np.load(runner.cache_path(output, "sub-999")) as cache:
        assert str(cache["cache_key"]) == runner.cache_version("std18")
        for key, value in fresh.items():
            np.testing.assert_array_equal(cache[key], value)
    assert runner.prepare_record((record, "std18", output, False))["status"] == "cached"
    assert not hasattr(runner, "upgradable_cache_version")


def test_splits_are_subject_level_and_stratified(runner):
    rng = np.random.default_rng(0)
    subjects = pd.DataFrame({
        "participant_id": [f"sub-{index:03d}" for index in range(50)],
        "label": np.r_[np.zeros(20, dtype=int), np.ones(30, dtype=int)]})
    records = pd.concat([subjects, subjects.assign(recording=1)], ignore_index=True)
    records["recording_id"] = [f"rec-{index}" for index in range(len(records))]
    folds, splits = runner.make_splits(records)
    assert len(folds) == 5
    test_ids = set(folds[0]["test"])
    for fold in folds:
        assert set(fold["test"]) == test_ids
        train, validation = set(fold["train"]), set(fold["validation"])
        assert not train & validation and not (train | validation) & test_ids
        assert train | validation == set(subjects.participant_id) - test_ids
    validated = [participant for fold in folds for participant in fold["validation"]]
    assert sorted(validated) == sorted(set(subjects.participant_id) - test_ids)
    labels = subjects.set_index("participant_id").label
    test_labels = labels.loc[sorted(test_ids)]
    assert test_labels.sum() == 6 and len(test_ids) == 10      # 20% stratified
    again, _ = runner.make_splits(records)
    assert again == folds                                    # deterministic


def test_xgboost_parameters_are_untuned_defaults(runner):
    params = runner.xgboost_params(4)
    assert params["n_estimators"] == 300 and params["max_depth"] == 3
    assert params["learning_rate"] == 0.05 and params["n_jobs"] == 4
    assert runner.xgboost_params(4, smoke=True)["n_estimators"] == 50
    library = runner.library_xgboost_params(2)
    assert library["n_estimators"] == 100 and library["max_depth"] == 6
    assert library["learning_rate"] == 0.3 and library["n_jobs"] == 2




# ---------------------------------------------------------------------------
# Analysis contracts (synthetic predictions, no real data)
# ---------------------------------------------------------------------------
def _predictions(rng, n_dev, n_test, folds=5):
    rows = []
    development = np.array_split(np.arange(n_dev), folds)
    for family in ("power", "connectivity"):
        candidates = ["raw", "ica", "mwf", "xdawn"] + [
            f"ecmad_{tag}_{branch}" for _, tag in
            ((0.02, "0.02"), (0.05, "0.05"), (0.1, "0.1"), (0.3, "0.3"), (0.5, "0.5"),
             (1.0, "1.0"), (np.pi, "pi")) for branch in ("specific", "coherent")]
        for index, candidate in enumerate(candidates):
            for fold, members in enumerate(development, start=1):
                for subject in members:
                    label = int(subject % 3 == 0)
                    rows.append(dict(family=family, candidate=candidate, fold=fold,
                                     participant_id=f"dev-{subject}", label=label,
                                     pred_proba=np.clip(0.5 + (0.06 if index else 0.02)
                                                        * (label - 0.5) * 2 + rng.normal(0, .3), 0, 1)))
            for fold in range(1, folds + 1):
                for subject in range(n_test):
                    label = int(subject % 3 == 0)
                    rows.append(dict(family=family, candidate=candidate, fold=fold,
                                     participant_id=f"test-{subject}", label=label,
                                     pred_proba=np.clip(0.5 + (0.04 if index else 0.03)
                                                        * (label - 0.5) * 2 + rng.normal(0, .3), 0, 1)))
    candidates = pd.DataFrame([
        dict(family=family, candidate=f"ecmad_{tag}_{branch}", phase_tag=tag,
             phase_rad=phase, branch=branch, n_features=10, oof_auroc=0.5,
             test_ensemble_auroc=0.5, selected=(tag == "1.0" and branch == "specific"))
        for family in ("power", "connectivity")
        for phase, tag in ((0.02, "0.02"), (0.05, "0.05"), (0.1, "0.1"), (0.3, "0.3"),
                           (0.5, "0.5"), (1.0, "1.0"), (np.pi, "pi"))
        for branch in ("specific", "coherent")])
    return pd.DataFrame(rows), candidates


def test_analysis_reports_each_line_separately(analysis):
    rng = np.random.default_rng(4)
    frame, candidates = _predictions(rng, n_dev=60, n_test=20)
    validation = frame[frame.participant_id.str.startswith("dev")]
    testing = frame[frame.participant_id.str.startswith("test")]
    results = {family: analysis.analyse_family(family, validation, testing, candidates)
               for family in analysis.FAMILIES}
    table = analysis.long_metrics(
        results, {family: {method: 10 for method in analysis.METHODS}
                  for family in analysis.FAMILIES})
    assert list(table.line.unique()) == ["power", "connectivity"]
    assert table.groupby("line").method.apply(list).apply(tuple).apply(
        lambda names: names == analysis.METHODS).all()
    for family, result in results.items():
        assert result["selected"] == "ecmad_1.0_specific"
        assert list(result["test"].method) == list(analysis.METHODS)
        assert len(result["labels"]) == 20
        assert set(result["contrasts"].method) == set(analysis.BASELINES)
        assert set(result["contrasts"].metric) == set(analysis.BOOT_METRICS)
        assert result["fold_auc"].shape == (5, len(analysis.METHODS))
        assert len(result["stability"]) == 5
        assert np.isfinite(result["nested_auroc"])
        assert 0 <= result["nested_metrics"]["auroc"] <= 1
        assert result["confidence"].shape[0] == len(analysis.METHODS) * len(analysis.BOOT_METRICS)
        # The bootstrap interval always brackets the point estimate here.
        bounds = result["confidence"]
        for method in analysis.METHODS:
            row = bounds[bounds.method.eq(method) & bounds.metric.eq("auroc")].iloc[0]
            point = result["test"].set_index("method").loc[method, "auroc"]
            assert row.ci95_low <= point + 1e-9 and row.ci95_high >= point - 1e-9
    assert {"dev_oof_auroc", "nested_oof_auroc", "test_auroc", "test_auroc_ci95_low",
            "test_auroc_ci95_high", "test_auprc", "test_balanced_accuracy",
            "test_sensitivity", "test_specificity"} <= set(table.columns)
    assert len(table) == len(analysis.FAMILIES) * len(analysis.METHODS)


def test_supplementary_fusion_freezes_oof_weights_and_thresholds(analysis, monkeypatch):
    monkeypatch.setattr(analysis, "N_BOOT", 50)
    results = {}
    for family, strong in (("power", True), ("connectivity", False)):
        results[family] = dict(
            dev_ids=list(range(10)), dev_labels=np.tile([0, 1], 5),
            test_ids=[10, 11, 12, 13], labels=np.array([0, 1, 0, 1]),
            dev_probabilities={m: np.tile([.2, .8] if strong == (m == 'ecmad') else [.5, .5], 5)
                               for m in analysis.METHODS},
            probabilities={m: np.tile([.8, .2] if strong else [.2, .8], 2) for m in analysis.METHODS},
        )
    metrics, pred = analysis.analyse_fusion(results)
    assert metrics.set_index("method").loc["ecmad", "power"] == 1
    assert metrics.set_index("method").loc["raw", "connectivity"] == 1
    np.testing.assert_array_equal(pred.ecmad, results["power"]["probabilities"]["ecmad"])
    for line in results.values():
        line["labels"] = 1 - line["labels"]
    changed, _ = analysis.analyse_fusion(results)
    assert metrics[["power", "connectivity", "threshold"]].equals(
        changed[["power", "connectivity", "threshold"]])
    results["power"]["dev_ids"].reverse()
    with pytest.raises(ValueError, match="dev_ids"):
        analysis.analyse_fusion(results)


def test_equal_fusion_strategy_uses_fixed_weights(analysis, monkeypatch):
    monkeypatch.setattr(analysis, "N_BOOT", 50)
    results = {
        family: dict(
            dev_ids=list(range(10)), dev_labels=np.tile([0, 1], 5),
            test_ids=[10, 11, 12, 13], labels=np.array([0, 1, 0, 1]),
            dev_probabilities={m: np.tile([.2, .8], 5) for m in analysis.METHODS},
            probabilities={m: np.tile([.7, .3] if family == "power" else [.3, .7], 2)
                           for m in analysis.METHODS},
        )
        for family in analysis.FAMILIES
    }
    metrics, pred = analysis.analyse_fusion(results, strategy="equal")
    assert (metrics.power == 0.5).all() and (metrics.connectivity == 0.5).all()
    expected = 0.5 * (results["power"]["probabilities"]["ecmad"]
                      + results["connectivity"]["probabilities"]["ecmad"])
    np.testing.assert_allclose(pred.ecmad.to_numpy(), expected)
    with pytest.raises(ValueError, match="fusion strategy"):
        analysis.analyse_fusion(results, strategy="unknown")


def test_fusion_strategy_resolves_from_run_config(tmp_path):
    from eeg_bg.classifier_protocol import resolve_fusion_config

    assert resolve_fusion_config(tmp_path)["strategy"] == "gated_power_law"
    (tmp_path / "run_config.json").write_text(json.dumps(
        {"fusion": {"strategy": "equal", "tau": 0.2, "gamma": 3.0}}))
    assert resolve_fusion_config(tmp_path) == {
        "strategy": "equal", "tau": 0.2, "gamma": 3.0}
    assert resolve_fusion_config(tmp_path, "gated_power_law")["strategy"] == "gated_power_law"
    with pytest.raises(ValueError, match="fusion strategy"):
        resolve_fusion_config(tmp_path, "unknown")


def test_analysis_rejects_a_wrong_search_space(analysis):
    rng = np.random.default_rng(6)
    frame, candidates = _predictions(rng, n_dev=30, n_test=10)
    frame = frame[~frame.candidate.eq("ecmad_0.02_coherent")]
    with pytest.raises(ValueError):
        analysis.analyse_family("power", frame, frame, candidates)


def test_report_tables_do_not_fuse_the_lines(analysis):
    report = _load(REPORT, "_ds004584_report_under_test")
    rng = np.random.default_rng(8)
    frame, candidates = _predictions(rng, n_dev=30, n_test=10)
    validation = frame[frame.participant_id.str.startswith("dev")]
    testing = frame[frame.participant_id.str.startswith("test")]
    results = {family: analysis.analyse_family(
        family, validation, testing, candidates) for family in analysis.FAMILIES}
    table = analysis.long_metrics(
        results, {family: {method: 10 for method in analysis.METHODS}
                  for family in analysis.FAMILIES})
    wide = report.wide_summary(table)
    for method in ("Raw", "常规 ICA", "常规 MWF", "xDAWN", "ECMAD"):
        assert method in wide
    assert wide.count("power") == wide.count("connectivity")
    assert "power 线：开发集 OOF AUROC" in wide and "connectivity 线：测试 AUROC" in wide
    assert "平均" not in wide and "融合" not in wide
    for family, result in results.items():
        text = report.method_table(result, {method: 10 for method in analysis.METHODS})
        assert text.count("\n") == len(analysis.METHODS) + 1  # header, rule and method rows
        assert "combo" not in text
        contrast = report.contrast_table(result)
        assert all(name in contrast for name in ("ΔAUROC", "Holm p", "DeLong", "McNemar"))
        assert report.candidate_label("ecmad_pi_coherent") == "π rad / coherent"


def test_report_describes_the_gates_of_the_run():
    """The report is driven by the recorded run: current and earlier settings."""
    report = _load(REPORT, "_ds004584_report_gates_under_test")
    current = {"wiener_ecmad": {"protected_band_hz": None,
                                "filter_magnitude_threshold": None}}
    earlier = {"wiener_ecmad": {"protected_band_hz": [5.0, 20.0],
                                "filter_magnitude_threshold": 50.0}}
    assert report.protected_band_text(None) == "无"
    assert report.protected_band_text([5.0, 20.0]) == "5–20 Hz"
    assert report.filter_magnitude_text(None) == "无"
    assert report.filter_magnitude_text(50.0) == "50"
    assert report.guards_text(current) == "只有相位门"
    assert report.guards_text(earlier) == "相位门、保护带（5–20 Hz）与相干/幅值门限"
