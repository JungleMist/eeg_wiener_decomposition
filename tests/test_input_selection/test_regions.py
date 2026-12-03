import numpy as np
import pytest

from eeg_bg.config.settings import load_config
from eeg_bg.input_selection.dataset import ROOT
from eeg_bg.input_selection.regions import (
    regional_channel_groups, regional_record_mapping, resolve_group_config,
)
from eeg_bg.input_selection.signals import window_filters


def test_regions_for_standard_and_extended_names():
    layout = ["Fp1", "Fp2", "F7", "F8", "T3", "T8", "T5", "P8", "Cz", "FC3",
              "CPz", "P3", "O1", "POz", "A1", "F3-C3"]
    cfg = load_config(ROOT / "configs/manifest_input_selection.yaml")
    cfg["channels"]["standard_19"] = layout
    channels = resolve_group_config(cfg)["channels"]
    assert channels["regional_groups"] == {
        "frontal": ["Fp1", "Fp2", "F7", "F8"],
        "left_temporal": ["F7", "T3", "T5"],
        "right_temporal": ["F8", "T8", "P8"],
        "central": ["Cz", "FC3"], "parietal": ["CPz", "P3"], "occipital": ["O1", "POz"],
    }
    assert channels["passthrough"] == ["A1", "F3-C3"]
    assert resolve_group_config(cfg)["selection"]["pairs"][4] == ["T3", "T8"]
    assert cfg["channels"]["channel_groups"] == "auto"
    assert regional_channel_groups(["Fp1", "O1"]) == {}
    with pytest.raises(ValueError, match="Duplicate electrode"):
        regional_channel_groups(["T7", "EEG t3-ref"])
    cfg["channels"]["standard_19"] = ["Fp1", "O1"]
    with pytest.raises(ValueError, match="No scalp region"):
        resolve_group_config(cfg)


def test_record_aliases_and_partial_groups():
    assert regional_record_mapping(["T3", "P7", "Cz"], ["EEG T7-REF", "T5", "Cz-Pz"], {}) == {
        "EEG T7-REF": "T3", "T5": "P7"}
    with pytest.raises(ValueError, match="Ambiguous"):
        regional_record_mapping(["T7"], ["EEG T7-LE", "EEG T7-REF"], {})
    cfg = resolve_group_config(load_config(ROOT / "configs/ds003478_classifier.yaml"))
    names = ["T3", "T5", "O1"]
    chunk = np.random.default_rng(42).normal(size=(3, 2500))
    active = window_filters(chunk, names, cfg)
    assert {item[0] for item in active} == {0, 1}
    manual = load_config(ROOT / "configs/ds003478_input_selection.yaml")
    assert resolve_group_config(manual) is manual
    assert window_filters(chunk, names, manual) == []
