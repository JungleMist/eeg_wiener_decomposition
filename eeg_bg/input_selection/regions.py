"""Deterministic scalp-region groups for referential 10–20 and common 10–10 EEG labels."""

from collections import defaultdict

# Four regions replicate the fixed ECMAD groups of the benchmark experiments:
# prefrontal, left/right temporal-central and occipitoparietal. Every pool is a
# superset of all electrodes that can belong to its region, so any 10-20, 10-10
# or 10-5 layout is resolved by intersecting the pools with that layout.
# Boundary electrodes stay in both neighbouring regions (F3/F4 in prefrontal and
# the lateral regions, P3/P4 in the lateral regions and occipitoparietal)
# because ECMAD fuses overlapping candidates with its group coherence scores.
# Midline electrodes follow their row: FZ joins prefrontal, CZ and FCZ join the
# left temporal-central region, PZ and CPZ join occipitoparietal.
_REGION_ELECTRODES = {
    "prefrontal": "FP1 FPZ FP2 FP9 FP10 AF9 AF7 AF5 AF3 AF1 AFZ AF2 AF4 AF6 AF8 AF10 "
                  "F9 F7 F5 F3 F1 FZ F2 F4 F6 F8 F10",
    "left_temporal_central": "F1 F3 F5 FC1 FC3 FC5 FCZ FT7 FT9 T7 T9 C1 C3 C5 CZ "
                             "TP7 TP9 CP1 CP3 CP5 P1 P3 P5 P7 P9",
    "right_temporal_central": "F2 F4 F6 FC2 FC4 FC6 FT8 FT10 T8 T10 C2 C4 C6 "
                              "TP8 TP10 CP2 CP4 CP6 P2 P4 P6 P8 P10",
    "occipitoparietal": "CP5 CP3 CP1 CPZ CP2 CP4 CP6 P5 P3 P1 PZ P2 P4 P6 "
                        "PO9 PO7 PO5 PO3 PO1 POZ PO2 PO4 PO6 PO8 PO10 O1 OZ O2 IZ I1 I2",
}
_TEMPORAL_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def electrode_key(label):
    """Normalize monopolar reference annotations, preserving bipolar derivations."""
    name = label.strip().upper().removeprefix("EEG ").strip()
    electrode, sep, ref = name.rpartition("-")
    if sep and ref.strip() in {"REF", "AR", "LE"}:
        name = electrode.strip()
    return _TEMPORAL_ALIASES.get(name, name)


def regional_channel_groups(layout):
    """Return usable named groups in layout order and retain original label spelling."""
    lookup = {}
    for name in layout:
        key = electrode_key(name)
        if key in lookup:
            raise ValueError(f"Duplicate electrode in layout: {lookup[key]} and {name}")
        lookup[key] = name

    groups = {}
    for region, labels in _REGION_ELECTRODES.items():
        allowed = set(labels.split())
        members = [name for key, name in lookup.items() if key in allowed]
        if len(members) >= 2:
            groups[region] = members
    return groups


def resolve_group_config(cfg):
    """Freeze regional groups before fingerprinting and model serialization."""
    channels = cfg["channels"]
    setting = channels.get("channel_groups", "auto")
    if isinstance(setting, list):
        return cfg
    if setting != "auto":
        raise ValueError("channels.channel_groups must be 'auto' or a list of groups")
    layout = channels["standard_19"]
    groups = regional_channel_groups(layout)
    if not groups:
        raise ValueError("No scalp region contains two recognized electrodes; check the layout or supply explicit channel_groups")
    grouped = {name for members in groups.values() for name in members}
    resolved = dict(channels, regional_groups=groups, channel_groups=list(groups.values()),
                    passthrough=[name for name in layout if name not in grouped])
    # Keep the configured pair order and size when a layout uses alternate spelling.
    names = {electrode_key(name): name for name in layout}
    pairs = [[names.get(electrode_key(name), name) for name in pair] for pair in cfg["selection"]["pairs"]]
    return dict(cfg, channels=resolved, selection=dict(cfg["selection"], pairs=pairs))


def regional_record_mapping(layout, raw_names, aliases):
    """Map recorded channels to frozen model labels, rejecting ambiguous fallbacks."""
    by_key = defaultdict(list)
    for source in raw_names:
        by_key[electrode_key(source)].append(source)
    mapping = {}
    for name in layout:
        exact = [source for source in by_key[electrode_key(name)] if source.upper() == name.upper()]
        matches = exact or by_key[electrode_key(name)]
        if not matches and name in aliases:
            matches = by_key[electrode_key(aliases[name])]
        if len(matches) > 1 or (matches and matches[0] in mapping):
            raise ValueError(f"Ambiguous recording channels for {name}: {matches}")
        if matches:
            mapping[matches[0]] = name
    return mapping
