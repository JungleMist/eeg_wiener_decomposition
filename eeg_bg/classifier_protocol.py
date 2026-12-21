"""Shared protocol for the dataset ECMAD classifier comparison.

Every classifier in this module uses the MDD (ds003478) channel-group scheme:
the 19-channel 10-20 layout is partitioned into four regional groups and only
channels that appear in at least one group enter any model, ECMAD or baseline.
Datasets that do not record every channel use the same groups with the missing
channels removed (``adapt_mdd_layout``); channels outside the scheme are
dropped from the signal before epoching.

The ECMAD search is restricted to the ``specific`` and ``coherent`` branches of
the phase-gated channel-group Wiener decomposition.  ``raw`` and ``combo`` are
not candidates.  The XGBoost baselines are Raw, conventional ICA, conventional
MWF and xDAWN, all fitted on exactly the same channels.

Two independent feature lines are used everywhere:  ``power`` (per-channel
relative and log band power) and ``connectivity`` (homophic coherence and
PLV).  Each line selects its own ECMAD phase/branch candidate on development
out-of-fold predictions; line probabilities are then fused with a configured
strategy: fixed ``equal`` weights or ``gated_power_law`` weights frozen on
development predictions.

xDAWN uses exactly the same channel groups as ECMAD: one supervised spatial
filter pair (one component per class) is fitted per group on training windows
only, and both lines are extracted from the component signals
(``xdawn_names``/``xdawn_pairs``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from eeg_bg.features.band_power import BANDS
from eeg_bg.features.connectivity import build_connectivity_names
from eeg_bg.input_selection.fusion import fuse_predictions
from eeg_bg.input_selection.model import threshold
from eeg_bg.input_selection.signals import extract_features
from eeg_bg.input_selection.statistics import development_fusion_weights

# ---------------------------------------------------------------------------
# Frozen MDD channel-group scheme
# ---------------------------------------------------------------------------
MDD_CHANNELS = (
    "FP1", "FP2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4",
    "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2",
)
MDD_GROUPS = (
    ("FP1", "FP2", "F7", "F3", "Fz", "F4", "F8"),
    ("F3", "T3", "C3", "Cz", "T5", "P3"),
    ("F4", "T4", "C4", "T6", "P4"),
    ("P3", "P4", "Pz", "O1", "O2"),
)
MDD_PAIRS = (
    ("FP1", "FP2"), ("F3", "F4"), ("F7", "F8"), ("C3", "C4"),
    ("T3", "T4"), ("T5", "T6"), ("P3", "P4"), ("O1", "O2"),
)
# 10-10 names accepted in datasets that use the newer terminology.
CHANNEL_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}

PHASES = ((0.02, "0.02"), (0.05, "0.05"), (0.1, "0.1"), (0.3, "0.3"),
          (0.5, "0.5"), (1.0, "1.0"), (float(np.pi), "pi"))
BRANCHES = ("specific", "coherent")
FAMILIES = ("power", "connectivity")
BASELINES = ("raw", "ica", "mwf", "xdawn")
METHODS = (*BASELINES, "ecmad")
ECMAD_CANDIDATES = tuple(
    f"ecmad_{tag}_{branch}" for _, tag in PHASES for branch in BRANCHES)

TAU = 0.1
GAMMA = 2.0
N_BOOT = 2000
SEED = 42
FUSION_STRATEGIES = ("gated_power_law", "equal")


def resolve_fusion_config(output: Path, strategy: str | None = None) -> dict:
    """Fusion settings for an experiment: CLI override, frozen config, default.

    ``equal`` fuses the power and connectivity probabilities with fixed
    0.5:0.5 weights; ``gated_power_law`` derives development-frozen weights
    from the paired bootstrap AUROC difference.
    """
    path = Path(output) / "run_config.json"
    frozen = json.loads(path.read_text()).get("fusion") if path.is_file() else {}
    frozen = frozen or {}
    chosen = strategy or frozen.get("strategy") or "gated_power_law"
    if chosen not in FUSION_STRATEGIES:
        raise ValueError(f"Unsupported fusion strategy: {chosen}")
    return {
        "strategy": chosen,
        "tau": float(frozen.get("tau", TAU)),
        "gamma": float(frozen.get("gamma", GAMMA)),
    }

# xDAWN baseline (same channel groups as ECMAD).
XDAWN_COMPONENTS_PER_CLASS = 1
XDAWN_REG = 1e-6


def adapt_mdd_layout(present) -> tuple[list[str], list[list[str]], list[tuple[str, str]]]:
    """Restrict the MDD scheme to the channels a dataset actually records.

    ``present`` holds canonical MDD names (map dataset aliases to the MDD names
    first, e.g. P7 -> T5).  The returned channel list preserves the MDD order,
    groups keep only recorded channels and groups with fewer than two channels
    are dropped.  Every returned channel is covered by a group.
    """
    present = {str(name) for name in present}
    groups = [[name for name in group if name in present] for group in MDD_GROUPS]
    groups = [group for group in groups if len(group) >= 2]
    covered = {name for group in groups for name in group}
    channels = [name for name in MDD_CHANNELS if name in covered]
    pairs = [pair for pair in MDD_PAIRS
             if pair[0] in channels and pair[1] in channels]
    if len(channels) < 2 or not pairs:
        raise ValueError(f"Too few MDD channels present: {sorted(present)}")
    if set(channels) != covered:
        raise ValueError("MDD layout must cover exactly the retained channels")
    return channels, groups, pairs


def canonical_name(name: str) -> str:
    """Map a dataset channel name (10-10 or case variant) to the MDD name."""
    upper = str(name).strip().upper()
    for mdd, alias in CHANNEL_ALIASES.items():
        if upper == alias:
            return mdd
    for mdd in MDD_CHANNELS:
        if upper == mdd.upper():
            return mdd
    return upper


def candidate_parts(candidate: str) -> tuple[float, str, str]:
    """Return (phase_rad, phase_tag, branch) for an ECMAD candidate."""
    prefix, tag, branch = candidate.split("_", 2)
    if prefix != "ecmad" or branch not in BRANCHES:
        raise ValueError(f"Not an ECMAD candidate: {candidate}")
    phase = next(value for value, name in PHASES if name == tag)
    return float(phase), tag, branch


def candidate_bank(candidate: str) -> str:
    """Name of the cached signal bank that feeds a candidate."""
    if candidate in ("raw", "ica", "mwf"):
        return candidate
    if candidate == "xdawn":
        raise ValueError("xDAWN filters are fitted per fold and have no bank")
    _, tag, branch = candidate_parts(candidate)
    return f"{branch}_{tag}"


def feature_names(family: str, channels, pairs) -> list[str]:
    channels, pairs = list(channels), [tuple(pair) for pair in pairs]
    if family == "power":
        return [f"{channel}_{band}_{kind}" for channel in channels
                for band in BANDS for kind in ("relative", "log10_uv2")]
    if family == "connectivity":
        return build_connectivity_names(pairs)
    raise ValueError(f"Unknown feature family: {family}")


def feature_config(channels, pairs, nperseg: int, sfreq: float) -> dict:
    return {
        "preprocessing": {"target_sfreq": float(sfreq)},
        "channels": {"standard_19": list(channels)},
        "selection": {"pairs": [list(pair) for pair in pairs],
                      "feature_nperseg": int(nperseg)},
    }


def line_features(epochs_uv: np.ndarray, channels, pairs, sfreq: float,
                  power_nperseg: int, connectivity_nperseg: int) -> dict:
    """Return the ``power`` and ``connectivity`` matrices of one epoch batch.

    ``epochs_uv`` is ``(n_epochs, n_channels, n_times)`` in microvolts and its
    channel axis follows ``channels``.
    """
    channels = list(channels)
    pairs = [tuple(pair) for pair in pairs]
    output = {}
    for family, nperseg in (("power", power_nperseg),
                            ("connectivity", connectivity_nperseg)):
        nperseg = min(int(nperseg), epochs_uv.shape[-1])
        cfg = feature_config(channels, pairs, nperseg, sfreq)
        output[family] = np.nan_to_num(
            np.asarray(
                extract_features(np.asarray(epochs_uv, dtype=np.float64),
                                 channels, cfg, (family,))[family],
                dtype=np.float32),
            nan=0.0, posinf=0.0, neginf=0.0)
    return output


# ---------------------------------------------------------------------------
# xDAWN baseline (per ECMAD channel group)
# ---------------------------------------------------------------------------
def xdawn_names(groups) -> list[str]:
    """One name per xDAWN component, in group order (one component per class)."""
    return [f"G{group + 1}c{component + 1}" for group in range(len(groups))
            for component in range(2 * XDAWN_COMPONENTS_PER_CLASS)]


def xdawn_pairs(groups) -> list[tuple[str, str]]:
    """Every component pair, matching the previous ECMAD classifier baseline."""
    names = xdawn_names(groups)
    return [(names[left], names[right])
            for left in range(len(names)) for right in range(left + 1, len(names))]


def _xdawn_shrink(covariance: np.ndarray,
                  reg: float = XDAWN_REG) -> np.ndarray:
    """Regularised covariance with the same shrinkage convention as MNE."""
    n_channels = covariance.shape[0]
    mu = np.trace(covariance) / n_channels
    return (1.0 - reg) * covariance + reg * mu * np.eye(n_channels)


def _xdawn_cov(data: np.ndarray, reg: float = XDAWN_REG) -> np.ndarray:
    covariance = data @ data.T / max(data.shape[1], 1)
    return _xdawn_shrink(covariance, reg)


def fit_xdawn(epochs: np.ndarray, labels: np.ndarray, channels, groups,
              subjects=None) -> list[tuple[np.ndarray, list[int]]]:
    """Fit one xDAWN spatial-filter pair per ECMAD channel group.

    The generalised eigendecomposition follows MNE's Xdawn algorithm: the
    signal covariance comes from the training windows and the prototype
    covariance from each class-average window.  Each group yields one
    component per class.  When ``subjects`` is given, every subject has the
    same weight in the signal covariance and in the class prototype, however
    many windows it contributes (the ds004584 strategy); otherwise the pooled
    training windows are used directly (the TUEP/TUAB/Flankers strategy).
    """
    from scipy.linalg import eigh

    epochs = np.asarray(epochs, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    channels = list(channels)
    groups = [list(group) for group in groups]
    n_channels, n_times = epochs.shape[1], epochs.shape[2]
    prototypes = np.zeros((2, n_channels, n_times))
    counts = np.array([(labels == target).sum() for target in (0, 1)])
    if counts.min() <= 0:
        raise ValueError("xDAWN needs training windows from both classes")
    if subjects is None:
        signal_cov = _xdawn_cov(
            epochs.transpose(1, 0, 2).reshape(n_channels, -1))
        for target in (0, 1):
            prototypes[target] = epochs[labels == target].mean(axis=0)
        class_counts = counts
    else:
        names, member = np.unique(np.asarray(subjects), return_inverse=True)
        if len(names) < 2:
            raise ValueError("xDAWN needs at least two training subjects")
        signal_cov = np.zeros((n_channels, n_channels))
        subject_labels = np.array(
            [labels[member == index][0] for index in range(len(names))])
        for index in range(len(names)):
            part = epochs[member == index]
            flat = part.transpose(1, 0, 2).reshape(n_channels, -1)
            signal_cov += flat @ flat.T / flat.shape[1]
            prototypes[subject_labels[index]] += part.mean(axis=0)
        signal_cov = signal_cov / len(names)
        class_counts = np.array(
            [(subject_labels == target).sum() for target in (0, 1)])
        if class_counts.min() <= 0:
            raise ValueError("xDAWN needs both classes among the subjects")
        prototypes /= class_counts[:, None, None]
    signal_cov = _xdawn_shrink(signal_cov)
    filters = []
    for group in groups:
        indices = [channels.index(name) for name in group]
        n_components = min(XDAWN_COMPONENTS_PER_CLASS, len(indices) - 1)
        group_signal_cov = signal_cov[np.ix_(indices, indices)]
        matrices = []
        for target in (0, 1):
            prototype_cov = _xdawn_cov(prototypes[target][indices])
            try:
                eigenvalues, eigenvectors = eigh(prototype_cov,
                                                 group_signal_cov)
            except np.linalg.LinAlgError:
                # Deterministic SVD fallback for singular group data.
                class_epochs = epochs[labels == target][:, indices, :]
                left, _, _ = np.linalg.svd(
                    class_epochs.transpose(1, 0, 2).reshape(len(indices), -1),
                    full_matrices=False)
                matrices.append(left[:, :n_components].T)
                continue
            order = np.argsort(eigenvalues)[::-1]
            eigenvectors = eigenvectors[:, order]
            eigenvectors /= np.maximum(
                np.linalg.norm(eigenvectors, axis=0, keepdims=True), 1e-12)
            matrices.append(eigenvectors[:, :n_components].T)
        filters.append((np.vstack(matrices).astype(np.float64), indices))
    return filters


def apply_xdawn(epochs: np.ndarray,
                filters: list[tuple[np.ndarray, list[int]]]) -> np.ndarray:
    """Project windows onto the fitted xDAWN components."""
    parts = [np.einsum("fc,nct->nft", matrix,
                       np.asarray(epochs[:, indices, :], dtype=np.float64))
             for matrix, indices in filters]
    return np.concatenate(parts, axis=1)


# ---------------------------------------------------------------------------
# Candidate selection and participant-level aggregation
# ---------------------------------------------------------------------------
def participant_oof(frame: pd.DataFrame, participant: str = "participant_id",
                    candidate: str = "candidate") -> pd.DataFrame:
    """One row per participant and candidate: first label, mean probability."""
    keys = [key for key in ("family", candidate, participant)
            if key in frame]
    return frame.groupby(keys, as_index=False).agg(
        label=("label", "first"), pred_proba=("pred_proba", "mean"))


def select_candidates(validation: pd.DataFrame, candidates, families=FAMILIES,
                      participant: str = "participant_id") -> pd.DataFrame:
    """Select one ECMAD candidate per line by pooled OOF participant AUROC.

    ``validation`` must have one row per participant, fold and candidate.  The
    first configured candidate within ``1e-6`` of the best pooled AUROC wins,
    matching the packaged ECMAD classifier's tie rule.
    """
    candidates = list(candidates)
    oof = participant_oof(validation)
    rows = []
    for family in families:
        part = oof[oof.family.eq(family)] if "family" in oof else oof
        scores = {}
        family_rows = []
        for candidate in candidates:
            group = part[part.candidate.eq(candidate)]
            if group.empty:
                raise ValueError(f"No validation rows for {family}/{candidate}")
            scores[candidate] = float(roc_auc_score(group.label, group.pred_proba))
            family_rows.append({"family": family, "candidate": candidate,
                                "oof_auroc": scores[candidate]})
        best = max(scores.values())
        selected = next(name for name in candidates
                        if best - scores[name] <= 1e-6)
        for row in family_rows:
            row["selected"] = row["candidate"] == selected
        rows.extend(family_rows)
    return pd.DataFrame(rows)


def participant_probabilities(frame: pd.DataFrame, candidate: str,
                              participant: str = "participant_id",
                              fold: str | None = "fold") -> pd.DataFrame:
    """Participant mean probability across the rows of one candidate."""
    part = frame[frame.candidate.eq(candidate)]
    if part.empty:
        raise ValueError(f"No predictions for candidate {candidate}")
    aggregation = {"label": ("label", "first"),
                   "pred_proba": ("pred_proba", "mean")}
    if fold is not None and fold in part:
        aggregation[fold] = (fold, "first")
    return part.groupby(participant, as_index=False).agg(**aggregation)


def fusion_tables(validation: pd.DataFrame, testing: pd.DataFrame,
                  selection: pd.DataFrame, n_boot: int = N_BOOT,
                  seed: int = SEED, tau: float = TAU,
                  gamma: float = GAMMA,
                  strategy: str = "gated_power_law",
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-method line fusion with development-frozen weights and threshold.

    ``validation`` holds participant-level out-of-fold predictions and
    ``testing`` participant-level predictions averaged over the five fold
    models.  Both are in long format with ``family`` and ``candidate``.
    """
    selected = {row.family: row.candidate
                for row in selection[selection.selected].itertuples()}
    families = list(FAMILIES)
    dev_frames, test_frames = {}, {}
    for family in families:
        candidate = selected[family]
        dev_frames[family] = participant_probabilities(
            validation[validation.family.eq(family)], candidate,
            fold=None).set_index("participant_id").sort_index()
        test_frames[family] = participant_probabilities(
            testing[testing.family.eq(family)], candidate,
            fold=None).set_index("participant_id").sort_index()
    ids = dev_frames[families[0]].index
    labels = dev_frames[families[0]].label.to_numpy(dtype=int)
    for family in families[1:]:
        if not dev_frames[family].index.equals(ids):
            raise ValueError("Development participants differ between lines")
    for family in families:
        if not test_frames[family].index.equals(test_frames[families[0]].index):
            raise ValueError("Test participants differ between lines")
    test_ids = test_frames[families[0]].index
    test_labels = test_frames[families[0]].label.to_numpy(dtype=int)

    rows, predictions = [], pd.DataFrame(
        {"participant_id": test_ids, "label": test_labels})
    for method in METHODS:
        dev = []
        for family in families:
            candidate = selected[family] if method == "ecmad" else method
            part = participant_probabilities(
                validation[validation.family.eq(family)], candidate,
                fold=None).set_index("participant_id").sort_index()
            if not part.index.equals(ids):
                raise ValueError("Development participants differ between methods")
            dev.append(part.pred_proba.to_numpy(dtype=float))
        dev_weights = development_fusion_weights(
            strategy, labels, *dev, np.arange(len(labels)), strata=labels,
            tau=tau, gamma=gamma, n_boot=n_boot, seed=seed)
        cut = threshold(labels, fuse_predictions(*dev, dev_weights))
        test = []
        for family in families:
            candidate = selected[family] if method == "ecmad" else method
            part = participant_probabilities(
                testing[testing.family.eq(family)], candidate,
                fold=None).set_index("participant_id").sort_index()
            if not part.index.equals(test_ids):
                raise ValueError("Test participants differ between methods")
            test.append(part.pred_proba.to_numpy(dtype=float))
        fused = fuse_predictions(*test, dev_weights)
        predictions[method] = fused
        rows.append({
            "method": method, **dev_weights.as_dict(),
            "equal_test_auroc": float(roc_auc_score(
                test_labels, np.mean(np.stack(test), axis=0))),
            "fused_test_auroc": float(roc_auc_score(test_labels, fused)),
            "threshold": float(cut),
        })
    return pd.DataFrame(rows), predictions


def trial_fusion_tables(validation: pd.DataFrame, testing: pd.DataFrame,
                        selection: pd.DataFrame, groups=None,
                        n_boot: int = N_BOOT, seed: int = SEED,
                        tau: float = TAU,
                        gamma: float = GAMMA,
                        strategy: str = "gated_power_law",
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trial-level fusion for ERP datasets with subject-cluster bootstrap.

    Weights are frozen on development out-of-fold trials.  ``equal`` uses fixed
    0.5:0.5 weights; ``gated_power_law`` uses a class-stratified
    subject-cluster bootstrap of the AUROC difference.  The fused threshold
    maximises development balanced accuracy.  ``groups`` aligns with the
    development rows; when it is None the ``subject_id`` column of the
    validation frame is used.
    """
    selected = {row.family: row.candidate
                for row in selection[selection.selected].itertuples()}
    families = list(FAMILIES)
    dev = {}
    for family in families:
        dev[family] = validation[validation.family.eq(family)].reset_index(drop=True)
    reference = dev[families[0]][
        dev[families[0]].candidate.eq(selected[families[0]])].reset_index(drop=True)
    labels = reference.label.to_numpy(dtype=int)
    for family in families[1:]:
        part = dev[family][dev[family].candidate.eq(selected[family])] \
            .reset_index(drop=True)
        if not np.array_equal(part.label.to_numpy(dtype=int), labels):
            raise ValueError("Development rows differ between lines")
    if groups is None:
        if "subject_id" not in reference:
            raise ValueError("Trial fusion needs a subject_id or explicit groups")
        groups = reference.subject_id.to_numpy()
    groups = np.asarray(groups)
    if len(groups) != len(labels):
        raise ValueError("groups must align with the development rows")
    test = {}
    for family in families:
        test[family] = testing[testing.family.eq(family)].reset_index(drop=True)
    reference_test = test[families[0]][
        test[families[0]].candidate.eq(selected[families[0]])].reset_index(drop=True)
    test_labels = reference_test.label.to_numpy(dtype=int)
    for family in families[1:]:
        part = test[family][test[family].candidate.eq(selected[family])] \
            .reset_index(drop=True)
        if len(part) != len(reference_test):
            raise ValueError("Test rows differ between lines")
    identifier = ("participant_id" if "participant_id" in reference_test
                  else "trial_id")
    test_ids = reference_test[identifier].to_numpy()

    rows, predictions = [], pd.DataFrame(
        {identifier: test_ids, "label": test_labels})
    for method in METHODS:
        dev_prob = []
        for family in families:
            candidate = selected[family] if method == "ecmad" else method
            part = dev[family]
            values = part.loc[part.candidate.eq(candidate), "pred_proba"]
            if len(values) != len(labels):
                raise ValueError("Development rows differ between methods")
            dev_prob.append(values.to_numpy(dtype=float))
        weights = development_fusion_weights(
            strategy, labels, dev_prob[0], dev_prob[1], groups,
            n_boot=n_boot, seed=seed, tau=tau, gamma=gamma,
            stratify_classes=True)
        cut = threshold(labels, fuse_predictions(*dev_prob, weights))
        test_prob = []
        for family in families:
            candidate = selected[family] if method == "ecmad" else method
            part = test[family]
            values = part.loc[part.candidate.eq(candidate), "pred_proba"]
            if len(values) != len(test_labels):
                raise ValueError("Test rows differ between methods")
            test_prob.append(values.to_numpy(dtype=float))
        fused = fuse_predictions(*test_prob, weights)
        predictions[method] = fused
        rows.append({
            "method": method, **weights.as_dict(),
            "equal_test_auroc": float(roc_auc_score(
                test_labels, np.mean(np.stack(test_prob), axis=0))),
            "fused_test_auroc": float(roc_auc_score(test_labels, fused)),
            "threshold": float(cut),
        })
    return pd.DataFrame(rows), predictions


def candidate_table_with_meta(selection: pd.DataFrame, n_features: dict,
                              phases=PHASES) -> pd.DataFrame:
    """Add phase/branch metadata and feature counts to a selection table."""
    table = selection.copy()
    meta = [candidate_parts(name) for name in table.candidate]
    table["phase_rad"] = [value[0] for value in meta]
    table["phase_tag"] = [value[1] for value in meta]
    table["branch"] = [value[2] for value in meta]
    table["n_features"] = [int(n_features[(row.family, row.candidate)])
                           for row in table.itertuples()]
    return table


def frame_validation(rows: pd.DataFrame, participant: str = "participant_id",
                      recording: str | None = None) -> pd.DataFrame:
    """Collapse window rows to one participant row, averaging recordings first."""
    frame = pd.DataFrame({
        "participant_id": rows[participant].to_numpy(),
        "pred_proba": np.asarray(rows["pred_proba"], dtype=float),
    })
    if recording is not None:
        frame["recording_id"] = rows[recording].to_numpy()
        frame = frame.groupby(["participant_id", "recording_id"],
                              as_index=False).pred_proba.mean()
    return frame.groupby("participant_id", as_index=False).pred_proba.mean()
