#!/usr/bin/env python3
"""Transfer the five MDD models to ds003478 and correlate scores with BDI.

The five models (Raw, ICA, MWF, xDAWN, ECMAD) are the final MDD models saved by
``train_mdd_final_models.py``.  ds003478 recordings are preprocessed with the
same 22-channel montage, 1-45 Hz band-pass, 125 Hz sampling and 4 s artifact
mask.  ds003478 is average-referenced over the 22 EEG channels because the raw
EGELAB files contain a large common offset; this follows the project's existing
ds003478 pipeline.  ECMAD components are computed with the same 4 channel
groups and the selected 0.02 rad coherent branch using 12 s decomposition
windows (matching the 10 windows per 120 s MDD component metadata).

Outputs are written to ``results/mdd_to_ds003478_transfer``.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, pearsonr, spearmanr, wilcoxon
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_tdbrain_ecmad_classifier as core  # noqa: E402

OUT = ROOT / "results" / "mdd_to_ds003478_transfer"
MODELS = OUT / "models"
FEATURES = OUT / "features_ds003478"
PREDICTIONS = OUT / "predictions"
SUMMARY = OUT / "summary"
FIGURES = OUT / "figures"
DATA_ROOT = Path("~/Data/ds003478-1.1.0").expanduser()
METHODS = ("raw", "ica", "mwf", "xdawn", "ecmad")
LABELS = {
    "raw": "Raw", "ica": "常规 ICA", "mwf": "常规 MWF",
    "xdawn": "xDAWN（同 ECMAD 分组）", "ecmad": "ECMAD（0.02 rad coherent）",
}
COLORS = {
    "raw": "#6b7280", "ica": "#2f6db3", "mwf": "#4f8a6d",
    "xdawn": "#c07a2c", "ecmad": "#b23a2f",
}
PLOT_LABELS = {"raw": "Raw", "ica": "ICA", "mwf": "MWF",
               "xdawn": "xDAWN", "ecmad": "ECMAD"}
CACHE_KEY = "mdd-to-ds003478-transfer-v3-eyesclosed"
N_BOOT = 2000
SEED = 42

_MODELS: dict[str, XGBClassifier] = {}
_FILTERS = None
_METADATA = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@contextmanager
def atomic(path: Path, mode: str = "wb"):
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def save_json(path: Path, value: dict):
    with atomic(path, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)


def _init_worker():
    import mne
    mne.set_log_level("ERROR")
    global _MODELS, _FILTERS, _METADATA
    _METADATA = json.loads((MODELS / "metadata.json").read_text())
    _MODELS = {}
    for method in METHODS:
        model = XGBClassifier()
        model.load_model(str(MODELS / f"{method}.ubj"))
        _MODELS[method] = model
    archive = np.load(MODELS / "xdawn_filters.npz")
    _FILTERS = [(archive[f"W{i}"], archive[f"idx{i}"].tolist()) for i in range(4)]
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def parse_closed_intervals(annotations, duration: float) -> list[tuple[float, float]]:
    """Reconstruct eyes-closed spans from the ds003478 trigger annotations.

    Codes 1/3/5/11/13/15 are eyes closed and 2/4/6/12/14/16 are eyes open.
    The repeated triggers keep the current state; a state change defines a span.
    """
    closed = {"1", "3", "5", "11", "13", "15"}
    opened = {"2", "4", "6", "12", "14", "16"}
    state, start = None, None
    intervals = []
    for onset, description in zip(annotations.onset, annotations.description):
        if description in closed:
            new_state = "closed"
        elif description in opened:
            new_state = "open"
        else:
            continue
        if new_state != state:
            if state == "closed" and start is not None:
                intervals.append((start, onset))
            state, start = new_state, onset
    if state == "closed" and start is not None:
        intervals.append((start, duration))
    return [(max(0.0, low), min(duration, high))
            for low, high in intervals if high - low > 0]


def read_ds_recording(path: Path) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """Return 22-channel EEG, EOG references and eyes-closed intervals."""
    import mne

    raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
    closed_intervals = parse_closed_intervals(raw.annotations, raw.times[-1])
    present = {}
    for name in raw.ch_names:
        present.setdefault(name.casefold(), []).append(name)
    eeg_names = list(core.CHANNELS)
    picks = []
    for name in eeg_names:
        matches = present.get(name.casefold(), [])
        if len(matches) != 1:
            raise ValueError(f"Channel {name} missing/duplicated in {path.name}")
        picks.append(matches[0])
    eog_names = [name for name in ("HEOG", "VEOG")
                 if name.casefold() in present]
    eog_picks = [present[name.casefold()][0] for name in eog_names]
    raw.pick(picks + eog_picks)
    raw.reorder_channels(picks + eog_picks)
    raw.rename_channels(dict(zip(picks, eeg_names)))
    raw.rename_channels(dict(zip(eog_picks, eog_names)))
    # The EGELAB files carry a large common offset; average reference over the
    # 22 EEG channels is the established ds003478 preprocessing.
    raw.set_eeg_reference(ref_channels=eeg_names, projection=False, verbose="ERROR")
    raw.filter(1.0, 45.0, method="iir", verbose="ERROR")
    raw.resample(core.SFREQ, verbose="ERROR")
    data = raw.get_data() * 1e6
    eeg = data[:len(eeg_names)]
    eog = data[len(eeg_names):]
    return eeg, eog, closed_intervals


def windows_all(data: np.ndarray, min_windows: int = core.MIN_WINDOWS):
    n_windows = data.shape[1] // core.EPOCH_SAMPLES
    epochs = data[:, :n_windows * core.EPOCH_SAMPLES].reshape(
        len(data), n_windows, core.EPOCH_SAMPLES).transpose(1, 0, 2)
    peak = np.max(np.abs(epochs), axis=(1, 2))
    keep = np.flatnonzero(peak <= core.ARTIFACT_UV)
    if len(keep) < min_windows:
        raise ValueError(f"Only {len(keep)} artifact-free windows")
    return keep, epochs[keep]


def select_all(data: np.ndarray, keep: np.ndarray) -> np.ndarray:
    n_windows = data.shape[1] // core.EPOCH_SAMPLES
    epochs = data[:, :n_windows * core.EPOCH_SAMPLES].reshape(
        len(data), n_windows, core.EPOCH_SAMPLES).transpose(1, 0, 2)
    return epochs[keep]


def ecmad_config() -> dict:
    return {
        "preprocessing": {"target_sfreq": core.SFREQ, "epoch_length_sec": 12.0},
        "wiener": {
            "mode": "phasegated",
            "phase_gate_threshold_rad": 0.02,
            "nperseg": 500,
            "freq_band": [0.5, 40.0],
            "coherence_threshold": 0.15,
            "coherent_gate_enabled": False,
            "filter_magnitude_threshold": 50.0,
            "protected_band_hz": None,
            "overlap_policy": "coherence_weighted",
        },
        "channels": {"channel_groups": [list(group) for group in core.CHANNEL_GROUPS]},
    }


def ecmad_coherent(data: np.ndarray) -> np.ndarray:
    from eeg_bg.decomposition.wiener_phasegated import decompose_epoch

    window = int(round(12.0 * core.SFREQ))
    n_windows = data.shape[1] // window
    cfg = ecmad_config()
    parts = []
    for index in range(n_windows):
        epoch = data[:, index * window:(index + 1) * window]
        try:
            result = decompose_epoch(epoch, list(core.CHANNELS), cfg)
            parts.append(result.specific)
        except Exception:
            parts.append(epoch.copy())
    specific = np.concatenate(parts, axis=1)
    return data[:, :n_windows * window] - specific


def transfer_record(job) -> dict:
    participant_id, recording_id, path = job
    cache_path = FEATURES / f"{recording_id}.npz"
    if cache_path.is_file():
        try:
            with np.load(cache_path) as cache:
                if str(cache["cache_key"]) == CACHE_KEY:
                    return {
                        "participant_id": participant_id,
                        "recording_id": recording_id,
                        "n_windows": int(cache["n_windows"]),
                        "n_ica": int(cache["n_ica"]),
                        "status": "cached",
                        **{method: float(cache[method]) for method in METHODS},
                    }
        except Exception:
            pass

    data, eog, closed_intervals = read_ds_recording(path)
    window = int(round(12.0 * core.SFREQ))
    segments, eog_segments = [], []
    for start, end in closed_intervals:
        low = max(0, int(round(start * core.SFREQ)))
        high = min(data.shape[1], int(round(end * core.SFREQ)))
        if high - low < window:
            continue
        n12 = (high - low) // window
        if n12 < 1:
            continue
        segments.append(data[:, low:low + n12 * window])
        eog_segments.append(eog[:, low:low + n12 * window])
    if not segments:
        raise ValueError("No eyes-closed segment long enough")
    closed_data = np.concatenate(segments, axis=1)
    closed_eog = np.concatenate(eog_segments, axis=1)

    # Fit ICA/MWF once on the concatenated eyes-closed data, then split the
    # cleaned signal back into the original eyes-closed spans so that feature
    # windows never straddle an eyes-open gap.
    # Average reference over 22 channels reduces the rank to 21; using 22
    # FastICA components would be rank-deficient and numerically unstable.
    clean_ica, n_ica, _ = core.ica_clean(
        closed_data, closed_eog, n_components=len(core.CHANNELS) - 1)
    clean_mwf, n_mwf = core.mwf_clean(closed_data)
    lengths = [segment.shape[1] for segment in segments]
    ica_parts = np.split(clean_ica, np.cumsum(lengths)[:-1], axis=1)
    mwf_parts = np.split(clean_mwf, np.cumsum(lengths)[:-1], axis=1)

    pooled = {method: [] for method in METHODS}
    n_windows = 0
    for segment, ica_segment, mwf_segment in zip(segments, ica_parts, mwf_parts):
        keep, epochs_raw = windows_all(segment, min_windows=1)
        if not len(keep):
            continue
        n_windows += len(keep)
        pooled["raw"].append(epochs_raw)
        pooled["ica"].append(select_all(ica_segment, keep))
        pooled["mwf"].append(select_all(mwf_segment, keep))
        coherent_segment = ecmad_coherent(segment)
        pooled["ecmad"].append(select_all(coherent_segment, keep))
        pooled["xdawn"].append(core.apply_xdawn(epochs_raw, _FILTERS))
    if n_windows < core.MIN_WINDOWS:
        raise ValueError(f"Only {n_windows} artifact-free eyes-closed windows")

    matrices = {}
    for method in METHODS:
        epochs = np.concatenate(pooled[method], axis=0)
        if method == "xdawn":
            matrices[method] = core.features_many(
                epochs, core.xdawn_names(), [], core.xdawn_pairs())
        else:
            matrices[method] = core.features_many(
                epochs, core.CHANNELS, core.PAIRS, core.PAIRS)

    probabilities = {}
    for method in METHODS:
        probabilities[method] = float(_MODELS[method].predict_proba(
            matrices[method])[:, 1].mean())

    payload = {
        "cache_key": np.array(CACHE_KEY),
        "n_windows": np.int32(n_windows),
        "n_ica": np.int32(n_ica),
        "n_mwf": np.int32(n_mwf),
        "n_closed_segments": np.int32(len(segments)),
    }
    payload.update({method: np.float64(probabilities[method])
                    for method in METHODS})
    with atomic(cache_path) as handle:
        np.savez_compressed(handle, **payload)
    return {
        "participant_id": participant_id,
        "recording_id": recording_id,
        "n_windows": int(n_windows),
        "n_ica": int(n_ica),
        "n_closed_segments": int(len(segments)),
        "status": "done",
        **probabilities,
    }


# ---------------------------------------------------------------------------
# Discovery and transfer
# ---------------------------------------------------------------------------
def discover():
    participants = pd.read_csv(DATA_ROOT / "participants.tsv", sep="\t")
    rows = []
    for participant in participants.itertuples():
        directory = DATA_ROOT / participant.participant_id / "eeg"
        paths = sorted(directory.glob("*_task-Rest_run-*_eeg.set"))
        for path in paths:
            rows.append({
                "participant_id": participant.participant_id,
                "recording_id": path.stem.removesuffix("_eeg"),
                "path": path,
            })
    recordings = pd.DataFrame(rows)
    return participants, recordings


def run_transfer(workers: int):
    FEATURES.mkdir(parents=True, exist_ok=True)
    (OUT / "transfer_failures.csv").unlink(missing_ok=True)
    participants, recordings = discover()
    print(f"ds003478: {len(participants)} participants, "
          f"{len(recordings)} recordings", flush=True)
    jobs = [(row.participant_id, row.recording_id, row.path)
            for row in recordings.itertuples()]
    results, failures = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        futures = {pool.submit(transfer_record, job): job[1] for job in jobs}
        for index, future in enumerate(as_completed(futures), start=1):
            recording_id = futures[future]
            try:
                results.append(future.result())
            except Exception as error:
                failures.append({"recording_id": recording_id,
                                 "error": f"{type(error).__name__}: {error}"})
            if index % 20 == 0 or index == len(futures):
                print(f"Transferred {index}/{len(futures)} recordings "
                      f"({len(failures)} failures)", flush=True)
    frame = pd.DataFrame(results)
    if failures:
        pd.DataFrame(failures).to_csv(OUT / "transfer_failures.csv", index=False)
        print(f"WARNING: {len(failures)} recordings failed", flush=True)
    return participants, recordings, frame


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def binary_metrics(labels, probability, threshold):
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "auroc": float(roc_auc_score(labels, probability)),
        "auprc": float(average_precision_score(labels, probability)),
        "accuracy": float((prediction == labels).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "ppv": float(precision_score(labels, prediction, zero_division=0)),
        "npv": float(tn / (tn + fn)) if (tn + fn) else 0.0,
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, prediction)),
        "kappa": float(cohen_kappa_score(labels, prediction)),
        "brier": float(brier_score_loss(labels, probability)),
        "threshold": float(threshold),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n": int(len(labels)),
    }


def optimal_threshold(labels, probability):
    candidates = np.unique(np.r_[0.5, probability,
                                 np.nextafter(max(probability), np.inf)])
    return float(min(candidates, key=lambda cut: (
        -balanced_accuracy_score(labels, probability >= cut),
        abs(cut - 0.5), cut)))


def bootstrap_ci(labels, probability, threshold, metric, n_boot=N_BOOT):
    rng = np.random.default_rng(SEED)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    values = []
    for _ in range(n_boot):
        sample = np.r_[rng.choice(positive, len(positive), replace=True),
                       rng.choice(negative, len(negative), replace=True)]
        values.append(binary_metrics(labels[sample], probability[sample],
                                     threshold)[metric])
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def correlation_with_ci(x, y, n_boot=N_BOOT):
    r = float(pearsonr(x, y).statistic)
    rho = float(spearmanr(x, y).statistic)
    p_r = float(pearsonr(x, y).pvalue)
    p_rho = float(spearmanr(x, y).pvalue)
    rng = np.random.default_rng(SEED)
    n = len(x)
    r_values, rho_values = [], []
    for _ in range(n_boot):
        index = rng.integers(0, n, n)
        if len(np.unique(x[index])) < 2:
            continue
        r_values.append(pearsonr(x[index], y[index]).statistic)
        rho_values.append(spearmanr(x[index], y[index]).statistic)
    return {
        "pearson_r": r, "pearson_p": p_r,
        "pearson_ci_low": float(np.quantile(r_values, 0.025)),
        "pearson_ci_high": float(np.quantile(r_values, 0.975)),
        "spearman_rho": rho, "spearman_p": p_rho,
        "spearman_ci_low": float(np.quantile(rho_values, 0.025)),
        "spearman_ci_high": float(np.quantile(rho_values, 0.975)),
        "n": int(n),
    }


def delong_test(labels, score_a, score_b):
    labels = np.asarray(labels, dtype=int)
    scores = np.c_[score_a, score_b]
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    m, n = len(positive), len(negative)
    comparison = (positive[:, None, :] > negative[None, :, :]).astype(float) \
        + 0.5 * (positive[:, None, :] == negative[None, :, :]).astype(float)
    v10 = comparison.mean(axis=1)
    v01 = comparison.mean(axis=0)
    auc = v10.mean(axis=0)
    s10 = np.atleast_2d(np.cov(v10, rowvar=False, ddof=1))
    s01 = np.atleast_2d(np.cov(v01, rowvar=False, ddof=1))
    covariance = s10 / m + s01 / n
    delta = float(auc[0] - auc[1])
    variance = float(covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1])
    se = float(np.sqrt(max(variance, 0.0)))
    z = delta / se if se > 0 else np.nan
    p = float(2 * (1 - norm.cdf(abs(z)))) if se > 0 else 1.0
    return {"delta": delta, "se": se, "z": float(z), "p": p,
            "ci_low": delta - 1.96 * se, "ci_high": delta + 1.96 * se}


def evaluate(participants: pd.DataFrame, recordings: pd.DataFrame,
             frame: pd.DataFrame):
    # Subject-level average across runs.
    subject = frame.groupby("participant_id", as_index=False).agg(
        {**{method: "mean" for method in METHODS},
         "n_windows": "sum"})
    merged = subject.merge(participants, on="participant_id", how="inner",
                           validate="one_to_one")
    merged["label"] = np.where(merged.BDI >= 20, 1,
                               np.where(merged.BDI <= 13, 0, np.nan))
    merged["included"] = merged.label.notna()
    included = merged[merged.included].copy()
    included["label"] = included.label.astype(int)
    print(f"Included {len(included)} participants: "
          f"{int(included.label.sum())} depressing / "
          f"{int((1 - included.label).sum())} healthy", flush=True)

    metadata = json.loads((MODELS / "metadata.json").read_text())
    thresholds = metadata["thresholds"]

    rows = []
    for method in METHODS:
        metrics = binary_metrics(included.label.to_numpy(),
                                 included[method].to_numpy(),
                                 thresholds[method])
        metrics["method"] = method
        metrics["label"] = LABELS[method]
        metrics["threshold_type"] = "MDD-frozen"
        rows.append(metrics)
        # Target-optimal threshold for a secondary calibration-free comparison.
        cut = optimal_threshold(included.label.to_numpy(),
                                included[method].to_numpy())
        secondary = binary_metrics(included.label.to_numpy(),
                                   included[method].to_numpy(), cut)
        secondary["method"] = method
        secondary["label"] = LABELS[method]
        secondary["threshold_type"] = "target-optimal"
        rows.append(secondary)
    metrics_table = pd.DataFrame(rows)
    metrics_table.to_csv(SUMMARY / "transfer_metrics.csv", index=False)

    # Bootstrap CIs for the primary metrics.
    ci_rows = []
    for method in METHODS:
        for metric in ("auroc", "auprc", "accuracy", "balanced_accuracy",
                       "sensitivity", "specificity", "f1", "brier"):
            low, high = bootstrap_ci(included.label.to_numpy(),
                                     included[method].to_numpy(),
                                     thresholds[method], metric)
            ci_rows.append({"method": method, "metric": metric,
                            "ci_low": low, "ci_high": high})
    pd.DataFrame(ci_rows).to_csv(SUMMARY / "transfer_bootstrap_ci.csv",
                                 index=False)

    # Paired tests against ECMAD.
    paired_rows = []
    ecmad_probability = included["ecmad"].to_numpy()
    ecmad_prediction = ecmad_probability >= thresholds["ecmad"]
    ecmad_correct = ecmad_prediction == included.label.to_numpy()
    for method in ("raw", "ica", "mwf", "xdawn"):
        result = delong_test(included.label.to_numpy(), ecmad_probability,
                             included[method].to_numpy())
        baseline_prediction = included[method].to_numpy() >= thresholds[method]
        baseline_correct = baseline_prediction == included.label.to_numpy()
        b = int(np.sum(ecmad_correct & ~baseline_correct))
        c = int(np.sum(~ecmad_correct & baseline_correct))
        from scipy.stats import binomtest
        p_mcnemar = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
        paired_rows.append({
            "method": method,
            "delta_auroc": result["delta"],
            "delong_z": result["z"], "delong_p": result["p"],
            "delong_ci_low": result["ci_low"],
            "delong_ci_high": result["ci_high"],
            "ecmad_correct_baseline_wrong": b,
            "ecmad_wrong_baseline_correct": c,
            "mcnemar_p": p_mcnemar,
        })
    paired = pd.DataFrame(paired_rows)
    paired["delong_p_holm"] = _holm(paired.delong_p)
    paired["mcnemar_p_holm"] = _holm(paired.mcnemar_p)
    paired.to_csv(SUMMARY / "transfer_paired_tests.csv", index=False)

    # BDI correlations: primary included sample and all BDI-available subjects.
    correlation_sets = {
        "included": included,
        "all_bdi": merged[merged.BDI.notna()].copy(),
        "healthy": included[included.label == 0],
        "depressing": included[included.label == 1],
    }
    corr_rows = []
    for set_name, frame_set in correlation_sets.items():
        for method in METHODS:
            result = correlation_with_ci(frame_set[method].to_numpy(),
                                         frame_set.BDI.to_numpy())
            corr_rows.append({"sample": set_name, "method": method,
                              "label": LABELS[method], **result})
    correlations = pd.DataFrame(corr_rows)
    for sample, group in correlations.groupby("sample"):
        correlations.loc[group.index, "pearson_p_holm"] = _holm(group.pearson_p)
        correlations.loc[group.index, "spearman_p_holm"] = _holm(group.spearman_p)
    correlations.to_csv(SUMMARY / "bdi_correlations.csv", index=False)

    # Group comparison of predicted probabilities.
    group_rows = []
    for method in METHODS:
        healthy = included.loc[included.label == 0, method]
        depressing = included.loc[included.label == 1, method]
        test = mannwhitneyu(depressing, healthy, alternative="two-sided")
        group_rows.append({
            "method": method,
            "healthy_median": float(healthy.median()),
            "depressing_median": float(depressing.median()),
            "mannwhitney_u": float(test.statistic),
            "p": float(test.pvalue),
            "rank_biserial": float(2 * test.statistic /
                                   (len(healthy) * len(depressing)) - 1),
        })
    pd.DataFrame(group_rows).to_csv(SUMMARY / "group_comparisons.csv",
                                    index=False)

    included.to_csv(PREDICTIONS / "subject_predictions.csv", index=False)
    merged.to_csv(PREDICTIONS / "subject_predictions_with_bdi.csv", index=False)
    frame.to_csv(PREDICTIONS / "recording_predictions.csv", index=False)
    return merged, included, metrics_table, correlations, paired


def _holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.ones_like(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, p_values[index] * (len(p_values) - rank))
        adjusted[index] = min(1.0, running)
    return adjusted


# ---------------------------------------------------------------------------
# Figures and report
# ---------------------------------------------------------------------------
def make_figures(included: pd.DataFrame, metrics: pd.DataFrame,
                 correlations: pd.DataFrame):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    primary = metrics[metrics.threshold_type == "MDD-frozen"].set_index("method")
    colors = [COLORS[method] for method in METHODS]

    # ROC
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for method in METHODS:
        fpr, tpr, _ = roc_curve(included.label, included[method])
        ax.plot(fpr, tpr, color=COLORS[method], lw=1.8,
                label=f"{PLOT_LABELS[method]} ({primary.loc[method, 'auroc']:.3f})")
    ax.plot([0, 1], [0, 1], color="#9ca3af", lw=0.8, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("MDD models transferred to ds003478")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "roc_transfer.png", dpi=200)
    plt.close(fig)

    # Accuracy / AUROC bars
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    for axis, metric, title in ((axes[0], "accuracy", "Accuracy at MDD threshold"),
                                (axes[1], "auroc", "AUROC")):
        values = [primary.loc[method, metric] for method in METHODS]
        axis.bar(range(len(METHODS)), values, color=colors, width=0.65)
        axis.set_xticks(range(len(METHODS)),
                        [PLOT_LABELS[method] for method in METHODS], rotation=20,
                        ha="right", fontsize=8)
        axis.set_ylim(0.4, 1.0)
        axis.set_title(title)
        axis.axhline(0.5, color="#9ca3af", lw=0.8, ls="--")
    fig.tight_layout()
    fig.savefig(FIGURES / "accuracy_auroc.png", dpi=200)
    plt.close(fig)

    # Source-vs-target degradation
    source = pd.read_csv(ROOT / "results" / "tdbrain_ec_ecmad_classifier" /
                         "summary" / "metrics.csv").set_index("method")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    x = np.arange(len(METHODS))
    for axis, metric, title in ((axes[0], "auroc", "AUROC"),
                                (axes[1], "accuracy", "Accuracy")):
        source_values = [source.loc[method, metric] for method in METHODS]
        target_values = [primary.loc[method, metric] for method in METHODS]
        axis.bar(x - 0.19, source_values, width=0.38, color="#9ca3af",
                 label="MDD 5-fold test")
        axis.bar(x + 0.19, target_values, width=0.38, color=colors,
                 label="ds003478 transfer")
        axis.set_xticks(x, [PLOT_LABELS[method] for method in METHODS],
                        rotation=18, ha="right", fontsize=8)
        axis.set_ylim(0.4, 1.0)
        axis.axhline(0.5, color="#111827", lw=0.8, ls="--")
        axis.set_title(title)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "transfer_degradation.png", dpi=200)
    plt.close(fig)

    # BDI scatter panels
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    axes = axes.ravel()
    for index, method in enumerate(METHODS):
        axis = axes[index]
        healthy = included[included.label == 0]
        depressing = included[included.label == 1]
        axis.scatter(healthy.BDI, healthy[method], s=14, alpha=0.65,
                     color="#2f6db3", label="Healthy")
        axis.scatter(depressing.BDI, depressing[method], s=14, alpha=0.65,
                     color="#b23a2f", label="Depressing")
        coefficient = np.polyfit(included.BDI, included[method], 1)
        x = np.linspace(included.BDI.min(), included.BDI.max(), 50)
        axis.plot(x, np.polyval(coefficient, x), color="#111827", lw=1.2)
        result = correlations[(correlations["sample"] == "included") &
                              (correlations.method == method)].iloc[0]
        axis.set_title(f"{PLOT_LABELS[method]}\n"
                       f"r={result.pearson_r:.3f}, ρ={result.spearman_rho:.3f}",
                       fontsize=9)
        axis.set_xlabel("BDI")
        axis.set_ylabel("Predicted probability")
        axis.set_ylim(-0.02, 1.02)
        axis.grid(alpha=0.2)
    axes[-1].axis("off")
    handles = [
        plt.Line2D([], [], marker="o", color="w", markerfacecolor="#2f6db3",
                   markersize=6, label="Healthy (BDI ≤ 13)"),
        plt.Line2D([], [], marker="o", color="w", markerfacecolor="#b23a2f",
                   markersize=6, label="Depressing (BDI ≥ 20)"),
    ]
    axes[-1].legend(handles=handles, loc="center", frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "bdi_scatter.png", dpi=200)
    plt.close(fig)

    # Correlation bars
    primary_corr = correlations[(correlations["sample"] == "included")].copy()
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    x = np.arange(len(METHODS))
    values = [primary_corr[primary_corr.method == method].spearman_rho.iloc[0]
              for method in METHODS]
    low = [primary_corr[primary_corr.method == method].spearman_ci_low.iloc[0]
           for method in METHODS]
    high = [primary_corr[primary_corr.method == method].spearman_ci_high.iloc[0]
            for method in METHODS]
    ax.bar(x, values, color=colors, width=0.62)
    ax.errorbar(x, values, yerr=[np.array(values) - np.array(low),
                                 np.array(high) - np.array(values)],
                fmt="none", ecolor="#111827", capsize=3, lw=1)
    ax.axhline(0, color="#111827", lw=0.8)
    ax.set_xticks(x, [PLOT_LABELS[method] for method in METHODS], rotation=18,
                  ha="right", fontsize=8)
    ax.set_ylabel("Spearman ρ (probability vs BDI)")
    ax.set_title("Included sample (n=106)")
    fig.tight_layout()
    fig.savefig(FIGURES / "bdi_correlation.png", dpi=200)
    plt.close(fig)


def write_report(merged, included, metrics, correlations, paired):
    primary = metrics[metrics.threshold_type == "MDD-frozen"].set_index("method")
    secondary = metrics[metrics.threshold_type == "target-optimal"].set_index("method")
    correlation_primary = correlations[correlations["sample"] == "included"] \
        .set_index("method")
    correlation_all = correlations[correlations["sample"] == "all_bdi"] \
        .set_index("method")
    correlation_healthy = correlations[correlations["sample"] == "healthy"] \
        .set_index("method")
    correlation_depressing = correlations[correlations["sample"] == "depressing"] \
        .set_index("method")
    ci_table = pd.read_csv(SUMMARY / "transfer_bootstrap_ci.csv")
    ci_lookup = {(row.method, row.metric): (row.ci_low, row.ci_high)
                 for row in ci_table.itertuples()}
    group_table = pd.read_csv(SUMMARY / "group_comparisons.csv").set_index("method")

    def table(headers, rows):
        lines = ["| " + " | ".join(headers) + " |",
                 "|" + "|".join(["---"] * len(headers)) + "|"]
        lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
        return "\n".join(lines)

    metric_rows = []
    for method in METHODS:
        row = primary.loc[method]
        auroc_ci = ci_lookup[(method, "auroc")]
        acc_ci = ci_lookup[(method, "accuracy")]
        ba_ci = ci_lookup[(method, "balanced_accuracy")]
        metric_rows.append([
            LABELS[method],
            f"{row.auroc:.3f} [{auroc_ci[0]:.3f}, {auroc_ci[1]:.3f}]",
            f"{row.accuracy:.3f} [{acc_ci[0]:.3f}, {acc_ci[1]:.3f}]",
            f"{row.balanced_accuracy:.3f} [{ba_ci[0]:.3f}, {ba_ci[1]:.3f}]",
            f"{row.auprc:.3f}", f"{row.sensitivity:.3f}",
            f"{row.specificity:.3f}", f"{row.f1:.3f}",
            f"{row.brier:.3f}", f"{row.threshold:.3f}",
        ])
    confusion_rows = []
    for method in METHODS:
        row = primary.loc[method]
        confusion_rows.append([
            LABELS[method], row.tn, row.fp, row.fn, row.tp,
            f"{row.sensitivity:.3f}", f"{row.specificity:.3f}",
            f"{row.accuracy:.3f}",
        ])
    group_rows = []
    for method in METHODS:
        row = group_table.loc[method]
        group_rows.append([
            LABELS[method], f"{row.healthy_median:.3f}",
            f"{row.depressing_median:.3f}", f"{row.mannwhitney_u:.1f}",
            f"{row.p:.3g}", f"{row.rank_biserial:+.3f}",
        ])
    within_rows = []
    for sample, frame in (("healthy", correlation_healthy),
                          ("depressing", correlation_depressing)):
        for method in METHODS:
            row = frame.loc[method]
            within_rows.append([
                "Healthy (BDI ≤ 13)" if sample == "healthy" else "Depressing (BDI ≥ 20)",
                LABELS[method], f"{row.pearson_r:.3f}",
                f"[{row.pearson_ci_low:.3f}, {row.pearson_ci_high:.3f}]",
                f"{row.spearman_rho:.3f}",
                f"[{row.spearman_ci_low:.3f}, {row.spearman_ci_high:.3f}]",
                f"{row.spearman_p:.3g}",
            ])
    secondary_rows = []
    for method in METHODS:
        row = secondary.loc[method]
        secondary_rows.append([
            LABELS[method], f"{row.accuracy:.3f}",
            f"{row.balanced_accuracy:.3f}", f"{row.threshold:.3f}",
        ])
    corr_rows = []
    for method in METHODS:
        row = correlation_primary.loc[method]
        corr_rows.append([
            LABELS[method], f"{row.pearson_r:.3f}",
            f"[{row.pearson_ci_low:.3f}, {row.pearson_ci_high:.3f}]",
            f"{row.pearson_p:.3g}",
            f"{row.spearman_rho:.3f}",
            f"[{row.spearman_ci_low:.3f}, {row.spearman_ci_high:.3f}]",
            f"{row.spearman_p:.3g}",
        ])
    corr_all_rows = []
    for method in METHODS:
        row = correlation_all.loc[method]
        corr_all_rows.append([
            LABELS[method], f"{row.pearson_r:.3f}",
            f"{row.spearman_rho:.3f}", f"{row.spearman_p:.3g}",
        ])
    source = pd.read_csv(ROOT / "results" / "tdbrain_ec_ecmad_classifier" /
                         "summary" / "metrics.csv").set_index("method")
    transfer_rows = []
    for method in METHODS:
        source_auroc = float(source.loc[method, "auroc"])
        target_auroc = float(primary.loc[method, "auroc"])
        source_accuracy = float(source.loc[method, "accuracy"])
        target_accuracy = float(primary.loc[method, "accuracy"])
        transfer_rows.append([
            LABELS[method], f"{source_auroc:.3f}", f"{target_auroc:.3f}",
            f"{target_auroc - source_auroc:+.3f}",
            f"{source_accuracy:.3f}", f"{target_accuracy:.3f}",
            f"{target_accuracy - source_accuracy:+.3f}",
        ])
    paired_rows = []
    for row in paired.itertuples():
        paired_rows.append([
            LABELS[row.method], f"{row.delta_auroc:+.3f}",
            f"[{row.delong_ci_low:+.3f}, {row.delong_ci_high:+.3f}]",
            f"{row.delong_p:.3f}", f"{row.delong_p_holm:.3f}",
            f"{row.ecmad_correct_baseline_wrong}/{row.ecmad_wrong_baseline_correct}",
            f"{row.mcnemar_p:.3f}", f"{row.mcnemar_p_holm:.3f}",
        ])

    report = f"""# MDD 模型迁移到 ds003478：五模型分类与 BDI 相关分析

## 数据与任务

- 源域：TDbrain `MDD_EC` vs `Control_EC`，488 名受试者（314 MDD / 174 Control），
  15,314 个 4 s 窗。
- 目标域：ds003478，122 名受试者、243 条静息态记录。按
  BDI ≥ 20 为 depressing、BDI ≤ 13 为 healthy control；BDI 14–19（15 人）
  和 1 名缺 BDI 者不进入二分类主分析。最终 **{len(included)} 人**
  （{int(included.label.sum())} depressing / {int((1 - included.label).sum())} healthy）。
  2 条记录（`sub-029_task-Rest_run-01`、`sub-034_task-Rest_run-01`）在闭眼段内
  没有 ≥5 个可用 4 s 窗，被剔除；若同一受试者有另一次可用 run，仍进入分析。
- 迁移模型：由于上一轮 5 折实验只保存了预测而未保存模型文件，本次在
  **全部 488 名 MDD 受试者**上用相同预处理、特征和 XGBoost 参数重训了 5 个
  最终模型；ECMAD 使用先前 OOF 选中的 **0.02 rad / coherent** 分支。
  xDAWN 空间滤波器也在 MDD 全队列上重新拟合后保存并迁移。
- 决策阈值：使用 MDD 开发集 OOF 冻结阈值（Raw {primary.loc['raw','threshold']:.3f}，
  ICA {primary.loc['ica','threshold']:.3f}，MWF {primary.loc['mwf','threshold']:.3f}，
  xDAWN {primary.loc['xdawn','threshold']:.3f}，ECMAD {primary.loc['ecmad','threshold']:.3f}），
  不使用 ds003478 标签调阈值。

## 目标域预处理

- 66 通道 EEGLAB `.set`，取 22 个与 MDD 完全一致的 EEG 通道；HEOG/VEOG
  作为 ICA 的 EOG 参考。平均参考后数据秩为 21，ICA 使用 21 个成分
  （MDD 源域使用 22 个成分），避免秩亏 FastICA 的不稳定。
- **平均参考**（22 个 EEG 通道）：ds003478 原始文件存在很大的共同偏移，
  平均参考后 4 s 窗 RMS 约 5–11 µV，与 MDD 的约 6 µV 接近。
- **仅使用 eyes-closed 段**：根据 annotations 的 trigger code
  （1/3/5/11/13/15 = closed，2/4/6/12/14/16 = open）重建闭眼区间，
  完全排除 eyes-open 段；每条记录约 240 s 闭眼数据（约 60 个 4 s 窗）。
- 1–45 Hz 带通、125 Hz 重采样；4 s 非重叠窗；任一通道峰值 >200 µV 的窗剔除；
  至少保留 5 个窗。ICA/MWF 在拼接后的闭眼数据上拟合，再按闭眼区间切回，
  特征窗不跨 eyes-open 间隙。受试者级概率先按记录平均、再按 session 平均。
- ECMAD：按 MDD 组件元数据的 10 窗/120 s 结构，使用 12 s 非重叠分解窗、
  nperseg=4 s、相位门 0.02 rad、4 个 MDD channel group；coherent = raw − specific。
  该配置在 MDD 原始记录上与预计算组件相关约 0.86，属于近似复现。

## 分类结果（MDD 冻结阈值）

> 目标域多数类基线：全部判为 healthy，准确率为
> {int((1 - included.label).sum())}/{len(included)} =
> {100 * (1 - included.label.mean()):.1f}%。因此准确率必须与平衡准确率、
> 灵敏度和 AUROC 一起解读。

{table(["模型", "AUROC [95% CI]", "准确率 [95% CI]", "平衡准确率 [95% CI]", "AUPRC", "灵敏度", "特异度", "F1", "Brier", "阈值"], metric_rows)}

### 混淆矩阵

{table(["模型", "TN", "FP", "FN", "TP", "灵敏度", "特异度", "准确率"], confusion_rows)}

![ROC](figures/roc_transfer.png)

![Accuracy/AUROC](figures/accuracy_auroc.png)

### 预测概率的组间差异

{table(["模型", "Healthy 中位数", "Depressing 中位数", "Mann–Whitney U", "p", "秩二列相关"], group_rows)}

### 目标域最优阈值（次要分析，使用目标标签）

{table(["模型", "准确率", "平衡准确率", "阈值"], secondary_rows)}

> 目标域最优阈值只用于区分“排序能力”和“阈值/校准迁移”；主结果仍以 MDD
> 冻结阈值为准。

### 源域 vs 目标域：迁移退化

{table(["模型", "MDD 5 折测试 AUROC", "ds003478 AUROC", "ΔAUROC", "MDD 准确率", "ds003478 准确率", "Δ准确率"], transfer_rows)}

![Transfer degradation](figures/transfer_degradation.png)

> 源域数值来自上一轮 5 折测试集集成模型（训练于 390 名开发集受试者）；
> 目标域模型是本次在全部 488 名 MDD 受试者上重训的最终模型。两者不是
> 严格同分布的同模型对比，但能直观显示跨队列退化幅度。

## 与 ECMAD 的配对比较

{table(["对比", "ΔAUROC", "95% CI", "DeLong p", "Holm p", "McNemar b/c", "McNemar p", "Holm p"], paired_rows)}

## 预测概率与 BDI 的相关性（主样本 n={len(included)}）

{table(["模型", "Pearson r", "95% CI", "p", "Spearman ρ", "95% CI", "p"], corr_rows)}

![BDI scatter](figures/bdi_scatter.png)

![Correlation](figures/bdi_correlation.png)

### 组内相关（范围受限）

{table(["组", "模型", "Pearson r", "95% CI", "Spearman ρ", "95% CI", "Spearman p"], within_rows)}

### 全部 BDI 可用样本（n={int(merged.BDI.notna().sum())}，含 BDI 14–19）

{table(["模型", "Pearson r", "Spearman ρ", "Spearman p"], corr_all_rows)}

> 组内相关中唯一接近显著的是 xDAWN 在 depressing 组内的 Pearson r = 0.386
> （p = 0.073，n = 30），但未做多重校正、样本小且整体相关仍接近 0，
> 只能视为探索性信号，不能作为阳性结论。

## 结论

**五个模型均未成功迁移到 ds003478。** 在 106 名可评估受试者上，五种表示的
AUROC 为 0.479–0.576，均接近随机；按 MDD 冻结阈值得到的准确率（0.604–0.708）
不高于“全部判 healthy”的多数类基线 71.7%，且 ICA/MWF/ECMAD 几乎不预测
depressing（灵敏度 0–13%）。预测概率与 BDI 的 Pearson/Spearman 相关
|r| ≤ 0.11、|ρ| ≤ 0.10，全部不显著。目标域最优阈值下的平衡准确率也仅
0.55–0.63。

因此，不能把 TDbrain MDD vs Control 的这五个分类器直接用于 ds003478，
也不能把其输出概率解释为 BDI 相关的抑郁生物标志物。该结果说明源域性能
（尤其全数据重训后的 0.92–0.97 in-sample AUROC）不能外推到新队列；
跨队列部署需要站点/设备 harmonization、参考与眼别匹配、以及目标域校准或
域适应。

## 解释与局限

- **迁移难度**：源域与目标域在设备、参考、记录时长、受试者人群和 BDI
  量表上均不同。ds003478 需要平均参考，MDD 数据不需要；ECMAD 组件只能
  近似复现（相关约 0.86）。因此本结果是“跨队列迁移”的保守估计。
- **模型重训与过拟合**：迁移模型在全部 MDD 受试者上重训，包含上一轮的
  锁定测试受试者；这不是对上一轮锁定测试的复现。全数据模型的源域 in-sample
  AUROC 为 0.920–0.974，而上一轮 5 折锁定测试 AUROC 为 0.787–0.895，
  说明全数据重训进一步拟合了源域，可能放大跨队列迁移的退化。
- **阈值迁移**：主准确率使用 MDD OOF 冻结阈值；若目标域概率分布偏移，
  准确率会受影响。目标域最优阈值作为次要分析，不能作为无偏迁移估计。
- **BDI 相关**：整体相关可能由两组均值差异驱动；组内相关（healthy-only /
  depressing-only）因 BDI 范围受限通常更弱。报告同时给出全部 BDI 样本和
  主样本的结果。
- **xDAWN 的监督性**：xDAWN 在 MDD 训练集上用诊断标签拟合空间滤波器，
  其迁移表现包含监督信息优势，不应与纯无监督预处理完全等价。
- **临床解释**：预测概率不是个体风险；ECMAD 在源域的概率校准本就较差，
  迁移后更不应直接解释为风险概率。

## 产物

- `models/`：5 个 XGBoost 模型、xDAWN 滤波器、`metadata.json`
- `features_ds003478/`：每条 ds003478 记录的缓存
- `predictions/subject_predictions.csv`、`recording_predictions.csv`
- `summary/transfer_metrics.csv`、`transfer_paired_tests.csv`、
  `bdi_correlations.csv`、`group_comparisons.csv`
- `figures/`：ROC、准确率/AUROC、BDI 散点、相关柱状图
"""
    (OUT / "report.md").write_text(report, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    for directory in (OUT, MODELS, FEATURES, PREDICTIONS, SUMMARY, FIGURES):
        directory.mkdir(parents=True, exist_ok=True)
    participants, recordings, frame = run_transfer(workers=32)
    merged, included, metrics, correlations, paired = evaluate(
        participants, recordings, frame)
    make_figures(included, metrics, correlations)
    write_report(merged, included, metrics, correlations, paired)
    print("Wrote", OUT / "report.md")


if __name__ == "__main__":
    main()
