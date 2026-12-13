#!/usr/bin/env python3
"""Train final MDD models used for the ds003478 transfer test.

The previous 5-fold experiment saved predictions but not model files.  This
script refits one final XGBoost model per representation on every usable MDD
recording (488 participants / 529 recordings), using the same features and
hyperparameters as the locked-test experiment.  ECMAD uses the previously
selected 0.02 rad / coherent candidate.  xDAWN spatial filters are fitted on
the same MDD windows and stored for transfer.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_tdbrain_ecmad_classifier as core  # noqa: E402

OUT = ROOT / "results" / "tdbrain_ec_ecmad_classifier"
DEST = ROOT / "results" / "mdd_to_ds003478_transfer"
MODELS = DEST / "models"
PARAMS = dict(core.PARAMS)
PARAMS.update(n_jobs=8, device="cpu", tree_method="hist")


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    recordings = pd.read_csv(OUT / "recordings.csv")
    status = pd.read_csv(OUT / "prepare_status.csv")
    records = recordings[recordings.recording_id.isin(status.recording_id)].copy()
    rows, data, raw_epochs = core.load_dataset(records, OUT)
    labels = rows.label.to_numpy(dtype=int)
    weights = rows.weight.to_numpy(dtype=float)
    weights = weights / weights.mean()
    print(f"Training on {len(rows)} windows from "
          f"{rows.participant_id.nunique()} participants / "
          f"{rows.recording_id.nunique()} recordings", flush=True)

    metrics = pd.read_csv(OUT / "summary" / "metrics.csv").set_index("method")
    metadata = {
        "training": {
            "participants": int(rows.participant_id.nunique()),
            "recordings": int(rows.recording_id.nunique()),
            "windows": int(len(rows)),
            "positives": int(labels.sum()),
            "negatives": int((1 - labels).sum()),
        },
        "channels": list(core.CHANNELS),
        "eog_references": list(core.EOGS),
        "channel_groups": [list(group) for group in core.CHANNEL_GROUPS],
        "symmetric_pairs": [list(pair) for pair in core.PAIRS],
        "xgboost": PARAMS,
        "thresholds": {},
        "features": {},
        "models": {},
        "xdawn": {},
        "ecmad": {
            "selected_candidate": "ecmad_g0.02_coherent",
            "phase_rad": 0.02,
            "branch": "coherent",
            "decomposition": {
                "window_sec": 12.0,
                "nperseg": 500,
                "freq_band": [0.5, 40.0],
                "phase_gate_threshold_rad": 0.02,
                "coherence_threshold": 0.15,
                "coherent_gate_enabled": False,
                "protected_band_hz": None,
                "filter_magnitude_threshold": 50.0,
                "overlap_policy": "coherence_weighted",
            },
        },
        "preprocessing": {
            "target_sfreq": core.SFREQ,
            "bandpass": [1.0, 45.0],
            "epoch_sec": core.EPOCH_SEC,
            "artifact_uv": core.ARTIFACT_UV,
            "min_windows": core.MIN_WINDOWS,
        },
        "ica": {
            "method": "fastica",
            "n_components": len(core.CHANNELS),
            "artifact_corr_threshold": core.ICA_CORR_THRESHOLD,
        },
        "mwf": {
            "mode": "frequency",
            "n_groups": 1,
            "nperseg": core.EPOCH_SAMPLES,
        },
    }

    feature_sets = {
        "raw": data["raw"],
        "ica": data["ica"],
        "mwf": data["mwf"],
        "ecmad": data["ecmad_g0.02_coherent"],
    }
    for method, matrix in feature_sets.items():
        model = XGBClassifier(**PARAMS)
        model.fit(matrix, labels, sample_weight=weights)
        model.save_model(MODELS / f"{method}.ubj")
        joblib.dump(model, MODELS / f"{method}.joblib")
        metadata["thresholds"][method] = float(metrics.loc[method, "threshold"])
        metadata["features"][method] = int(matrix.shape[1])
        metadata["models"][method] = f"{method}.ubj"
        print(f"{method}: {matrix.shape[1]} features -> {MODELS / (method + '.ubj')}",
              flush=True)

    # xDAWN: fit spatial filters on the full MDD windows, then train XGBoost
    # on the component features.
    filters = core.fit_xdawn(raw_epochs, labels)
    components = core.apply_xdawn(raw_epochs, filters)
    xdawn_X = core.features_parallel(components, core.xdawn_names(), [],
                                     core.xdawn_pairs(), workers=16)
    model = XGBClassifier(**PARAMS)
    model.fit(xdawn_X, labels, sample_weight=weights)
    model.save_model(MODELS / "xdawn.ubj")
    joblib.dump(model, MODELS / "xdawn.joblib")
    metadata["thresholds"]["xdawn"] = float(metrics.loc["xdawn", "threshold"])
    metadata["features"]["xdawn"] = int(xdawn_X.shape[1])
    metadata["models"]["xdawn"] = "xdawn.ubj"
    metadata["xdawn"] = {
        "components_per_group": core.XDAWN_COMPONENTS,
        "reg": core.XDAWN_REG,
        "names": core.xdawn_names(),
        "pairs": [list(pair) for pair in core.xdawn_pairs()],
    }
    payload = {}
    for index, (matrix, indices) in enumerate(filters):
        payload[f"W{index}"] = matrix.astype(np.float64)
        payload[f"idx{index}"] = np.asarray(indices, dtype=np.int32)
    np.savez_compressed(MODELS / "xdawn_filters.npz", **payload)
    print(f"xdawn: {xdawn_X.shape[1]} features -> {MODELS / 'xdawn.ubj'}",
          flush=True)

    (DEST / "models" / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote", DEST / "models" / "metadata.json")


if __name__ == "__main__":
    main()
