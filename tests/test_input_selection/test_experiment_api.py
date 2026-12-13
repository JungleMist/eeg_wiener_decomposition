"""End-to-end contract of the two-input experiment command."""
import json
import subprocess
import sys

import joblib
import mne
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

from eeg_bg.input_selection.dataset import ROOT
from eeg_bg.input_selection.model import predict_records


def test_labeled_manifest_returns_final_subject_metrics(tmp_path):
    config = {
        "extends": str(ROOT / "configs/manifest_input_selection.yaml"),
        "paths": {"results_dir": str(tmp_path / "results")},
        "execution": {"workers": 1},
        "channels": {"standard_19": ["F3", "F4"]},
        "selection": {"pairs": [["F3", "F4"]]},
    }
    cfg = tmp_path / "experiment.yaml"
    cfg.write_text(yaml.safe_dump(config))
    rows = []
    rng = np.random.default_rng(42)
    for i in range(10):
        path = tmp_path / f"{i}_raw.fif"
        raw = mne.io.RawArray(rng.normal(0, 1e-6, (2, 2500)),
                              mne.create_info(["F3", "F4"], 125, "eeg"), verbose=False)
        raw.save(path, verbose=False)
        rows.append(dict(participant_id=f"p{i}", recording_id=f"r{i}", path=path.name,
                         label=i % 2, split="development" if i < 8 else "holdout"))
    manifest = tmp_path / "records.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    process = subprocess.run(
        [sys.executable, "-m", "eeg_bg.ecmad_classifier", "--input", str(manifest), "--config", str(cfg)],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    result = json.loads(process.stdout)
    directory, = (tmp_path / "results" / "runs").iterdir()
    assert result == json.loads((directory / "final_metrics.json").read_text())
    assert result["selected"] == json.loads((directory / "selection.json").read_text())["selected"]
    assert result["n_subjects"] == 2 and result["positives"] == 1
    pred = pd.read_csv(directory / "holdout_predictions.csv")
    metrics = result["metrics"]
    assert metrics["accuracy"] == accuracy_score(pred.label, pred.auto_prediction)
    assert metrics["precision"] == precision_score(pred.label, pred.auto_prediction, zero_division=0)
    assert metrics["recall"] == recall_score(pred.label, pred.auto_prediction)
    assert metrics["auroc"] == roc_auc_score(pred.label, pred.auto)
    bundle = joblib.load(directory / "model.joblib")
    for name, key in [('auto', 'fusion'), ('raw', 'raw_fusion')]:
        vote = result[key]
        assert vote == bundle[key]
        assert vote["strategy"] == "gated_power_law"
        assert vote["bootstrap_samples"] == 2000
        np.testing.assert_allclose(pred[name], vote["power"] * pred[name + "_power"]
                                   + vote["connectivity"] * pred[name + "_connectivity"])
    assert bundle["config"]["channels"]["regional_groups"] == {"prefrontal": ["F3", "F4"]}
    probability = predict_records(bundle, [tmp_path / "8_raw.fif"])["probability"]
    np.testing.assert_allclose(probability, pred.set_index("participant").loc["p8", "auto"])
