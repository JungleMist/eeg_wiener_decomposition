"""Run the ECMAD input-selection experiment and return final binary classification metrics."""

import argparse
from contextlib import redirect_stdout
import fcntl
import json
from pathlib import Path
import sys
from time import monotonic

from eeg_bg.config.settings import load_config
from eeg_bg.input_selection.dataset import fingerprint, inventory, prepare, write_csv, write_json
from eeg_bg.input_selection.model import evaluate, fit, select
from eeg_bg.input_selection.regions import resolve_group_config


def _final_metrics(out):
    evaluation = json.loads((out / "holdout_metrics.json").read_text())
    selection = json.loads((out / "selection.json").read_text())
    scores = evaluation["metrics"]["auto"].copy()
    tn, fp, fn, tp = (scores.pop(key) for key in ("tn", "fp", "fn", "tp"))
    scores.update(
        accuracy=(tp + tn) / evaluation["n_subjects"],
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=scores["sensitivity"],
        auroc_ci95=evaluation["ci95"]["auto"],
        confusion_matrix={"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    )
    return {
        "selected": selection["selected"],
        "fusion": selection["fusion"],
        "raw_fusion": selection.get("raw_fusion", selection["fusion"]),
        "n_subjects": evaluation["n_subjects"],
        "positives": evaluation["positives"],
        "metrics": scores,
    }


def run_stages(loaded, data, out, stage, workers, smoke=False, *, isolate=False):
    """Shared orchestration for the packaged experiment and the staged research CLI."""
    if workers < 1:
        raise ValueError("workers must be positive")
    cfg = {name: loaded[name] for name in ("selection", "channels", "wiener", "preprocessing")}
    cfg = resolve_group_config(cfg)
    records = inventory(cfg, data.expanduser().resolve(), smoke)
    manifest = fingerprint(cfg, records, smoke)
    run_id = manifest["id"]
    if isolate:
        out = out / "runs" / run_id
    out.mkdir(exist_ok=True, parents=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / "run_manifest.json"
        if path.exists() and json.loads(path.read_text())["id"] != run_id:
            raise ValueError("Run inputs or implementation changed. Choose a new --output-dir.")
        write_json(path, manifest)
        write_csv(out / "recordings.csv", records)
        subjects = records[["participant_id", "label", "split", "fold"]].drop_duplicates()
        write_csv(out / "splits.csv", subjects.sort_values("participant_id"))
        timings = out / "timings.json"
        times = json.loads(timings.read_text()) if timings.exists() else {}
        stages = ("prepare", "select", "fit", "evaluate") if stage == "all" else (stage,)
        result = None
        for step in stages:
            start = monotonic()
            print(f"Starting {step}", flush=True)
            if step == "prepare":
                prepare(cfg, records, out, run_id, workers)
            elif step == "select":
                select(cfg, records, out, run_id)
            elif step == "fit":
                fit(cfg, records, out, run_id)
            elif step == "evaluate":
                evaluate(cfg, records, out, run_id, workers, smoke)
                result = _final_metrics(out)
                write_json(out / "final_metrics.json", result)
            else:
                raise ValueError(f"Unknown experiment stage: {step}")
            times[step] = monotonic() - start
            write_json(timings, times)
            print(f"{step} completed in {times[step]:.1f}s", flush=True)
        if result is not None:
            print(f"Metrics saved to {out / 'final_metrics.json'}", flush=True)
        return result


def run_experiment(input_path: str | Path, config_path: str | Path) -> dict:
    """Select inputs, fit XGBoost, and return subject-level holdout metrics.

    input_path is a labeled recording manifest or dataset root, according to the
    YAML adapter. The YAML paths.results_dir is the base for per-run artifacts.
    """
    cfg = load_config(Path(config_path).expanduser())
    workers = cfg.get("execution", {}).get("workers", 4)
    if type(workers) is not int or workers < 1:
        raise ValueError("execution.workers must be a positive integer")
    return run_stages(cfg, Path(input_path), Path(cfg["paths"]["results_dir"]),
                      "all", workers, isolate=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Labeled CSV or dataset root")
    parser.add_argument("--config", required=True, type=Path, help="Experiment YAML")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        result = run_experiment(args.input, args.config)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
