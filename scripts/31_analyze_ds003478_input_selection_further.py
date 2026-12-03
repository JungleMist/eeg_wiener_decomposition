#!/usr/bin/env python3
"""Standalone CLI to run further statistical and physiological analyses on ds003478."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import pandas as pd

from eeg_bg.ds003478_further.data_and_signals import (
    cache_all_recordings,
    load_cohort_metadata,
    write_csv,
    write_json,
)
from eeg_bg.ds003478_further.experiments import (
    run_ablation_shap_stage,
    run_audit_stage,
    run_confounders_stage,
    run_nested_cv_stage,
    run_phenotype_stage,
    run_state_run_stage,
)
from eeg_bg.ds003478_further.reporting import build_summary_and_report

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["cache", "audit", "nested_cv", "state_run", "phenotype", "confounders", "ablation_shap", "report", "all"],
        default="all",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("~/Data/ds003478-1.1.0"))
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "results/ds003478_input_selection")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/ds003478_input_selection_further_analysis")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--perm-holdout", type=int, default=30)
    parser.add_argument("--perm-nested-fixed", type=int, default=300)
    parser.add_argument("--perm-nested-select", type=int, default=30)
    args = parser.parse_args()

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    subjects_df, records_df = load_cohort_metadata(args.data_dir)
    write_csv(out_dir / "tables" / "exp0_cohort_metadata.csv", subjects_df)
    write_csv(out_dir / "tables" / "exp0_recordings_inventory.csv", records_df)

    stages = (
        ["cache", "audit", "nested_cv", "state_run", "phenotype", "confounders", "ablation_shap", "report"]
        if args.stage == "all"
        else [args.stage]
    )

    timings_path = out_dir / "timings.json"
    timings = {}
    if timings_path.exists():
        import json
        timings = json.loads(timings_path.read_text())

    audit_path = out_dir / "tables" / "exp0_recording_cache_audit.csv"
    cache_audit_df = pd.read_csv(audit_path) if audit_path.exists() else None

    for step in stages:
        t0 = monotonic()
        print(f"=== Stage: {step} ===", flush=True)
        if step == "cache":
            cache_audit_df = cache_all_recordings(records_df, out_dir, workers=args.workers)
        elif step == "audit":
            if cache_audit_df is None:
                cache_audit_df = pd.read_csv(audit_path)
            run_audit_stage(subjects_df, records_df, cache_audit_df, args.baseline_dir.resolve(), out_dir)
        elif step == "nested_cv":
            run_nested_cv_stage(
                subjects_df,
                records_df,
                out_dir,
                workers=args.workers,
                n_perm_holdout=args.perm_holdout,
                n_perm_nested_fixed=args.perm_nested_fixed,
                n_perm_nested_select=args.perm_nested_select,
            )
        elif step == "state_run":
            run_state_run_stage(subjects_df, records_df, out_dir, workers=args.workers)
        elif step == "phenotype":
            if cache_audit_df is None:
                cache_audit_df = pd.read_csv(audit_path)
            run_phenotype_stage(subjects_df, records_df, cache_audit_df, out_dir)
        elif step == "confounders":
            if cache_audit_df is None:
                cache_audit_df = pd.read_csv(audit_path)
            run_confounders_stage(subjects_df, records_df, cache_audit_df, out_dir)
        elif step == "ablation_shap":
            if cache_audit_df is None:
                cache_audit_df = pd.read_csv(audit_path)
            run_ablation_shap_stage(subjects_df, records_df, cache_audit_df, out_dir, workers=args.workers)
        elif step == "report":
            build_summary_and_report(out_dir, args.baseline_dir.resolve())
        timings[step] = round(monotonic() - t0, 2)
        write_json(timings_path, timings)
        print(f"Stage {step} finished in {timings[step]:.1f}s", flush=True)


if __name__ == "__main__":
    main()
