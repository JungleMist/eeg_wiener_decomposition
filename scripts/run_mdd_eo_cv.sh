#!/usr/bin/env bash
# Staged driver for the MDD_EO (eye-open) ECMAD 10-fold experiment.
#
# Usage:
#   bash scripts/run_mdd_eo_cv.sh [check|prepare|xgboost|eegnet|summarize|analyze|all]
#
# Environment overrides:
#   PHASES   comma-separated phase gates (default: g0.02,g0.05,g0.1)
#   WORKERS  feature/EDF workers and XGBoost n_jobs (default: 16)
#   EEGNET_WORKERS  EEGNet torch threads; must match any resumed fits (default: 8)
#   DEVICE   EEGNet device: auto|cpu|cuda|mps (default: cuda)
#   GPU      CUDA_VISIBLE_DEVICES value for the EEGNet run (default: 1)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

STAGE="${1:-all}"
PHASES="${PHASES:-g0.02,g0.05,g0.1}"
WORKERS="${WORKERS:-16}"
EEGNET_WORKERS="${EEGNET_WORKERS:-8}"
DEVICE="${DEVICE:-cuda}"
GPU="${GPU:-1}"
OUT="results/mdd_eo_cv"
LOG_DIR="$OUT/logs"
mkdir -p "$LOG_DIR"

run_stage() {
    local name="$1"
    shift
    echo "[$(date '+%F %T')] $name" | tee -a "$LOG_DIR/driver.log"
    conda run -n eeg_pipeline "$@" 2>&1 | tee -a "$LOG_DIR/$name.log"
}

train_common=(python scripts/run_mdd_ec_cv.py --dataset eo
              --phases "$PHASES" --stage train --workers "$WORKERS")

case "$STAGE" in
    check)
        run_stage check python scripts/run_mdd_ec_cv.py --dataset eo \
            --phases "$PHASES" --stage check --workers "$WORKERS"
        ;;
    prepare)
        run_stage prepare python scripts/run_mdd_ec_cv.py --dataset eo \
            --phases "$PHASES" --stage prepare --workers "$WORKERS"
        ;;
    xgboost)
        run_stage train_xgboost "${train_common[@]}" --method xgboost --device cpu
        ;;
    eegnet)
        CUDA_VISIBLE_DEVICES="$GPU" run_stage train_eegnet \
            python scripts/run_mdd_ec_cv.py --dataset eo --phases "$PHASES" \
            --stage train --workers "$EEGNET_WORKERS" --method eegnet --device "$DEVICE"
        ;;
    summarize)
        run_stage summarize python scripts/run_mdd_ec_cv.py --dataset eo \
            --phases "$PHASES" --stage summarize --workers "$WORKERS"
        ;;
    analyze)
        run_stage analyze python scripts/analyze_mdd_ec_cv.py \
            --output "$OUT" --workers "$WORKERS"
        ;;
    all)
        bash "$0" check
        bash "$0" prepare
        bash "$0" xgboost
        bash "$0" eegnet
        bash "$0" summarize
        bash "$0" analyze
        ;;
    *)
        echo "Unknown stage: $STAGE" >&2
        exit 2
        ;;
esac
