#!/usr/bin/env bash
# CPU-only reproducible entry point. Raw files are never modified.
set -euo pipefail
umask 077
if [[ $# -lt 1 || $# -gt 2 || "$1" == "--help" ]]; then
    echo "usage: bash scripts/run_icunet_mdd_pair.sh EXPERIMENT_ROOT [check|prepare|features|train|null|controls|boundary|summarize|all]"
    exit 0
fi
source_root="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$1"
root="$(cd "$1" && pwd)"
stage="${2:-all}"
data_root="${EEG_DATA_ROOT:-$HOME/Data}"
workers="${PAIR_WORKERS:-10}"
reference="${PAIR_REFERENCE:-$root/reference}"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$source_root"
command -v conda >/dev/null
cd "$root"
run_pair_python() {
    nice -n 12 conda run --no-capture-output -n eeg_pipeline python -uB "$@"
}
run_pair_module() {
    local module="$1"
    shift
    run_pair_python -m "scripts.icunet_pair.$module" "$@"
}
check_pair_sources() {
    run_pair_python -m pytest "$source_root/tests/test_scripts/test_icunet_pair.py" \
        "$source_root/tests/test_scripts/test_icunet_pair_summary.py" -q -p no:cacheprovider
    run_pair_module source --data "$data_root" --workers "$workers"
    run_pair_module export_audit --workers "$workers"
}
prepare_pair_signals() {
    if [[ -s outputs/audit/waves.json ]]; then
        run_pair_module quality --before-features
        return
    fi
    if [[ ! -f "$reference/outputs/audit/pilot.json" ]]; then
        mkdir -p "$reference"
        for entry in weights inputs; do
            if [[ ! -e "$reference/$entry" ]]; then
                ln -s "$root/$entry" "$reference/$entry"
            fi
        done
        run_pair_module source --root "$reference" --data "$data_root" --workers "$workers"
        run_pair_module separate --root "$reference" --reference --smoke --workers 2
    fi
    run_pair_module separate --smoke --compare "$reference" --workers 3
    run_pair_module features --smoke --workers 3
    run_pair_module numerical
    run_pair_module separate --workers "$workers"
}
prepare_pair_features() {
    run_pair_module quality --before-features
    if [[ ! -e outputs/features/complete.json ]]; then
        run_pair_module features --workers "$workers"
    fi
    run_pair_module quality
    run_pair_module periods --workers "$workers"
    run_pair_module periods --replay --workers "$workers"
}
train_pair_models() {
    run_pair_module quality
    run_pair_module train --stage dev --smoke --workers 4
    run_pair_module train --stage dev --workers "$workers"
    run_pair_module quality
    run_pair_module train --stage test --workers "$workers"
    run_pair_module quality
    run_pair_module sensitivity --workers "$workers"
    run_pair_module strict --workers 5
    run_pair_module readout
    run_pair_module alignment
}
run_pair_null() {
    run_pair_module quality
    run_pair_module train --stage null --workers "$workers"
}
run_pair_controls() {
    run_pair_module probe_signals --smoke --workers 2
    run_pair_module probe_signals --workers "$workers"
    run_pair_module probe_features --workers "$workers"
    run_pair_module probe_analysis
}
run_pair_boundary() {
    if [[ ! -s outputs/middle/receipt.json ]]; then
        run_pair_module middle --workers "$workers"
    fi
    run_pair_module boundary --workers "$workers"
    run_pair_module temporal_alignment
    run_pair_module position --workers "$workers"
    run_pair_module position_stats
}
case "$stage" in
    check) check_pair_sources ;;
    prepare) prepare_pair_signals ;;
    features) prepare_pair_features ;;
    train) train_pair_models ;;
    null) run_pair_null ;;
    controls) run_pair_controls ;;
    boundary) run_pair_boundary ;;
    summarize)
        run_pair_module analysis
        run_pair_module verify_results
        ;;
    all)
        check_pair_sources
        prepare_pair_signals
        prepare_pair_features
        train_pair_models
        run_pair_null
        run_pair_controls
        run_pair_boundary
        run_pair_module analysis
        run_pair_module verify_results
        ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
