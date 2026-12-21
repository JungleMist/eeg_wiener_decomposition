#!/usr/bin/env bash
set -euo pipefail

WORKTREE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$WORKTREE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-/home/sujunhang/miniconda3/envs/eeg_pipeline/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python binary not found or not executable: $PYTHON_BIN" >&2
    exit 1
fi

usage() {
    cat <<'EOF'
Usage:
  ./scripts/run_ecmad_branch_benchmark.sh <target> [--smoke]

Targets:
  check      Read-only dataset discovery and split check for all 4 datasets
  ds004584   Run ds004584 benchmark (--stage all --workers 48 --train-threads 8 --layout std18)
  flankers   Run ERP-CORE Flankers benchmark (--stage all --workers 16 --threads 8)
  tuep       Run TUEP benchmark (--stage all --workers 40 --train-threads 8)
  tuab       Run TUAB benchmark (--stage all --workers 56 --train-threads 8)
  compare    Build cross-dataset comparison under results/ecmad_classifier_benchmark/
  all        Run ds004584, flankers, tuep, tuab sequentially, then compare

Options:
  --smoke    Run small stratified smoke subset (writes to *_smoke output dirs)
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 1
fi

TARGET="$1"
shift

SMOKE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --smoke)
            SMOKE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            exit 1
            ;;
    esac
done

# Preflight: ensure eeg_bg resolves from THIS worktree, never from master editable install
"$PYTHON_BIN" - "$WORKTREE_ROOT" <<'PY'
import sys
import eeg_bg

worktree = sys.argv[1]
pkg_path = eeg_bg.__file__ or ""
assert pkg_path.startswith(worktree), f"eeg_bg shadowed by {pkg_path}, expected under {worktree}"
print(f"[preflight] eeg_bg -> {pkg_path}")
PY

LOG_DIR="$WORKTREE_ROOT/results/logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"

run_logged() {
    local name="$1"
    shift
    local log_file="$LOG_DIR/${name}_${STAMP}.log"
    echo "[run] $* (log: $log_file)"
    "$@" 2>&1 | tee "$log_file"
}

run_check() {
    echo "=== [check] ds004584 ==="
    "$PYTHON_BIN" "$WORKTREE_ROOT/scripts/run_ds004584_ecmad_classifier.py" --stage check --layout std18
    echo "=== [check] ERP-CORE Flankers ==="
    "$PYTHON_BIN" "$WORKTREE_ROOT/scripts/run_erpcore_flanker_ecmad_classifier.py" --stage check
    echo "=== [check] TUEP ==="
    "$PYTHON_BIN" "$WORKTREE_ROOT/scripts/run_tuep_ecmad_classifier.py" --stage check
    echo "=== [check] TUAB ==="
    "$PYTHON_BIN" "$WORKTREE_ROOT/scripts/run_tuab_ecmad_classifier.py" --stage check
}

run_ds004584() {
    local args=(--stage all --workers 48 --train-threads 8 --layout std18)
    [[ "$SMOKE" -eq 1 ]] && args+=(--smoke)
    run_logged "ds004584" "$PYTHON_BIN" "$WORKTREE_ROOT/scripts/run_ds004584_ecmad_classifier.py" "${args[@]}"
}

run_flankers() {
    local args=(--stage all --workers 16 --threads 8)
    if [[ "$SMOKE" -eq 1 ]]; then
        args+=(--subjects sub-002 sub-003 sub-004 sub-005 sub-006 sub-007 sub-008 sub-009
              --output-dir "$WORKTREE_ROOT/results/erpcore_flanker_ecmad_classifier_mdd_smoke")
    fi
    run_logged "flankers" "$PYTHON_BIN" "$WORKTREE_ROOT/scripts/run_erpcore_flanker_ecmad_classifier.py" "${args[@]}"
}

run_tuep() {
    local args=(--stage all --workers 40 --train-threads 8)
    [[ "$SMOKE" -eq 1 ]] && args+=(--smoke)
    run_logged "tuep" "$PYTHON_BIN" "$WORKTREE_ROOT/scripts/run_tuep_ecmad_classifier.py" "${args[@]}"
}

run_tuab() {
    local args=(--stage all --workers 56 --train-threads 8)
    [[ "$SMOKE" -eq 1 ]] && args+=(--smoke)
    run_logged "tuab" "$PYTHON_BIN" "$WORKTREE_ROOT/scripts/run_tuab_ecmad_classifier.py" "${args[@]}"
}

run_compare() {
    run_logged "compare" "$PYTHON_BIN" "$WORKTREE_ROOT/scripts/build_ecmad_classifier_comparison.py"
}

cd "$WORKTREE_ROOT"

case "$TARGET" in
    check)
        run_logged "check" run_check
        ;;
    ds004584)
        run_ds004584
        ;;
    flankers)
        run_flankers
        ;;
    tuep)
        run_tuep
        ;;
    tuab)
        run_tuab
        ;;
    compare)
        run_compare
        ;;
    all)
        run_ds004584
        run_flankers
        run_tuep
        run_tuab
        if [[ "$SMOKE" -eq 0 ]]; then
            run_compare
        else
            echo "[info] Skipping compare in --smoke mode (outputs are in *_smoke directories)."
        fi
        ;;
    *)
        echo "Unknown target: $TARGET" >&2
        usage
        exit 1
        ;;
esac
