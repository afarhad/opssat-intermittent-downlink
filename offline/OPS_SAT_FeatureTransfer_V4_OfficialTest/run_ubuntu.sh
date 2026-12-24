#!/usr/bin/env bash
# OPS_SAT_FeatureTransfer_V4_OfficialTest launcher.
#   --quick     compile + unit tests + real-data preflight + 2-epoch smoke (pseudo-test, NO official test labels)
#   --train     phase 1: refit the 7 pre-declared models x 5 seeds on all 1,594 training segments, then SEAL
#   --evaluate  phase 2: verify the seal, score the sealed models ONCE on the 529 official test segments, verify
#   --full      --train followed by --evaluate
#   --verify    re-check the seal and the logged evaluation outputs (no scoring)
# Exits non-zero on any failure. Installs nothing; does not modify the V4 package, its results or the dataset.
set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PYTHON:-$ROOT/python/.venv/bin/python}"
RESULTS="$ROOT/opssat_study/results/offline_campaigns/feature_transfer_fc_ops_v4_official_test"
SMOKE="$RESULTS/_smoke_test"
export PYTHONDONTWRITEBYTECODE=1

usage() { sed -n '2,8p' "$0"; }
die() { echo "ERROR: $*" >&2; exit 1; }
trap 'echo "LAUNCHER FAILED (line $LINENO, exit $?)" >&2' ERR

[[ $# -ge 1 ]] || { usage; exit 2; }
MODE="$1"; shift
case "$MODE" in --quick|--train|--evaluate|--full|--verify) ;; -h|--help) usage; exit 0 ;; *) usage; exit 2 ;; esac

[[ -x "$PY" ]] || die "Python interpreter not found: $PY (set PYTHON=/path/to/python)"
"$PY" -c "import torch, sklearn, numpy, pandas, joblib" || die "Required packages missing in $PY (nothing was installed)"
[[ -f "$ROOT/OPS_SAT_FeatureTransfer_V4/train_cv.py" ]] || die "V4 package not found next to this folder"
cd "$HERE"
mkdir -p "$RESULTS/logs"
LOG="$RESULTS/logs/launcher_${MODE#--}_$(date +%Y%m%d_%H%M%S).log"
echo "Interpreter: $PY" | tee -a "$LOG"
echo "Results:     $RESULTS" | tee -a "$LOG"

step() { echo; echo "=== $* ===" | tee -a "$LOG"; }
run() { "$@" 2>&1 | tee -a "$LOG"; }

phase_train() {
  step "Preflight (no official-test labels are read)"
  run "$PY" ot_train.py --preflight --project-root "$ROOT"
  step "Phase 1: refit on all training segments + seal (resumable; Ctrl-C is safe, rerun --train)"
  run "$PY" ot_train.py --project-root "$ROOT" "$@"
}
phase_eval() {
  step "Phase 2: one-shot official-test evaluation of the sealed models"
  run "$PY" ot_evaluate.py --project-root "$ROOT" "$@"
  step "Verification"
  run "$PY" ot_evaluate.py --verify --project-root "$ROOT"
  echo; echo "Results: $RESULTS/test_results/TEST_SUMMARY.md" | tee -a "$LOG"
}

case "$MODE" in
  --quick)
    step "Compile"
    run "$PY" -m py_compile ot_core.py ot_train.py ot_evaluate.py build_workbook.py
    step "Unit + end-to-end tests (synthetic data)"
    run "$PY" -m pytest -q -p no:cacheprovider tests
    step "Real-data preflight"
    run "$PY" ot_train.py --preflight --project-root "$ROOT"
    step "Smoke phase 1: FCNN_18 + OPS_110, 1 seed, 2 epochs, 192 training rows"
    rm -rf "$SMOKE"
    run "$PY" ot_train.py --smoke --project-root "$ROOT"
    step "Smoke resume check (must skip both verified tasks)"
    run "$PY" ot_train.py --smoke --project-root "$ROOT"
    [[ "$(grep -c 'SKIP (verified complete)' "$SMOKE/training.log")" == 2 ]] || die "resume did not skip completed smoke tasks"
    step "Smoke phase 2 on a pseudo-test of 96 TRAINING rows (official test labels NOT read)"
    run "$PY" ot_evaluate.py --smoke --project-root "$ROOT" --n-boot 200
    run "$PY" ot_evaluate.py --smoke --verify --project-root "$ROOT"
    echo; echo "QUICK VERIFICATION PASSED. Official test NOT evaluated." | tee -a "$LOG"
    ;;
  --train)    phase_train "$@" ;;
  --evaluate) phase_eval "$@" ;;
  --full)     phase_train; phase_eval "$@" ;;
  --verify)   run "$PY" ot_evaluate.py --verify --project-root "$ROOT" ;;
esac
