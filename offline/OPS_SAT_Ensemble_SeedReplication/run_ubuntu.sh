#!/usr/bin/env bash
# OPS_SAT_Ensemble_SeedReplication launcher (5-seed official-test replication of the locked MLP + HistGB recipe).
#   --quick     compile + unit tests + real-data preflight + 2-epoch smoke (pseudo-test, NO official test labels)
#   --train     phase 1: retrain the locked recipe with seeds 42, 1, 7, 123, 2024; θ on dev-validation; SEAL
#   --evaluate  phase 2: verify the seal, score the sealed models ONCE on the 529 official test segments, verify
#   --full      --train followed by --evaluate
#   --verify    re-check the seal and the logged evaluation outputs (no scoring)
# Exits non-zero on any failure. Installs nothing; never modifies sota_supervised_v1, the V4 results or the dataset.
set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PYTHON:-$ROOT/python/.venv/bin/python}"
RESULTS="$ROOT/opssat_study/results/offline_campaigns/ensemble_seed_replication_official_test"
SMOKE="$RESULTS/_smoke_test"
export PYTHONDONTWRITEBYTECODE=1

usage() { sed -n '2,8p' "$0"; }
die() { echo "ERROR: $*" >&2; exit 1; }
trap 'echo "LAUNCHER FAILED (line $LINENO, exit $?)" >&2' ERR

[[ $# -ge 1 ]] || { usage; exit 2; }
MODE="$1"; shift
case "$MODE" in --quick|--train|--evaluate|--full|--verify) ;; -h|--help) usage; exit 0 ;; *) usage; exit 2 ;; esac

[[ -x "$PY" ]] || die "Python interpreter not found: $PY (set PYTHON=/path/to/python)"
"$PY" -c "import torch, sklearn, scipy, numpy, pandas, joblib" || die "Required packages missing in $PY (nothing was installed)"
[[ -f "$ROOT/OPS_SAT_SOTA_RECOVERY/sota_recovery/train.py" ]] || die "OPS_SAT_SOTA_RECOVERY not found next to this folder"
[[ -f "$ROOT/opssat_study/results/sota_supervised_v1/locked_selection.json" ]] || die "locked run sota_supervised_v1 not found"
cd "$HERE"
mkdir -p "$RESULTS/logs"
LOG="$RESULTS/logs/launcher_${MODE#--}_$(date +%Y%m%d_%H%M%S).log"
echo "Interpreter: $PY" | tee -a "$LOG"
echo "Results:     $RESULTS" | tee -a "$LOG"

step() { echo; echo "=== $* ===" | tee -a "$LOG"; }
run() { "$@" 2>&1 | tee -a "$LOG"; }

phase_train() {
  step "Preflight (official-test labels are not read)"
  run "$PY" rep_train.py --preflight --project-root "$ROOT"
  step "Phase 1: 5 seeds x (MLP + HistGB) on development-training, θ on development-validation, then SEAL"
  run "$PY" rep_train.py --project-root "$ROOT" "$@"
}
phase_eval() {
  step "Phase 2: one-shot official-test evaluation of the sealed models"
  run "$PY" rep_evaluate.py --project-root "$ROOT" "$@"
  step "Verification"
  run "$PY" rep_evaluate.py --verify --project-root "$ROOT"
  echo; echo "Results: $RESULTS/test_results/REPLICATION_SUMMARY.md" | tee -a "$LOG"
}

case "$MODE" in
  --quick)
    step "Compile"
    run "$PY" -m py_compile rep_core.py rep_train.py rep_evaluate.py
    step "Unit + end-to-end tests (synthetic data)"
    run "$PY" -m pytest -q -p no:cacheprovider tests
    step "Real-data preflight"
    run "$PY" rep_train.py --preflight --project-root "$ROOT"
    step "Smoke phase 1: seed 42, 2 epochs, 192 development-training rows"
    rm -rf "$SMOKE"
    run "$PY" rep_train.py --smoke --project-root "$ROOT"
    step "Smoke resume check (must skip the verified seed)"
    run "$PY" rep_train.py --smoke --project-root "$ROOT"
    [[ "$(grep -c 'SKIP (verified complete)' "$SMOKE/training.log")" == 1 ]] || die "resume did not skip the completed smoke seed"
    step "Smoke phase 2 on a pseudo-test of 96 development-training rows (official test labels NOT read)"
    run "$PY" rep_evaluate.py --smoke --project-root "$ROOT" --n-boot 200
    run "$PY" rep_evaluate.py --smoke --verify --project-root "$ROOT"
    echo; echo "QUICK VERIFICATION PASSED. Official test NOT evaluated." | tee -a "$LOG"
    ;;
  --train)    phase_train "$@" ;;
  --evaluate) phase_eval "$@" ;;
  --full)     phase_train; phase_eval "$@" ;;
  --verify)   run "$PY" rep_evaluate.py --verify --project-root "$ROOT" ;;
esac
