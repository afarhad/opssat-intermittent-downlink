#!/usr/bin/env bash
# OPS_SAT_HistGB_Study launcher.
#   --quick    compile + unit tests + real-data smoke of all three phases (pseudo-test; official test labels NOT read)
#   --cv       phase 1: HistGB grid + tree-ensemble family under V4 nested CV, summary, LOCKED_FINAL.json, verify
#   --test     phase 2 (locked HistGB + family, all 1,594 segments) and phase 3 (user's earlier models, sota recipe):
#              train + SEAL each, then score each ONCE on the official test, then verify
#   --full     --cv followed by --test
#   --verify   re-check phase 1 and both test parts (no training or scoring)
# Exits non-zero on any failure. Installs nothing; never modifies V4, ensemble, sota_supervised_v1 results or the data.
set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PYTHON:-$ROOT/python/.venv/bin/python}"
RESULTS="$ROOT/opssat_study/results/offline_campaigns/histgb_study"
export PYTHONDONTWRITEBYTECODE=1

usage() { sed -n '2,8p' "$0"; }
die() { echo "ERROR: $*" >&2; exit 1; }
trap 'echo "LAUNCHER FAILED (line $LINENO, exit $?)" >&2' ERR

[[ $# -ge 1 ]] || { usage; exit 2; }
MODE="$1"; shift
case "$MODE" in --quick|--cv|--test|--full|--verify) ;; -h|--help) usage; exit 0 ;; *) usage; exit 2 ;; esac
[[ -x "$PY" ]] || die "Python interpreter not found: $PY"
"$PY" -c "import torch, sklearn, scipy, xgboost, lightgbm, catboost, joblib" || die "Required packages missing (nothing installed)"
for d in OPS_SAT_FeatureTransfer_V4 OPS_SAT_FeatureTransfer_V4_Ensemble OPS_SAT_FeatureTransfer_V4_OfficialTest OPS_SAT_SOTA_RECOVERY; do
  [[ -d "$ROOT/$d" ]] || die "$d not found next to this folder"
done
cd "$HERE"
mkdir -p "$RESULTS/logs"
LOG="$RESULTS/logs/launcher_${MODE#--}_$(date +%Y%m%d_%H%M%S).log"
echo "Interpreter: $PY" | tee -a "$LOG"
echo "Results:     $RESULTS" | tee -a "$LOG"
step() { echo; echo "=== $* ===" | tee -a "$LOG"; }
run() { "$@" 2>&1 | tee -a "$LOG"; }

phase_cv() {
  step "Phase 1: V4 nested CV (training partition only; resumable, rerun --cv after Ctrl-C)"
  run "$PY" hs_cv.py --project-root "$ROOT"
  run "$PY" hs_cv.py --verify --project-root "$ROOT"
  echo "Phase 1 report: $RESULTS/cv/CV_SUMMARY.md" | tee -a "$LOG"
}
phase_test() {
  for part in histgb sota; do
    step "Phase test/$part: train + SEAL (official-test labels not read)"
    run "$PY" hs_test.py --part "$part" --train --project-root "$ROOT"
    step "Phase test/$part: one-shot official-test evaluation"
    run "$PY" hs_test.py --part "$part" --evaluate --project-root "$ROOT"
    run "$PY" hs_test.py --part "$part" --verify --project-root "$ROOT"
  done
  echo "Reports: $RESULTS/test_histgb/test_results/TEST_SUMMARY.md and $RESULTS/test_sota/test_results/TEST_SUMMARY.md" | tee -a "$LOG"
}

case "$MODE" in
  --quick)
    step "Compile"
    run "$PY" -m py_compile hs_core.py hs_cv.py hs_test.py
    step "Unit tests"
    run "$PY" -m pytest -q -p no:cacheprovider tests
    step "Smoke phase 1 (fold-0 subset, 4 configurations)"
    rm -rf "$RESULTS/cv/_smoke_test"
    run "$PY" hs_cv.py --smoke --project-root "$ROOT"
    step "Smoke phase 1 resume (must skip all 4 tasks)"
    run "$PY" hs_cv.py --smoke --project-root "$ROOT"
    [[ "$(grep -c 'SKIP (verified complete)' "$RESULTS/cv/_smoke_test/training.log")" == 4 ]] || die "resume did not skip"
    run "$PY" hs_cv.py --smoke --verify --project-root "$ROOT"
    for part in histgb sota; do
      step "Smoke test/$part on a pseudo-test of training rows (official test labels NOT read)"
      run "$PY" hs_test.py --part "$part" --train --smoke --project-root "$ROOT"
      run "$PY" hs_test.py --part "$part" --evaluate --smoke --n-boot 200 --project-root "$ROOT"
      run "$PY" hs_test.py --part "$part" --verify --smoke --project-root "$ROOT"
    done
    echo; echo "QUICK VERIFICATION PASSED. Official test NOT evaluated." | tee -a "$LOG"
    ;;
  --cv)   phase_cv ;;
  --test) phase_test ;;
  --full) phase_cv; phase_test ;;
  --verify)
    run "$PY" hs_cv.py --verify --project-root "$ROOT"
    run "$PY" hs_test.py --part histgb --verify --project-root "$ROOT"
    run "$PY" hs_test.py --part sota --verify --project-root "$ROOT"
    ;;
esac
