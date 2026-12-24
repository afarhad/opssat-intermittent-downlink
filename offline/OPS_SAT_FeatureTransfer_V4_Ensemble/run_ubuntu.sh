#!/usr/bin/env bash
# OPS_SAT_FeatureTransfer_V4_Ensemble launcher (MLP + HistGB ensemble under the V4 nested-CV protocol).
#   --quick         compile + unit tests + real-data check (V4 fold identity) + 2-epoch smoke + resume + summary
#   --full          full resumable GPU campaign (32 components x 5 folds x 5 seeds = 800 tasks), summary, verify
#   --resume        same as --full (verified tasks are skipped)
#   --summary-only  rebuild all tables from completed runs and verify
# Extra arguments after --full/--resume go to ens_train.py (e.g. --configs MLP_F110_D3 HGB_F110_H450).
# Installs nothing; reads the V4 package/results without modifying them; never touches the official test set.
set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PYTHON:-$ROOT/python/.venv/bin/python}"
RESULTS="$ROOT/opssat_study/results/offline_campaigns/feature_transfer_v4_mlp_histgb_ensemble"
SMOKE="$RESULTS/_smoke_test"
export PYTHONDONTWRITEBYTECODE=1

usage() { sed -n '2,8p' "$0"; }
die() { echo "ERROR: $*" >&2; exit 1; }
trap 'echo "LAUNCHER FAILED (line $LINENO, exit $?)" >&2' ERR
[[ $# -ge 1 ]] || { usage; exit 2; }
MODE="$1"; shift
case "$MODE" in --quick|--full|--resume|--summary-only) ;; -h|--help) usage; exit 0 ;; *) usage; exit 2 ;; esac
[[ -x "$PY" ]] || die "Python interpreter not found: $PY (set PYTHON=/path/to/python)"
"$PY" -c "import torch, sklearn, numpy, pandas, scipy, joblib" || die "Required packages missing in $PY (nothing installed)"
[[ -f "$ROOT/OPS_SAT_FeatureTransfer_V4/train_cv.py" ]] || die "V4 package not found next to this folder"
cd "$HERE"
mkdir -p "$RESULTS/logs"
LOG="$RESULTS/logs/launcher_${MODE#--}_$(date +%Y%m%d_%H%M%S).log"
echo "Interpreter: $PY" | tee -a "$LOG"; echo "Results:     $RESULTS" | tee -a "$LOG"
step() { echo; echo "=== $* ===" | tee -a "$LOG"; }
run() { "$@" 2>&1 | tee -a "$LOG"; }

case "$MODE" in
  --quick)
    step "Compile"
    run "$PY" -m py_compile ens_core.py ens_train.py ens_summarize.py
    step "Unit + end-to-end tests (synthetic data)"
    run "$PY" -m pytest -q -p no:cacheprovider tests
    step "Real-data check: hashes, V4 code, outer folds identical to V4, stop splits (no training)"
    run "$PY" ens_train.py --mode check --project-root "$ROOT"
    step "Smoke: 4 components, 1 fold subset, 1 seed, 2 epochs (with nested inner models)"
    rm -rf "$SMOKE"
    run "$PY" ens_train.py --mode smoke --project-root "$ROOT"
    step "Smoke resume check (must skip all 4 verified tasks)"
    run "$PY" ens_train.py --mode smoke --project-root "$ROOT"
    [[ "$(grep -c 'SKIP (verified complete)' "$SMOKE/training.log")" == 4 ]] || die "resume did not skip completed tasks"
    step "Smoke summary + verification"
    run "$PY" ens_summarize.py --project-root "$ROOT" --out "$SMOKE"
    run "$PY" ens_summarize.py --verify --project-root "$ROOT" --out "$SMOKE"
    echo; echo "QUICK VERIFICATION PASSED. Full campaign NOT started." | tee -a "$LOG"
    ;;
  --full|--resume)
    step "Real-data check"
    run "$PY" ens_train.py --mode check --project-root "$ROOT"
    step "Full campaign (resumable; Ctrl-C is safe, rerun with --resume)"
    run "$PY" ens_train.py --mode full --project-root "$ROOT" "$@"
    step "Summary"
    run "$PY" ens_summarize.py --project-root "$ROOT"
    step "Verification"
    run "$PY" ens_summarize.py --verify --expect-complete --project-root "$ROOT"
    echo; echo "FULL CAMPAIGN COMPLETE: $RESULTS/EXPERIMENT_SUMMARY.md" | tee -a "$LOG"
    ;;
  --summary-only)
    run "$PY" ens_summarize.py --project-root "$ROOT"
    run "$PY" ens_summarize.py --verify --project-root "$ROOT"
    ;;
esac
