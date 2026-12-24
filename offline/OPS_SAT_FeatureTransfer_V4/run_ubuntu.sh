#!/usr/bin/env bash
# OPS_SAT_FeatureTransfer_V4_NestedCV launcher.
#   --quick         compile + source audit + preflight + unit tests + 2-epoch smoke (never full training)
#   --full          preflight gate, then the full resumable campaign, summary and verification
#   --resume        same as --full (completed, verified tasks are skipped)
#   --summary-only  rebuild tables/figures/LaTeX from completed tasks and verify
# Extra arguments after the mode are forwarded to train_cv.py (e.g. --nested-scope primary).
# Exits non-zero on any failure. Installs nothing; does not touch CUDA, drivers, ns-3 or datasets.
set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PYTHON:-$ROOT/python/.venv/bin/python}"
RESULTS="$ROOT/opssat_study/results/offline_campaigns/feature_transfer_fc_ops_v4_nested_cv"
SMOKE="$RESULTS/_smoke_test"

usage() { sed -n '2,9p' "$0"; }
die() { echo "ERROR: $*" >&2; exit 1; }
trap 'echo "LAUNCHER FAILED (line $LINENO, exit $?)" >&2' ERR

[[ $# -ge 1 ]] || { usage; exit 2; }
MODE="$1"; shift
case "$MODE" in --quick|--full|--resume|--summary-only) ;; -h|--help) usage; exit 0 ;; *) usage; exit 2 ;; esac

[[ -x "$PY" ]] || die "Python interpreter not found: $PY (set PYTHON=/path/to/python)"
"$PY" -c "import torch, sklearn, numpy, pandas, scipy, matplotlib, joblib" \
  || die "Required packages missing in $PY (nothing was installed)"
cd "$HERE"
mkdir -p "$RESULTS/logs"
LOG="$RESULTS/logs/launcher_${MODE#--}_$(date +%Y%m%d_%H%M%S).log"
echo "Interpreter: $PY" | tee -a "$LOG"
echo "Project:     $ROOT" | tee -a "$LOG"
echo "Results:     $RESULTS" | tee -a "$LOG"

step() { echo; echo "=== $* ===" | tee -a "$LOG"; }
run() { "$@" 2>&1 | tee -a "$LOG"; }

compile_all() {
  step "Compile all modules (py_compile)"
  run "$PY" - <<'EOF'
import py_compile, pathlib, sys
bad = 0
for p in sorted(pathlib.Path('.').rglob('*.py')):
    try:
        py_compile.compile(str(p), doraise=True)
    except py_compile.PyCompileError as e:
        print('COMPILE FAIL', p, e); bad += 1
print('compiled OK' if not bad else f'{bad} failures'); sys.exit(1 if bad else 0)
EOF
}

case "$MODE" in
  --quick)
    compile_all
    step "Source audit + unit tests (synthetic data)"
    run "$PY" -m pytest -q -p no:cacheprovider tests
    step "Real-data preflight"
    run "$PY" preflight.py --project-root "$ROOT"
    step "Smoke training: FCNN_18 + OPS_110, 1 fold, 1 seed, 2 epochs, small subset"
    rm -rf "$SMOKE"
    run "$PY" train_cv.py --mode smoke --project-root "$ROOT" --epochs 2 --out "$SMOKE"
    step "Smoke resume check (must skip both verified tasks)"
    run "$PY" train_cv.py --mode smoke --project-root "$ROOT" --epochs 2 --out "$SMOKE"
    grep -c "SKIP (verified complete)" "$SMOKE/training.log" | grep -qx 2 || die "resume did not skip completed smoke tasks"
    step "Smoke summary + verification"
    run "$PY" summarize.py --project-root "$ROOT" --out "$SMOKE"
    run "$PY" verify_campaign.py --project-root "$ROOT" --out "$SMOKE"
    echo; echo "QUICK VERIFICATION PASSED. Full campaign NOT started." | tee -a "$LOG"
    ;;
  --full|--resume)
    compile_all
    step "Preflight gate"
    run "$PY" preflight.py --project-root "$ROOT"
    step "Full campaign (resumable; Ctrl-C is safe, rerun with --resume)"
    run "$PY" train_cv.py --mode full --project-root "$ROOT" "$@"
    step "Summary"
    run "$PY" summarize.py --project-root "$ROOT"
    step "Verification"
    run "$PY" verify_campaign.py --project-root "$ROOT" --expect-complete
    echo; echo "FULL CAMPAIGN COMPLETE: $RESULTS" | tee -a "$LOG"
    ;;
  --summary-only)
    step "Summary"
    run "$PY" summarize.py --project-root "$ROOT"
    step "Verification"
    run "$PY" verify_campaign.py --project-root "$ROOT"
    ;;
esac
