#!/usr/bin/env bash
# AutoGluon comparison under the HistGB nested-CV protocol (training partition only).
#   ./run.sh --export     step 1, original environment (python/.venv): export the study's fold inputs and verify them
#   ./run.sh --smoke      step 2 check: fold 0, seed 42, one default model per type (incl. the neural nets), 300 s per fit, writes to autogluon_cv/_smoke/
#   ./run.sh --full       step 2: 5 folds x 4 levels = 20 fits, full best_quality portfolio, at most 1 h each; resumable
#   ./run.sh --summary    rebuild the tables from completed fits
#   ./run.sh --cost       step 3: size and single-segment latency of the kept predictor (one thread)
# Extra arguments are passed on, e.g. ./run.sh --full --seeds all   or   ./run.sh --full --trees-only
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PKG/.."                                        # offline/
AG="$PKG/.venv/bin/python"
[ -x "$AG" ] || { echo "AutoGluon environment missing; create it with the three commands at the top of $PKG/requirements.txt"; exit 1; }
mode="${1:-}"; shift || true
case "$mode" in
  --export)  python/.venv/bin/python -u "$PKG/ag_export.py" "$@" ;;
  --smoke)   "$AG" -u "$PKG/ag_cv.py" --smoke "$@" ;;
  --full)    "$AG" -u "$PKG/ag_cv.py" "$@" ;;
  --summary) "$AG" -u "$PKG/ag_cv.py" --summary-only "$@" ;;
  --cost)    "$AG" -u "$PKG/ag_cost.py" "$@" ;;
  *) sed -n '2,8p' "$0"; exit 1 ;;
esac
