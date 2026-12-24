#!/usr/bin/env bash
# OPS-SAT HistGB ground station over ns-3.48/SNS3.
#   bash online/ns3_histgb/run.sh --test        unit tests and C++/Python parity (seconds; no simulator needed)
#   bash online/ns3_histgb/run.sh --smoke       4 scenarios x 1 seed on a 6,200 s horizon
#   bash online/ns3_histgb/run.sh --full [N]    26 runs (S0-S3) on the 42,000 s horizon, N in parallel (default 8)
#   bash online/ns3_histgb/run.sh --aggregate   evaluate the runs of --full
# --smoke and --full need the programs built by simulation/setup_ns3.sh. The published logs in online/results/matrix_v1
# are not touched: --full writes to online/results/matrix_repeat.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
py="${PYTHON:-$root/python/.venv/bin/python}"
full_out="$root/online/results/matrix_repeat"
smoke_out="$root/online/results/_smoke_matrix"

need_programs() {
  for p in opssat-histgb-ground-station opssat-pass-plan; do
    [[ -x "$here/bin/$p" ]] || { echo "missing $here/bin/$p; run simulation/setup_ns3.sh first"; exit 1; }
  done
}

tests() {
  tmp="$(mktemp -d)"
  g++ -std=c++17 -Wall -Wextra -Werror -o "$tmp/core" "$here/tests/test_ground_core.cpp" && "$tmp/core"
  g++ -std=c++17 -O2 -Wall -Wextra -o "$tmp/parity" "$here/tests/test_histgb_parity.cpp"
  mkdir -p "$tmp/parity_out" && "$tmp/parity" "$here" "$tmp/parity_out"
  rm -rf "$tmp"
}

case "${1:-}" in
  --test) tests ;;
  --smoke) need_programs; tests; rm -rf "$smoke_out"
    "$py" "$here/src/run_matrix.py" --out "$smoke_out" --smoke --jobs "${2:-4}"
    "$py" "$here/src/aggregate_matrix.py" --matrix "$smoke_out" ;;
  --full) need_programs; tests
    "$py" "$here/src/run_matrix.py" --out "$full_out" --jobs "${2:-8}"
    "$py" "$here/src/aggregate_matrix.py" --matrix "$full_out" ;;
  --aggregate) "$py" "$here/src/aggregate_matrix.py" --matrix "$full_out" ;;
  *) sed -n '2,8p' "$0"; exit 2 ;;
esac
