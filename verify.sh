#!/usr/bin/env bash
# Check the stored results. Needs python/.venv, gcc and g++; no simulator and no GPU. Logs: _verify/
#   bash verify.sh
set -uo pipefail
cd "$(dirname "$0")"; py="${PYTHON:-python/.venv/bin/python}"; mkdir -p _verify; fail=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore

group() {  # runs its commands in parallel and reports each result
  local pids=() names=() i
  while [[ $# -gt 0 ]]; do bash -c "$2" > "_verify/$1.log" 2>&1 & pids+=($!); names+=("$1"); shift 2; done
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then echo "ok      ${names[$i]}"; else echo "FAILED  ${names[$i]} (see _verify/${names[$i]}.log)"; fail=1; fi
  done
}
group cpp_detector      "bash online/ns3_histgb/run.sh --test" \
      online_recompute  "$py analysis/verify/recompute_online.py" \
      offline_values    "$py analysis/verify/values_offline.py" \
      descriptors       "$py analysis/scripts/make_descriptor_appendix.py"
group risk_coverage     "$py analysis/scripts/exp1_risk_coverage.py && $py analysis/scripts/exp1_risk_coverage.py --extra" \
      delivery_table    "$py analysis/scripts/check_delivery_table.py && $py analysis/scripts/exp34_analyze.py" \
      grace_period      "$py analysis/scripts/exp6_grace.py" \
      queue_warnings    "$py analysis/scripts/queue_overflow.py"
group completeness      "$py analysis/scripts/exp34_completeness.py" \
      contact_windows   "$py analysis/scripts/exp4_contact_windows.py" \
      elevation         "$py analysis/scripts/exp4_compare_s6_s1.py" \
      text_numbers      "$py analysis/scripts/manuscript_numbers.py"
group mcu_detector      "$py mcu/tools/check_pc.py" \
      mcu_results       "$py analysis/scripts/exp7_microcontroller.py"
group tables            "$py analysis/scripts/make_result_tables.py" \
      figures           "$py analysis/scripts/make_result_figures.py"
exit $fail
