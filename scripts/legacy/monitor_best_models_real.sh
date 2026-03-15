#!/usr/bin/env bash
set -euo pipefail

# Historical script retained for reference and occasional manual reruns.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

if [[ $# -lt 3 || $# -gt 4 ]]; then
  cat <<'EOF'
usage: monitor_best_models_real.sh <launch_log> <pipeline_log> <out_log> [interval_sec]

This legacy helper no longer ships with default history-path inputs.
Pass explicit paths when using it for manual archaeology.
EOF
  exit 2
fi

LAUNCH_LOG="$1"
PIPELINE_LOG="$2"
OUT_LOG="$3"
INTERVAL="${4:-60}"

while true; do
  ts="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
  line="[$ts]"

  run_py_pid="$(ps -ef | rg "python -m src.train --config" | rg -v rg | awk '{print $2}' | tr '\n' ',' | sed 's/,$//' || true)"
  run_py_status=""
  if [[ -n "$run_py_pid" ]]; then
    run_py_status="$(ps -p ${run_py_pid%%,*} -o etime=,%cpu=,%mem=,cmd= | tr -s ' ' | sed 's/^ //')"
  fi

  matrix_trial_count="0"
  matrix_done_count="0"
  if [[ -f "$LAUNCH_LOG" ]]; then
    matrix_trial_count="$(rg -c "MATRIX_TRIAL" "$LAUNCH_LOG" 2>/dev/null || true)"
    matrix_done_count="$(rg -c "MATRIX_DONE" "$LAUNCH_LOG" 2>/dev/null || true)"
    matrix_trial_count="${matrix_trial_count:-0}"
    matrix_done_count="${matrix_done_count:-0}"
  fi

  baseline_mode="missing"
  best_mode="missing"
  if [[ -f baseline_models/baseline_report.json ]]; then
    baseline_mode="$(python - <<'PY'
import json
j=json.load(open('baseline_models/baseline_report.json'))
print(j.get('manifest',{}).get('run_mode','<none>'))
PY
)"
  fi
  if [[ -f best_models/best_models_report.json ]]; then
    best_mode="$(python - <<'PY'
import json
j=json.load(open('best_models/best_models_report.json'))
print(j.get('manifest',{}).get('run_mode','<none>'))
PY
)"
  fi

  latest_stage=""
  if [[ -f "$PIPELINE_LOG" ]]; then
    latest_stage="$(tail -n 1 "$PIPELINE_LOG" | tr -d '\n')"
  fi

  echo "$line pids=${run_py_pid:-none} status='${run_py_status:-none}' matrix_trial=${matrix_trial_count} matrix_done=${matrix_done_count} baseline_mode=${baseline_mode} best_mode=${best_mode} stage='${latest_stage:-none}'" | tee -a "$OUT_LOG"
  sleep "$INTERVAL"
done
