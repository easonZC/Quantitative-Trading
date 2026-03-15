#!/usr/bin/env bash
set -euo pipefail

# Historical script retained for reference and occasional manual reruns.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

INTERVAL="${1:-60}"
OUT_LOG="${2:-runtime/logs/maintenance/phase3_final_optuna_monitor.log}"
ACTIVE_PID_FILE="runtime/logs/active/phase3_final_optuna.pid"
LEGACY_PID_FILE="logs/phase3_final_optuna.pid"

mkdir -p "$(dirname "$OUT_LOG")"

while true; do
  bash "$ROOT_DIR/scripts/legacy/check_phase3_final_optuna_status.sh" | tee -a "$OUT_LOG"

  worker_pid="$(tr -d '[:space:]' < "$ACTIVE_PID_FILE" 2>/dev/null || true)"
  if [[ -z "${worker_pid:-}" ]]; then
    worker_pid="$(tr -d '[:space:]' < "$LEGACY_PID_FILE" 2>/dev/null || true)"
  fi
  if [[ -n "${worker_pid:-}" ]] && ps -p "$worker_pid" > /dev/null 2>&1; then
    ps -p "$worker_pid" -o pid=,etimes=,%cpu=,%mem=,rss=,stat=,cmd= | tee -a "$OUT_LOG"
  else
    echo "worker_process=missing" | tee -a "$OUT_LOG"
    break
  fi

  if command -v nvidia-smi > /dev/null 2>&1; then
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu \
      --format=csv,noheader | tee -a "$OUT_LOG"
  fi

  echo "" | tee -a "$OUT_LOG"
  sleep "$INTERVAL"
done
