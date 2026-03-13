#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

mkdir -p logs

PID_FILE="logs/phase3_final_optuna.pid"
LOGPATH_FILE="logs/phase3_final_optuna.logpath"
TIMESTAMP="$(date -u +%Y%m%d-%H%M%S)"
LOG_PATH="logs/phase3_final_optuna_${TIMESTAMP}.log"

if [[ -f "$PID_FILE" ]]; then
  existing_pid="$(tr -d '[:space:]' < "$PID_FILE")"
  if [[ -n "${existing_pid:-}" ]] && ps -p "$existing_pid" > /dev/null 2>&1; then
    echo "Phase 3-2 already running with pid=$existing_pid"
    exit 1
  fi
fi

if [[ ! -x "$ROOT_DIR/.phase3-py311/bin/python" ]]; then
  echo "Missing executable: $ROOT_DIR/.phase3-py311/bin/python" >&2
  exit 1
fi

nohup "$ROOT_DIR/.phase3-py311/bin/python" -u -m src.train \
  --config conf/train/final_optuna_tuning_real.yaml \
  > "$LOG_PATH" 2>&1 &
worker_pid="$!"

printf '%s\n' "$worker_pid" > "$PID_FILE"
printf '%s\n' "$LOG_PATH" > "$LOGPATH_FILE"

printf 'PID=%s\nLOG=%s\n' "$worker_pid" "$LOG_PATH"
