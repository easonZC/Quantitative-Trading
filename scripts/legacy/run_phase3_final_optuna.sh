#!/usr/bin/env bash
set -euo pipefail

# Historical script retained for reference and occasional manual reruns.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

ACTIVE_LOG_DIR="runtime/logs/active"
LEGACY_LOG_DIR="logs"

mkdir -p "$ACTIVE_LOG_DIR"

PID_FILE="$ACTIVE_LOG_DIR/phase3_final_optuna.pid"
LOGPATH_FILE="$ACTIVE_LOG_DIR/phase3_final_optuna.logpath"
TIMESTAMP="$(date -u +%Y%m%d-%H%M%S)"
LOG_PATH="$ACTIVE_LOG_DIR/phase3_final_optuna_${TIMESTAMP}.log"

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

# Keep the old path family readable while maintenance scripts migrate.
mkdir -p "$LEGACY_LOG_DIR"
printf '%s\n' "$worker_pid" > "$LEGACY_LOG_DIR/phase3_final_optuna.pid"
printf '%s\n' "$LOG_PATH" > "$LEGACY_LOG_DIR/phase3_final_optuna.logpath"

printf 'PID=%s\nLOG=%s\n' "$worker_pid" "$LOG_PATH"
