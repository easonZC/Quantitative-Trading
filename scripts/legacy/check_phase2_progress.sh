#!/usr/bin/env bash
set -euo pipefail

# Historical script retained for reference and occasional manual reruns.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG_DIR="${1:-$ROOT_DIR/runs/history/latest-phase2-comparison}"
LOG_FILE="$LOG_DIR/phase2_matrix_real_timestamped.log"
EVENTS_FILE="$LOG_DIR/phase2_completion_events.log"

if [[ ! -d "$LOG_DIR" ]]; then
  echo "Missing log directory: $LOG_DIR" >&2
  exit 1
fi
if [[ ! -f "$LOG_FILE" ]]; then
  echo "Missing log file: $LOG_FILE" >&2
  exit 1
fi

FOLD_DONE="$(grep -c 'MATRIX_FOLD_DONE' "$LOG_FILE" || true)"
TRIAL_DONE="$(grep -c 'MATRIX_TRIAL ' "$LOG_FILE" || true)"
NOW_UTC="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"

echo "snapshot_utc=$NOW_UTC"
echo "log_dir=$LOG_DIR"
echo "log_file=$LOG_FILE"
echo "events_file=$EVENTS_FILE"
echo "fold_done=$FOLD_DONE"
echo "trial_done=$TRIAL_DONE"

echo ""
echo "recent_completion_events:"
if [[ -f "$EVENTS_FILE" ]]; then
  tail -n 20 "$EVENTS_FILE" || true
else
  echo "(none)"
fi
