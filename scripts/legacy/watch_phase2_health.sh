#!/usr/bin/env bash
set -euo pipefail

# Historical script retained for reference and occasional manual reruns.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <run_dir> <wrapper_pid> [interval_sec]" >&2
  exit 2
fi

RUN_DIR="$1"
WRAPPER_PID="$2"
INTERVAL_SEC="${3:-15}"
STALL_SECONDS="${PHASE2_HEALTH_STALL_SECONDS:-1200}"

LOG_FILE="$RUN_DIR/phase2_matrix_real_timestamped.log"
OUT_FILE="$RUN_DIR/phase2_health_watch.log"
DEBUG_DIR="$RUN_DIR/debug"
mkdir -p "$DEBUG_DIR"

is_alive() {
  kill -0 "$1" 2>/dev/null
}

kill_phase2_tree() {
  local pid="$1"
  if is_alive "$pid"; then
    kill -TERM "$pid" 2>/dev/null || true
  fi
  while IFS= read -r p; do
    [[ -z "$p" ]] && continue
    kill -TERM "$p" 2>/dev/null || true
  done < <(pgrep -f -- "src.train --config conf/train/matrix_18_sac_real.yaml" || true)

  sleep 3

  if is_alive "$pid"; then
    kill -KILL "$pid" 2>/dev/null || true
  fi
  while IFS= read -r p; do
    [[ -z "$p" ]] && continue
    kill -KILL "$p" 2>/dev/null || true
  done < <(pgrep -f -- "src.train --config conf/train/matrix_18_sac_real.yaml" || true)
}

write_debug_snapshot() {
  local reason="$1"
  local ts="$2"
  local snapshot="$DEBUG_DIR/phase2_failure_${ts}.log"
  {
    echo "timestamp_utc=$ts"
    echo "reason=$reason"
    echo "run_dir=$RUN_DIR"
    echo "wrapper_pid=$WRAPPER_PID"
    echo ""
    echo "[nvidia-smi]"
    nvidia-smi --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv,noheader,nounits || true
    echo ""
    echo "[processes]"
    ps -eo pid,ppid,etimes,%cpu,%mem,cmd | rg "phase2_logged_runner.py|src.train --config conf/train/matrix_18_sac_real.yaml|SpawnProcess|monitor_phase2_progress.sh" || true
    echo ""
    echo "[recent_log_tail]"
    tail -n 260 "$LOG_FILE" || true
  } > "$snapshot"
  echo "[$ts] HEALTH_DEBUG_SNAPSHOT path=$snapshot reason=$reason" | tee -a "$OUT_FILE"
}

echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] PHASE2_HEALTH_WATCH_START run_dir=$RUN_DIR wrapper_pid=$WRAPPER_PID interval_sec=$INTERVAL_SEC" | tee -a "$OUT_FILE"

while is_alive "$WRAPPER_PID"; do
  now="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
  now_epoch="$(date +%s)"
  if [[ -f "$LOG_FILE" ]]; then
    last_tail="$(tail -n 320 "$LOG_FILE" || true)"
    if printf '%s\n' "$last_tail" | rg -qi "cuda error: out of memory|cuda out of memory"; then
      echo "[$now] PHASE2_HEALTH_ALERT reason=gpu_oom action=stop_run" | tee -a "$OUT_FILE"
      write_debug_snapshot "gpu_oom" "$now"
      kill_phase2_tree "$WRAPPER_PID"
      echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] PHASE2_HEALTH_WATCH_EXIT stopped_due_to=gpu_oom" | tee -a "$OUT_FILE"
      exit 0
    fi
    if printf '%s\n' "$last_tail" | rg -q "PHASE2_RUNNER_EXIT code=[1-9]"; then
      echo "[$now] PHASE2_HEALTH_ALERT reason=nonzero_exit_detected action=debug_snapshot" | tee -a "$OUT_FILE"
      write_debug_snapshot "nonzero_exit" "$now"
      echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] PHASE2_HEALTH_WATCH_EXIT runner_exit_nonzero" | tee -a "$OUT_FILE"
      exit 0
    fi

    log_mtime_epoch="$(stat -c %Y "$LOG_FILE" 2>/dev/null || echo 0)"
    if [[ "$log_mtime_epoch" -gt 0 ]]; then
      stall_age="$((now_epoch - log_mtime_epoch))"
      if [[ "$stall_age" -ge "$STALL_SECONDS" ]]; then
        echo "[$now] PHASE2_HEALTH_ALERT reason=log_stall stall_age_sec=$stall_age threshold_sec=$STALL_SECONDS action=stop_run" | tee -a "$OUT_FILE"
        write_debug_snapshot "log_stall_${stall_age}s" "$now"
        kill_phase2_tree "$WRAPPER_PID"
        echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] PHASE2_HEALTH_WATCH_EXIT stopped_due_to=log_stall" | tee -a "$OUT_FILE"
        exit 0
      fi
    fi
  fi
  sleep "$INTERVAL_SEC"
done

echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] PHASE2_HEALTH_WATCH_EXIT wrapper_not_alive" | tee -a "$OUT_FILE"
