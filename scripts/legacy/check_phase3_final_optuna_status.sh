#!/usr/bin/env bash
set -euo pipefail

# Historical script retained for reference and occasional manual reruns.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

ACTIVE_LOG_DIR="runtime/logs/active"
LEGACY_LOG_DIR="logs"
PID_FILE="$ACTIVE_LOG_DIR/phase3_final_optuna.pid"
LOGPATH_FILE="$ACTIVE_LOG_DIR/phase3_final_optuna.logpath"
LEGACY_PID_FILE="$LEGACY_LOG_DIR/phase3_final_optuna.pid"
LEGACY_LOGPATH_FILE="$LEGACY_LOG_DIR/phase3_final_optuna.logpath"

read_trimmed_file() {
  local path="$1"
  if [[ -f "$path" ]]; then
    tr -d '[:space:]' < "$path"
  fi
}

resolve_worker_pid() {
  local pid="$1"
  if [[ -z "$pid" ]] || ! ps -p "$pid" > /dev/null 2>&1; then
    return 1
  fi

  local cmd
  cmd="$(ps -p "$pid" -o cmd=)"
  if [[ "$cmd" == *"src.train --config conf/train/final_optuna_tuning_real.yaml"* ]]; then
    printf '%s\n' "$pid"
    return 0
  fi

  local children
  children="$(cat "/proc/$pid/task/$pid/children" 2>/dev/null || true)"
  for child in $children; do
    if ps -p "$child" > /dev/null 2>&1; then
      local child_cmd
      child_cmd="$(ps -p "$child" -o cmd=)"
      if [[ "$child_cmd" == *"src.train --config conf/train/final_optuna_tuning_real.yaml"* ]]; then
        printf '%s\n' "$child"
        return 0
      fi
    fi
  done

  return 1
}

pid_value="$(read_trimmed_file "$PID_FILE")"
if [[ -z "${pid_value:-}" ]]; then
  pid_value="$(read_trimmed_file "$LEGACY_PID_FILE")"
fi

log_path="$(read_trimmed_file "$LOGPATH_FILE")"
if [[ -z "${log_path:-}" ]]; then
  log_path="$(read_trimmed_file "$LEGACY_LOGPATH_FILE")"
fi
worker_pid=""
worker_alive="0"

if worker_pid="$(resolve_worker_pid "${pid_value:-}")"; then
  worker_alive="1"
fi

if [[ -z "${log_path:-}" || ! -f "$log_path" ]]; then
  latest_log="$(ls -1t "$ACTIVE_LOG_DIR"/phase3_final_optuna_*.log "$LEGACY_LOG_DIR"/phase3_final_optuna_*.log 2>/dev/null | head -n 1 || true)"
  if [[ -n "${latest_log:-}" ]]; then
    log_path="$latest_log"
  fi
fi

latest_run_dir="$(find runs/final_optuna -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -n 1 || true)"

python - "$ROOT_DIR" "$pid_value" "$worker_pid" "$worker_alive" "$log_path" "$latest_run_dir" <<'PY'
import json
import pathlib
import sys
from datetime import datetime, timezone

root_dir = pathlib.Path(sys.argv[1])
pid_value = sys.argv[2]
worker_pid = sys.argv[3]
worker_alive = sys.argv[4] == "1"
log_path_arg = sys.argv[5]
run_dir_arg = sys.argv[6]

def print_kv(key, value):
    print(f"{key}={value}")

print_kv("snapshot_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
print_kv("status_file_pid", pid_value or "missing")
print_kv("worker_pid", worker_pid or "missing")
print_kv("worker_alive", int(worker_alive))

log_path = pathlib.Path(log_path_arg) if log_path_arg else None
if log_path and log_path.exists():
    stat = log_path.stat()
    print_kv("log_path", log_path)
    print_kv("log_size_bytes", stat.st_size)
    print_kv("log_mtime_utc", datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
else:
    print_kv("log_path", "missing")

run_dir = pathlib.Path(run_dir_arg) if run_dir_arg else None
if not run_dir or not run_dir.exists():
    print_kv("run_dir", "missing")
    sys.exit(0)

print_kv("run_dir", run_dir)

trial_registry_path = run_dir / "trial_registry.json"
if trial_registry_path.exists():
    try:
        registry = json.loads(trial_registry_path.read_text())
    except Exception:
        registry = {}
    records = registry.get("records", []) if isinstance(registry, dict) else []
    print_kv("trial_registry_records", len(records))
else:
    print_kv("trial_registry_records", "missing")

trial_states = sorted(run_dir.glob("finalists/*/trials/trial_*/trial_state.json"))
seed_states = sorted(run_dir.glob("finalists/*/trials/trial_*/seed_*/trial_state.json"))
print_kv("trial_state_files", len(trial_states))
print_kv("seed_state_files", len(seed_states))

running_trial = None
for path in trial_states:
    try:
        data = json.loads(path.read_text())
    except Exception:
        continue
    if data.get("status") == "running":
        running_trial = (path, data)
        break

if running_trial:
    path, data = running_trial
    print_kv("active_trial_state", path)
    print_kv("active_finalist_id", data.get("finalist_id", "unknown"))
    print_kv("active_trial_id", data.get("trial_id", "unknown"))
    print_kv("active_trial_status", data.get("status", "unknown"))
    updated = data.get("updated_at_utc")
    if updated:
      print_kv("active_trial_updated_at_utc", updated)
else:
    print_kv("active_trial_state", "none")

running_seed = None
for path in seed_states:
    try:
        data = json.loads(path.read_text())
    except Exception:
        continue
    if data.get("status") == "running":
        running_seed = (path, data)
        break

if running_seed:
    path, data = running_seed
    print_kv("active_seed_state", path)
    folds = data.get("folds", {})
    running_folds = [name for name, fold in folds.items() if isinstance(fold, dict) and fold.get("status") == "running"]
    pending_folds = [name for name, fold in folds.items() if isinstance(fold, dict) and fold.get("status") == "pending"]
    print_kv("active_seed_status", data.get("status", "unknown"))
    print_kv("active_running_folds", ",".join(running_folds) or "none")
    print_kv("active_pending_folds", ",".join(pending_folds) or "none")
    updated = data.get("updated_at_utc")
    if updated:
        print_kv("active_seed_updated_at_utc", updated)
else:
    print_kv("active_seed_state", "none")

fold_summaries = sorted(run_dir.glob("finalists/*/trials/trial_*/seed_*/folds/fold_*_summary.json"))
print_kv("fold_summary_files", len(fold_summaries))
PY
