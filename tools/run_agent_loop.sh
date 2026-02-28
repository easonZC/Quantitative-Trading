#!/usr/bin/env bash
set -euo pipefail

ITER_MAX=${ITER_MAX:-100}
SLEEP_SEC=${SLEEP_SEC:-15}

need_cmd() { command -v "$1" >/dev/null 2>&1 || { echo "Missing dependency: $1"; exit 2; }; }
need_cmd rg
need_cmd git
need_cmd tee

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"
mkdir -p runs

for ((i=1; i<=ITER_MAX; i++)); do
  echo "=== Iteration $i/$ITER_MAX ==="
  test -f STOP && { echo "STOP file found. Exiting."; exit 0; }

  if [[ -n "$(git status --porcelain=v1)" ]]; then
    echo "Working tree not clean. Exiting to avoid undefined behavior."
    git status --porcelain=v1
    exit 3
  fi

  # 可选：你也可以把 pull 关掉，完全以本机为准
  git pull --rebase || true

  TASK_LINE=$(rg -n "^- Task:" AGENT_STATE.md | head -n 1 | sed 's/^.*- Task: *//') || true
  if [[ -z "${TASK_LINE:-}" ]]; then
    echo "No '- Task:' found in AGENT_STATE.md. Stop."
    exit 0
  fi

  echo "Task: $TASK_LINE"
  set +e
  ./scripts/codex_autopush.sh "$TASK_LINE" 2>&1 | tee "runs/loop_iter_${i}.log"
  rc=$?
  set -e

  if [[ $rc -eq 0 ]]; then
    echo "Iteration $i succeeded."
  else
    echo "Iteration $i failed (rc=$rc). Will continue after sleep."
  fi

  sleep "$SLEEP_SEC"
done

echo "Reached ITER_MAX=$ITER_MAX. Stop."
