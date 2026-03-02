#!/usr/bin/env bash
set -euo pipefail

ITER_MAX=${ITER_MAX:-500}
SLEEP_SEC=${SLEEP_SEC:-60}
FAIL_THRESHOLD=5  # 连续失败 5 次就开启熔断
fail_count=0

need_cmd() { command -v "$1" >/dev/null 2>&1 || { echo "Missing dependency: $1"; exit 2; }; }
need_cmd rg
need_cmd git
need_cmd tee

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

# 全局暴露 LEAN 引擎物理路径，供后续 Agent 及测试脚本调用
export LEAN_DIR="${LEAN_DIR:-../Lean}"

mkdir -p runs/loop_sessions
SESSION_ID="$(date +%Y%m%d-%H%M%S)"
SESSION_DIR="runs/loop_sessions/${SESSION_ID}"
mkdir -p "$SESSION_DIR"
echo "Starting new Agent Loop Session: ${SESSION_ID}"

for ((i=1; i<=ITER_MAX; i++)); do
  echo "=== Iteration $i/$ITER_MAX ==="
  test -f STOP && { echo "STOP file found. Exiting."; exit 0; }

  # 1. 环境自检 (Git 保持干净是王道，过滤掉 runs/ 和 jupyter checkpoints)
  if [[ -n "$(git status --porcelain=v1 | grep -v 'runs/' | grep -v '.ipynb_checkpoints')" ]]; then
    echo "Working tree not clean. Exiting."
    git status --porcelain=v1 | grep -v 'runs/' | grep -v '.ipynb_checkpoints'
    exit 3
  fi

  # 2. 任务提取 (这是 Agent 的灵魂)
  TASK_LINE=$(rg -n "^- Task:" AGENT_STATE.md | head -n 1 | sed 's/^.*- Task: *//')
  if [[ -z "${TASK_LINE}" ]]; then
    echo "No active task in AGENT_STATE.md. Peacefully stop."
    exit 0
  fi

  # 3. 执行核心 (调用 autopush)
  set +e
  ./scripts/codex_autopush.sh "$TASK_LINE" 2>&1 | tee "${SESSION_DIR}/iter_${i}.log"
  rc=$?
  set -e

  # 4. 统计与自愈逻辑
  if [[ $rc -eq 0 ]]; then
    fail_count=0 # 成功一次，计数清零
    echo "Success! Moving to next loop."
  else
    ((fail_count++))
    echo "Iteration $i failed (Total fails in row: $fail_count)"
    
    if [[ $fail_count -ge $FAIL_THRESHOLD ]]; then
      echo "CRITICAL: Consecutive failure threshold reached ($FAIL_THRESHOLD). Melting down."
      touch STOP # 自动拉响警报，创建 STOP 文件，防止死循环
      exit 4
    fi
  fi

  sleep "$SLEEP_SEC"
done
