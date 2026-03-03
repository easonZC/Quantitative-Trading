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
  # 2. 从 TODO.md 提取第一项未完成的任务
  TASK_LINE=$(rg -n "^- \[ \] " TODO.md | head -n 1 | sed 's/^[0-9]*:- \[ \] *//')
  
  if [[ -z "${TASK_LINE}" ]]; then
    echo "🎉 没有发现未完成的 [ ] 任务。TODO.md 已全部完成！安全停机。"
    exit 0
  fi
  
  # 追加一个全局防偏航 Prompt 给这个任务
  ENFORCED_TASK="${TASK_LINE}。
【系统级警告】：执行此任务期间，若遇到死胡同、微小冲突或测试难以全绿，请适可而止，不要深陷边角料逻辑修改。写完此任务核心逻辑并确保主要链路通畅后，请直接在 TODO.md 将其标记为 [x]，并结束当前循环。"

  # 3. 执行核心 (调用 autopush)
  set +e
  ./scripts/codex_autopush.sh "$ENFORCED_TASK" 2>&1 | tee "${SESSION_DIR}/iter_${i}.log"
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
