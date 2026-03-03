#!/usr/bin/env bash
set -euo pipefail

task="${*:-}"
if [[ -z "$task" ]]; then
  echo "Usage: $0 \"<task description>\""
  exit 1
fi

need_cmd() { command -v "$1" >/dev/null 2>&1 || { echo "Missing dependency: $1"; exit 2; }; }
need_cmd git
need_cmd pytest
need_cmd codex
need_cmd date

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

# 全局暴露 LEAN 引擎物理路径，避免 Agent 在项目内部寻找 LEAN
export LEAN_DIR="${LEAN_DIR:-../Lean}"

# 如果工作区不干净，直接退出，避免把脏状态带进无人值守 (过滤掉 runs/ 和 jupyter checkpoints)
if [[ -n "$(git status --porcelain=v1 | grep -v 'runs/' | grep -v '.ipynb_checkpoints')" ]]; then
  echo "Working tree not clean. Please commit/stash first."
  git status --porcelain=v1 | grep -v 'runs/' | grep -v '.ipynb_checkpoints'
  exit 3
fi

run_id="$(date +%Y%m%d-%H%M%S)"
branch="codex/${run_id}"
git switch -c "$branch"

mkdir -p "runs/history/${run_id}"
RUN_DIR="runs/history/${run_id}"

printf "%s\n" "$task" > "${RUN_DIR}/task.txt"

# Context pack
tools/make_context_pack.sh "${RUN_DIR}/context_pack.txt"

# Codex 执行 (将 Context 和 Task 拼接成一个大 Prompt 传给 Agent)
set +e
codex exec "CONTEXT:
$(cat "${RUN_DIR}/context_pack.txt")

### TASK
${task}" 2>&1 | tee "${RUN_DIR}/codex.log"
rc_codex=${PIPESTATUS[0]}
set -e
if [[ $rc_codex -ne 0 ]]; then
  echo "codex exec failed (rc=${rc_codex})"
  exit $rc_codex
fi

# 验收
set +e

PYTHONPATH=. pytest -q 2>&1 | tee "${RUN_DIR}/pytest.log"
rc_pytest=${PIPESTATUS[0]}
set -e
if [[ -f "${RUN_DIR}/pytest.log" ]]; then
  cat "${RUN_DIR}/pytest.log" > "runs/_last_pytest.log.tmp" && mv -f "runs/_last_pytest.log.tmp" "runs/_last_pytest.log" || true
fi

# 有改动才提交
if ! git diff --quiet; then
  git add -A

  # 固定短 message，避免 task 太长/含奇怪字符
  git commit -m "codex: ${run_id}" -m "$task" || true

  git push -u origin "$branch"
  echo "Pushed branch: $branch"
else
  echo "No changes to commit."
fi

if [[ $rc_pytest -ne 0 ]]; then
  echo "pytest failed (rc=${rc_pytest})"
  exit $rc_pytest
fi
