#!/usr/bin/env bash
set -euo pipefail

# 这是一个自动化 Agent 循环执行脚本，核心功能是：
# 1. 从 TODO.md 中提取未完成的任务（- [ ]
# 2. 调用 autopush 脚本执行任务
# 3. 记录日志并统计连续失败次数，超过阈值则自动停止循环，防止死循环
# 4. 单轮最多执行 ITER_MAX 次，默认 100 次，每次循环后休眠 SLEEP_SEC 秒，默认 60 秒
ITER_MAX=${ITER_MAX:-100}
SLEEP_SEC=${SLEEP_SEC:-60}
FAIL_THRESHOLD=5  # 连续失败 5 次就开启熔断
fail_count=0
TODO_FILE=${TODO_FILE:-TODO.md}
STATE_FILE=${AGENT_STATE_FILE:-AGENT_STATE.md}

need_cmd() { command -v "$1" >/dev/null 2>&1 || { echo "Missing dependency: $1"; exit 2; }; }
need_cmd rg
need_cmd git
need_cmd tee
need_cmd date

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

# 全局暴露 LEAN 引擎物理路径，供后续 Agent 及测试脚本调用
export LEAN_DIR="${LEAN_DIR:-../Lean}"

mkdir -p runs/loop_sessions
SESSION_ID="$(date +%Y%m%d-%H%M%S)"
SESSION_DIR="runs/loop_sessions/${SESSION_ID}"
mkdir -p "$SESSION_DIR"
echo "Starting new Agent Loop Session: ${SESSION_ID}"
printf "todo_file=%s\nagent_state_file=%s\n" "$TODO_FILE" "$STATE_FILE" > "${SESSION_DIR}/session_inputs.txt"

if [[ ! -f "$TODO_FILE" ]]; then
  echo "Missing TODO file: ${TODO_FILE}"
  echo "Create it with one or more '- [ ] ...' tasks before starting the loop."
  exit 2
fi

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
  TASK_LINE=$(rg -n "^- \[ \] " "$TODO_FILE" | head -n 1 | sed 's/^[0-9]*:- \[ \] *//')
  
  if [[ -z "${TASK_LINE}" ]]; then
    echo "No unfinished '- [ ]' tasks found in ${TODO_FILE}. Exiting cleanly."
    exit 0
  fi
  
  # 追加一个全局防偏航 Prompt 给这个任务
  ENFORCED_TASK="${TASK_LINE}。
【必读护栏】：在动手写任何代码前，你必须优先使用读取工具查阅项目根目录下的 ARCHITECTURE.md, 并严格遵循其中的'数据标准化 TS-only'、'掩码屏蔽'以及'Gymnasium 返回规范'等纪律，绝不可凭自己大模型的经验胡乱发明网络接口！！
【系统级终极指令】：
1. 你的核心任务是完成上面这句话描述的业务逻辑。严禁为了 1% 的边缘用例（比如配置文件别名冲突）去写几十个无用的单元测试！写完主链路能跑通即可。
2. 当你认为代码修改完毕并通过测试后：
   a) 你必须打开项目根目录的 ${TODO_FILE} 文件，找到你刚才执行的这个任务，将开头的 '- [ ]' 修改为 '- [x]'。
   b) 如果项目根目录存在 ${STATE_FILE}，将你的执行记录简要更新至该文件；如果它不存在，不要仅为了这一步额外创建新文件。
3. 如果上下文中存在 runs/_last_pytest.log 且内容为报错，你的【首要任务】是先查明并修复该报错（往往发生在上一次循环中），修复后再次确保核心逻辑跑通。所有代码和文档修改将被外层脚本自动 commit，你无需手动执行 git 操作！"

  # 3. 执行核心 (调用 autopush)
  set +e
  ./scripts/maintenance/codex_autopush.sh "$ENFORCED_TASK" 2>&1 | tee "${SESSION_DIR}/iter_${i}.log"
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
