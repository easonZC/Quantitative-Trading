# Codex 无人值守迭代运行手册（Context Pack + Agent Loop）

> 目标：把 Codex 当成“无状态执行器”，把项目记忆与进度 **落盘到仓库**，从而不依赖 Codex 会话的上下文容量（例如 UI 底部的 `xx% left`）。
>
> 适用：AutoDL 远程 GPU 实例 + Codex CLI（API 路线）+ GitHub 私有仓库（Deploy Key / SSH 443）+ 本项目 Phase 2/3/4 全自动迭代。

---

## 0. 为什么要这么做（Context 预算问题）

Codex 的 `xx% left` 表示当前会话上下文窗口剩余容量。随着你：
- 打开大文件 / 读很多源码
- 开启 web search
- 长对话与多轮修改

上下文会被占满，历史内容会被压缩/丢失。  
**解决思路**：把“长期记忆”写进 repo（文件），每次任务执行前由脚本自动生成一个最小上下文包（Context Pack），让 Codex 只读“必要信息”。

---

## 1. 设计原则（必须遵守）

### 1.1 把“记忆”分成 3 类文件（都进 Git）
1) **状态真相（State of truth）**：`AGENT_STATE.md`  
   - 当前 Phase、下一步任务、最近失败原因、下一轮要改的文件白名单、验收命令、停机条件。
2) **运行真相（Repro truth）**：`runs/<run_id>/manifest.json` + `metrics.json` + `stdout.log`  
   - 记录：git_sha、配置、数据版本、fee_schedule_id、随机种子、关键超参等。
3) **项目宪法（Constitution）**：你现有的 MD  
   - `ARCHITECTURE.md`（主规则）
   - `MODEL_ZOO.md`（调参靶点）
   - `LEAN_GUIDE.md`（执行/仿真/实盘口径）
   - `CROSS_ASSET_MIXER.md`（mask/截面交互契约）

> Codex 不需要“记住”这些文档，只需要每次任务前自动摘取关键片段进入 Context Pack。

### 1.2 每次只做“单一任务”（Single-task / Small diff）
无人值守最容易翻车的原因是 scope 太大。  
规则：一次迭代只允许改 **少量白名单文件**，并且必须带 **验收命令**（pytest / 最小训练 dry-run）。

### 1.3 任何一次迭代都必须落盘：更新 State + 写 manifest + commit/push
只要发生改动：
- 更新 `AGENT_STATE.md`（下一步、失败信息、如何复现）
- 写 `runs/<run_id>/manifest.json`
- `git add -A && git commit && git push`

---

## 2. Repo 中需要新增/固定的文件

### 2.1 `AGENT_STATE.md`（模板）
建议你在 repo 根目录新增此文件（可直接复制）：

```md
# AGENT_STATE

## Current phase
- Phase: 3 (auto-iteration)

## Objective (1 sentence)
- Improve champion config by tuning Mixer + Mapping + Backbone under fixed data/exec assumptions.

## Next task (single-task)
- Task: Tune `logit_scale` + entmax mode and add a regression test for mapping invariants.

## Allowed files (whitelist)
- src/policy/*
- src/env/mapping.py
- tests/test_mapping.py
- MODEL_ZOO.md (only the tuning section)
- runs/* (new run artifacts)

## Commands (must pass)
- pytest -q
- python -m src.train --config configs/champion.yaml --dry-run

## Last failure
- Date/Run: 2026-02-xx / run_id=...
- Error: <short message>
- Pointer: runs/<run_id>/stdout.log (tail)

## Stop conditions
- Max iterations: 15
- Stop if: repeated same failure 3x OR no improvement 5x OR costs exceed budget
```

### 2.2 `runs/` 目录规范（建议）
```
runs/
  _last_pytest.log
  _last_train.log
  <run_id>/
    manifest.json
    metrics.json
    stdout.log
    stderr.log
    artifacts/...
```

---

## 3. Context Pack：让 Codex 每次只拿“最少但足够”的上下文

### 3.1 Context Pack 固定结构（5 块）
1) 本次目标（1 句）
2) 允许改动文件白名单
3) 宪法摘录（只摘关键几行）
4) 当前失败证据（pytest tail / traceback tail）
5) 验收命令 + 落盘要求（更新 State/manifest/commit）

### 3.2 生成脚本：`tools/make_context_pack.sh`
把下面脚本保存到 `tools/make_context_pack.sh` 并 `chmod +x`：

```bash
#!/usr/bin/env bash
set -euo pipefail

OUT=${1:-runs/_context_pack.txt}
mkdir -p "$(dirname "$OUT")"

echo "### 0) AGENT_STATE" > "$OUT"
test -f AGENT_STATE.md && sed -n '1,220p' AGENT_STATE.md >> "$OUT" || echo "(missing AGENT_STATE.md)" >> "$OUT"

echo -e "\n### 1) git status (porcelain)" >> "$OUT"
git status --porcelain=v1 >> "$OUT" || true

echo -e "\n### 2) last failure evidence" >> "$OUT"
test -f runs/_last_pytest.log && { echo "- runs/_last_pytest.log (tail)"; tail -n 140 runs/_last_pytest.log; } >> "$OUT" || true
test -f runs/_last_train.log  && { echo "- runs/_last_train.log (tail)";  tail -n 140 runs/_last_train.log; }  >> "$OUT" || true

echo -e "\n### 3) constitution excerpts (minimal)" >> "$OUT"
# 只抓关键词行，避免把整个 MD 塞进上下文
rg -n "Phase 3|Phase 4|AGENT_STATE|Commit Capsule|run_manifest|fee_schedule_id|Scheme A|mask_t" ARCHITECTURE.md 2>/dev/null | head -n 120 >> "$OUT" || true
rg -n "自动迭代指南|Optuna|logit_scale|entmax|sparsemax|Mixer|Backbone|Mapping" MODEL_ZOO.md 2>/dev/null | head -n 120 >> "$OUT" || true
rg -n "Pseudo|PSEUDO|15:55|15:59|exec_sequence|entmax|hard TopK|band|min_notional" LEAN_GUIDE.md 2>/dev/null | head -n 120 >> "$OUT" || true
rg -n "mask_t\\s*=|availability_mask|data_valid_mask|min_history_mask|DeepSets|SelfAttn" CROSS_ASSET_MIXER.md 2>/dev/null | head -n 120 >> "$OUT" || true

echo -e "\n### 4) required actions" >> "$OUT"
cat <<'REQ' >> "$OUT"
- Must run and pass: pytest -q
- If training is involved, also run: python -m src.train --config <...> --dry-run (or a fast smoke run)
- After success:
  1) Update AGENT_STATE.md (next task, what changed, how to reproduce)
  2) Write runs/<run_id>/manifest.json (git_sha, config, fee_schedule_id, etc.)
  3) git add -A && git commit -m "<capsule>" && git push
REQ

echo "Wrote $OUT"
```

> 说明：这份 pack “够用就好”，不要把全仓库读进去。需要更多上下文时，靠下一轮迭代再补。

---

## 4. Codex 自动改代码并推送：`scripts/maintenance/codex_autopush.sh`

如果你还没有，建议把主实现放到 `scripts/maintenance/codex_autopush.sh`。顶层 `scripts/codex_autopush.sh` 可以保留成兼容包装器：

```bash
#!/usr/bin/env bash
set -euo pipefail

task="${*:-}"
if [[ -z "$task" ]]; then
  echo "Usage: $0 \"<task description>\""
  exit 1
fi

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

branch="codex/$(date +%Y%m%d-%H%M%S)"
git switch -c "$branch"

# 生成 context pack，并把它作为任务的前缀输入（避免会话上下文依赖）
tools/make_context_pack.sh runs/_context_pack.txt

codex exec --full-auto --search "$(cat runs/_context_pack.txt)

### TASK
${task}
"

# 运行验收（失败就写日志并退出非 0）
pytest -q 2>&1 | tee runs/_last_pytest.log

if ! git diff --quiet; then
  git add -A
  git commit -m "codex: ${task}" || true
  git push -u origin "$branch"
  echo "Pushed branch: $branch"
else
  echo "No changes to commit."
fi
```

> 你如果想让 Codex 不直接 push main：这个脚本默认开新分支，安全。

---

## 5. 无人值守循环：`tools/run_agent_loop.sh`

目的：反复执行“生成 pack → Codex 修改 → 验收 → 提交”，直到满足 Stop Conditions。

```bash
#!/usr/bin/env bash
set -euo pipefail

ITER_MAX=${ITER_MAX:-15}
SLEEP_SEC=${SLEEP_SEC:-15}

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

mkdir -p runs

for ((i=1; i<=ITER_MAX; i++)); do
  echo "=== Iteration $i/$ITER_MAX ==="
  test -f STOP && { echo "STOP file found. Exiting."; exit 0; }

  git pull --rebase || true

  # 从 AGENT_STATE.md 里抓 Task（一行即可，避免复杂解析）
  TASK_LINE=$(rg -n "^- Task:" AGENT_STATE.md | head -n 1 | sed 's/^.*- Task: *//') || true
  if [[ -z "${TASK_LINE:-}" ]]; then
    echo "No '- Task:' found in AGENT_STATE.md. Stop."
    exit 0
  fi

  echo "Task: $TASK_LINE"
  set +e
  ./scripts/maintenance/codex_autopush.sh "$TASK_LINE" 2>&1 | tee "runs/loop_iter_${i}.log"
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
```

### 推荐在 screen/tmux 中运行
```bash
screen -S agent
ITER_MAX=15 SLEEP_SEC=20 tools/run_agent_loop.sh
# detach: Ctrl+A then D
# resume: screen -r agent
```

---

## 6. Phase 结合（你的 ARCHITECTURE.md）

- **Phase 2 → Phase 3**：`AGENT_STATE.md` 的 Task 应围绕：
  - champion config 的 Optuna 目标（来自 MODEL_ZOO 对应模型段落）
  - Mixer/Mapping/Backbone/RL 四个维度逐个压榨（一次只改一类）
- **Phase 4（LEAN）**：把 Task 切换为：
  - “根据 LEAN_GUIDE，实现 Pseudo-MOC 5 分钟重试撮合”
  - “确保映射链路与本地 env-side 完全一致”
  - “产出 exec_sequence_v2.parquet 并对齐对账口径”

> 建议：Phase 4 的任务更危险，务必启用更严格的白名单（只允许改 LEAN adapter 层与执行层）。

---

## 7. 安全与成本（无人值守必备）

### 7.1 Kill switch
在 repo 根目录放一个 `STOP` 文件即可停止 loop。

### 7.2 预算/迭代上限
- `ITER_MAX` 默认 15
- Stop 条件写进 `AGENT_STATE.md`（重复失败/无提升/超预算）

### 7.3 失败证据永远落盘
- `runs/_last_pytest.log`
- `runs/_last_train.log`
- 每轮 `runs/loop_iter_<i>.log`

### 7.4 AutoDL 省钱（可选）
- 训练脚本后加 `&& /usr/bin/shutdown`（成功自动关机）
- 或用 AutoDL “无卡模式”维持环境（仅需要训练时升配）

---

## 8. 最小“启动清单”（现在就能照做）

1) 在 repo 新增：
- `AGENT_STATE.md`
- `tools/make_context_pack.sh`
- `scripts/maintenance/codex_autopush.sh`
- `tools/run_agent_loop.sh`

2) `chmod +x tools/*.sh scripts/*.sh scripts/pipeline/*.sh scripts/maintenance/*.sh`

3) 先跑一轮单步：
```bash
./scripts/maintenance/codex_autopush.sh "Your small task here"
```

4) 再跑 loop：
```bash
screen -S agent
ITER_MAX=10 tools/run_agent_loop.sh
```

---

## 9. 任务写法模板（强烈推荐）

写 Task 时用这四段结构（让 Codex 不会发散）：

1) **What**：要实现什么（精确到函数/文件）
2) **Constraints**：必须遵守哪些不变量（mask、SchemeA、LEAN 执行顺序）
3) **Acceptance**：必须通过哪些命令（pytest -q / dry-run）
4) **Deliverables**：必须更新哪些文件（AGENT_STATE / manifest / commit）

示例：
```
- Task: In src/env/mapping.py, add logit_scale tuning knob and entmax mode switch. Add tests/test_mapping.py to assert mapping order (mask->entmax->hard TopK->band->min_notional). Must pass pytest -q. Update AGENT_STATE.md and write runs/<run_id>/manifest.json.
```

---

## 10. 后续增强（可选）

- 把 `make_context_pack.sh` 改成 Python：更易做结构化摘录（按 Phase 动态选关键词）
- 分段跑：Optuna 只写 config；训练另开 job 产出 metrics；Codex 再读 metrics 决策下一轮
- Phase 4：把 LEAN 适配层独立到 `lean_adapter/`，并强制白名单只允许动该目录
