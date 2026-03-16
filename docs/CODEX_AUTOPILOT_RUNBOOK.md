# Codex 无人值守运行手册

> 目标：把 Codex 当成短上下文执行器，依赖仓库内的状态文件、日志和 context pack 持续推进小任务，而不是依赖单次会话记忆。

当前仓库里已经有可用脚本，不需要再手工“把脚本保存到某路径”。

## 1. 当前 canonical 入口

| 路径 | 角色 | 当前用途 |
| --- | --- | --- |
| `tools/make_context_pack.sh` | context pack 生成器 | 收集最小必要上下文，供 Codex 执行前读取 |
| `scripts/maintenance/codex_autopush.sh` | 单轮自动执行器 | 新建分支、生成 pack、调用 Codex、跑 `pytest -q`、有改动则提交并 push |
| `tools/run_agent_loop.sh` | 无人值守循环器 | 从 `TODO.md` 或 `TODO_FILE` 指向的文件提取未完成任务，多轮调用 `codex_autopush.sh` |
| `tools/README.md` | 工具目录索引 | 说明 `tools/` 的职责边界 |

配套文档：

- `tools/README.md`
- `ARCHITECTURE.md`
- `docs/CURRENT_CONTRACT.md`
- `docs/OPERATOR_RUNBOOK.md`

## 2. 什么时候适合用

适合：

- 文档、元数据、维护脚本、小型架构清理
- 非 GPU 依赖的审计、索引修复、路径规范化
- 明确白名单的小改动

不适合默认无人值守处理：

- 真正的训练/重训练
- 大规模实验编排
- 需要人工研判结果质量的 promotion 决策

对本仓库当前状态，更推荐把它当成“文档/维护/审计自动化工具”，不要默认让它发起重训练。

## 3. 状态文件约定

### `TODO.md`

`tools/run_agent_loop.sh` 当前是 **TODO 驱动** 的。

- 如果你要跑 loop，根目录需要有 `TODO.md`
- loop 会读取第一条 `- [ ] ...` 任务
- 任务完成后，外层 prompt 会要求 Codex 把该项改成 `- [x]`
- 如果不想用默认文件名，可通过 `TODO_FILE=/path/to/file.md` 覆盖

最小示例：

```md
# TODO

- [ ] Tighten retention/audit docs without touching training flows
- [ ] Refresh promoted artifact metadata sidecars
```

### `AGENT_STATE.md`

`AGENT_STATE.md` 当前是 **推荐但非强制** 的人类状态台账。

- `tools/make_context_pack.sh` 会在文件存在时自动收录
- `codex_autopush.sh` 不依赖它才能运行
- 适合记录：当前阶段、下一步、最近失败原因、人工决策备注
- 如果需要别名路径，可通过 `AGENT_STATE_FILE=/path/to/file.md` 覆盖

建议内容：

```md
# AGENT_STATE

## Current focus
- Repo architecture and metadata maintenance

## Checkpoints
- 2026-03-16: refreshed docs boundaries; no training changes

## Next
- verify retention policy vs artifact topology wording
```

### `STOP`

如果根目录存在 `STOP` 文件，`tools/run_agent_loop.sh` 会停止。

## 4. Context Pack 现在会收集什么

`tools/make_context_pack.sh` 当前会写出：

1. `AGENT_STATE.md` 内容（如果存在）
2. `TODO.md` 内容（如果存在）
3. `git status --porcelain`
4. `runs/_last_pytest.log` / `runs/_last_train.log` 尾部
5. `ARCHITECTURE.md`、`docs/MODEL_ZOO.md`、`docs/LEAN_GUIDE.md`、`docs/CROSS_ASSET_MIXER.md` 的关键摘录
6. 固定的收尾要求：
   - 通过 `pytest -q`
   - 如果存在 TODO 文件且任务来自其中，勾掉当前任务
   - 如果存在 `AGENT_STATE` 文件，写入简短 checkpoint
   - 提交并 push

典型调用：

```bash
tools/make_context_pack.sh runs/_context_pack.txt
```

## 5. 单轮执行：`codex_autopush.sh`

这是最稳的入口，适合一次只做一个明确任务。

当前行为：

- 要求工作区干净
  - 但会忽略 `runs/` 和 `.ipynb_checkpoints`
- 自动创建分支：`codex/<timestamp>`
- 写运行目录：`runs/history/<timestamp>/`
- 生成 `context_pack.txt`
- 调用 `codex exec`
- 执行 `PYTHONPATH=. pytest -q`
- 若有改动则 `git add -A && git commit && git push`

典型调用：

```bash
./scripts/maintenance/codex_autopush.sh "Tighten docs boundaries without touching training code"
```

运行产物通常包括：

- `runs/history/<run_id>/task.txt`
- `runs/history/<run_id>/context_pack.txt`
- `runs/history/<run_id>/codex.log`
- `runs/history/<run_id>/pytest.log`
- `runs/_last_pytest.log`

## 6. 循环执行：`tools/run_agent_loop.sh`

这是更激进的入口，只建议在任务足够小、格式足够规范时使用。

当前行为和约束：

- 从 `TODO.md` 或 `TODO_FILE` 读取第一条未完成任务
- 为任务追加一段固定护栏 prompt
- 调用 `./scripts/maintenance/codex_autopush.sh`
- 日志写到 `runs/loop_sessions/<session_id>/`
- 连续失败达到 5 次时自动创建 `STOP`
- 如果没有 TODO 文件，会直接报错退出，而不是隐式创建

典型调用：

```bash
ITER_MAX=10 SLEEP_SEC=20 tools/run_agent_loop.sh
```

建议配合 `screen` 或 `tmux`：

```bash
screen -S agent
ITER_MAX=10 SLEEP_SEC=20 tools/run_agent_loop.sh
```

## 7. 任务写法建议

无人值守任务必须小、窄、可验证。建议任务中同时写清：

1. 改什么
2. 不许碰什么
3. 通过什么验证
4. 需要更新哪些状态文件

推荐风格：

```text
Tighten RUNS_RETENTION_POLICY.md and ARTIFACTS.md boundary wording only.
Do not change training code or run new experiments.
Must pass: ./.phase3-py311/bin/python scripts/maintenance/audit_preflight.py --fail-on-errors
Update docs/README links if needed.
```

不推荐：

- “优化整个项目结构”
- “把所有历史问题一起清理”
- “顺手把训练脚本也统一了”

## 8. 安全边界

- 默认只做小 diff
- 不要把真实训练作为 loop 的默认动作
- 在 promotion、runs 删除、权重替换这类高影响操作前，先走人工复核
- `codex_autopush.sh` 会新建分支；不要把它改成直接推 `main`
- 如果工作区本来就脏，先人工整理，再开无人值守

如果你只是想让 Codex 做一次受控修订，优先用单轮 `codex_autopush.sh`，而不是直接开 loop。

## 9. 最小启动清单

### 单轮模式

1. 确认依赖存在：`git`、`codex`、`pytest`
2. 确认工作区干净
3. 直接执行：

```bash
./scripts/maintenance/codex_autopush.sh "Your small task here"
```

### Loop 模式

1. 在根目录准备 `TODO.md`
2. 可选准备 `AGENT_STATE.md`
3. 确认没有 `STOP`
4. 执行：

```bash
ITER_MAX=10 SLEEP_SEC=20 tools/run_agent_loop.sh
```

如果你想覆盖默认路径：

```bash
TODO_FILE=runtime/agent/TODO.md AGENT_STATE_FILE=runtime/agent/AGENT_STATE.md tools/run_agent_loop.sh
```

如果某些 shell 文件执行位在迁移后丢失，再补一次：

```bash
chmod +x tools/*.sh scripts/maintenance/*.sh
```

这一步只是兼容性修复，不是当前仓库的常规初始化动作。
