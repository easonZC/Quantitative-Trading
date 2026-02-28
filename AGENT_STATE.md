# AGENT_STATE

## Current phase
- Phase: 0 (Scaffolding) & Phase 1.1 (Env & Normalization)

## Objective (1 sentence)
- 校验项目基础目录结构，生成并安装核心依赖 (requirements.txt)，并开始基于离线数据预计算 PIT 成分掩码。

## Next task (single-task)
- Task: (在写代码前，请你静默、完整地查阅 ARCHITECTURE.md 中的“第 10 节 工程物理目录结构”与“第 14 节 Phase 0/Phase 1 里程碑”，确保对系统全貌有全局观) 你的任务是：1. 确认或补齐 `src/`, `conf/`, `tests/`, `runs/` 目录结构；2. 在根目录创建并写入项目所需的 `requirements.txt`；3. 在 `src/envs/masks.py` 中编写 Phase 1.1 的历史成分解析与掩码生成逻辑（只构建骨架和数据加载入口即可），并提供对应的 `tests/test_masks.py` 测试。

## Allowed files (whitelist)
- AGENT_STATE.md
- requirements.txt
- src/envs/masks.py
- tests/test_masks.py

## Commands (must pass)
- pytest tests/test_masks.py -q

## Last failure
- Date/Run: N/A
- Error: N/A
- Pointer: 刚刚启动 Phase 1，无报错历史。

## Stop conditions
- Max iterations: 100
- Stop if: repeated same failure 3x OR no improvement 5x OR costs exceed budget
