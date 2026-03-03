# AGENT_STATE

## Current phase
- Phase: 1.1 completed (Env & Normalization)

## Objective (1 sentence)
- 已完成 Phase 0 脚手架与 Phase 1.1 掩码骨架，下一步进入 Phase 1.2 的 TS-only 标准化实现。

## Next task (single-task)
- Task: 在 `src/envs/` 实现滚动 TS-only 标准化算子（覆盖 OHLCV 与 macro），并补齐防未来信息泄漏的单元测试。

## Allowed files (whitelist)
- AGENT_STATE.md
- requirements.txt
- src/envs/masks.py
- tests/test_masks.py

## Commands (must pass)
- pytest tests/test_masks.py -q

## What changed
- 已确认并补齐目录：`src/`, `conf/`（含 data/env/model/train/bt/exec 子目录）, `tests/`, `runs/`。
- 新建 `requirements.txt`，写入 Phase 0/1 所需核心依赖。
- 新建 `src/envs/masks.py`：实现 PIT 成分加载入口（CSV/Parquet）、OHLCV 有效日期加载、`availability_mask`/`data_valid_mask`/`min_history_mask` 与 `tradeable_mask` 组合骨架。
- 新建 `tests/test_masks.py`：覆盖成分解析去重标准化与三层掩码联立逻辑。

## How to reproduce
- `pytest tests/test_masks.py -q`
- `pytest -q`

## Last failure
- Date/Run: N/A
- Error: N/A
- Pointer: 当前任务首轮完成并通过测试。

## Stop conditions
- Max iterations: 500
- Stop if: repeated same failure 5x OR no improvement 5x OR costs exceed budget
