# AGENT_STATE

## Current phase
- Phase: Phase 1.2 completed; entering Phase 1.3 (Core Gymnasium Env)

## Objective (1 sentence)
- 在完成掩码与标准化后，下一步搭建 Env 主循环骨架并接入执行约束占位逻辑。

## Next task (single-task)
- Task: 实现 `src/envs/core.py` 的 Gymnasium Env 骨架（obs 组装、`tradeable_mask` 接入、`step/reset` 最小闭环），并补齐基础形状与掩码应用测试。

## Allowed files (whitelist)
- AGENT_STATE.md
- src/envs/masks.py
- src/envs/normalizer.py
- src/envs/core.py
- tests/test_masks.py
- tests/test_normalizer.py
- tests/test_core_env.py

## Commands (must pass)
- pytest tests/test_masks.py -q
- pytest tests/test_normalizer.py -q
- pytest -q

## Last failure
- Date/Run: 2026-03-01 / local
- Error: N/A (green)
- Pointer: `src/envs/normalizer.py`、`tests/test_normalizer.py` 新增并通过；全量 `pytest -q` 通过。

## What changed
- Confirmed/scaffolded core tree: `src/`, `conf/`, `tests/`, `runs/` (+ expected subdirs).
- Implemented Phase 1.1 mask skeleton in `src/envs/masks.py`:
  - constituent history loading entry (csv/parquet),
  - availability mask,
  - data-valid mask,
  - min-history mask,
  - final tradeable mask combination,
  - `PITMaskBuilder` orchestration skeleton.
- Added unit tests in `tests/test_masks.py` for loader/availability, data-valid+history, and bundle combination.
- Implemented Phase 1.2 TS-only rolling normalizer in `src/envs/normalizer.py`:
  - leakage-safe rolling z-score with strict `t-1` history,
  - stock/macro wrappers with unified protocol,
  - boundary handling for empty history / zero variance.
- Added `tests/test_normalizer.py`:
  - no-future-leakage check,
  - rolling window boundary behavior check,
  - stock vs macro normalization consistency check.

## Reproduce
- `pytest tests/test_masks.py -q`
- `pytest tests/test_normalizer.py -q`
- `pytest -q`

## Stop conditions
- Max iterations: 500
- Stop if: repeated same failure 5x OR no improvement 5x OR costs exceed budget
