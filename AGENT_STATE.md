# AGENT_STATE

## Current phase
- Phase: Phase 1.3 completed; entering Phase 1.4 (Execution Mapping Refinement)

## Objective (1 sentence)
- 在 Env 骨架落地后，下一步把 logits->稀疏权重映射从占位 softmax 升级到 entmax/sparsemax 并补齐执行端测试。

## Next task (single-task)
- Task: 在 `src/envs/core.py` 中实现 `entmax/sparsemax + hard topk` 的执行映射（保持 tradeable_mask 先行），并补充 cash/stock simplex 与 TopK 约束测试。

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
- Pointer: `src/envs/core.py`、`tests/test_core_env.py` 新增并通过；全量 `pytest -q` 通过。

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
- Implemented Phase 1.3 Gymnasium env skeleton in `src/envs/core.py`:
  - observation assembly for `x_adj/tradeable_mask/macro/w_prev/delta_exec`,
  - action endpoint applies `tradeable_mask` before stock-leg mapping,
  - minimal `reset/step` closed loop with placeholder execution constraints and reward stub.
- Added `tests/test_core_env.py`:
  - reset observation shape/key checks,
  - action-mask enforcement check (`mask=0` asset weight remains zero),
  - minimal terminal loop behavior and post-terminal step guard.

## Reproduce
- `pytest tests/test_masks.py -q`
- `pytest tests/test_normalizer.py -q`
- `pytest tests/test_core_env.py -q`
- `pytest -q`

## Stop conditions
- Max iterations: 500
- Stop if: repeated same failure 5x OR no improvement 5x OR costs exceed budget
