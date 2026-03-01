# AGENT_STATE

## Current phase
- Phase: Phase 1.4 completed; entering Phase 1.5 (Execution Constraints Skeleton)

## Objective (1 sentence)
- 在稀疏执行映射落地后，下一步补齐执行约束骨架（band/min_notional/min_weight）并维持可测闭环。

## Next task (single-task)
- Task: 在 `src/envs/core.py` 中把 `_apply_execution_constraints` 从占位升级为可配置骨架（至少含 band/min_notional 入口），并补充对应单测。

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
- Pointer: `src/envs/core.py` 执行映射已升级为 `entmax/sparsemax + hard topk`，`tests/test_core_env.py` 新增 simplex/topk 约束测试并通过。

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
- Implemented Phase 1.4 execution mapping refinement in `src/envs/core.py`:
  - added `entmax_mode` (`entmax15/sparsemax/entmax_bisect`) config validation,
  - replaced placeholder softmax with masked entmax/sparsemax stock simplex mapping,
  - retained strict action-end `tradeable_mask` first (`masked logits = -1e9`) and then hard TopK pruning,
  - kept cash leg with sigmoid gate and enforced final cash+stock simplex safety normalization.
- Extended `tests/test_core_env.py`:
  - parametric simplex checks for both `entmax15` and `sparsemax`,
  - hard TopK constraint check (`topk=1`) with masked asset stay-zero assertion.

## Reproduce
- `pytest tests/test_masks.py -q`
- `pytest tests/test_normalizer.py -q`
- `pytest tests/test_core_env.py -q`
- `pytest -q`

## Stop conditions
- Max iterations: 500
- Stop if: repeated same failure 5x OR no improvement 5x OR costs exceed budget
