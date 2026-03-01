# AGENT_STATE

## Current phase
- Phase: Phase 1.5 completed; entering Phase 1.6 (Execution Constraints Refinement)

## Objective (1 sentence)
- 在执行约束骨架可用后，继续细化执行端可配置项并保持 `env.step` 闭环可测、可追踪。

## Next task (single-task)
- Task: 在 `src/envs/core.py` 中继续细化执行约束（优先补 `band_notional`/约束命中信息回传），并补充对应单测。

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
- Pointer: `src/envs/core.py` 已补齐 `band_weight/min_notional/min_weight` 执行约束入口，`tests/test_core_env.py` 新增约束命中测试并通过。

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
- Implemented Phase 1.5 execution constraints skeleton in `src/envs/core.py`:
  - added config entries: `band_weight/min_notional/min_weight/portfolio_value`,
  - upgraded `_apply_execution_constraints` from placeholder to deterministic projection skeleton,
  - constraint path now supports small-delta hold (`band_weight`) and small-notional hold (`min_notional`) plus tiny-leg pruning (`min_weight`),
  - preserves long-only simplex and re-applies action-end tradeable-mask safeguard after constraints.
- Extended `tests/test_core_env.py`:
  - added `band_weight` no-trade threshold unit test,
  - added `min_notional` no-trade threshold unit test.

## Reproduce
- `pytest tests/test_masks.py -q`
- `pytest tests/test_normalizer.py -q`
- `pytest tests/test_core_env.py -q`
- `pytest -q`

## Stop conditions
- Max iterations: 500
- Stop if: repeated same failure 5x OR no improvement 5x OR costs exceed budget
