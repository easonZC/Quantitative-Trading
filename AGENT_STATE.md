# AGENT_STATE

## Current phase
- Phase: Phase 1.10 completed; entering Phase 1.11 (Execution Cost Diagnostics bps Polish)

## Objective (1 sentence)
- 在执行约束骨架可用后，继续细化执行端可配置项并保持 `env.step` 闭环可测、可追踪。

## Next task (single-task)
- Task: 在 `src/envs/core.py` 中补充执行成本 bps 归一化辅助字段（如 per-notional-bps/per-turnover-bps）并补充 `step-info` 对应单测。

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
- Pointer: `src/envs/core.py` 已补齐执行成本归一化辅助字段（per-notional/per-turnover）并回传至 `step info`，`tests/test_core_env.py` 新增对应断言并通过。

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
- Implemented Phase 1.6 execution constraints refinement in `src/envs/core.py`:
  - added config entry: `band_notional` with validation,
  - extended `_apply_execution_constraints` to support notional-band hold (`band_notional`) and optional structured report output (`return_report=True`),
  - report now returns per-constraint hit masks/counts (`band_weight/band_notional/min_notional/min_weight/mask_enforced`) and aggregated `hit_mask`,
  - `env.step` now returns `constraint_hit_mask` and `constraint_report` in `info` for closed-loop traceability.
- Extended `tests/test_core_env.py`:
  - added `band_notional` no-trade threshold unit test with hit-mask assertion,
  - added `step`-path constraint report回传测试（覆盖 `constraint_hit_mask` 与 `hit_counts`）。
- Implemented Phase 1.7 execution constraints hardening in `src/envs/core.py`:
  - added config entry: `min_trade_notional` and kept `min_notional` as backward alias with consistency validation,
  - layered notional constraints as `band_notional -> min_trade_notional` to keep threshold behavior deterministic,
  - stabilized hit reporting with epsilon-based order detection and explicit report fields (`min_trade_notional_hit_mask`, alias `min_notional_hit_mask`, `effective_min_trade_notional`).
- Extended `tests/test_core_env.py`:
  - added `min_trade_notional` threshold unit test,
  - added backward alias compatibility test for `min_notional`,
  - added `band_notional` vs `min_trade_notional` layering test,
  - added repeated-call hit-stat stability test.
- Implemented Phase 1.8 execution diagnostics extension in `src/envs/core.py`:
  - added step-level execution diagnostics payload (`execution_diagnostics`) with stable turnover fields,
  - exposed top-level aliases in `step info` (`turnover`, `constraint_hit_ratio`) for lightweight consumption,
  - extended constraint report with stable denominator fields and ratios (`n_legs`, `n_active_orders`, `hit_ratios`, `active_order_hit_ratios`).
- Extended `tests/test_core_env.py`:
  - expanded step-info assertions to cover turnover and constraint hit-ratio diagnostics,
  - added zero-active-order stability test to ensure ratio fields remain deterministic (`0.0`) without divide-by-zero behavior.
- Implemented Phase 1.9 execution cost diagnostics extension in `src/envs/core.py`:
  - added cost decomposition ratio fields (`cost_fee_ratio/cost_slippage_ratio/cost_impact_ratio`) into `execution_diagnostics`,
  - expanded nested `cost_breakdown` with ratio placeholders for fee/slippage/impact,
  - exposed top-level step-info aliases for decomposed costs (`execution_cost_fee/slippage/impact` and ratio variants) plus `execution_cost_breakdown`.
- Extended `tests/test_core_env.py`:
  - expanded no-active-order stability assertions to cover all new cost decomposition placeholders,
  - added step-info decomposition assertions for deterministic non-zero cost path.
- Implemented Phase 1.10 execution cost diagnostics polish in `src/envs/core.py`:
  - added cost normalization helper fields (`cost_*_per_notional`, `cost_*_per_turnover`) with zero-denominator safe fallback,
  - expanded nested `cost_breakdown` with per-notional/per-turnover placeholders for fee/slippage/impact/total,
  - exposed top-level step-info aliases (`execution_cost_*_per_notional`, `execution_cost_*_per_turnover`) for lightweight monitoring.
- Extended `tests/test_core_env.py`:
  - expanded zero-active-order stability assertions to include all per-notional/per-turnover placeholders,
  - added deterministic non-zero path assertions for diagnostics + step-info normalization fields.

## Reproduce
- `pytest tests/test_masks.py -q`
- `pytest tests/test_normalizer.py -q`
- `pytest tests/test_core_env.py -q`
- `pytest -q`

## Stop conditions
- Max iterations: 500
- Stop if: repeated same failure 5x OR no improvement 5x OR costs exceed budget
