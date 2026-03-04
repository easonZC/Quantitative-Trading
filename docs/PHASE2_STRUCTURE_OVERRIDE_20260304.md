# Phase 2 Structure Override (2026-03-04)

This document is the active Phase 2 execution policy and overrides the older "full Cartesian matrix sweep" interpretation in `ARCHITECTURE.md` for production runs.

## Scope

- Applies to `runner: matrix_18_sac` in REAL mode.
- Implemented in:
  - `src/train_impl.py` (`run_matrix_18_sac`)
  - `conf/train/matrix_18_sac_real.yaml` (`matrix.reduction`)

## Previous vs New Structure

## Previous (full-grid)

- Trials:
  - `18 variants x 3 seeds x 3 logit_scales x 1 cash_scale = 162 trials`
- Training jobs (with 4-fold CV + 1 deploy train per trial):
  - `162 x 5 = 810 SAC trainings`

## New (two-stage reduction)

### Stage A: Pilot logit selection

- Run one robust/light reference variant:
  - Default: `TCN-None-EntmaxOnly`
- Sweep:
  - `3 seeds x 3 logit_scales x 1 cash_scale = 9 pilot trials`
- Select one `logit_scale` by:
  - max(`mean val_sharpe`)
  - tie-breaker: max(`mean total_return`)
  - final tie-breaker: smaller `logit_scale`

### Stage B: Full 18-variant comparison

- Fix selected `logit_scale`
- Fix one `seed` and one `cash_scale`
- Run:
  - `18 variants x 1 seed x 1 logit_scale x 1 cash_scale = 18 trials`

### Total cost

- Trials: `9 + 18 = 27`
- Training jobs: `27 x 5 = 135`
- Relative reduction vs previous:
  - `810 -> 135` (about 6x fewer SAC trainings)

## Config Contract

In `conf/train/matrix_18_sac_real.yaml`:

```yaml
matrix:
  seeds: [20260303, 20260304, 20260305]
  logit_scales: [1.0, 5.0, 15.0]
  cash_scales: [1.0]
  reduction:
    enabled: true
    pilot_variant: TCN-None-EntmaxOnly
    pilot_cash_scale: 1.0
    final_seed: 20260303
    final_cash_scale: 1.0
```

Notes:
- If `matrix.reduction.enabled=false`, behavior falls back to the full grid.
- Reduction is only activated in REAL mode.

## Reporting

`matrix_report.json` now includes:
- `phase2_structure.mode`:
  - `two_stage_reduction` or `full_grid`
- `phase2_structure.reduction`:
  - pilot settings, per-logit pilot summary, selected logit, final seed/cash, and reuse count
- `trial_grid.planned_trials` and `trial_grid.executed_trials`

This keeps downstream `extract_baseline_models` compatibility because leaderboard still covers all 18 variants.

## Why this override exists

The full-grid design was computationally expensive for REAL mode and caused very long wall-clock time with limited incremental value in Phase 2. The two-stage policy preserves architecture coverage (all 18 variants) while moving expensive mapping-scale search to later stages (especially `final_optuna_tuning_real`).

## SAC Speed Profile Update (2026-03-04)

To reduce CPU-bound SAC overhead in Phase 2 while keeping training behavior reasonable, the REAL profile was updated in `conf/train/matrix_18_sac_real.yaml`:

- `total_timesteps`: `20000 -> 12000`
- `buffer_size`: `512 -> 8192`
- `learning_starts`: `4 -> 1024`
- `batch_size`: `8 -> 64`
- `train_freq`: `1 -> 4`
- `gradient_steps`: `1` (unchanged)
- `learning_rate`: `0.0003` (unchanged)
- `tau`: `0.005` (unchanged)
- `gamma`: `0.99` (unchanged)

Rationale:
- Prior setup triggered many tiny SAC updates and made training CPU-heavy.
- New setup reduces update-call frequency and increases per-update batch density, which improves end-to-end throughput and GPU utilization stability for Phase 2 ranking runs.

Approximate update-call comparison:
- Previous: `(20000 - 4) / 1 * 1 ≈ 19996`
- New: `(12000 - 1024) / 4 * 1 ≈ 2744`
