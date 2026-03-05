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

## Phase 2 Acceleration Change Log (2026-03-04, appended)

This section records the additional REAL-mode performance changes made after the initial structure override.

- Trial-level parallelism was added for Phase 2 in `run_matrix_18_sac`:
  - `matrix.parallel_trials` now controls concurrent trial workers.
  - Execution uses `ProcessPoolExecutor` with `spawn` for isolation/stability.
  - Worker auto-sizing can use effective cgroup CPU quota when configured as `auto`.
  - Implementation: `src/train_impl.py` (`_resolve_parallel_trial_workers`, `_run_matrix_trial_tasks`).

- Current active Phase 2 REAL runtime profile (`conf/train/matrix_18_sac_real.yaml`):
  - `rl.n_envs: 1`
  - `rl.vec_env: dummy`
  - `matrix.parallel_trials: auto` (candidates `[3, 6, 9]`, cap `9`, target utilization `0.75`)
  - `rl.total_timesteps: 4000` (about `5 x 4000 = 20000` timesteps per trial with 4 CV folds + deploy train)
  - `rl.train_freq: 4`
  - `rl.gradient_steps: 1`
  - `env.simplex_mode: sparsemax`
  - `env.skip_data_valid_mask: true`

- Subprocess thread-cap controls were added for SB3 subproc environments:
  - Sets `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`.
  - Torch intra/inter-op thread cap is applied in subproc workers only.
  - Implementation: `src/train_impl.py` (`_configure_subproc_thread_cap`, `_build_sb3_vec_env`).
  - Shell defaults were added in `scripts/run_real_pipeline.sh`.

- Environment-side allocation pressure was reduced:
  - Reused buffers in action-to-target conversion path to avoid repeated temporary allocations each step.
  - Implementation: `src/envs/stock_env.py` (preallocated arrays around `_action_to_target_weights` path).

- Learner/update-side redundant work reductions were implemented for Phase 2 SAC:
  - Added `FeatureCachedSAC` to reuse critic observation features in shared-extractor mode within each gradient step.
  - This removes one duplicate feature-extractor pass per update step.
  - Implementation: `src/rl_agents/fast_sac.py`, wired in `src/train_impl.py` (Phase 2 matrix trainer).

- Feature-extractor/mixer hot-path cleanups:
  - `MatrixFeatureExtractor.forward` now pools stock/mixed branches directly without materializing an extra concatenated `[B, N, 2D]` tensor.
  - Base mixer mask path avoids duplicate validate/mask work for already-validated masks.
  - `DeepSetsMixer` no longer applies a second redundant mask multiply at return (base class already masks output).
  - Implementation:
    - `src/train_impl.py` (`MatrixFeatureExtractor.forward`)
    - `src/models/mixers/base_cross_asset_mixer.py`
    - `src/models/mixers/deepsets_mixer.py`

- Validation state for the above updates:
  - `py_compile` passed for modified modules.
  - Target tests passed:
    - `tests/test_models_base.py`
    - `tests/test_matrix_components.py`
    - `tests/test_matrix_run.py`

## Candidate Execution Status (2026-03-04)

Implemented now:

1. Skip deploy retrain in pilot-logit stage (Stage A) while keeping fold-metric ranking logic unchanged.
2. Enable CUDA worker fast-path runtime flags (`TF32 matmul`, `TF32 cudnn`, `cudnn benchmark`).
3. Replace fixed parallel-trial count with auto-tuned worker selection.
4. Extend env-step allocation cleanup in rebalance/band paths with logic consistency preserved:
   - fees
   - minimum trade notional
   - tradeable mask behavior
5. Add a lighter Phase-2 search profile (`phase2_light_sweep_v1`) for faster ranking:
   - narrower temporal/mixer widths in `conf/train/matrix_18_sac_real.yaml`
   - smaller SAC head (`net_arch: [64, 64]`)
   - single-critic setup for Phase 2 (`rl.sac_n_critics: 1`)
   - explicit tradeoff metadata written into `matrix_report.json` under `phase2_search_profile`

Future candidates (pending):

6. Further reduce learner update density (`train_freq`/`gradient_steps` tuning) to improve throughput, with controlled validation of ranking stability.
