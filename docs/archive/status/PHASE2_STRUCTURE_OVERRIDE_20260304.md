# Phase 2 Structure Override (2026-03-04)

This document is the active Phase 2 execution policy and overrides the older "full Cartesian matrix sweep" interpretation in `ARCHITECTURE.md` for production runs.

Current status note (2026-03-15):

- the key active Phase 2 contract has now been summarized in `PIPELINE.md` and
  `ARCHITECTURE.md`
- this file remains the detailed rationale / change log for the Phase 2
  reduction and acceleration decisions
- if a high-level rule conflicts with current active configs or the main
  contract docs, prefer the main contract docs plus the active config files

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
  - CUDA runs now support GPU safety guards:
    - explicit worker cap: `matrix.parallel_trials_gpu_cap`
    - OOM backoff: if parallel startup hits CUDA OOM, workers are reduced and remaining tasks are retried automatically.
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
  - Shell defaults were added in `scripts/legacy/run_real_pipeline.sh`.

- Environment-side allocation pressure was reduced:
  - Reused buffers in action-to-target conversion path to avoid repeated temporary allocations each step.
  - Step hot path now uses additional in-place updates to reduce implicit copies:
    - `reset()` no longer reallocates state arrays (`shares`, `w_prev`, `delta_exec`), uses `.fill(...)` reuse.
    - `step()` reuses preallocated float32 buffers for `w_hard/w_target` conversion (`np.copyto`) and `delta_exec` (`np.subtract(out=...)`).
    - Masking in `_action_to_target_weights` / `_apply_rebalance_band` uses in-place multiply (`np.multiply(out=...)`) instead of extra mask-write patterns.
  - Added layout guards for key observation/state arrays (`float32 + C_CONTIGUOUS`) to reduce hidden conversion copies in the training loop.
  - Implementation: `src/envs/stock_env.py` (preallocated arrays around `_action_to_target_weights` path).

- Data preparation cross-process reuse (C1) was added for Phase 2:
  - `StockEnv` now supports disk-backed prepared-data cache with hash-keyed entries and lock coordination.
  - Cache stores preprocessed arrays (`feature_cube`, `macro`, `prices`, `tradeable`, `dates`, `tickers`) and loads via `np.load(..., mmap_mode="r")` to avoid repeated CSV/parquet + rolling + mask rebuild per worker.
  - Phase 2 REAL enables it by default in `conf/train/matrix_18_sac_real.yaml`:
    - `env.enable_disk_cache: true`
    - `env.disk_cache_dir: runs/cache/phase2_env_prepared`
  - Implementation:
    - `src/envs/stock_env.py` (`_prepare_data_cached` + disk cache helpers)
    - `src/train_impl.py` (`_build_env_kwargs` passthrough)

- Phase 2 timing bill + fold-progress instrumentation was added:
  - Worker now writes stage timing events to `runs/.../timing.jsonl` (JSONL):
    - trial start
    - probe env init
    - train timing (`env_init`, `model_init`, `learn`, `learn_rollout_est`, `learn_update`)
    - fold eval timing (`eval_total`, `env_step_total`, `env_step_count`)
    - fold done, checkpoint save, trial done
  - Added in-training fold progress logs:
    - `MATRIX_FOLD_PROGRESS ... timesteps=x/total pct=...`
  - This enables real fold progress tracking instead of elapsed-time guessing.
  - Implementation:
    - `src/train_impl.py` (`_append_timing_event`, matrix trial callback/timing writes)
    - `src/rl_agents/fast_sac.py` (learn/update time accumulation)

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
6. Keep mask build on Phase-2 fast path (C2 alignment):
   - `env.skip_data_valid_mask: true` remains default for Phase 2 REAL
   - min-history mask remains vectorized (`cumsum`/rolling-equivalent), avoiding Python loop hot path

Future candidates (pending):

7. Further reduce learner update density (`train_freq`/`gradient_steps` tuning) to improve throughput, with controlled validation of ranking stability.

## Phase 2 Execution Update (2026-03-05)

- Phase 2 deploy retrain is now disabled by default.
  - Purpose: Phase 2 is used for walk-forward CV ranking/selection, not final deploy checkpoint training.
  - Config switch: `rl.phase2_deploy_train_enabled` (default `false`) in `conf/train/matrix_18_sac_real.yaml`.
  - Behavior:
    - when `false`: all Phase 2 trials run fold CV only (no extra deploy train after folds);
    - when `true`: legacy behavior remains available (pilot still skips deploy train).
  - Implementation: `src/train_impl.py` (`_run_single_matrix_trial`, `run_matrix_18_sac` reuse gate).

- Parallel-trial workers are now stage-overridable to keep CPU/GPU allocation flexible.
  - New optional matrix keys:
    - `matrix.parallel_trials_pilot`
    - `matrix.parallel_trials_matrix`
    - `matrix.parallel_trials_full_grid`
  - Optional per-stage tuning keys are also supported (`*_candidates`, `*_max`, `*_gpu_cap`, `*_target_utilization`, `*_gpu_reserve_mb`, `*_gpu_mem_per_worker_mb`).
  - Tail waves are naturally handled by task count (`max_workers` is capped by remaining tasks), e.g. `9 tasks @ 4 workers -> 4 + 4 + 1`.
  - Implementation: `src/train_impl.py` (`_resolve_stage_parallel_trial_workers`).

## Phase 2 Performance Candidate Board (2026-03-05, appended)

Status legend:
- `done`: implemented in current workspace
- `pending`: candidate kept for next optimization wave

1. `done` - Env-step fast path when band/notional controls are off.
   - Goal: skip redundant rebalance-band/min-notional filtering work for the common Phase2 profile (`band_weight=0`, `band_notional=0`, `min_trade_notional=0`).
   - Implementation:
     - `src/envs/stock_env.py`:
       - added fast-path guards (`_rebalance_band_enabled`, `_enforce_min_trade_notional`)
       - skip `_apply_rebalance_band` when all band gates are off
       - skip min-notional mask passes in `_rebalance_to_target` when `min_trade_notional<=0`
       - reused preallocated portfolio-weight buffers to avoid per-step allocations

2. `pending` - Reduce learner update density (`train_freq`/`gradient_steps`) with rank-stability check.
   - Goal: reduce `learn_update_sec` share while preserving Phase2 ranking consistency.
   - Planned validation: compare top-k rank overlap / Spearman between old vs new profile.

3. `pending` - Add early-stop/elimination policy across trials (successive halving style).
   - Goal: cut total Phase2 wall-clock by terminating low-potential trials after early fold signals.
   - Constraint: keep walk-forward CV selection rules auditable.

4. `done` - Training env minimal step-info path (reduce Python object churn).
   - Goal: avoid constructing rich per-step `info` payload during rollout collection.
   - Implementation:
     - `src/envs/stock_env.py`: added `emit_step_info` switch (empty `info` in training path)
     - `src/train_impl.py`: `_build_training_env_kwargs` now supports `rl.train_emit_step_info`
     - `conf/train/matrix_18_sac_real.yaml`: `rl.train_emit_step_info: false`
   - Note: evaluation path still keeps step info enabled (needed for NAV/turnover metrics).

5. `done` - Parallel wave target shifted to 6 workers for Phase2 matrix stages.
   - Goal: reduce pilot/matrix wave count (`9 -> 6+3`, `18 -> 6+6+6`) while keeping stage-level control.
   - Implementation:
     - `conf/train/matrix_18_sac_real.yaml`:
       - `matrix.parallel_trials_pilot: 6`
       - `matrix.parallel_trials_matrix: 6`
       - `matrix.parallel_trials_full_grid: 6`
       - `matrix.parallel_trials_gpu_cap: 6`
   - Next measurement task (pending execution): run partial Fold-1 A/B (`parallel=4` vs `parallel=6`) before full rerun.
   - Note: temporary A/B config files were cleaned from `conf/train/` to avoid stale-entry confusion.

## Phase 2 Structure Hardening Update (2026-03-05, appended)

Applied decisions (A/B/C) for the next full Phase2 rerun:

1. `done` - Matrix stage hard-disables pilot-result reuse.
   - Change: matrix-stage task build no longer uses `MATRIX_TRIAL_REUSE` path.
   - Effect: after pilot selects `selected_logit_scale`, matrix stage always executes all 18 variants explicitly.
   - Rationale: avoid hidden coupling between pilot trial and matrix trial accounting.
   - Implementation: `src/train_impl.py` (`run_matrix_18_sac`).

2. `done` - Matrix stage uses a new seed disjoint from pilot seed set.
   - Change: `matrix.reduction.final_seed` updated to `20260306`.
   - Pilot seeds remain `[20260303, 20260304, 20260305]`.
   - Rationale: remove overlap by construction and keep matrix-stage evaluation clean.
   - Implementation: `conf/train/matrix_18_sac_real.yaml`.

3. `done` - Pilot is treated strictly as logit-scale selector; matrix leaderboard no longer mixes pilot scores.
   - Change:
     - pilot results retained for `pilot_logit_summary` and `selected_logit_scale`;
     - ranking/leaderboard/best-overall use matrix-stage results only.
   - Effect:
     - execution plan remains `9 (6+3) pilot` + `18 (6+6+6) matrix`;
     - phase report now exposes matrix-only trial ranking plus total/pilot/matrix counts.
   - Implementation: `src/train_impl.py` (`run_matrix_18_sac`).

4. `done` - Phase3 baseline pool enforces temporal family coverage.
   - Change: when selecting `top_architectures`, ensure each temporal family has at least one representative (if capacity allows), then fill remaining slots by rank.
   - Current practical setup: `top_architectures=3` and temporal families `{TCN, Mamba, PatchTST}` -> at least one per family.
   - Implementation:
     - `src/train_impl.py` (`_select_baselines_with_temporal_family_coverage`)
     - `src/train_impl.py` (`run_structural_auto_iteration`, `enforce_temporal_family_coverage`, default `true`).

## Phase3 Manual Exception Note (2026-03-05, appended)

This section records a one-time manual promotion exception requested by operator judgment.
Default policy is unchanged for future runs.

- Exception purpose:
  - reduce potential bias from Phase2 pilot logit-scale screening and keep cross-family representation for the next stage.

- Manual Phase3 baseline set for this run only:
  - `TCN-DeepSets-EntmaxHard`
  - `Mamba-DeepSets-EntmaxHard`
  - `PatchTST-Attn-EntmaxHard`

- Where this manual selection is written (source of truth for current run):
  - `conf/exec/baseline_report_phase3_active.json`
  - field: `selected_models` (exactly the 3 baseline variants above).

- Which config uses this baseline pool:
  - `conf/train/structural_auto_iteration_real.yaml`
  - key: `auto_iteration.baseline_report_path=conf/exec/baseline_report_phase3_active.json`

- Reverting to normal/default selection for future cycles:
  - edit `conf/train/structural_auto_iteration_real.yaml`
  - set `auto_iteration.baseline_report_path=baseline_models/baseline_report.json`
  - then selection returns to the standard rule (family coverage + rank).
