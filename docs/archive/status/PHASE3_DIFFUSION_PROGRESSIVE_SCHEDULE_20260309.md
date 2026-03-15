# Phase 3 Diffusion Progressive Spec Schedule — 2026-03-09

## Goal

- Keep structural spec generation unchanged.
- Keep trial / registry / summary file structure unchanged.
- Reduce diffusion Phase 3-1 executed trial count by changing only the scheduling policy.

## New scheduling rule

- For each diffusion `(variant + algorithm)` group:
  - run `structural_id=1` for **all** groups
  - rank groups using the existing Phase 3 logic
  - run `structural_id=2` only for the **top 50%**
  - rank again using the same logic
  - run `structural_id=3` only for the **top 4**

## What stays unchanged

- `structural_specs_manifest.json` still materializes the full spec list.
- `structural_id` assignment stays stable.
- Every executed trial still writes the normal:
  - `trial_spec.json`
  - `trial_state.json`
  - `trial_summary.json`
  - `folds/<fold_id>_summary.json`
- Unexecuted specs remain in the manifest / registry but are simply not scheduled.

## Runner semantics

- Diffusion Phase 3-1 is now `continue-on-failure`:
  - any single diffusion trial exception is isolated at the trial level
  - the parent process records the failure into `trial_state.json` / `trial_registry.json`
  - the remaining diffusion trials keep running
- Failure metadata is now explicit:
  - `failure_type` (`cuda_oom`, `cuda_invalid_config`, generic exception, etc.)
  - `failure_stage` (`stage1` / `stage2` / `stage3`)
  - `failure_context.group_key`
  - `failure_context.algorithm`
  - `failure_context.structural_id`

## Registry / status semantics

- Diffusion trial raw `status` still records the terminal/runtime state:
  - `pending`, `running`, `done`, `failed`, `pruned`
- `trial_state.json` and `trial_registry.json` now also carry schedule semantics:
  - `status_semantic=pending_scheduled`
  - `status_semantic=pending_unscheduled`
  - `status_semantic=dropped_by_progressive_schedule`
  - `status_semantic=failed_retryable` (for retry-eligible OOM only)
- `progressive_schedule.disposition` clarifies why a non-terminal slot exists:
  - `scheduled`
  - `unscheduled`
  - `dropped`
- Typical interpretations:
  - `pending_scheduled`: already in the active progressive execution set
  - `pending_unscheduled`: materialized in the manifest but waiting for a future progressive decision
  - `dropped_by_progressive_schedule`: materialized for auditability, but no longer runnable under the current progressive outcome

## OOM fallback

- The benchmark/default diffusion config is unchanged.
- Automatic OOM fallback is intentionally narrow:
  - only `idql`
  - only the heavy `Mamba + IDQL` family
  - `diffusion_ql` is not downscaled by this rule
- Automatic retry budget:
  - at most `1` automatic retry per trial
- Current fallback ladder:
  - first eligible downshift: `batch_size 128 -> 64`
  - if a future base config already starts below that, the next predefined step is `64 -> 32`
- Fallback tracing is explicit in state / summary:
  - `retry`
  - `oom_fallback`
  - `fallback_used`
  - `fallback_level`
  - `original_training_config`
  - `resolved_training_config`
  - `fallback_history`

## PatchTST invalid-config handling

- `CUDA invalid configuration argument` is now classified separately as `failure_type=cuda_invalid_config`.
- These trials are isolated and marked failed.
- They are not blindly retried via the OOM fallback path.

## Resume rule

- Resume keeps the same `run_id`.
- `done` trials with a valid summary/checkpoint are reused and never rerun.
- Diffusion `failed` trials are resumed only when they are retry-eligible OOM cases with retry budget remaining.
- Terminal failures such as `cuda_invalid_config` stay failed and are skipped on resume.
- These changes do not alter:
  - manifest generation
  - SB3 result handling
  - Phase 3-2 / Final Optuna logic

## Current active roster budget

- Active diffusion variants:
  - `PatchTST-Attn-EntmaxHard`
  - `Mamba-DeepSets-EntmaxHard`
  - `TCN-DeepSets-EntmaxHard`
- Active diffusion algorithms:
  - `diffusion_ql`
  - `idql`
- Therefore current diffusion `(variant + algorithm)` group count is:
  - `6`

### Budget comparison

- Full materialized slots under the current manifest generation rule:
  - `6 groups * 6 materialized specs = 36 trial slots`
- Old fixed diffusion budget (`3 specs/group`):
  - `6 * 3 = 18 trials`
- New progressive schedule estimate:
  - stage 1: `6`
  - stage 2: `3`
  - stage 3: `3`
  - total: `12 trials`

## Validation

- Unit tests:
  - `./.phase3-py311/bin/pytest -q tests/test_structural_auto_iteration.py tests/test_final_optuna_tuning.py`
  - result: `22 passed`
- A full dry-run of `conf/train/structural_auto_iteration_real.yaml` reached the new schedule logging path successfully, but later hit an existing diffusion CUDA OOM during actual model training; this is separate from the scheduling change itself.

## GPU dispatch switch

- Phase 3 now also has an opt-in diffusion GPU dispatch switch in:
  - `conf/train/structural_auto_iteration_real.yaml`
- New fields:
  - `auto_iteration.diffusion_gpu_dispatch.enabled`
  - `auto_iteration.diffusion_gpu_dispatch.gpu_ids`
  - `auto_iteration.diffusion_gpu_dispatch.isolate_process_per_trial`
- Current default:
  - dispatch disabled
  - per-trial process isolation enabled
- Intended future use:
  - when multiple GPUs are available, set `enabled: true`
  - populate `gpu_ids`, for example `[0, 1, 2]`
  - raise `trial_parallel.diffusion` accordingly
  - diffusion trials will then be queued separately per GPU instead of contending on a single device
