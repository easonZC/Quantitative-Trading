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
