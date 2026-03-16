# Phase 3 Legacy Alias Debt Audit

Date: `2026-03-14`

> Historical-only note:
> - this file records a cleanup-time alias-reduction pass
> - do not treat it as the current Phase 3 contract or current todo list
> - for active behavior, start from `PIPELINE.md`, `docs/CURRENT_CONTRACT.md`,
>   `docs/archive/status/README.md`, and the current code under
>   `src/pipeline/phase3/`

Scope:

- `src/pipeline/phase3/auto_iteration.py`
- `src/pipeline/phase3/final_optuna.py`
- `src/train_impl.py`

Goal:

- reduce low-risk alias debt without reopening Phase 3 orchestration refactor

## What Was Reduced In This Pass

Low-risk direct-import cleanup landed for helpers that already had canonical homes outside `src.train_impl`.

Completed:

- `rl_candidates` parsing/loading moved into `src/pipeline/phase3/promotion_helpers.py`
- `src.train_impl._parse_rl_candidate_group` now delegates to the canonical helper
- `src.train_impl._load_phase3_rl_candidates` now delegates to the canonical helper
- `auto_iteration.py` now imports these directly instead of routing through `train_impl`:
  - model/runtime helper aliases:
    - `_is_diffusion_algorithm`
    - `_normalize_algorithm_name`
    - `_parse_variant_signature`
  - common serialization helpers:
    - `_load_json_payload`
    - `_serialize_optional_path`
    - `_to_optional_float`
    - `_to_optional_int`
    - `_to_optional_str`
  - promotion helpers:
    - `_load_phase3_rl_candidates`
    - `_select_baselines_with_temporal_family_coverage`
  - active baseline resolver:
    - `resolve_phase3_active_baseline_report_path`
- `final_optuna.py` now imports these directly instead of routing through `train_impl`:
  - model/runtime helper aliases:
    - `_is_diffusion_algorithm`
    - `_normalize_algorithm_name`
  - common serialization helpers:
    - `_as_list`
    - `_load_json_payload`
    - `_phase3_trial_state_path`
    - `_phase3_trial_summary_path`
    - `_serialize_optional_path`
    - `_to_optional_float`
    - `_to_optional_int`
    - `_to_optional_str`
  - promotion helpers:
    - `_load_phase3_rl_candidates`
    - `_passes_promotion_hard_filters`
  - canonical path/helper imports:
    - `build_structural_trial_specs`
    - `resolve_auto_iteration_report_path`

## Alias Count Snapshot

Measured by counting `name = _legacy.name` bindings inside the orchestration files.

Before this pass:

- `src/pipeline/phase3/auto_iteration.py`: `69`
- `src/pipeline/phase3/final_optuna.py`: `71`

After this pass:

- `src/pipeline/phase3/auto_iteration.py`: `57`
- `src/pipeline/phase3/final_optuna.py`: `57`

Interpretation:

- this pass removed the thin compatibility aliases that were already canonical elsewhere
- the remaining debt is mostly not import-only cleanup anymore

## What Still Remains

The remaining alias debt is concentrated in four buckets:

### 1. Phase 3 policy/resume helpers still owned by `train_impl`

Examples:

- diffusion progressive schedule helpers
- trial state lookup/update helpers
- Phase 3 mode / pinned-scale / hard-filter resolution helpers
- finalist scoring / prune-decision helpers

These are still business-logic helpers, not just import indirections.

### 2. Execution helpers still owned by `train_impl`

Examples:

- `_execute_phase3_algorithm_group_calls`
- `_run_single_structural_sb3_trial`
- `_run_single_diffusion_trial`
- model-alignment / Optuna loader helpers

Moving these would touch orchestration behavior and should not be done casually.

### 3. Shared serialization/report helpers still split across layers

Examples:

- report identity helpers
- final-Optuna summary normalization
- some score/failure payload helpers

These can be migrated later, but should move as grouped helper slices, not as random one-offs.

### 4. Phase 3 dataclasses/constants still sourced from `train_impl`

Examples:

- `AutoIterationTrialResult`
- `FinalOptunaTrialResult`
- `FinalistCandidate`
- several Phase 3 constants

These are low-risk to move only if a stable Phase 3 types/constants module is introduced.

## Recommended Next Step

Do not reopen a broad Phase 3 rewrite.

If more cleanup is needed, the next sane slice is:

1. extract a small `src/pipeline/phase3/types.py` for dataclasses/constants
2. extract a grouped `src/pipeline/phase3/io_helpers.py` or `trial_state_helpers.py`
3. leave execution runners and Optuna orchestration behavior alone unless there is an operational reason

## Verification For This Pass

Validated with:

```bash
./.phase3-py311/bin/pytest -q tests/test_structural_auto_iteration.py tests/test_final_optuna_tuning.py tests/test_kwargs_builder_flow.py
```

Result:

```text
56 passed, 2 warnings
```
