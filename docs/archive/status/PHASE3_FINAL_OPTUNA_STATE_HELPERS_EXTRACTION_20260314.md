# Phase 3 Final Optuna State Helpers Extraction

Date: `2026-03-14`

> Historical-only note:
> - this file records one Phase 3 helper-extraction pass
> - do not treat it as the current Phase 3 contract or current todo list
> - for active behavior, start from `PIPELINE.md`, `docs/CURRENT_CONTRACT.md`,
>   `docs/archive/status/README.md`, and the current code under
>   `src/pipeline/phase3/`

Scope:

- `src/pipeline/phase3/final_optuna_state_helpers.py`
- `src/pipeline/phase3/final_optuna.py`
- `src/train_impl.py`
- `tests/test_kwargs_builder_flow.py`

Goal:

- extract Final Optuna trial path/state/summary normalization helpers out of `final_optuna.py` / `train_impl`
- preserve `src.train_impl` as the compatibility export surface

## Landed In This Pass

Added canonical shared module:

- `src/pipeline/phase3/final_optuna_state_helpers.py`

Moved into that module:

- `_finalist_run_dir`
- `_finalist_trial_dir`
- `_finalist_trial_spec_path`
- `_finalist_trial_state_path`
- `_finalist_trial_summary_path`
- `_write_finalist_trial_spec_if_missing`
- `_ensure_finalist_trial_state`
- `_update_finalist_trial_state`
- `_load_finalist_trial_summary_payload`
- `_normalize_final_optuna_trial_summary_payload`

Compatibility preserved:

- `src.train_impl` now imports and re-exports `_normalize_final_optuna_trial_summary_payload`
- `src/pipeline/phase3/final_optuna.py` now imports the path/state helpers directly instead of defining them inline or routing the summary normalizer through `_legacy`
- wrapper coverage was extended in `tests/test_kwargs_builder_flow.py`

## What This Pass Deliberately Did Not Touch

This pass did not change:

- Optuna study creation
- trial scheduling
- objective scoring
- failure record construction
- SB3/diffusion execution behavior

Those remain behaviorful orchestration concerns and should move only if there is an operational reason.

## Alias Count Snapshot

Measured by counting `name = _legacy.name` bindings in canonical orchestration files.

Before this pass:

- `src/pipeline/phase3/auto_iteration.py`: `49`
- `src/pipeline/phase3/final_optuna.py`: `48`

After this pass:

- `src/pipeline/phase3/auto_iteration.py`: `49`
- `src/pipeline/phase3/final_optuna.py`: `47`

Interpretation:

- the remaining `final_optuna.py` alias debt is now mostly behaviorful helper logic
- import-only/state-only debt has been reduced further without reopening orchestration behavior

## Recommended Next Step

Keep the same narrow approach.

The next sane slice is:

- extract grouped Final Optuna failure/report payload helpers

Good candidates are helper sets around:

- failure record normalization
- stale/deploy artifact payload updates
- trial registry row assembly

Avoid touching:

- study sampling/pruning behavior
- per-trial execution paths
- promotion semantics

## Verification

Validated with:

```bash
./.phase3-py311/bin/pytest -q tests/test_structural_auto_iteration.py tests/test_final_optuna_tuning.py tests/test_kwargs_builder_flow.py
```

Result:

```text
60 passed, 2 warnings
```
