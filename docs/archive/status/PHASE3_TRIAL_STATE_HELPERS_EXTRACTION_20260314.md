# Phase 3 Trial State Helpers Extraction

Date: `2026-03-14`

> Historical-only note:
> - this file records one Phase 3 helper-extraction pass
> - do not treat it as the current Phase 3 contract or current todo list
> - for active behavior, start from `PIPELINE.md`, `docs/CURRENT_CONTRACT.md`,
>   `docs/archive/status/README.md`, and the current code under
>   `src/pipeline/phase3/`

Scope:

- `src/pipeline/phase3/trial_state_helpers.py`
- `src/train_impl.py`
- `src/pipeline/phase3/auto_iteration.py`
- `tests/test_kwargs_builder_flow.py`

Goal:

- extract structural Phase 3 trial state / trial summary IO helpers out of `src.train_impl`
- preserve `src.train_impl` as the compatibility export surface

## Landed In This Pass

Added canonical shared module:

- `src/pipeline/phase3/trial_state_helpers.py`

Moved into that module:

- `_ensure_phase3_trial_state`
- `_update_phase3_trial_state`
- `_load_phase3_trial_summary`
- `_load_phase3_trial_state_lookup`

Internal-only implementation detail moved with them:

- structural trial state template assembly
- checkpoint path existence resolution for structural trial summaries

Compatibility preserved:

- `src.train_impl` now imports and re-exports the canonical helper functions
- `src/pipeline/phase3/auto_iteration.py` now imports these directly instead of routing through `_legacy`
- wrapper coverage was extended in `tests/test_kwargs_builder_flow.py`

## Why This Pass Did Not Touch Final Optuna State Helpers

`final_optuna.py` still owns its own finalist-specific nested state helpers.

Those helpers are not the same structural-trial payload shape:

- different directory layout
- different manifest fields
- seed-run-specific state structure

So this pass only extracted the shared structural-trial state slice and stopped there.

## Alias Count Snapshot

Measured by counting `name = _legacy.name` bindings in canonical orchestration files.

Before this pass:

- `src/pipeline/phase3/auto_iteration.py`: `53`
- `src/pipeline/phase3/final_optuna.py`: `48`

After this pass:

- `src/pipeline/phase3/auto_iteration.py`: `49`
- `src/pipeline/phase3/final_optuna.py`: `48`

Interpretation:

- `auto_iteration.py` shed the remaining structural trial-state import indirections
- the next remaining debt is mostly behaviorful helpers or final-Optuna-specific state/report logic

## Recommended Next Step

Stay narrow.

The next sane slice is one of:

- extract final-Optuna summary/state normalization helpers into a small dedicated module
- or extract grouped failure/report payload helpers used by final Optuna, without touching execution behavior

Avoid touching:

- diffusion/SB3 execution helpers
- trial scheduling behavior
- Optuna search behavior

## Verification

Validated with:

```bash
./.phase3-py311/bin/pytest -q tests/test_structural_auto_iteration.py tests/test_final_optuna_tuning.py tests/test_kwargs_builder_flow.py
```

Result:

```text
59 passed, 2 warnings
```
