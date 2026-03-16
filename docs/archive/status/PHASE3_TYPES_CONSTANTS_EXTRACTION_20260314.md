# Phase 3 Types And Constants Extraction

Date: `2026-03-14`

> Historical-only note:
> - this file records one Phase 3 helper-extraction pass
> - do not treat it as the current Phase 3 contract or current todo list
> - for active behavior, start from `PIPELINE.md`, `docs/CURRENT_CONTRACT.md`,
>   `docs/archive/status/README.md`, and the current code under
>   `src/pipeline/phase3/`

Scope:

- `src/pipeline/phase3/types.py`
- `src/train_impl.py`
- `src/pipeline/phase3/auto_iteration.py`
- `src/pipeline/phase3/final_optuna.py`
- `tests/test_kwargs_builder_flow.py`

Goal:

- extract the remaining low-risk Phase 3 dataclasses/constants out of `src.train_impl`
- keep `src.train_impl` as a compatibility export surface

## Landed In This Pass

Added canonical shared module:

- `src/pipeline/phase3/types.py`

Moved into that module:

- `AutoIterationTrialResult`
- `FinalistCandidate`
- `FinalOptunaTrialResult`
- `Phase3TrialSummary`
- `STRUCTURAL_ALGORITHM_OFFSETS`
- `PHASE3_FINAL_OPTUNA_MIN_PRUNE_FOLDS`
- `PHASE3_FINAL_OPTUNA_HARD_FILTER_OBJECTIVE_PENALTY`
- `PHASE3_FINAL_OPTUNA_STUDY_NAMESPACE`
- `PHASE3_FINAL_OPTUNA_LEGACY_STUDY_NAMESPACE`

Compatibility preserved:

- `src.train_impl` now imports and re-exports these canonical definitions
- wrapper-style compatibility test coverage was extended in `tests/test_kwargs_builder_flow.py`

Additional direct-import cleanup completed in the same pass:

- `MODEL_ALIGNMENT_CONFIG_PATH` now comes from `src/pipeline/config_loading_helpers.py`
- `PHASE4_REAL_BLIND_START_DATE` now comes from `src/pipeline/phase4/four_track_real_paths.py`

## Alias Count Snapshot

Measured by counting `name = _legacy.name` bindings in canonical orchestration files.

Before this pass:

- `src/pipeline/phase3/auto_iteration.py`: `57`
- `src/pipeline/phase3/final_optuna.py`: `57`

After this pass:

- `src/pipeline/phase3/auto_iteration.py`: `53`
- `src/pipeline/phase3/final_optuna.py`: `48`

Interpretation:

- the import-only/shared-shape debt is now mostly removed
- most remaining aliases are business-logic helpers, execution helpers, or Optuna-specific policy code

## Recommended Next Step

Keep the same narrow strategy.

The next sane slice is to extract one grouped helper module, not more scattered one-offs. The strongest candidate is:

- `src/pipeline/phase3/trial_state_helpers.py` or similar, covering trial summary/state load-update helpers used by both orchestration files

Avoid touching:

- execution runners
- diffusion/SB3 run functions
- Optuna orchestration behavior

## Verification

Validated with:

```bash
./.phase3-py311/bin/pytest -q tests/test_structural_auto_iteration.py tests/test_final_optuna_tuning.py tests/test_kwargs_builder_flow.py
```

Result:

```text
58 passed, 2 warnings
```
