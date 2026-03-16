# Phase 3 Final Optuna Failure Helpers Extraction

Date: `2026-03-14`

> Historical-only note:
> - this file records one Phase 3 helper-extraction pass
> - do not treat it as the current Phase 3 contract or current todo list
> - for active behavior, start from `PIPELINE.md`, `docs/CURRENT_CONTRACT.md`,
>   `docs/archive/status/README.md`, and the current code under
>   `src/pipeline/phase3/`

Scope:

- `src/pipeline/phase3/final_optuna_failure_helpers.py`
- `src/pipeline/phase3/final_optuna.py`
- `src/train_impl.py`
- `tests/test_kwargs_builder_flow.py`

Goal:

- extract Final Optuna failure classification and failure-record assembly helpers out of `train_impl`
- preserve `train_impl` compatibility behavior for `_Phase3FoldPruned`

## Landed In This Pass

Added canonical shared module:

- `src/pipeline/phase3/final_optuna_failure_helpers.py`

Moved into that module:

- exception-chain walk helper
- failure classification helper
- fold-progress snapshot helper
- final-Optuna resource-config snapshot helper
- terminal-reason label helper
- final-Optuna failure-record assembly helper

Compatibility preserved:

- `src.train_impl._classify_phase3_failure` now acts as a thin wrapper that injects `_Phase3FoldPruned`
- `src.train_impl._phase3_build_final_optuna_failure_record` now delegates to the canonical helper with the same injected pruned-exception type
- `src/pipeline/phase3/final_optuna.py` now imports the canonical failure-record helper directly

## Alias Count Snapshot

Measured by counting `name = _legacy.name` bindings in canonical orchestration files.

Before this pass:

- `src/pipeline/phase3/auto_iteration.py`: `49`
- `src/pipeline/phase3/final_optuna.py`: `47`

After this pass:

- `src/pipeline/phase3/auto_iteration.py`: `49`
- `src/pipeline/phase3/final_optuna.py`: `46`

Interpretation:

- one more Final Optuna `_legacy` alias was removed
- the remaining alias debt is increasingly concentrated in behaviorful orchestration helpers

## Verification

Validated with:

```bash
./.phase3-py311/bin/pytest -q tests/test_structural_auto_iteration.py tests/test_final_optuna_tuning.py tests/test_kwargs_builder_flow.py
```

Result:

```text
65 passed, 2 warnings
```

## Recommended Next Step

Keep the same narrow rule:

- only extract grouped behavior-neutral helper slices

The next sane candidate is:

- Final Optuna registry/deploy write orchestration wrapper cleanup, or stop here and avoid forcing diminishing-return refactors

Do not touch:

- Optuna sampling/pruning behavior
- per-seed execution flow
- promotion/report semantics
