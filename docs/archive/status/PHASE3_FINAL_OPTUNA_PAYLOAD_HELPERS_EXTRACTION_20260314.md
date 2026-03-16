# Phase 3 Final Optuna Payload Helpers Extraction

Date: `2026-03-14`

> Historical-only note:
> - this file records one Phase 3 helper-extraction pass
> - do not treat it as the current Phase 3 contract or current todo list
> - for active behavior, start from `PIPELINE.md`, `docs/CURRENT_CONTRACT.md`,
>   `docs/archive/status/README.md`, and the current code under
>   `src/pipeline/phase3/`

Scope:

- `src/pipeline/phase3/final_optuna_payload_helpers.py`
- `src/pipeline/phase3/final_optuna.py`
- `tests/test_final_optuna_tuning.py`

Goal:

- extract pure Final Optuna report/deploy payload assembly helpers out of orchestration
- keep execution behavior unchanged

## Landed In This Pass

Added canonical shared module:

- `src/pipeline/phase3/final_optuna_payload_helpers.py`

Moved into that module:

- trial registry row assembly
- trial registry payload assembly
- deploy artifact stale-reason resolution
- stale deploy-artifact payload assembly
- deploy artifact payload assembly

`src/pipeline/phase3/final_optuna.py` now uses these helpers for:

- `trial_registry.json` construction
- best-trial deploy stale detection
- best-trial deploy artifact payload writes

## Why Failure Record Assembly Was Not Moved Yet

`_phase3_build_final_optuna_failure_record` still depends on behavior-adjacent helpers such as:

- exception classification
- fold-progress summarization
- terminal-reason labeling

Those are still tied closely enough to orchestration semantics that this pass kept them in place.

## Alias Count Snapshot

Measured by counting `name = _legacy.name` bindings in canonical orchestration files.

Before this pass:

- `src/pipeline/phase3/auto_iteration.py`: `49`
- `src/pipeline/phase3/final_optuna.py`: `47`

After this pass:

- `src/pipeline/phase3/auto_iteration.py`: `49`
- `src/pipeline/phase3/final_optuna.py`: `47`

Interpretation:

- this pass reduced local orchestration bulk and isolated pure payload logic
- it did not target remaining `_legacy` behavior aliases directly

## Verification

Validated with:

```bash
./.phase3-py311/bin/pytest -q tests/test_structural_auto_iteration.py tests/test_final_optuna_tuning.py tests/test_kwargs_builder_flow.py
```

Result:

```text
63 passed, 2 warnings
```

## Recommended Next Step

The next sane slice is:

- extract Final Optuna failure-record helpers as one grouped module

That should move together, not piecemeal:

- failure classification normalization
- resource-config snapshot helper
- fold-progress snapshot helper
- final failure-record assembly

Avoid touching:

- Optuna sampling/pruning behavior
- seed execution flow
- promotion/report semantics
