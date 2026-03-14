# Pipeline Package Layout

This package has one canonical rule:

- new implementation modules go into `common/`, `phase2/`, `phase3/`, or `phase4/`
- do not add new flat `phase23_*` or `phase4_*` files under `src/pipeline/`

## Canonical Layout

- `common/`
  - cross-phase helpers that are not owned by a single phase
- `phase2/`
  - matrix screening and baseline promotion
- `phase3/`
  - structural auto-iteration, final Optuna, promotion/runtime/report helpers
- `phase4/`
  - LEAN sanity, friction calibration, locked final, paper, production
  - keep single-flow helpers close to their owning orchestrator; do not split tiny `four_track_real_*` or one-function calibration modules back out unless they gain independent lifecycle

## Shared Top-Level Modules

These remain at the package root because they are reused by multiple phases:

- `config_loading_helpers.py`
- `model_runtime_helpers.py`
- `promotion_payloads.py`
- `lean_bridge.py`

If one of these becomes phase-specific, move the implementation into that phase package and leave compatibility only if needed.

## Legacy Import Compatibility

Historical flat imports like:

- `src.pipeline.phase23_runtime_payloads`
- `src.pipeline.phase4_result_types`

are now handled centrally in `src/pipeline/__init__.py`.

That compatibility layer exists to preserve older imports while keeping the directory itself readable.

## Practical Rule

Before adding a new file, ask:

1. Is this a real new semantic boundary?
2. Or is it just another tiny wrapper around an existing module?

If it is only a wrapper, prefer:

- moving the logic into the owning package
- exporting from `__init__.py`
- or extending the centralized compatibility alias map

Do not create new one-file compatibility shims unless there is a strong reason.
