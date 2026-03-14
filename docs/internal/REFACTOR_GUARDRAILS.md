# Refactor Guardrails

This is the compact internal safety guide for structural cleanup work.

## Search Priority

When the task is about code or configs, search in this order:

1. `src/`
2. `conf/`
3. `runtime/state/`
4. `artifacts/promoted/`
5. `tests/`
6. top-level canonical docs
7. `runs/` only when the task is explicitly about historical artifacts or provenance

## Do Not Break

Do not casually rename or change semantics for:

- `src/train.py`
- active `src/runners/*.py` entrypoints
- active `conf/train/*.yaml` families for Phase 2 / 3 / 4
- `baseline_models/baseline_report.json`
- `best_models/best_models_report.json`
- `runtime/state/phase3/baseline_report_active.json`
- `runtime/state/phase3/baseline_report_active.pointer.json`
- `artifacts/promoted/CURRENT_PROMOTED.json`
- `artifacts/promoted/*/current/metadata.json`
- current active Phase 4 lineage under:
  - `runs/friction_calibration/20260312-021636/`
  - `runs/reports/20260312-025222/`
  - `runs/reports/20260312-033116/`
  - `runs/paper_trading/20260312-182330/`

Do not change report payload schemas while doing path cleanup.

## Dangerous Legacy / Noise Paths

These paths are easy to misuse during search or refactor work:

- `docs/Lean/`
- `data/backups/`
- `backups/`
- `.phase3-py311/`
- `runs/cache/`
- `runs/tmp/`
- `runs/logs/`
- `runs/launcher_logs/`
- top-level `scripts/*` compatibility wrappers
- generated `.py` under `runs/`
- historical resume / repair configs under `conf/train/*resume*`

## Compatibility Rules

- `runtime/state/phase3/baseline_report_active.json` is canonical live runtime state.
- `conf/exec/baseline_report_phase3_active.json` remains a legacy compatibility copy.
- `artifacts/promoted/` is canonical metadata.
- top-level `experiments/phase*/` indices are canonical current-run metadata.
- `src/artifacts/` and `src/experiments/` runtime mirrors are non-canonical generated noise and should not be treated as live state.
- payload trees remain in `baseline_models/`, `best_models/`, and `runs/...` until a later migration wave.
- top-level `scripts/*.py` and `scripts/*.sh` still work, but canonical implementations live under grouped `scripts/` subdirectories.

## Archived Planning Docs

Historical audit / migration / wave-planning docs were moved to `docs/archive/repo_cleanup/`.
Use them only when you need the history of the cleanup process, not for the current operational contract.
