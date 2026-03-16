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
- active `conf/release/phase3/*.yaml` special-purpose release configs
- `baseline_models/baseline_report.json`
- `best_models/best_models_report.json`
- `best_models/phase3_2_deploy_window.json`
- current promoted Phase 3 checkpoints:
  - `best_models/PatchTST_Attn_EntmaxHard_diffusion_ql_final.pth`
  - `best_models/Mamba_DeepSets_EntmaxHard_diffusion_ql_final.pth`
  - `best_models/Mamba_DeepSets_EntmaxHard_sac_final.pth`
  - `best_models/PatchTST_Attn_EntmaxHard_sac_final.pth`
- `runtime/state/phase3/baseline_report_active.pointer.json`
- `runtime/state/phase3/baseline_report_active.json`
- `artifacts/promoted/CURRENT_PROMOTED.json`
- `artifacts/promoted/*/current/metadata.json`
- current active Phase 2 / Phase 3 lineage under:
  - `runs/matrix/20260305-084346/`
  - `runs/final_optuna/20260311-040209/`
  - `runs/final_optuna/20260311-040209/finalists/`
  - `archive/legacy_runs/runs/auto_iteration/20260308-120421/`
- current active Phase 4 lineage under:
  - `runs/friction_calibration/20260312-021636/`
  - `runs/reports/20260312-025222/`
  - `runs/reports/20260312-033116/`
  - `runs/paper_trading/20260312-182330/`

Do not change report payload schemas while doing path cleanup.

## Dangerous Legacy / Noise Paths

These paths are easy to misuse during search or refactor work:

- `Lean/`
- `data/backups/`
- `backups/`
- `.phase3-py311/`
- `runs/cache/`
- `runs/tmp/`
- `runs/logs/`
- `runs/launcher_logs/`
- `scripts/legacy/`
- generated `.py` under `runs/`
- historical resume / repair configs under `conf/train/*resume*`

## Compatibility Rules

- `runtime/state/phase3/baseline_report_active.pointer.json` is the canonical
  active Phase 3 runtime pointer.
- `runtime/state/phase3/baseline_report_active.json` remains a protected
  compatibility state copy.
- `conf/exec/baseline_report_phase3_active.json` remains a legacy compatibility copy.
- `artifacts/promoted/` is canonical metadata.
- top-level `experiments/phase*/` indices are canonical current-run metadata.
- `conf/release/` is the current special-purpose release-config surface.
- `archive/conf/recovery/` is the historical recovery / resume config surface.
- `Lean/` is the canonical LEAN vendor / engine tree for integration work.
- older archive docs may still mention a removed duplicate LEAN mirror; do not
  treat that old path as part of the current repo surface.
- `src/artifacts/` and `src/experiments/` runtime mirrors are non-canonical generated noise and should not be treated as live state.
- payload trees remain in `baseline_models/`, `best_models/`, and `runs/...` until a later migration wave.
- grouped scripts under `scripts/pipeline/`, `scripts/maintenance/`, and
  `scripts/experiments/` are the maintained implementation surface.
- `scripts/legacy/` remains a historical/manual helper surface.
- top-level executable `scripts/*.py` and `scripts/*.sh` wrappers were removed.

## Archived Planning Docs

Historical audit / migration / wave-planning docs were moved to `docs/archive/repo_cleanup/`.
Use them only when you need the history of the cleanup process, not for the current operational contract.
