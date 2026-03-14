# Artifacts

This file defines the current artifact model: canonical metadata/state layers, legacy payload roots, and the active lineage chain.

## Canonical Metadata And State Layers

| Layer | Role | Canonical Path |
| --- | --- | --- |
| promoted artifacts | current promoted metadata and lineage pointers | `artifacts/promoted/` |
| Phase 3 active runtime state | active baseline bridge from Phase 2 into Phase 3 | `runtime/state/phase3/` |
| phase lineage indexes | current phase-level lineage for future runs | `experiments/phase2/`, `experiments/phase3/`, `experiments/phase4/` |
| future small analysis outputs | future semantic home for derived analysis | `analysis/` |
| runtime logs | canonical home for small runtime logs and maintenance logs | `runtime/logs/` |

These layers are canonical for metadata and runtime state. They do not relocate large legacy payload trees.

Runtime log note:
- new operator-facing pid/logpath/current-process logs should go under `runtime/logs/active/`
- maintenance, audits, and cleanup outputs should go under `runtime/logs/maintenance/`
- `logs/`, `runs/logs/`, and `runs/launcher_logs/` remain historical compatibility areas only

## Legacy Payload Roots That Still Matter

These remain operationally important and should not be deleted or casually moved.

- `baseline_models/`
- `best_models/`
- `runs/matrix/`
- `runs/auto_iteration/`
- `runs/final_optuna/`
- `runs/friction_calibration/`
- `runs/reports/`
- `runs/paper_trading/`

Compatibility rule:
- readers should prefer the canonical metadata/state layers when available
- large payloads and checkpoints still live in legacy roots

## Current Active Lineage Snapshot

### Phase 2
- source matrix run: `runs/matrix/20260305-084346/`
- promoted baseline payload: `baseline_models/baseline_report.json`
- canonical metadata: `artifacts/promoted/phase2_baselines/current/`
- canonical active Phase 3 runtime state: `runtime/state/phase3/baseline_report_active.json`

### Phase 3
- source auto-iteration run: `runs/auto_iteration/20260308-120421/`
- source final Optuna run: `runs/final_optuna/20260311-040209/`
- promoted winner payload: `best_models/best_models_report.json`
- canonical metadata: `artifacts/promoted/phase3_winners/current/`

### Phase 4
- friction calibration: `runs/friction_calibration/20260312-021636/`
- locked final: `runs/reports/20260312-025222/`
- production report: `runs/reports/20260312-033116/`
- paper report: `runs/paper_trading/20260312-182330/`
- canonical metadata:
  - `artifacts/promoted/phase4_locked/current/`
  - `artifacts/promoted/phase4_production/current/`
  - `artifacts/promoted/phase4_paper/current/`

## Current Phase Index Files

These files now auto-update for new runs in the active pipeline:

- `experiments/phase2/CURRENT.json`
- `experiments/phase3/CURRENT.json`
- `experiments/phase4/CURRENT.json`

Git policy for tracked live state vs ignored generated lineage is documented in `docs/LIVE_STATE_GIT_POLICY.md`.

Per-run lightweight lineage metadata now lands under:

- `experiments/phase2/runs/<run_id>/metadata.json`
- `experiments/phase3/runs/<run_id>/metadata.json`
- `experiments/phase4/runs/<run_id>/metadata.json`

These files are intentionally small and only store enough information to recover lineage and locate the real payloads.

## Important Analysis Artifacts Still Worth Knowing

Historical analysis remains under legacy roots. The most important current ones are:

- `archive/legacy_runs/runs/analysis/regime_diagnostic_20260312-191231/`
- `runs/analysis/paper_vs_truelean_20260312-185238/`
- `runs/analysis/delta_exec_phase_b_20260312-185138/`
- `runs/sensitivity/exec_tuning_grid_20260312-051335/`
- `runs/sensitivity/force_exposure_20260312-045032/`
- `runs/sensitivity/exec_limits_20260312-041403_lean/`

Future small analysis outputs should prefer `analysis/`, but historical sensitivity and analysis payloads remain under `runs/`.

For current Phase 4 experiments, prefer `analysis/phase4/...`; treat `runs/analysis/` and `runs/sensitivity/` as historical payload roots.

## Compatibility Summary

Canonical now:
- `artifacts/promoted/`
- `runtime/state/phase3/`
- `experiments/phase*/CURRENT.json`
- `experiments/phase*/runs/<run_id>/metadata.json`

Legacy but still active:
- `conf/exec/baseline_report_phase3_active.json`
- `baseline_models/`
- `best_models/`
- current `runs/...` report bundles

If a cleanup task needs stronger guardrails, see `docs/internal/REFACTOR_GUARDRAILS.md`.
