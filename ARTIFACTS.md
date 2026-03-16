# Artifacts

This file defines the current artifact model: canonical metadata/state layers, legacy payload roots, and the active lineage chain.

Read this together with:

- `docs/CURRENT_CONTRACT.md` for the compact active workflow / control-plane summary
- `docs/REPO_GLOSSARY.md` for similarly named directory and metadata terms

Use this file when the question is:

- where the current truth lives after a phase completes
- which surfaces are canonical metadata vs heavy payload roots
- how promoted checkpoints, reports, sidecars, and tracked pointers fit together
- which lineage bundles are still protected even if most old runs are archived

Boundary note:

- this file describes artifact topology and the current lineage map
- `RUNS_RETENTION_POLICY.md` is the operational authority for archive/delete
  decisions
- if both documents mention the same path, read this file as structure/context
  and the retention policy as the action rule

Do not use this file as the primary source for:

- runner/config mapping
- model-registry or admission semantics

For those, prefer:

- `PIPELINE.md`
- `docs/MODEL_ZOO.md`
- `docs/ALIGNMENT.md`
- `docs/OPERATOR_RUNBOOK.md`

## Quick Routes

### If you want the current active lineage

Start from:

- `artifacts/promoted/`
- `runtime/state/phase3/`
- `experiments/phase2/CURRENT.json`
- `experiments/phase3/CURRENT.json`
- `experiments/phase4/CURRENT.json`

Then use:

- `baseline_models/baseline_report.json`
- `best_models/best_models_report.json`

### If you want to inspect a promoted checkpoint

Treat the minimum explainable unit as:

- `.pth`
- `.spec.json`
- promotion report

Useful operational companion:

- `docs/OPERATOR_RUNBOOK.md`

### If you want to review what can be archived or deleted

Start with:

- `RUNS_RETENTION_POLICY.md`
- `docs/OPERATOR_RUNBOOK.md`

## Mental Model

This repo intentionally splits artifact surfaces into three layers:

1. small canonical metadata/state
2. heavy payload roots that remain operationally important
3. sidecars that bridge retained checkpoints back to enough structure and lineage context

If you remember one rule, remember this:

- read from canonical metadata/state first
- keep heavy payload roots as evidence
- use sidecars to avoid chasing all the way back into `runs/` for every promoted checkpoint

## Canonical Metadata And State Layers

| Layer | Role | Canonical Path |
| --- | --- | --- |
| promoted artifacts | current promoted metadata and lineage pointers | `artifacts/promoted/` |
| Phase 3 active runtime state | active baseline bridge from Phase 2 into Phase 3 | `runtime/state/phase3/` |
| phase lineage indexes | current phase-level lineage for future runs | `experiments/phase2/`, `experiments/phase3/`, `experiments/phase4/` |
| future small analysis outputs | future semantic home for derived analysis | `analysis/` |
| runtime logs | canonical home for small runtime logs and maintenance logs | `runtime/logs/` |

These layers are canonical for metadata and runtime state. They do not relocate large legacy payload trees.

Operational reading rule:

- if the task is "which phase is current", read the phase lineage indexes
- if the task is "which winners are promoted", read `artifacts/promoted/`
- if the task is "what Phase 2 handed into Phase 3", read `runtime/state/phase3/`

Runtime log note:
- new operator-facing pid/logpath/current-process logs should go under `runtime/logs/active/`
- maintenance, audits, and cleanup outputs should go under `runtime/logs/maintenance/`
- `logs/`, `runs/logs/`, and `runs/launcher_logs/` remain historical compatibility areas only
- `scripts/maintenance/audit_log_surface.py` is the non-destructive check for
  active-code drift back into those legacy roots

## Legacy Payload Roots That Still Matter

These remain operationally important and should not be deleted or casually moved.

- `baseline_models/`
- `best_models/`
- `runs/matrix/`
- `runs/final_optuna/`
- `runs/friction_calibration/`
- `runs/reports/`
- `runs/paper_trading/`

Compatibility rule:
- readers should prefer the canonical metadata/state layers when available
- large payloads and checkpoints still live in legacy roots
- some lineage-critical historical runs now live under `archive/legacy_runs/` rather
  than remaining in the live `runs/` tree
- promoted checkpoint roots now also carry colocated `*.spec.json` sidecars so
  architecture / hyperparameter context is not only recoverable from `runs/`
  - `baseline_models/*.spec.json`
  - `best_models/*.spec.json`

Practical rule:

- `baseline_models/` and `best_models/` are legacy payload roots that still matter operationally
- they are not replaced by `artifacts/promoted/`
- `artifacts/promoted/` tells you what is promoted; the payload roots still carry the real checkpoints and reports

## Current Active Lineage Snapshot

Treat this section as the current "where does each phase land" map.

Interpretation rule:

- paths listed here are lineage anchors and navigation shortcuts
- retention or disposal decisions still belong to `RUNS_RETENTION_POLICY.md`

### Phase 2
- source matrix run: `runs/matrix/20260305-084346/`
- promoted baseline payload: `baseline_models/baseline_report.json`
- canonical metadata: `artifacts/promoted/phase2_baselines/current/pointer_manifest.json`
- canonical active Phase 3 runtime pointer: `runtime/state/phase3/baseline_report_active.pointer.json`
- compatibility state copy: `runtime/state/phase3/baseline_report_active.json`

### Phase 3
- latest structural handoff preserved in archive:
  `archive/legacy_runs/runs/auto_iteration/20260308-120421/`
- source final Optuna run: `runs/final_optuna/20260311-040209/`
- promoted winner payload: `best_models/best_models_report.json`
- canonical metadata: `artifacts/promoted/phase3_winners/current/pointer_manifest.json`
- protected promoted assets consumed by Phase 4:
  - `best_models/PatchTST_Attn_EntmaxHard_diffusion_ql_final.pth`
  - `best_models/Mamba_DeepSets_EntmaxHard_diffusion_ql_final.pth`
  - `best_models/Mamba_DeepSets_EntmaxHard_sac_final.pth`
  - `best_models/PatchTST_Attn_EntmaxHard_sac_final.pth`
  - `best_models/phase3_2_deploy_window.json`
  - `runs/final_optuna/20260311-040209/finalists/`
- deploy-window tracking artifact:
  - `best_models/phase3_2_deploy_window.json`
  - current recorded window: `2011-01-03` -> `2023-12-29`

### Phase 4
- friction calibration: `runs/friction_calibration/20260312-021636/`
- locked final: `runs/reports/20260312-025222/`
- production report: `runs/reports/20260312-033116/`
- paper report: `runs/paper_trading/20260312-182330/`
- canonical metadata:
  - `artifacts/promoted/phase4_locked/current/pointer_manifest.json`
  - `artifacts/promoted/phase4_production/current/pointer_manifest.json`
  - `artifacts/promoted/phase4_paper/current/pointer_manifest.json`

Operational note:

- if Phase 4 promotion-chain integrity is in question, use `scripts/maintenance/audit_phase4_promotion_chain.py`
- if the task is broader daily inspection, see `docs/OPERATOR_RUNBOOK.md`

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

Interpretation rule:

- these are tracked live-state pointers
- they are not replacement report bundles
- they can move during controlled metadata refresh without implying a fresh rerun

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

If a task is purely operational and does not require analysis archaeology, you usually do not need to start here.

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

Current lineage evidence that should still be preserved even if archived:
- `archive/legacy_runs/runs/auto_iteration/20260308-120421/`

If a cleanup task needs stronger guardrails, see `docs/internal/REFACTOR_GUARDRAILS.md`.
If a cleanup task is operational rather than architectural, also pair this with `docs/OPERATOR_RUNBOOK.md`.
