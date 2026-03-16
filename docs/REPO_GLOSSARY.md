# Repo Glossary

This file defines the small shared vocabulary for the current repo.

Use it when similarly named files or directories look close but mean different
things.

Boundary note:

- this file defines terms and directory semantics
- `docs/CURRENT_CONTRACT.md` answers what is active right now
- `ARTIFACTS.md` answers artifact topology and lineage structure
- `RUNS_RETENTION_POLICY.md` answers retain/archive/delete decisions

## Phase Terms

- `phase2`
  - Matrix screening and baseline selection.
  - Main outputs: `runs/matrix/...`, `baseline_models/baseline_report.json`,
    `artifacts/promoted/phase2_baselines/current/pointer_manifest.json`.
- `phase3`
  - Structural auto-iteration and final Optuna winner promotion.
  - Main outputs: `runs/auto_iteration/...`, `runs/final_optuna/...`,
    `best_models/best_models_report.json`,
    `artifacts/promoted/phase3_winners/current/pointer_manifest.json`.
- `phase4`
  - LEAN sanity, friction calibration, locked final, paper continuation, and
    production reporting.
- `phase23`
  - Legacy compatibility label only.
  - Not a current architectural stage.
  - Allowed today only in narrow compatibility surfaces such as old import
    aliases and the historical smoke wrapper filename.

## Artifact Terms

- `promoted`
  - Small canonical metadata layer that points at lineage-critical outputs.
  - Lives under `artifacts/promoted/`.
- `pointer manifest`
  - The machine-readable promoted pointer file under
    `artifacts/promoted/*/current/pointer_manifest.json`.
  - This is part of the control plane, not the heavy payload itself.
- `runtime state`
  - Small mutable state/pointer layer that supports active workflow handoff.
  - Current example: `runtime/state/phase3/baseline_report_active.pointer.json`.
- `legacy payload`
  - Large report/checkpoint/output trees that still remain operationally
    important.
  - Examples: `baseline_models/`, `best_models/`, `runs/...`.

## Directory Terms

- `src/`
  - Importable Python library code and the public training entrypoint.
- `src/pipeline/`
  - Reusable pipeline/orchestration modules.
- `scripts/pipeline/`
  - Operator-facing smoke or narrow pipeline wrappers.
- `scripts/maintenance/`
  - Audit, retention, refresh, and repo-maintenance utilities.
- `scripts/experiments/`
  - Focused experiment-driving or analysis-driving scripts.
- `scripts/legacy/`
  - Historical/manual helper wrappers kept for archaeology and rare manual use.
- `experiments/`
  - Small tracked lineage pointer layer, including `phase*/CURRENT.json`.
  - Not the same thing as experiment-driving scripts.
- `runs/`
  - Heavy payload roots: reports, checkpoints, sensitivity bundles, paper
    outputs, and historical run outputs.
- `analysis/`
  - Preferred future semantic home for small derived analysis outputs.
- `artifacts/promoted/`
  - Canonical promoted metadata and pointer layer.
- `runtime/state/phase3/`
  - Canonical active Phase 3 runtime-state layer.
- `conf/release/`
  - Operator/release config surface for non-default operational entrypoints.
  - Current live use is `conf/release/phase3/` for deploy-only Phase 3 variants.
- `archive/conf/recovery/`
  - Historical recovery/restart config surface.
  - Current live examples sit under `archive/conf/recovery/phase3/`.
- `Lean/`
  - Canonical LEAN vendor / engine tree for integration work.
  - Current code paths that bridge into LEAN should prefer this root.
  - Older archive docs may mention a former duplicate LEAN mirror; that local
    duplicate has been removed from the active repo surface.
- `docs/internal/`
  - Narrow internal-doc surface for cleanup/refactor guardrails.
  - Current live example: `docs/internal/REFACTOR_GUARDRAILS.md`.

## Config Terms

- `active config`
  - Default operational config under `conf/train/` used for the current Phase 2
    / Phase 3 / Phase 4 workflow.
- `release config`
  - Special-purpose operational config under `conf/release/`.
  - Example: Phase 3 deploy-only variants.
- `recovery config`
  - Historical resume/repair config kept under `archive/conf/recovery/`.

## Practical Rules

- If a question is about “what is active right now”, start from:
  - `PIPELINE.md`
  - `ARTIFACTS.md`
  - `docs/CURRENT_CONTRACT.md`
- If a question is about retain/archive/delete actions, switch to:
  - `RUNS_RETENTION_POLICY.md`
  - `docs/OPERATOR_RUNBOOK.md`
- If a question is about “why was this changed”, then dated notes and archive
  status docs become relevant.
