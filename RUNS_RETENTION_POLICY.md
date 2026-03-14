# Runs Retention Policy

This document defines how to retain, archive, and dispose of run artifacts
without deleting current evidence needed for the active Phase 2/3/4 chain.

## 1. Retained In `runs/`

These runs stay in the live `runs/` tree.

- Any run referenced by:
  - `experiments/phase2|3|4/CURRENT.json`
  - `artifacts/promoted/CURRENT_POINTERS.json`
  - promoted metadata under `artifacts/promoted/*/current/`
  - `runtime/state/phase3/`
- Small set of explicitly pinned high-value analysis bundles:
  - `runs/analysis/delta_exec_phase_b_20260312-185138`
  - `runs/analysis/paper_vs_truelean_20260312-185238`
  - `runs/sensitivity/exec_tuning_grid_20260312-051335`
  - `runs/sensitivity/force_exposure_20260312-045032`
  - `runs/sensitivity/exec_limits_20260312-041403_lean`

Retention purpose:

- active promotion lineage verification
- current analysis comparison
- current architecture / contract debugging

Everything else should default toward `archive/legacy_runs/`, not toward indefinite residency in `runs/`.

## 2. Archive Runs

These runs should be moved to an archive area instead of being deleted.

- Older completed Phase 2 / Phase 3 / Phase 4 runs that are no longer the active chain
- Historical LEAN/report bundles kept only for archaeology
- Prior tuning batches whose summary artifacts may still be worth inspecting later

Recommended handling:

- move under `archive/legacy_runs/`
- compress large artifact folders after integrity verification
- keep manifests, reports, and summary payloads adjacent to archived checkpoints

## 3. Disposable Runs

These runs may be deleted after confirmation that they are not referenced by
any pointer, report, or promotion record.

- `runs/history/*`
- `runs/loop_sessions/*`
- `runs/alignment_validate/*`
- failed / interrupted / launch-only residue
- debug / smoke / probe / tmp runs whose output has already been summarized elsewhere

Safety checks before disposal:

- confirm the run is not the target of `CURRENT.json`, `CURRENT_POINTERS.json`, or promoted metadata
- confirm no report or promotion payload references the run directory
- confirm the run is not being used as a regression comparison anchor

## Operational Guidance

- Do not delete runs directly from an active migration branch without first classifying them.
- Prefer archive over deletion when run provenance is unclear.
- Keep canonical manifests and summary reports even when large checkpoints are archived.
- Use `scripts/audit_runs_retention.py` for a non-destructive baseline/archive/disposable audit before any cleanup.
- Use `scripts/maintenance/apply_runs_retention.py --apply` when the audit is already acceptable and you want to execute the move.
- Store the current audit snapshot under `runtime/logs/maintenance/` before any cleanup pass.
- Follow `runtime/logs/maintenance/runs_retention_cleanup_checklist.md` when reviewing archive/disposable candidates.
- Treat unreferenced empty directories and launch-only residue as disposable by default; they usually indicate interrupted or failed executions.
- The audit script supports both `runs/<category>/<run>` and legacy flat `runs/<run>` layouts.
