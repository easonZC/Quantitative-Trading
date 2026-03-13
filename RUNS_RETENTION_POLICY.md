# Runs Retention Policy

This document defines how to retain, archive, and dispose of run artifacts
without deleting current evidence needed for regression checks.

## 1. Baseline Runs

These runs must be retained.

- Phase2 and Phase3 stable runs created before major architecture refactors
- Baseline Optuna runs used as comparison anchors
- Runs produced before and after report schema changes
- Any run referenced by promoted metadata, active pointers, or release notes

Retention purpose:

- regression comparison
- payload/schema comparison
- promotion lineage verification

## 2. Archive Runs

These runs should be moved to an archive area instead of being deleted.

- Older completed runs that are not active baselines but may still be useful
- Historical smoke runs that document migration milestones
- Prior tuning batches whose leaderboard results may still be cited

Recommended handling:

- move under `archive/`
- compress large artifact folders after integrity verification
- keep manifests, reports, and summary payloads adjacent to archived checkpoints

## 3. Disposable Runs

These runs may be deleted after confirmation that they are not referenced by
any pointer, report, or promotion record.

- failed runs
- interrupted runs
- debug runs
- obvious misconfigured runs
- temporary smoke runs whose outputs have been summarized elsewhere

Safety checks before disposal:

- confirm the run is not the target of `CURRENT.json`, `CURRENT_POINTERS.json`, or promoted metadata
- confirm no report or promotion payload references the run directory
- confirm the run is not being used as a regression comparison anchor

## Operational Guidance

- Do not delete runs directly from an active migration branch without first classifying them.
- Prefer archive over deletion when run provenance is unclear.
- Keep canonical manifests and summary reports even when large checkpoints are archived.
- Use `scripts/audit_runs_retention.py` for a non-destructive baseline/archive/disposable audit before any cleanup.
- Store the current audit snapshot under `runtime/logs/maintenance/` before any cleanup pass.
- Follow `runtime/logs/maintenance/runs_retention_cleanup_checklist.md` when reviewing archive/disposable candidates.
- Treat unreferenced empty directories and launch-only residue as disposable by default; they usually indicate interrupted or failed executions.
- The audit script supports both `runs/<category>/<run>` and legacy flat `runs/<run>` layouts.
