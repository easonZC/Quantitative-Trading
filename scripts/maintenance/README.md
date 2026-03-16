# Maintenance Scripts

This directory contains maintained operational utilities for inspection, audit,
metadata repair, retention review, and small operator-side data preparation.

Do not treat this directory as:

- the main training entry surface
- the canonical pipeline orchestration surface
- a place for historical/manual wrappers

For those, prefer:

- `src/train.py`
- `scripts/pipeline/`
- `scripts/legacy/`

## Script Families

### Preflight And Surface Audits

Use these to verify that the active repo contract is still coherent:

- `audit_preflight.py`
- `audit_control_plane.py`
- `audit_docs_contract.py`
- `audit_live_state_policy.py`
- `audit_log_surface.py`
- `audit_legacy_surface.py`
- `audit_json_absolute_paths.py`

### Metadata Repair And Refresh

Use these after an audit identifies tracked-surface drift:

- `repair_preflight_surfaces.py`
- `refresh_tracked_live_state.py`
- `normalize_promoted_model_reports.py`
- `materialize_model_spec_sidecars.py`

### Promoted Artifact And Phase 4 Inspection

Use these to inspect promoted checkpoints and promotion-chain integrity:

- `inspect_model_artifacts.py`
- `audit_phase4_promotion_chain.py`

### Runs Retention Review

Use these for non-destructive review or controlled application of retention rules:

- `audit_runs_retention.py`
- `audit_archive_runs_retention.py`
- `render_archive_review_first_candidates.py`
- `render_archive_quick_delete_draft.py`
- `render_archive_quick_delete_batches.py`
- `render_archive_delete_batch_execution_draft.py`
- `apply_runs_retention.py`

Decision rules live in `RUNS_RETENTION_POLICY.md`; these scripts are the
operator tooling around that policy.

### Small Utilities

- `convert_intraday_raw_to_qc_daily.py`
  - focused data-conversion helper
- `monitor_resources.py`
  - narrow machine/resource monitor
- `codex_autopush.sh`
  - operator helper for unattended Codex task execution

## Practical Rule

- New docs and automation should reference these grouped canonical paths
  directly.
- If a script in this directory starts looking like a historical launcher or a
  broad workflow wrapper, it probably belongs in `scripts/legacy/` or
  `scripts/pipeline/` instead.
