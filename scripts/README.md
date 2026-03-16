# Scripts

Maintained grouped script implementations live under:

- `scripts/pipeline/`
- `scripts/maintenance/`
- `scripts/experiments/`

Directory indexes:

- `scripts/maintenance/README.md`
- `scripts/legacy/README.md`

Use those grouped paths in new automation, docs, and operator runbooks.

Top-level `scripts/` no longer contains executable compatibility wrappers. Invoke scripts through their grouped canonical paths.

Historical training/ops shell scripts now live under `scripts/legacy/`. They are preserved for reference and occasional manual reruns, not as the active project surface.

See `scripts/legacy/README.md` for the retained historical wrappers and their intended status.

Representative canonical project entrypoints:

- `scripts/pipeline/smoke_phase2_matrix_run.py`
- `scripts/pipeline/smoke_phase23_run.py`
  - historical filename retained; internally this now exposes the canonical
    Phase 2 matrix smoke-validation flow
- `scripts/maintenance/audit_control_plane.py`
- `scripts/maintenance/audit_docs_contract.py`
- `scripts/maintenance/audit_legacy_surface.py`
- `scripts/maintenance/audit_json_absolute_paths.py`
- `scripts/maintenance/audit_log_surface.py`
- `scripts/maintenance/audit_preflight.py`
- `scripts/maintenance/repair_preflight_surfaces.py`
- `scripts/maintenance/inspect_model_artifacts.py`
- `scripts/maintenance/materialize_model_spec_sidecars.py`
- `scripts/maintenance/normalize_promoted_model_reports.py`
- `scripts/maintenance/audit_runs_retention.py`
- `scripts/maintenance/audit_archive_runs_retention.py`
- `scripts/maintenance/render_archive_review_first_candidates.py`
- `scripts/maintenance/render_archive_quick_delete_draft.py`
- `scripts/maintenance/render_archive_quick_delete_batches.py`
- `scripts/maintenance/render_archive_delete_batch_execution_draft.py`

Operator helper outside the pipeline contract:

- `scripts/maintenance/codex_autopush.sh`

Notable retained legacy scripts:

- `scripts/legacy/check_phase2_progress.sh`
- `scripts/legacy/check_phase3_final_optuna_status.sh`
- `scripts/legacy/monitor_phase3_final_optuna.sh`
- `scripts/legacy/monitor_best_models_real.sh`
- `scripts/legacy/watch_phase2_health.sh`
- `scripts/legacy/resume_phase3_scale_probe_tcn.py`
