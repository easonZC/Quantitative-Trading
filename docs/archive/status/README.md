# Status Archive

This directory stores point-in-time status snapshots, migration notes, rollout
audits, and narrow cleanup evidence that used to sit closer to the active docs
surface.

These files are useful for history and rationale, but they are not the current
operational contract.

Current contract docs remain:

- `README.md`
- `PIPELINE.md`
- `ARTIFACTS.md`
- `ARCHITECTURE.md`
- focused current docs under `docs/`

Before opening a dated note, use this rule:

1. If the question is "what is active now", start from the current top-level
   docs plus `docs/CURRENT_CONTRACT.md` and `docs/REPO_GLOSSARY.md`.
2. If the question is operational, prefer `docs/OPERATOR_RUNBOOK.md` and
   `RUNS_RETENTION_POLICY.md`.
3. If the question is "why did this cleanup or migration happen", then use the
   family map below and open only the narrow archive file you actually need.

## Current Consolidation Indexes

These are the best starting points inside the archive itself:

- `DOCS_ABSORPTION_AND_ROOT_SURFACE_PLAN_20260315.md`
- `ROOT_SURFACE_MIGRATION_CHECKLIST_20260315.md`
- `LEAN_ROOT_AND_INTERNAL_SURFACE_AUDIT_20260315.md`

## Family Map

### Phase Contract Absorption And Rollout Evidence

Files:

- `PHASE2_STRUCTURE_OVERRIDE_20260304.md`
- `PHASE3_OVERRIDE_20260305.md`
- `MODEL_ZOO_ALIGNMENT_AUDIT_20260305.md`
- `PHASE3_STATUS_20260308.md`
- `PHASE3_ARCHIVE_AND_SB3_LEADERBOARD_20260309.md`
- `PHASE3_DIFFUSION_PROGRESSIVE_SCHEDULE_20260309.md`
- `PHASE4_PROMOTION_CHAIN_AUDIT_20260314.md`

Current active homes:

- `PIPELINE.md`
- `ARTIFACTS.md`
- `ARCHITECTURE.md`
- `docs/MODEL_ZOO.md`
- `docs/ALIGNMENT.md`
- `docs/OPERATOR_RUNBOOK.md`
- `conf/train/structural_auto_iteration_real.yaml`
- `scripts/maintenance/audit_phase4_promotion_chain.py`

Archive role now:

- rollout logs
- historical rationale
- point-in-time audit evidence

### Current-Contract, Root-Surface, And Docs-Boundary Cleanup

Files:

- `CURRENT_CONTRACT_AND_GLOSSARY_BOOTSTRAP_20260315.md`
- `DOCS_ABSORPTION_AND_ROOT_SURFACE_PLAN_20260315.md`
- `DOCS_CONSOLIDATION_AUDIT_20260315.md`
- `ROOT_SURFACE_MIGRATION_CHECKLIST_20260315.md`
- `LEAN_ROOT_AND_INTERNAL_SURFACE_AUDIT_20260315.md`
- `REPO_FOLDER_LIVENESS_AUDIT_20260314.md`
- `ARCHITECTURE_CLOSURE_AUDIT_20260314.md`

Current active homes:

- `docs/CURRENT_CONTRACT.md`
- `docs/REPO_GLOSSARY.md`
- `docs/README.md`
- `ARCHITECTURE.md`
- `docs/internal/REFACTOR_GUARDRAILS.md`
- `docs/archive/repo_cleanup/README.md`

Archive role now:

- migration rationale
- one-time closure evidence
- decision trail for what stayed active versus what moved into archive

### Naming, Scripts, And Config Entrypoint Hygiene

Files:

- `CONFIG_ENTRYPOINT_RESHAPE_20260315.md`
- `PHASE23_NAMING_AND_LEGACY_ENTRYPOINT_AUDIT_20260315.md`
- `SCRIPTS_AND_PIPELINE_COMPAT_STATUS_20260315.md`

Current active homes:

- `PIPELINE.md`
- `docs/CURRENT_CONTRACT.md`
- `docs/REPO_GLOSSARY.md`
- `docs/CODEX_AUTOPILOT_RUNBOOK.md`
- `tools/README.md`

Archive role now:

- compatibility history
- explanation of why grouped script surfaces and the narrower `phase23` meaning
  became the stable contract

### Runs Retention And Archive-Cleanup Review History

Files:

- `LEGACY_RUNS_RETENTION_REVIEW_20260315.md`
- `ARCHIVE_REMAINING_REVIEW_AFTER_EXPORT_REVIEW_20260315.md`
- `ARCHIVE_RETENTION_BACKLOG_CLEARED_20260315.md`
- `ARCHIVE_REVIEW_AFTER_EXPORT_CLEARED_20260315.md`
- `ARCHIVE_REVIEW_AFTER_EXPORT_TRIAGE_20260315.md`
- `LARGE_KEEP_FOR_NOW_ARCHIVE_AUDIT_20260315.md`
- `ARCHIVE_TMP_BENCHMARK_SUMMARIES_20260315.md`
- `ARCHIVE_TMP_ROOT_RESOLUTION_20260315.md`

Current active homes:

- `RUNS_RETENTION_POLICY.md`
- `ARTIFACTS.md`
- `docs/OPERATOR_RUNBOOK.md`
- `runtime/logs/maintenance/`

Archive role now:

- exact review snapshots
- batch-by-batch cleanup evidence
- rationale for what was kept, archived, or left for later review

### Refactor Slice Notes And Helper Extraction Evidence

Files:

- `KWARGS_BUILDER_FLOW_AUDIT_20260314.md`
- `PHASE3_FINAL_OPTUNA_ARTIFACT_POLICY_CLEANUP_20260314.md`
- `PHASE3_FINAL_OPTUNA_FAILURE_HELPERS_EXTRACTION_20260314.md`
- `PHASE3_FINAL_OPTUNA_PAYLOAD_HELPERS_EXTRACTION_20260314.md`
- `PHASE3_FINAL_OPTUNA_STATE_HELPERS_EXTRACTION_20260314.md`
- `PHASE3_TRIAL_STATE_HELPERS_EXTRACTION_20260314.md`
- `PHASE3_TYPES_CONSTANTS_EXTRACTION_20260314.md`
- `PHASE3_LEGACY_ALIAS_DEBT_AUDIT_20260314.md`

Current active homes:

- `src/`
- `tests/`
- `PIPELINE.md`

Archive role now:

- implementation-history notes
- narrow refactor evidence rather than live contract prose

### Session Snapshots And Temporary Reasoning Notes

Files:

- `CURRENT_PROGRESS_AND_NEXT_STEPS_20260314.md`
- `PHASE2_MIGRATION_SESSION_20260313.md`
- `tmp_pipeline_runners_train_impl_relationship.md`

Archive role now:

- session memory
- local reasoning notes from a cleanup window

## Frequently Reopened Dated Notes

If you keep landing on one of these files, prefer the current homes first:

- `PHASE2_STRUCTURE_OVERRIDE_20260304.md`
  - read `PIPELINE.md` and `ARCHITECTURE.md` first
- `PHASE3_OVERRIDE_20260305.md`
  - read `PIPELINE.md`, `docs/MODEL_ZOO.md`, and `docs/ALIGNMENT.md` first
- `MODEL_ZOO_ALIGNMENT_AUDIT_20260305.md`
  - read `docs/MODEL_ZOO.md` and `docs/ALIGNMENT.md` first
- `PHASE3_STATUS_20260308.md`
  - read `PIPELINE.md`, `docs/OPERATOR_RUNBOOK.md`, and `conf/train/structural_auto_iteration_real.yaml` first
- `PHASE4_PROMOTION_CHAIN_AUDIT_20260314.md`
  - read `ARTIFACTS.md`, `docs/OPERATOR_RUNBOOK.md`, and `scripts/maintenance/audit_phase4_promotion_chain.py` first

## Practical Rule

- If a rule is still active, it should live in the current docs, configs, or
  scripts rather than only in a dated note.
- If a note only records process, rationale, or evidence, it should stay
  archived here.
- When a dated note conflicts with `PIPELINE.md`, `ARTIFACTS.md`,
  `docs/CURRENT_CONTRACT.md`, or `docs/REPO_GLOSSARY.md`, prefer the current
  docs unless the task is explicitly historical.
