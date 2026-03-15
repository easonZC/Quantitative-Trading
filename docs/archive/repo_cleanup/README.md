# Repository Cleanup Archive

This directory stores historical cleanup planning, migration proposals, and
structure audits.

These files are not the current repo contract.

Use the current docs first:

- `README.md`
- `PIPELINE.md`
- `ARTIFACTS.md`
- `docs/CURRENT_CONTRACT.md`
- `docs/REPO_GLOSSARY.md`
- `docs/README.md`
- `docs/internal/REFACTOR_GUARDRAILS.md`
- `RUNS_RETENTION_POLICY.md` when the task is run cleanup or archive policy

Use this archive only when the question is:

- why a path family was moved, kept, or downgraded
- how the current repo surface emerged from earlier cleanup waves
- whether an old proposal was already executed or intentionally abandoned

## Historical Markers Already Resolved

Many cleanup-era docs here predate later waves that already completed the most
important root-surface changes.

Treat these as historical facts now:

- the former `docs/Lean/` duplicate mirror was removed
- `ops/` was folded into `conf/release/phase3/`
- `archive/ops/` was folded into `archive/conf/recovery/phase3/`
- the temporary `repo_catalog/` root surface was removed
- top-level `scripts/*.py` and `scripts/*.sh` compatibility wrappers were retired as an active maintained surface

Do not reopen old planning docs as if those moves were still pending unless the
task is explicitly historical.

## Family Map

### Entrypoints, Config Semantics, And Repo Contract

Files:

- `OFFICIAL_ENTRYPOINTS.md`
- `REPO_CONTRACT.md`
- `COMPATIBILITY_PLAN.md`
- `RUNTIME_STATE_PLAN.md`

Current active homes:

- `README.md`
- `PIPELINE.md`
- `ARTIFACTS.md`
- `docs/CURRENT_CONTRACT.md`
- `docs/REPO_GLOSSARY.md`

Archive role now:

- cleanup-era semantic snapshot
- migration rationale for `runtime/state/`, `artifacts/promoted/`, `conf/release/`, and `archive/conf/recovery/`

### Artifact Topology, Lineage, And Run Surfaces

Files:

- `PROMOTED_ARTIFACTS.md`
- `RUNS_CATALOG.md`

Current active homes:

- `ARTIFACTS.md`
- `RUNS_RETENTION_POLICY.md`
- `docs/OPERATOR_RUNBOOK.md`

Archive role now:

- early compact catalogs from the cleanup pass
- historical explanation of why heavy payload roots were kept in place

### Path Migration, Script Layout, And Future-Layout Planning

Files:

- `LEGACY_PATHS.md`
- `PATH_MIGRATION_MATRIX.md`
- `SCRIPTS_CATALOG.md`
- `REPO_STRUCTURE_AUDIT.md`
- `REPO_STRUCTURE_MIGRATION_PLAN.md`
- `FUTURE_LAYOUT_PROPOSAL.md`
- `RUN_NAMING_CONVENTION.md`
- `WAVE2_IMPLEMENTATION_SLICE.md`
- `WAVE2_PRECHECK.md`

Current active homes:

- `docs/README.md`
- `docs/CURRENT_CONTRACT.md`
- `docs/REPO_GLOSSARY.md`
- `docs/internal/REFACTOR_GUARDRAILS.md`
- `tools/README.md`

Archive role now:

- planning history
- risk review for refactor waves
- evidence for why some messy but low-risk legacy roots were left alone

### Safety, Backups, And Guardrail Notes

Files:

- `AGENT_SAFETY_GUIDE.md`
- `DO_NOT_BREAK.md`
- `REPO_BACKUP_SELECTION_AUDIT.md`

Current active homes:

- `README.md`
- `docs/internal/REFACTOR_GUARDRAILS.md`

Archive role now:

- historical caution notes from the cleanup wave
- rationale for conservative sequencing around backups and root-surface changes

## Practical Rule

- Treat these files as planning snapshots, not as live action lists.
- If an archive doc proposes moving a root or renaming a surface, verify in the
  current docs whether that move already happened.
- Prefer current canonical docs for what the repo means today.
- Prefer this archive only for rationale, decision history, and audit evidence.
