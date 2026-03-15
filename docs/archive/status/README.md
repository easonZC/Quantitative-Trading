# Status Archive

This directory stores point-in-time status snapshots, migration notes, and narrow audits that were previously kept at the repo root.

These documents are useful for historical context, but they are not the current operational contract.

Current contract docs remain:

- `README.md`
- `PIPELINE.md`
- `ARTIFACTS.md`
- `ARCHITECTURE.md`
- focused current docs under `docs/`

Archived here:

- migration session notes
- closure audits
- progress snapshots
- temporary architecture relationship notes that were useful during cleanup

Use this directory with the following rule:

- if a rule is still active, it should eventually be absorbed back into the
  canonical docs
- if a note only records process/history/evidence, it should stay archived here
- if the active home is already clear from the absorption map below, prefer the
  current doc and use the archived file only for rationale or evidence

Current consolidation index:

- `DOCS_ABSORPTION_AND_ROOT_SURFACE_PLAN_20260315.md`
- `LEAN_ROOT_AND_INTERNAL_SURFACE_AUDIT_20260315.md`
- `ROOT_SURFACE_MIGRATION_CHECKLIST_20260315.md`

## Absorption Map

Use this map before reopening an old dated override as if it were still the live contract.

### `PHASE2_STRUCTURE_OVERRIDE_20260304.md`

Current active home:

- `../PIPELINE.md`
  - Phase 2 order, official config, and two-stage reduction summary
- `../ARCHITECTURE.md`
  - long-lived design rationale and system boundary

Archive doc role now:

- detailed migration log
- performance / acceleration history
- historical rationale for the reduction path

### `PHASE3_OVERRIDE_20260305.md`

Current active home:

- `../PIPELINE.md`
  - active Phase 3 / Phase 4 order and current stage rules
- `../MODEL_ZOO.md`
  - registry, roster, implementation status
- `../ALIGNMENT.md`
  - admission boundary, smoke / banned rules, metadata requirements

Archive doc role now:

- detailed rollout log
- implementation change evidence
- historical rationale for roster and Optuna transition

### `MODEL_ZOO_ALIGNMENT_AUDIT_20260305.md`

Current active home:

- `../MODEL_ZOO.md`
  - registry and implementation-status surface
- `../ALIGNMENT.md`
  - alignment-tier and admission-rule surface

Archive doc role now:

- audit evidence
- reasoning trace
- external-anchor comparison notes

Recently absorbed root-level dated docs now archived here:

- `PHASE2_STRUCTURE_OVERRIDE_20260304.md`
- `PHASE3_OVERRIDE_20260305.md`
- `MODEL_ZOO_ALIGNMENT_AUDIT_20260305.md`
- `PHASE3_STATUS_20260308.md`
- `PHASE3_ARCHIVE_AND_SB3_LEADERBOARD_20260309.md`
- `PHASE3_DIFFUSION_PROGRESSIVE_SCHEDULE_20260309.md`
