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

### `PHASE3_STATUS_20260308.md`

Current active home:

- `../PIPELINE.md`
  - current Phase 3 screening-only, roster, deploy-window, and active-rule summary
- `../OPERATOR_RUNBOOK.md`
  - day-to-day inspection of trial roots, registries, leaderboards, and promoted artifacts
- `../../conf/train/structural_auto_iteration_real.yaml`
  - current active Phase 3 runtime knobs, including diffusion progressive scheduling

Archive doc role now:

- point-in-time launch snapshot
- historical throughput / OOM / queue notes
- manual governance decisions and daily progress evidence

### `PHASE3_ARCHIVE_AND_SB3_LEADERBOARD_20260309.md`

Current active home:

- `../PIPELINE.md`
  - stable Phase 3 artifact layout and final Optuna trial-root summary
- `../OPERATOR_RUNBOOK.md`
  - practical review path for current trial registries and promoted artifacts

Archive doc role now:

- one-time leaderboard snapshot
- historical SB3 comparison evidence
- proof that the archive schema was stable at that point in time

### `PHASE3_DIFFUSION_PROGRESSIVE_SCHEDULE_20260309.md`

Current active home:

- `../PIPELINE.md`
  - current diffusion progressive-schedule summary
- `../../conf/train/structural_auto_iteration_real.yaml`
  - current active knob values

Archive doc role now:

- detailed rollout log
- rationale for the scheduling change
- historical validation evidence and earlier GPU-dispatch discussion

### `PHASE4_PROMOTION_CHAIN_AUDIT_20260314.md`

Current active home:

- `../ARTIFACTS.md`
  - promoted-chain surfaces and protected lineage
- `../OPERATOR_RUNBOOK.md`
  - operational review path and promotion-chain audit command
- `../../scripts/maintenance/audit_phase4_promotion_chain.py`
  - current canonical audit entrypoint

Archive doc role now:

- point-in-time audit evidence
- historical warning observations about report quality and portability debt

Recently absorbed root-level dated docs now archived here:

- `PHASE2_STRUCTURE_OVERRIDE_20260304.md`
- `PHASE3_OVERRIDE_20260305.md`
- `MODEL_ZOO_ALIGNMENT_AUDIT_20260305.md`
- `PHASE3_STATUS_20260308.md`
- `PHASE3_ARCHIVE_AND_SB3_LEADERBOARD_20260309.md`
- `PHASE3_DIFFUSION_PROGRESSIVE_SCHEDULE_20260309.md`
