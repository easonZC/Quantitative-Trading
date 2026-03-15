# Docs Absorption And Root Surface Plan

Date: `2026-03-15`

## Scope

This pass defines the intended end state for:

- dated `docs/*.md` override / status files
- `docs/archive/status/` as a historical log surface
- narrow root namespaces such as `ops/` and `repo_catalog/`

Wave B note:

- the dated Phase 2 / Phase 3 override and status docs covered here have now
  been moved under `docs/archive/status/`
- this file still records the absorption targets and root-surface reasoning

Execution addendum:

- `ops/` has since been removed after migrating release configs to
  `conf/release/phase3/` and recovery configs to `archive/conf/recovery/phase3/`
- `repo_catalog/` has since been removed because no active tooling depended on
  it
- the former `docs/Lean/` duplicate mirror has since been removed from the
  working tree

## Working Rule

The repo should converge toward:

- a small active contract surface
- dated notes absorbed into canonical docs once their live rules are preserved
- archived status docs kept as evidence, not as a competing source of truth

The preferred canonical docs are:

- `README.md`
- `PIPELINE.md`
- `ARTIFACTS.md`
- `ARCHITECTURE.md`
- `docs/MODEL_ZOO.md`
- `docs/ALIGNMENT.md`
- `docs/PHASE4_CALIBRATION_PLAYBOOK.md`

Bridge docs that are currently useful, but may later be absorbed if the main
surface becomes concise enough:

- `docs/CURRENT_CONTRACT.md`
- `docs/REPO_GLOSSARY.md`

## Root Surface Judgment

### `ops/`

Execution outcome on `2026-03-15`:

- completed
- current release-only configs live under `conf/release/phase3/`
- current historical recovery configs live under `archive/conf/recovery/phase3/`
- the old root `ops/` tree has been removed

Audit-time live content was only:

- `ops/release/phase3/final_optuna_deploy_only_real.yaml`
- `ops/release/phase3/final_optuna_deploy_only_window_real.yaml`

Judgment:

- keeping a root `ops/` namespace for two YAML files is heavier than necessary
- these files are configs, not code or runtime state

Preferred eventual destination at audit time:

- current release-only configs move to `conf/release/phase3/`
- historical recovery / resume configs move to `archive/conf/recovery/phase3/`

Conclusion:

- this judgment was later executed
- keep this section as rationale for why the root `ops/` namespace was removed

### `repo_catalog/`

Execution outcome on `2026-03-15`:

- completed
- `repo_catalog/runs_catalog.json` was removed
- no replacement root namespace was retained

Audit-time live content was only:

- `repo_catalog/runs_catalog.json`

Judgment:

- a dedicated root namespace is only justified if more machine-readable catalogs
  will keep accumulating there
- if this remains a single convenience index, the root directory is too expensive

Preferred eventual choices at audit time:

1. remove it entirely if nobody depends on it
2. if retained, move it under a lighter non-canonical surface such as
   `docs/catalog/` or a similar clearly non-contract location

Conclusion:

- do not merge it into `artifacts/promoted/`, `experiments/`, or `runs/`
- those surfaces have stronger semantic meaning and should stay clean
- the root `repo_catalog/` namespace was later removed instead

### `docs/Lean/`

Execution outcome on `2026-03-15`:

- completed
- the duplicate mirror was removed from the working tree
- repo-root `Lean/` remains the only current LEAN root in the active surface

Audit-time state:

- it is not just a harmless copied reference tree
- in the current workspace it shares LEAN gitdir metadata with the top-level
  `Lean/` tree
- current code and active configs treat repo-root `Lean/` as the canonical
  runtime/vendor root

Judgment:

- `docs/Lean/` is a legacy duplicate mirror and a real search/refactor hazard
- it should not be treated as the default LEAN tree in docs or automation

Safe rule at audit time:

- prefer repo-root `Lean/`
- keep the duplicate in place until LEAN-root dependencies are inventoried more
  explicitly

Inventory reference:

- `docs/archive/status/LEAN_ROOT_AND_INTERNAL_SURFACE_AUDIT_20260315.md`
- later execution removed the duplicate mirror after that audit

### `docs/internal/`

Current state:

- current content is intentionally narrow:
  - `docs/internal/REFACTOR_GUARDRAILS.md`

Judgment:

- this directory still has value as a small internal guardrail surface
- it should not expand into a second general-purpose documentation tree

Safe current rule:

- keep `docs/internal/` for concise cleanup/refactor safety notes
- do not move active operational contract prose into it

Inventory reference:

- `docs/archive/status/LEAN_ROOT_AND_INTERNAL_SURFACE_AUDIT_20260315.md`

## Dated Docs Absorption Map

### `docs/archive/status/PHASE2_STRUCTURE_OVERRIDE_20260304.md`

Current role:

- detailed rationale and change log for the REAL Phase 2 reduction

Absorb into:

- `PIPELINE.md`
  - active Phase 2 execution policy and config semantics
- `ARCHITECTURE.md`
  - short statement of the current Phase 2 contract and why the old full-grid
    interpretation is no longer the active path

Archive-only remainder:

- detailed acceleration chronology
- benchmark-style implementation notes
- one-off optimization candidates and test history

Target status:

- absorb the still-live contract facts
- then archive this file

### `docs/archive/status/PHASE3_OVERRIDE_20260305.md`

Current role:

- migration log for Phase 3 roster, IDQL adoption, scale-probe, and Optuna

Absorb into:

- `PIPELINE.md`
  - active Phase 3 stage semantics and official config/runner meaning
- `docs/MODEL_ZOO.md`
  - active roster and runtime registry-level algorithm facts
- `docs/ALIGNMENT.md`
  - active admissibility / alignment rules
- `ARCHITECTURE.md`
  - short current-state summary of how Phase 3 is structured now

Archive-only remainder:

- rollout chronology
- dependency / test checklist snapshots
- append-only implementation history
- benchmark notes that are no longer part of the active contract

Target status:

- absorb the surviving contract rules
- then archive this file

### `docs/archive/status/MODEL_ZOO_ALIGNMENT_AUDIT_20260305.md`

Current role:

- detailed evidence and reasoning behind model/alignment judgments

Absorb into:

- no large remaining absorption target beyond keeping `docs/MODEL_ZOO.md` and
  `docs/ALIGNMENT.md` current

Archive-only remainder:

- almost the entire file

Target status:

- keep only as historical evidence
- archive once the active registry docs are considered complete

### `docs/archive/status/PHASE3_STATUS_20260308.md`

Current role:

- live-run progress log, launch notes, rerun notes, and manual governance record

Absorb into:

- only narrow facts that are still truly active and not yet written elsewhere
- likely candidates, if still verified:
  - Phase 3 deploy-window tracking semantics
  - any still-live screening-only artifact policy facts

Archive-only remainder:

- launch snapshots
- process / log / ETA notes
- rerun status
- manual review checkpoints
- transient diffusion hold-state commentary

Target status:

- mostly archive-only
- do not keep this in the root `docs/` surface long term

### `docs/archive/status/PHASE3_ARCHIVE_AND_SB3_LEADERBOARD_20260309.md`

Current role:

- point-in-time archive verification and leaderboard snapshot

Absorb into:

- nothing substantial by default
- the final protected lineage decision already belongs in `ARTIFACTS.md`, not in
  a leaderboard snapshot

Archive-only remainder:

- almost the entire file

Target status:

- archive-only

### `docs/archive/status/PHASE3_DIFFUSION_PROGRESSIVE_SCHEDULE_20260309.md`

Current role:

- a narrow scheduling-policy note for a specific diffusion launch regime

Absorb into:

- only if any of its scheduling semantics are still meant to govern future
  Phase 3 reruns
- if still live, absorb a short stable rule into `PIPELINE.md` or
  `ARCHITECTURE.md`

Archive-only remainder:

- budget math
- launch-specific fallback commentary
- validation snapshot
- GPU dispatch future notes

Target status:

- likely archive-only under the current “no rerun / no GPU work” reality

## Status Docs Policy

`docs/archive/status/` should remain:

- point-in-time migration logs
- audit snapshots
- historical implementation notes

It should not become:

- a second active contract tree
- a giant permanent changelog that engineers must read before the main docs

Recommended rule:

- keep one archive index and one consolidation/absorption map
- absorb live rules into canonical docs
- leave the rest archived as evidence

That is preferable to writing a new giant “full update summary” doc that would
itself become another source of truth.

## Recommended Next Waves

### Wave A

- absorb still-live rules from:
  - `docs/archive/status/PHASE2_STRUCTURE_OVERRIDE_20260304.md`
  - `docs/archive/status/PHASE3_OVERRIDE_20260305.md`
  - any tiny still-live fragments from `docs/archive/status/PHASE3_STATUS_20260308.md`

### Wave B

- move root-level dated Phase 3 / audit docs into `docs/archive/` once Wave A is
  complete and the active contract remains readable without them

### Wave C

- collapse `ops/` into `conf/`
- decide whether `repo_catalog/` should be removed or moved under a lighter
  non-canonical surface

## Bottom Line

The repo should not keep accumulating parallel override/status docs at the
root of `docs/`.

The right end state is:

- current rules folded back into canonical docs
- dated notes archived
- narrow one-file root namespaces reduced when the surrounding references are
  ready
