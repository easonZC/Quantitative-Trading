# Docs Consolidation Audit

Date: `2026-03-15`

> Historical-only note:
> - this file records a dated docs-cleanup audit
> - do not treat it as the current docs surface contract or current todo list
> - for active guidance, start from `README.md`, `docs/README.md`,
>   `docs/CURRENT_CONTRACT.md`, and `docs/archive/status/README.md`

## Scope

This pass reviews documentation structure only.

It does not:

- change training code
- rerun experiments
- touch GPU-dependent flows
- modify protected Phase 2 / 3 / 4 lineage assets

## Main Findings

### 1. Active Contract And Dated Notes Were Mixed Together

`docs/README.md` previously listed current contract docs and dated override
notes in one flat group. This made it too easy to treat migration logs as the
same kind of source of truth as:

- `PIPELINE.md`
- `ARCHITECTURE.md`
- `docs/MODEL_ZOO.md`
- `docs/ALIGNMENT.md`

### 2. `ARCHITECTURE.md` Already Contained Modern Contract Sections

The repo no longer needs a full rewrite of `ARCHITECTURE.md`.

It already has current sections such as:

- code-ownership boundaries
- active artifact/state chains
- current Phase 2 / 3 / 4 completion status

The real need was precedence cleanup and path freshness, not wholesale rewrite.

### 3. MODEL_ZOO And Alignment Were Split Too Far Apart

`docs/MODEL_ZOO.md` is already the registry-oriented contract, but the
alignment-tier snapshot was stranded in a dated audit file.

That made the project’s current answer to questions like:

- which models are Phase3-safe
- which are `smoke`
- which are `banned`

harder to find than necessary.

### 4. Dated Phase Notes Still Matter, But As Rationale Logs

The Phase 2 / Phase 3 dated docs still contain useful detail:

- why the Phase 2 matrix contract changed
- how Phase 3 roster / scale / Optuna rules were introduced

They are still worth keeping, but they should no longer read like the first
place to look for the active contract.

## Changes Applied In This Pass

- `docs/README.md`
  - now separates active contract docs from detailed dated notes
- `ARCHITECTURE.md`
  - now declares current companion-doc precedence explicitly
  - now uses current pointer/manifest file names in active artifact-chain
    examples
  - now folds in a few current Phase 2 / 3 / 4 contract facts
- `docs/MODEL_ZOO.md`
  - now includes an alignment contract snapshot sourced from
    `conf/model_alignment.yaml`
- `docs/archive/status/MODEL_ZOO_ALIGNMENT_AUDIT_20260305.md`
  - now clearly reads as detailed historical evidence, not the main contract
- `docs/archive/status/PHASE2_STRUCTURE_OVERRIDE_20260304.md`
  - now clearly reads as detailed rationale / change log
- `docs/archive/status/PHASE3_OVERRIDE_20260305.md`
  - now clearly reads as detailed migration log
- `docs/PHASE4_CALIBRATION_PLAYBOOK.md`
  - now states its role relative to `PIPELINE.md` and `ARCHITECTURE.md`

## Further Improvement Ideas

### 1. Split Stable Principles From Current Contract

`ARCHITECTURE.md` still mixes:

- long-lived system principles
- current repo contract
- historical milestone commentary

A future cleanup could split it into:

- stable architecture principles
- current repo contract / current state

without changing technical behavior.

### 2. Create A Small Naming Glossary

The repo would benefit from one short canonical glossary for terms such as:

- `phase2`
- `phase3`
- `phase4`
- `phase23` (legacy compatibility only)
- `promoted`
- `runtime state`
- `pointer manifest`
- `legacy payload`

This would reduce repeated explanation across multiple docs.

### 3. Move More Dated Design Notes Under Archive

Some dated root docs under `docs/` could eventually move to
`docs/archive/` once their key rules are fully folded into the active contract
surface.

The strongest candidates are:

- `PHASE2_STRUCTURE_OVERRIDE_20260304.md`
- `PHASE3_OVERRIDE_20260305.md`
- `MODEL_ZOO_ALIGNMENT_AUDIT_20260305.md`

This should happen only after the active contract remains fully readable without
them.

### 4. Clarify The Status Of Vendored `docs/Lean/`

At audit time, `docs/Lean/` still existed as duplicate LEAN material inside the
docs tree, which implied a stronger contract role than intended.

Later execution result on `2026-03-15`:

- the duplicate mirror was removed
- repo-root `Lean/` remains the only current LEAN root in the active surface

### 5. Consolidate Phase4 Operational Docs

If Phase 4 keeps growing, it may be worth separating:

- execution/friction calibration contract
- LEAN reconciliation / tracking-error debugging
- production report bundle expectations

For now, the current playbook is still manageable, so this is not urgent.

## Bottom Line

The repo does not need a giant documentation rewrite right now.

The higher-value direction is:

- keep one clear active contract surface
- keep dated notes as rationale logs
- only merge or archive old docs after their essential rules are already
  preserved elsewhere
