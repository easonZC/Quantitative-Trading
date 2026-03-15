# Docs Surface

This file defines the current documentation surface and the fastest routes into it.

## Current Operational Docs

Read these first for active work:

1. `../README.md`
2. `../PIPELINE.md`
3. `../ARTIFACTS.md`
4. `CURRENT_CONTRACT.md`
5. `REPO_GLOSSARY.md`
6. `../ARCHITECTURE.md`
7. `../RUNS_RETENTION_POLICY.md` when the task touches run cleanup, archive policy, or retention review
8. `OPERATOR_RUNBOOK.md` when the task is day-to-day inspection, audit, metadata repair, or promoted-model review
9. `CODEX_AUTOPILOT_RUNBOOK.md` when the task is unattended Codex loop automation rather than normal repo operation

## Quick Routes

Use these routes instead of browsing `docs/archive/` or `runs/` blindly.

### If the task is "understand the active repo"

Read:

1. `../README.md`
2. `../PIPELINE.md`
3. `../ARTIFACTS.md`
4. `CURRENT_CONTRACT.md`
5. `REPO_GLOSSARY.md`

### If the task is "inspect the current live lineage or promoted models"

Start from:

- `../artifacts/promoted/`
- `../runtime/state/phase3/`
- `../experiments/phase2/CURRENT.json`
- `../experiments/phase3/CURRENT.json`
- `../experiments/phase4/CURRENT.json`
- `OPERATOR_RUNBOOK.md`

### If the task is "repair docs / metadata / control-plane drift"

Start from:

- `CURRENT_CONTRACT.md`
- `LIVE_STATE_GIT_POLICY.md`
- `PREFLIGHT_REPAIR_PLAYBOOK.md`
- `internal/REFACTOR_GUARDRAILS.md`
- `OPERATOR_RUNBOOK.md`

### If the task is "LEAN / Phase 4"

Start from:

- `LEAN_GUIDE.md`
- `PHASE4_CALIBRATION_PLAYBOOK.md`
- `OPERATOR_RUNBOOK.md`

Current focused docs under `docs/`:

- `CURRENT_CONTRACT.md`
- `REPO_GLOSSARY.md`
- `OPERATOR_RUNBOOK.md`
- `MODEL_ZOO.md`
- `ALIGNMENT.md`
- `CROSS_ASSET_MIXER.md` when the task touches mixer semantics, mask propagation, or macro late-fusion design
- `PHASE4_CALIBRATION_PLAYBOOK.md`
- `LIVE_STATE_GIT_POLICY.md` when the task touches `artifacts/promoted/`, `runtime/state/phase3/`, or `experiments/phase*/CURRENT.json`
- `PREFLIGHT_REPAIR_PLAYBOOK.md` when the task touches metadata/control-plane repair after an audit failure
- `LEAN_GUIDE.md`
- `CODEX_AUTOPILOT_RUNBOOK.md`
- `internal/REFACTOR_GUARDRAILS.md` when the task is structural cleanup, path migration, or refactor-risk review

Dated override / status docs that were absorbed out of the active surface now
live under:

- `archive/status/`

Important examples:

- `archive/status/PHASE2_STRUCTURE_OVERRIDE_20260304.md`
- `archive/status/PHASE3_OVERRIDE_20260305.md`
- `archive/status/MODEL_ZOO_ALIGNMENT_AUDIT_20260305.md`
- `archive/status/PHASE3_STATUS_20260308.md`
- `archive/status/PHASE3_ARCHIVE_AND_SB3_LEADERBOARD_20260309.md`
- `archive/status/PHASE3_DIFFUSION_PROGRESSIVE_SCHEDULE_20260309.md`

For the absorption plan and rationale, see:

- `archive/status/DOCS_ABSORPTION_AND_ROOT_SURFACE_PLAN_20260315.md`

Practical rule:

- if a dated override or audit conflicts with `PIPELINE.md`, `ARCHITECTURE.md`,
  `MODEL_ZOO.md`, or `ALIGNMENT.md`, prefer the current contract docs unless the
  task is explicitly historical/archeological
- if the task is operational rather than historical, prefer `OPERATOR_RUNBOOK.md`
  and the current top-level docs before opening dated archive notes

## Top-Level Surface Map

Use this map before assuming similarly named directories mean the same thing:

| Surface | Role |
| --- | --- |
| `../src/` | importable library code and public entrypoint |
| `../src/pipeline/` | reusable pipeline logic |
| `../scripts/` | grouped operator scripts, maintenance tools, and legacy/manual helpers |
| `../scripts/pipeline/` | canonical pipeline operator scripts |
| `../scripts/experiments/` | experiment-driving scripts and analysis sweeps |
| `../tools/` | small unattended-agent and operator helper scripts |
| `../experiments/` | small tracked phase lineage pointers |
| `../conf/release/` | special-purpose operational/release config surface |
| `../runs/` | large historical run payload roots |
| `../artifacts/promoted/` | canonical promoted metadata |
| `../runtime/state/phase3/` | canonical active Phase 3 state |
| `../Lean/` | canonical LEAN vendor / engine tree used by integration code |
| `internal/` | small internal guardrail docs for cleanup/refactor work |

Practical interpretation:

- `experiments/phase*/CURRENT.json` is a tracked pointer surface, not evidence that a fresh run just happened.
- `updated_at_utc` in those files may change during a live-state refresh from existing payload roots.
- When those files change, review them with `LIVE_STATE_GIT_POLICY.md`, not as generic test output.

## Specialized Docs

Use these only when the task actually needs them:

- `MODEL_ZOO.md`
  - model registry, status, external anchors, tuning contract
- `ALIGNMENT.md`
  - alignment tiers and formal Phase 3 admission rules
- `CROSS_ASSET_MIXER.md`
  - current mixer boundary, mask contract, and extension directions
- `PHASE4_CALIBRATION_PLAYBOOK.md`
  - friction calibration details
- `OPERATOR_RUNBOOK.md`
  - human/Codex daily operations without retraining
- `CODEX_AUTOPILOT_RUNBOOK.md`
  - unattended agent-loop workflow and context-pack generation

## Archived Docs

Historical cleanup planning remains under:

- `archive/repo_cleanup/`

Point-in-time migration, audit, and status snapshots now live under:

- `archive/status/`

Practical rule:

- top-level docs and the current `docs/` set describe the active contract
- `docs/archive/` describes history and should not override the active contract without an explicit reason
- absorbed dated docs should continue to accumulate under `archive/status/`,
  not return to the root active-doc layer
- `../Lean/` is the canonical LEAN vendor root for this repo
- older archive docs may mention a former duplicate LEAN mirror; that local
  duplicate has been removed and is not part of the current surface
- `internal/` is intentionally narrow and is only for internal guardrail docs,
  not for general operational contract prose
