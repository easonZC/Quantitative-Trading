# Docs Index

This file defines the current documentation surface.

## Current Operational Docs

Read these first for active work:

1. `../README.md`
2. `../PIPELINE.md`
3. `../ARTIFACTS.md`
4. `../ARCHITECTURE.md`
5. `../RUNS_RETENTION_POLICY.md` when the task touches run cleanup, archive policy, or retention review

Current focused docs under `docs/`:

- `LIVE_STATE_GIT_POLICY.md` when the task touches `artifacts/promoted/`, `runtime/state/phase3/`, or `experiments/phase*/CURRENT.json`
- `LEAN_GUIDE.md`
- `ALIGNMENT.md`
- `PHASE2_STRUCTURE_OVERRIDE_20260304.md`
- `PHASE3_OVERRIDE_20260305.md`
- `PHASE4_CALIBRATION_PLAYBOOK.md`
- `MODEL_ZOO.md`
- `CODEX_AUTOPILOT_RUNBOOK.md`

## Top-Level Surface Map

Use this map before assuming similarly named directories mean the same thing:

| Surface | Role |
| --- | --- |
| `../src/` | importable library code and public entrypoint |
| `../src/pipeline/` | reusable pipeline logic |
| `../scripts/` | operator entrypoints, maintenance tools, and compatibility wrappers |
| `../scripts/pipeline/` | canonical pipeline operator scripts |
| `../scripts/experiments/` | experiment-driving scripts and analysis sweeps |
| `../experiments/` | small tracked phase lineage pointers |
| `../runs/` | large historical run payload roots |
| `../artifacts/promoted/` | canonical promoted metadata |
| `../runtime/state/phase3/` | canonical active Phase 3 state |

Practical interpretation:

- `experiments/phase*/CURRENT.json` is a tracked pointer surface, not evidence that a fresh run just happened.
- `updated_at_utc` in those files may change during a live-state refresh from existing payload roots.
- When those files change, review them with `LIVE_STATE_GIT_POLICY.md`, not as generic test output.

## Archived Docs

Historical cleanup planning remains under:

- `archive/repo_cleanup/`

Point-in-time migration, audit, and status snapshots now live under:

- `archive/status/`

Practical rule:

- top-level docs and the current `docs/` set describe the active contract
- `docs/archive/` describes history and should not override the active contract without an explicit reason
