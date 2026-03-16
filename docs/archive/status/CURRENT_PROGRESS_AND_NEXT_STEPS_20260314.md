# Current Progress And Next Steps

Date: `2026-03-14`

> Historical-only note:
> - this file is a point-in-time cleanup snapshot
> - do not treat it as the current repo contract or current task list
> - for active guidance, start from `README.md`, `PIPELINE.md`, `ARTIFACTS.md`,
>   `docs/CURRENT_CONTRACT.md`, and `docs/archive/status/README.md`

This file is the current high-level status snapshot for the repository.

It is intended to answer two questions:

1. what has already been stabilized
2. what should be done next without reopening broad refactor work

## Current Position

The repo is no longer in a broad migration phase.

Current state is:

- architecture is largely stabilized
- canonical implementation is mostly single-pointed under `src/pipeline/`
- kwargs / builder flow has been narrowed and guarded
- smoke validation exists
- runs retention governance and cleanup have started landing
- main remaining work is repo hygiene and operational surface cleanup

Recommended operating mode now:

```text
stop broad refactor
continue narrow cleanup and validation
```

## What Has Been Completed

### 1. Architecture Closure

Completed:

- canonical Phase 2 / Phase 3 logic migrated into `src/pipeline/`
- `train_impl` reduced toward compatibility / delegation
- wrapper boundaries documented
- architecture closure audit completed

Reference docs:

- `ARCHITECTURE_CLOSURE_AUDIT_20260314.md`
- `KWARGS_BUILDER_FLOW_AUDIT_20260314.md`
- `PHASE2_MIGRATION_SESSION_20260313.md`

### 2. Kwargs / Builder Flow Cleanup

Completed:

- parameter construction was narrowed toward builder/helper paths
- execution path now carries less random kwargs mutation
- tests were added to protect builder-flow boundaries

Main principle now in effect:

```text
builders = configuration assembly
pipeline = execution
train_impl = compatibility / delegation
```

### 3. Smoke Validation

Completed:

- end-to-end Phase 2 / 3 smoke script added
- smoke test added
- canonical pipeline path validated without reopening structural refactor

Main artifacts:

- `scripts/smoke_phase23_run.py`
- `tests/test_smoke_pipeline.py`

### 4. Runs Retention Governance

Completed:

- runs retention policy defined
- audit tooling added
- audit snapshots and cleanup checklists generated
- disposable / archive candidates classified

Main references:

- `RUNS_RETENTION_POLICY.md`
- `scripts/audit_runs_retention.py`
- `src/runtime/run_retention.py`
- `runtime/logs/maintenance/repo_cleanup_round1_20260314.md`

### 5. Runs Cleanup Execution

Completed:

- empty disposable run directories deleted
- diagnostic / tmp / monitor / launch-only history moved under `archive/legacy_runs/`
- current retention state no longer contains disposable runs inside `runs/`

Latest retention snapshot:

- `151 total`
- `5 baseline`
- `146 archive`
- `0 disposable`

Snapshot file:

- `runtime/logs/maintenance/runs_retention_audit_post_history_archive_20260314.json`

### 6. Runtime State / Pointer Canonical Policy

Completed:

- top-level live state confirmed as canonical:
  - `artifacts/promoted/`
  - `runtime/state/phase3/`
  - `experiments/phase*/`
- Phase 4 repo-root resolution bug fixed
- canonical writers now detect external work roots and write state there instead of polluting repo-level `src/...`
- non-canonical runtime mirrors under `src/...` were deleted / ignored

Important result:

```text
src/artifacts and src/experiments are no longer treated as live runtime state
```

## Current Verified Test Status

Last verified command:

```bash
./.phase3-py311/bin/pytest -q
```

Result:

```text
218 passed, 4 warnings
```

Notes:

- the system Python in this machine is not the right validation environment for this repo
- use `./.phase3-py311/bin/pytest -q` for reliable repo verification

## What Has Been Cleaned Up In Practice

Already cleaned:

- empty `runs/` residue
- disposable historical run roots
- non-canonical `src/...` runtime mirror residue
- empty `src/experiments` / `src/artifacts` mirror shells

Intentionally preserved:

- baseline runs used for regression comparison
- top-level canonical runtime state
- promoted artifact metadata
- archived history under `archive/legacy_runs/`

## What Is Still Worth Improving

The main remaining work is not architecture refactor.

The remaining high-value items are repo hygiene and official-entrypoint cleanup.

### Priority 1: Script Entrypoint Consolidation

Current issue:

- `scripts/`
- `scripts/maintenance/`
- `scripts/pipeline/`
- `scripts/experiments/`

still contain overlapping or duplicated entrypoints.

This makes it unclear which script is canonical and increases maintenance noise.

Recommended next step:

```text
choose one canonical script surface
keep compatibility wrappers only where needed
remove or collapse duplicate entrypoints
```

This is the recommended next hands-on task.

### Priority 2: Live Pointer / State Git Noise Policy

Current issue:

- top-level live files still change frequently during tests or runtime:
  - `artifacts/promoted/*`
  - `runtime/state/phase3/*`
  - `experiments/phase*/CURRENT.json`

This is now canonical state, but it still creates noisy worktree churn.

Future decision needed:

- should these files stay tracked as live state
- should some be regenerated
- should some be git-ignored and recreated by tooling

This should be handled carefully because these are now part of the canonical operational contract.

### Priority 3: Documentation Surface Cleanup

Current issue:

- several top-level audit / migration / status docs are useful but not yet normalized

Likely future cleanup:

- keep a small top-level set of current docs
- move historical one-off progress notes into `docs/` or `docs/archive/`

### Priority 4: Optional Later Technical Debt

Lower priority for now:

- Phase 3 legacy alias debt inside:
  - `src/train_impl.py`
  - `src/pipeline/phase3/auto_iteration.py`
  - `src/pipeline/phase3/final_optuna.py`

This should not be reopened unless there is a concrete operational reason.

## Suggested Next Work Session

When resuming work, the recommended order is:

1. consolidate `scripts/` entrypoints
2. decide the long-term git policy for canonical live state files
3. clean the top-level documentation surface
4. only then consider any further code-level debt cleanup

## What Not To Reopen Right Now

Do not reopen broad work on:

- large-scale `train_impl` migrations
- payload schema changes
- artifact layout changes
- new retention subsystem expansion
- broad pipeline reshuffling

## Short Summary

The important part is done:

```text
architecture stabilized
runs retention cleanup landed
runtime canonical state policy is now clearer
tests are green
```

The next step is not more refactor.

The next step is:

```text
scripts entrypoint consolidation
```
