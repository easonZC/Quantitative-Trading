# Live State Git Policy

This document defines the git policy for canonical live state under the current stabilized repo layout.

## Goal

Keep the small canonical pointer surface reviewable without letting local test/runtime churn pollute the worktree.

## Repo-Tracked Live State

These files are part of the current operational contract and remain repo-tracked:

- `artifacts/promoted/CURRENT_POINTERS.json`
- `artifacts/promoted/CURRENT_PROMOTED.json`
- `artifacts/promoted/*/current/*.json`
- `runtime/state/phase3/*.json`
- `experiments/phase2/CURRENT.json`
- `experiments/phase3/CURRENT.json`
- `experiments/phase4/CURRENT.json`
- `conf/exec/baseline_report_phase3_active.json`

Interpretation:

- these files are control-plane metadata and pointers
- they are not large payloads or historical run archives
- diffs in these files should be reviewed as operational pointer changes, not as routine test output

## Generated But Ignored Live State

These files are generated lineage history and should stay out of version control:

- `experiments/phase2/runs/**`
- `experiments/phase3/runs/**`
- `experiments/phase4/runs/**`
- `runs/**`
- runtime logs and other disposable execution output

## Path Rules

Repo-tracked live state must follow these rules:

1. Prefer repo-relative paths for any reference that points inside the current checkout.
2. Do not commit ephemeral absolute paths such as `pytest` temp roots.
3. External absolute paths are only acceptable when the entire canonical layer is being written under an external semantic work root instead of the repo root.
4. `conf/exec/baseline_report_phase3_active.json` remains a tracked legacy compatibility mirror, but `runtime/state/phase3/` is the canonical source of truth.

## Operator Rule

Before committing live-state diffs, verify they represent an intentional operational pointer update.

When local runs or tests dirty these files, audit them first:

```bash
./.phase3-py311/bin/python scripts/maintenance/audit_live_state_policy.py --fail-on-errors
```

Use `--json` when you want machine-readable output.

To rewrite the tracked live-state surface from the current canonical payload roots:

```bash
./.phase3-py311/bin/python scripts/maintenance/refresh_tracked_live_state.py
```
