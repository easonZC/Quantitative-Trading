# Temporary Note: Maintenance Surface Round

Date: `2026-03-16`

This is a temporary handoff note for the most recent repo-architecture round.

## Branch

- GitHub branch: `codex/maintenance-surface-20260316-004617`
- Commit: `3cf2bfb`

## What Landed

### 1. Maintenance script index

Added:

- `scripts/maintenance/README.md`

Purpose:

- classify maintained maintenance scripts by function
- make it clearer that `scripts/maintenance/` is an operational utility surface,
  not the training entry surface and not a legacy-wrapper area

Main groupings now documented:

- preflight / audit scripts
- metadata repair / refresh scripts
- promoted artifact / Phase 4 inspection scripts
- runs retention review scripts
- small utilities

### 2. `conf/train/` compatibility-wrapper markers

Added compatibility comments to these thin include wrappers:

- `conf/train/final_optuna_deploy_only_real.yaml`
- `conf/train/final_optuna_deploy_only_window_real.yaml`
- `conf/train/structural_auto_iteration_real_resume_diffusion_20260308_120421.yaml`
- `conf/train/structural_auto_iteration_real_resume_diffusion_repair_20260310_20260308_120421.yaml`
- `conf/train/structural_auto_iteration_real_sb3_first.yaml`
- `conf/train/phase4_lean_sanity_real_calib_compare.yaml`

Purpose:

- make the canonical target path explicit
- discourage new docs / automation from continuing to cite the compatibility
  wrapper path as if it were the primary config

### 3. Script surface index update

Updated:

- `scripts/README.md`

Purpose:

- point readers to subdirectory indexes, especially
  `scripts/maintenance/README.md` and `scripts/legacy/README.md`

## Verification

Passed:

```bash
./.phase3-py311/bin/python scripts/maintenance/audit_preflight.py --fail-on-errors
```

## Suggested Next Step

If the cleanup continues, the next sensible pass is:

- inspect the remaining `conf/train/` files for any other names that still look
  like active configs but are actually compatibility wrappers or alias surfaces

## Status

This file is temporary and can be removed or folded into a later status note
once the next round is complete.
