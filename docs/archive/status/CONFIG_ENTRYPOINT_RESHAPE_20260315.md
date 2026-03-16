# Config Entrypoint Reshape

Date: `2026-03-15`

> Historical-only note:
> - this file records a dated config-surface cleanup pass
> - do not treat it as the current config contract or current migration checklist
> - for active guidance, start from `PIPELINE.md`, `docs/CURRENT_CONTRACT.md`,
>   `docs/REPO_GLOSSARY.md`, and `docs/archive/status/README.md`

## Scope

This pass reshapes config entrypoints without touching training logic, GPU
execution, or historical experiment outputs.

Execution addendum:

- later cleanup waves removed the old root `ops/` namespace
- the current canonical homes described by this reshape are now:
  - `conf/release/phase3/`
  - `archive/conf/recovery/phase3/`

## Changes

- active configs now prefer canonical metadata/state paths:
  - `conf/train/structural_auto_iteration_real.yaml`
    -> `runtime/state/phase3/baseline_report_active.pointer.json`
  - `conf/train/phase4_lean_sanity_real.yaml`
    -> `artifacts/promoted/phase3_winners/current/pointer_manifest.json`
  - `conf/train/phase4_friction_calibration_real.yaml`
    -> `artifacts/promoted/phase3_winners/current/pointer_manifest.json`
  - `conf/train/phase4_four_track_lean_final_real.yaml`
    -> `artifacts/promoted/phase3_winners/current/pointer_manifest.json`
- special-purpose configs now have dedicated canonical homes:
  - `conf/experimental/phase4/phase4_lean_sanity_real_calib_compare.yaml`
  - `conf/release/phase3/final_optuna_deploy_only_real.yaml`
  - `conf/release/phase3/final_optuna_deploy_only_window_real.yaml`
- historical recovery configs now have dedicated canonical homes:
  - `archive/conf/recovery/phase3/structural_auto_iteration_real_resume_diffusion_20260308_120421.yaml`
  - `archive/conf/recovery/phase3/structural_auto_iteration_real_resume_diffusion_repair_20260310_20260308_120421.yaml`
  - `archive/conf/recovery/phase3/structural_auto_iteration_real_sb3_first.yaml`

## Compatibility Strategy

- old `conf/train/*` paths were kept as thin include wrappers
- no runner names were changed
- no promoted artifact payload was moved
- no active run lineage under `runs/` was touched

## Result

`conf/train/` is closer to a clean active-entrypoint surface, while
experimental, release-control, and historical-recovery configs now have clearer
semantic homes.
