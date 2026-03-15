# Current Contract

This file is the compact answer to:

- what is the active workflow
- what is the active control plane
- what is still legacy but operationally important

It is intentionally shorter than `ARCHITECTURE.md`.

## Official Runtime Entry

- Public Python entrypoint: `src/train.py`
- Public runner names are resolved by `src/runners/*.py`

## Active Phase Order

1. Phase 2 matrix screening
2. Phase 2 baseline promotion
3. Phase 3 structural auto-iteration
4. Phase 3 final Optuna tuning
5. Phase 4 LEAN sanity
6. Phase 4 friction calibration
7. Phase 4 locked final
8. Phase 4 paper continuation
9. Phase 4 production report

See `PIPELINE.md` for the config/runner mapping.

## Current Stage Notes

- Phase 2 REAL defaults to the two-stage reduction path, not the old full-grid
  Cartesian sweep.
- Phase 3 roster source of truth is `conf/exec/rl_candidates.yaml`.
- Current enabled Phase 3 keys are:
  - `diffusion_q1` (runtime alias `diffusion_ql`)
  - `idql`
  - `sac`
  - `ppo`
- `dtql` remains implemented, but it is not in the current formal Phase 3
  scheduling roster.
- Current REAL Phase 3 configs pin:
  - `default_scale_logit = 2.0`
  - `default_scale_cash = 1.0`
  - `disable_phase31_scale_probe = true`
- Current REAL `structural_auto_iteration` is screening-only by default.
- Current Phase 3-2 deploy-window tracking file is:
  - `best_models/phase3_2_deploy_window.json`

## Active Control Plane

Canonical small metadata/state surfaces are:

- `artifacts/promoted/`
- `runtime/state/phase3/`
- `runtime/logs/`
- `experiments/phase2/CURRENT.json`
- `experiments/phase3/CURRENT.json`
- `experiments/phase4/CURRENT.json`

Current important pointer files:

- Phase 2 promoted pointer:
  `artifacts/promoted/phase2_baselines/current/pointer_manifest.json`
- Phase 3 active baseline pointer:
  `runtime/state/phase3/baseline_report_active.pointer.json`
- Phase 3 promoted winners pointer:
  `artifacts/promoted/phase3_winners/current/pointer_manifest.json`
- Phase 4 promoted pointers:
  `artifacts/promoted/phase4_locked/current/pointer_manifest.json`
  `artifacts/promoted/phase4_paper/current/pointer_manifest.json`
  `artifacts/promoted/phase4_production/current/pointer_manifest.json`

## Legacy Payload Roots Still In Active Use

These are still operationally important:

- `baseline_models/`
- `best_models/`
- `runs/matrix/`
- `runs/final_optuna/`
- `runs/friction_calibration/`
- `runs/reports/`
- `runs/paper_trading/`

These are heavy payload roots, not the small canonical metadata layer.

Promoted-model sidecars:

- `baseline_models/*.spec.json`
- `best_models/*.spec.json`

These sidecars are colocated snapshots of architecture / hyperparameter context
for promoted checkpoints. They reduce dependence on chasing lineage back into
`runs/` just to understand a retained `.pth`.

## Current Protected Live Lineage

- `runs/matrix/20260305-084346/`
- `runs/final_optuna/20260311-040209/`
- `runs/friction_calibration/20260312-021636/`
- `runs/reports/20260312-025222/`
- `runs/reports/20260312-033116/`
- `runs/paper_trading/20260312-182330/`
- `archive/legacy_runs/runs/auto_iteration/20260308-120421/`
- promoted winner checkpoints under `best_models/`

## Config Surface Meaning

- `conf/train/`
  - default active workflow configs
- `conf/release/`
  - current special-purpose operational configs
- `archive/conf/recovery/`
  - historical recovery/resume configs
- `conf/experimental/`
  - special-purpose experimental variants that are not the default path

Current `conf/release/` usage is intentionally narrow:

- `conf/release/phase3/final_optuna_deploy_only_real.yaml`
- `conf/release/phase3/final_optuna_deploy_only_window_real.yaml`

That means `conf/release/` is currently an operator/release namespace, not a general
runtime-code directory.

## Script Surface Meaning

- `scripts/pipeline/`
  - maintained smoke or narrow pipeline wrappers
- `scripts/maintenance/`
  - maintained maintenance/audit utilities
- `scripts/experiments/`
  - maintained focused experiment/analysis drivers
- `scripts/legacy/`
  - historical/manual wrappers

Top-level `scripts/*.py` and `scripts/*.sh` compatibility wrappers have been
retired.

Log-surface audit:

- `scripts/maintenance/audit_log_surface.py`
  - enforces that maintained code uses `runtime/logs/active/` and
    `runtime/logs/maintenance/`
  - treats `logs/`, `runs/logs/`, and `runs/launcher_logs/` as legacy
    compatibility roots only

## Naming Rules

- `phase2`, `phase3`, `phase4` are current stage names
- `phase23` is legacy compatibility only
- `promoted` means canonical pointer metadata, not the heavy payload tree
- `runtime state` means small mutable handoff state, not report bundles

See `docs/REPO_GLOSSARY.md` for the shared vocabulary.
