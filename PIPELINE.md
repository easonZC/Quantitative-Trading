# Pipeline

This is the operational guide for running the active Phase 2 / Phase 3 / Phase 4 workflow.

## Official Entrypoint

Run the pipeline through `src/train.py`:

```bash
python -m src.train --config <config.yaml>
```

Public runner names remain stable and are resolved by `src/train.py` via `src/runners/*.py`.

## Active Phase Order

| Stage | Runner / Config | Purpose | Primary Legacy Output |
| --- | --- | --- | --- |
| Phase 2 matrix | `matrix_18_sac` / `conf/train/matrix_18_sac_real.yaml` | screen the fixed 18 baseline variants | `runs/matrix/<run_id>/matrix_report.json` |
| Phase 2 baseline promotion | `extract_baseline_models` / `conf/train/extract_baseline_models.yaml` | promote the Phase 2 baseline set for Phase 3 | `baseline_models/baseline_report.json` |
| Phase 3 auto-iteration | `structural_auto_iteration` / `conf/train/structural_auto_iteration_real.yaml` | CV screening around promoted baselines | `runs/auto_iteration/<run_id>/auto_iteration_report.json` |
| Phase 3 final Optuna | `final_optuna_tuning` / `conf/train/final_optuna_tuning_real.yaml` | tune finalists and promote winners | `runs/final_optuna/<run_id>/final_optuna_report.json`, `best_models/best_models_report.json` |
| Phase 4 LEAN sanity | `phase4_lean_sanity_real` / `conf/train/phase4_lean_sanity_real.yaml` | verify local vs true LEAN reconciliation | `runs/reports/<run_id>/lean_sanity_real_report.json` |
| Phase 4 friction calibration | `phase4_friction_calibration_real` / `conf/train/phase4_friction_calibration_real.yaml` | lock execution/friction parameters | `runs/friction_calibration/<run_id>/friction_report.json` |
| Phase 4 locked final | `phase4_four_track_lean_final_real` / `conf/train/phase4_four_track_lean_final_real.yaml` | run the locked blind-window final and write `FINAL_LOCK.json` | `runs/reports/<run_id>/track_report.json` |
| Phase 4 paper | `phase_b_paper_trading` / `conf/train/phase_b_paper_trading.yaml` | continue the locked winner into paper-style replay | `runs/paper_trading/<run_id>/phase_b_paper_trading_report.json` |
| Phase 4 production report | `phase4_production_report_real` / `conf/train/phase4_production_report_real.yaml` | generate the final production-facing report bundle | `runs/reports/<run_id>/production_report.json` |

## Active Config Families

Prefer these configs unless the task is explicitly about recovery or historical replay.

- Phase 2:
  - `conf/train/matrix_18_sac_real.yaml`
  - `conf/train/extract_baseline_models.yaml`
- Phase 3:
  - `conf/train/structural_auto_iteration_real.yaml`
  - `conf/train/final_optuna_tuning_real.yaml`
  - `conf/train/final_optuna_deploy_only_real.yaml`
  - `conf/train/final_optuna_deploy_only_window_real.yaml`
- Phase 4:
  - `conf/train/phase4_lean_sanity_real.yaml`
  - `conf/train/phase4_friction_calibration_real.yaml`
  - `conf/train/phase4_four_track_lean_final_real.yaml`
  - `conf/train/phase_b_paper_trading.yaml`
  - `conf/train/phase4_production_report_real.yaml`

Historical resume / repair configs remain under `conf/train/`, but they are not the default operational path.

## Script Surface

Canonical script implementations now live under grouped paths:

- `scripts/pipeline/`
- `scripts/maintenance/`
- `scripts/experiments/`
- `scripts/legacy/`

Top-level `scripts/*.py` and `scripts/*.sh` are compatibility wrappers. They still work, but they are no longer the preferred implementation location.

For the current canonical mapping, see `scripts/README.md`.

## Surface Boundaries

Use this rule of thumb when navigating the repo:

| Surface | Meaning |
| --- | --- |
| `src/runners/` | stable public runner names resolved by `src/train.py` |
| `src/pipeline/` | reusable orchestration logic that runners call |
| `scripts/pipeline/` | operator entry scripts for running or smoke-testing the pipeline |
| `scripts/maintenance/` | audit, refresh, retention, and repair utilities |
| `scripts/experiments/` | experiment-driving scripts and focused analysis helpers |
| `experiments/phase*/` | small tracked lineage pointers and run indexes |
| `runs/**` | large run payloads, reports, and historical outputs |
| `artifacts/promoted/` | canonical promoted artifact metadata |
| `runtime/state/phase3/` | canonical active Phase 3 runtime state |

## Canonical Metadata Sidecars

The pipeline now writes lightweight semantic metadata alongside legacy payloads:

- promoted artifact metadata: `artifacts/promoted/`
- active Phase 3 runtime state: `runtime/state/phase3/`
- phase lineage indexes: `experiments/phase2/`, `experiments/phase3/`, `experiments/phase4/`

These canonical metadata layers do not replace legacy payload roots yet; they make lineage and promotion state explicit.

## CURRENT.json Semantics

- `experiments/phase2/CURRENT.json`, `experiments/phase3/CURRENT.json`, and `experiments/phase4/CURRENT.json` are tracked pointer files.
- Their timestamps can move when the tracked live-state surface is refreshed from existing canonical payload roots.
- A newer `updated_at_utc` in those files does not by itself mean Phase 2, 3, or 4 was rerun.
- For review rules and refresh commands, see `docs/LIVE_STATE_GIT_POLICY.md`.

## Reading Order

For a new engineer, read in this order:

1. `README.md`
2. `PIPELINE.md`
3. `ARTIFACTS.md`
4. `ARCHITECTURE.md`
5. `docs/LEAN_GUIDE.md` if the task involves LEAN integration

Point-in-time audits and migration/status snapshots are archived under `docs/archive/status/`.
