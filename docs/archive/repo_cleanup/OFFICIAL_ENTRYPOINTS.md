# Official Entrypoints

This file documents the current live entrypoints for the pipeline.
It is a guide for humans and agents. It does not change runtime behavior.

## Primary Dispatcher
- `src/train.py`
  - Role: public dispatcher that loads config, resolves the `runner`, and calls the matching implementation.
  - Status: official top-level Python entrypoint.

## Canonical Metadata / State Layers
These are not runner entrypoints, but they are now part of the operational contract.

- `artifacts/promoted/`
  - canonical promoted-artifact metadata layer
- `runtime/state/phase3/`
  - canonical live runtime-state layer for the Phase 2 -> Phase 3 bridge
- `experiments/phase2/CURRENT.json`
- `experiments/phase3/CURRENT.json`
- `experiments/phase4/CURRENT.json`
  - future-only phase indexes for active lineage tracking

## Active Runner Wrappers
These files are the named runner entrypoints used by `src/train.py`.

### Phase 2
- `src/runners/phase2_matrix.py`
  - Runner name: `matrix_18_sac`
  - Status: active.

### Phase 3
- `src/runners/phase3_auto_iteration.py`
  - Runner name: `structural_auto_iteration`
  - Status: active.
- `src/runners/phase3_final_optuna.py`
  - Runner name: `final_optuna_tuning`
  - Status: active.

### Phase 4 / Phase B
- `src/runners/phase4_lean_sanity_real.py`
  - Runner name: `phase4_lean_sanity_real`
  - Status: active.
- `src/runners/phase4_friction_calibration_real.py`
  - Runner name: `phase4_friction_calibration_real`
  - Status: active.
- `src/runners/phase4_four_track_lean_final_real.py`
  - Runner name: `phase4_four_track_lean_final_real`
  - Status: active.
- `src/runners/phase4_production_report_real.py`
  - Runner name: `phase4_production_report_real`
  - Status: active.
- `src/runners/phase4_paper.py`
  - Runner name: `phase_b_paper_trading`
  - Status: active for Phase B paper trading.

### Additional wrappers still present
- `src/runners/phase4_four_track.py`
  - Runner name: `four_track_lean_final_backtest`
  - Status: supported wrapper, not the main current real-mode path.
- `src/runners/phase4_production_report.py`
  - Runner name: `production_report`
  - Status: supported wrapper, not the main current real-mode path.

## Active Config Families

### Phase 2
- `conf/train/matrix_18_sac_real.yaml`
  - Purpose: live Phase 2 matrix sweep / baseline generation.
  - Status: current.
- `conf/train/extract_baseline_models.yaml`
  - Purpose: baseline promotion utility.
  - Status: current support config.

### Phase 3
- `conf/train/structural_auto_iteration_real.yaml`
  - Purpose: main Phase 3 structural auto-iteration.
  - Status: current.
- `conf/train/final_optuna_tuning_real.yaml`
  - Purpose: main Phase 3 final tuning / finalist selection.
  - Status: current.
- `conf/train/final_optuna_deploy_only_real.yaml`
  - Purpose: deploy-only derivative of Phase 3 tuning config.
  - Status: current special-purpose.
- `conf/train/final_optuna_deploy_only_window_real.yaml`
  - Purpose: deploy-window derivative of Phase 3 tuning config.
  - Status: current special-purpose.

### Phase 4 / Phase B
- `conf/train/phase4_lean_sanity_real.yaml`
  - Purpose: Phase 4 LEAN sanity gate.
  - Status: current.
- `conf/train/phase4_friction_calibration_real.yaml`
  - Purpose: Phase 4 friction calibration.
  - Status: current.
- `conf/train/phase4_four_track_lean_final_real.yaml`
  - Purpose: locked Phase 4 four-track final replay.
  - Status: current.
- `conf/train/phase4_production_report_real.yaml`
  - Purpose: current production report generation.
  - Status: current.
- `conf/train/phase_b_paper_trading.yaml`
  - Purpose: current paper-trading continuation from the locked final track.
  - Status: current.
- `conf/train/phase4_lean_sanity_real_calib_compare.yaml`
  - Purpose: comparison/special-purpose sanity variant.
  - Status: special-purpose.

## Recovery / Resume / Historical Configs
Use these only when the task specifically requires historical recovery.

- `conf/train/structural_auto_iteration_real_resume_diffusion_20260308_120421.yaml`
  - Status: historical recovery config.
- `conf/train/structural_auto_iteration_real_resume_diffusion_repair_20260310_20260308_120421.yaml`
  - Status: historical repair config.
- `conf/train/structural_auto_iteration_real_sb3_first.yaml`
  - Status: historical/special schedule variant.

## Practical Answer: “What is the official way to run this pipeline?”
- Use `src/train.py`.
- Start from the active configs listed above.
- Prefer the non-resume, non-repair configs unless the task is explicitly about historical recovery.
- Treat `scripts/pipeline/` as the canonical wrapper location.
- Treat top-level `scripts/*` as compatibility wrappers, not as the canonical implementation surface.
