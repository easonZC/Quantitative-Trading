# Official Entrypoints

This file was written as a cleanup-era snapshot of the live entrypoints for the
pipeline.
It is a guide for humans and agents. It does not change runtime behavior.

Execution note:

- current operational docs should be taken from `README.md`, `PIPELINE.md`,
  `docs/CURRENT_CONTRACT.md`, and `docs/REPO_GLOSSARY.md`
- the path families below have since been updated where relevant to reflect the
  current active contract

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
  - Active baseline state input: `runtime/state/phase3/baseline_report_active.pointer.json`
- `conf/train/final_optuna_tuning_real.yaml`
  - Purpose: main Phase 3 final tuning / finalist selection.
  - Status: current.

### Phase 4 / Phase B
- `conf/train/phase4_lean_sanity_real.yaml`
  - Purpose: Phase 4 LEAN sanity gate.
  - Status: current.
  - Winner input: `artifacts/promoted/phase3_winners/current/pointer_manifest.json`
- `conf/train/phase4_friction_calibration_real.yaml`
  - Purpose: Phase 4 friction calibration.
  - Status: current.
  - Winner input: `artifacts/promoted/phase3_winners/current/pointer_manifest.json`
- `conf/train/phase4_four_track_lean_final_real.yaml`
  - Purpose: locked Phase 4 four-track final replay.
  - Status: current.
  - Winner input: `artifacts/promoted/phase3_winners/current/pointer_manifest.json`
- `conf/train/phase4_production_report_real.yaml`
  - Purpose: current production report generation.
  - Status: current.
- `conf/train/phase_b_paper_trading.yaml`
  - Purpose: current paper-trading continuation from the locked final track.
  - Status: current.

## Special-Purpose / Release Configs
- `conf/release/phase3/final_optuna_deploy_only_real.yaml`
  - Purpose: deploy-only derivative of Phase 3 tuning config.
  - Status: current special-purpose.
- `conf/release/phase3/final_optuna_deploy_only_window_real.yaml`
  - Purpose: deploy-window derivative of Phase 3 tuning config.
  - Status: current special-purpose.
- `conf/experimental/phase4/phase4_lean_sanity_real_calib_compare.yaml`
  - Purpose: comparison/special-purpose sanity variant.
  - Status: special-purpose.
  - Input bundle: `artifacts/experimental/phase4/lean_sanity_real_calib_compare/best_models_report_topk8.json`

Legacy wrapper note:

- the old `conf/train/*` paths for these special-purpose configs still exist as thin include wrappers for compatibility during the transition period

## Recovery / Resume / Historical Configs
Use these only when the task specifically requires historical recovery.

- `archive/conf/recovery/phase3/structural_auto_iteration_real_resume_diffusion_20260308_120421.yaml`
  - Status: historical recovery config.
- `archive/conf/recovery/phase3/structural_auto_iteration_real_resume_diffusion_repair_20260310_20260308_120421.yaml`
  - Status: historical repair config.
- `archive/conf/recovery/phase3/structural_auto_iteration_real_sb3_first.yaml`
  - Status: historical/special schedule variant.

Legacy wrapper note:

- the old `conf/train/*` paths for these recovery configs still exist as thin include wrappers for compatibility during the transition period

## Practical Answer: “What is the official way to run this pipeline?”
- Use `src/train.py`.
- Start from the active configs listed above.
- Prefer the non-resume, non-repair configs unless the task is explicitly about historical recovery.
- Treat `scripts/pipeline/` as the canonical smoke-wrapper location.
- Treat `scripts/maintenance/` as operational tooling, not as training/pipeline entrypoints.
- Treat `scripts/legacy/` as historical/manual wrappers only.
- Treat top-level `scripts/*` as documentation-only surface, not as the canonical implementation surface.

## Naming Guardrail

- `phase2` means the matrix / baseline-selection stage.
- `phase3` means structural auto-iteration and final Optuna.
- `phase23` is retained only for narrow compatibility surfaces such as legacy import aliases and the historical smoke harness name `scripts/pipeline/smoke_phase23_run.py`.
- Do not introduce new `phase23` names for fresh configs, modules, or wrappers.
