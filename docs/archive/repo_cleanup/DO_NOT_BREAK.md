# Do Not Break

This is the safety checklist for future cleanup and refactor waves.

## Active Python Entrypoints
Do not casually rename or break:
- `src/train.py`
- `src/runners/phase2_matrix.py`
- `src/runners/phase3_auto_iteration.py`
- `src/runners/phase3_final_optuna.py`
- `src/runners/phase4_lean_sanity_real.py`
- `src/runners/phase4_friction_calibration_real.py`
- `src/runners/phase4_four_track_lean_final_real.py`
- `src/runners/phase4_production_report_real.py`
- `src/runners/phase4_paper.py`

## Active Config Families
Do not casually change semantics or includes for:
- `conf/train/matrix_18_sac_real.yaml`
- `conf/train/extract_baseline_models.yaml`
- `conf/train/structural_auto_iteration_real.yaml`
- `conf/train/final_optuna_tuning_real.yaml`
- `conf/train/final_optuna_deploy_only_real.yaml`
- `conf/train/final_optuna_deploy_only_window_real.yaml`
- `conf/train/phase4_lean_sanity_real.yaml`
- `conf/train/phase4_friction_calibration_real.yaml`
- `conf/train/phase4_four_track_lean_final_real.yaml`
- `conf/train/phase4_production_report_real.yaml`
- `conf/train/phase_b_paper_trading.yaml`

## Promoted Artifacts
Do not modify payloads or filenames casually:
- `artifacts/promoted/`
- `artifacts/promoted/CURRENT_PROMOTED.json`
- `artifacts/promoted/*/current/metadata.json`
- `artifacts/promoted/*/current/pointer_manifest.json`
- `baseline_models/`
- `baseline_models/baseline_report.json`
- `best_models/`
- `best_models/best_models_report.json`
- `best_models/phase3_2_deploy_window.json`

## Runtime State
Do not casually repurpose or remove:
- `runtime/state/phase3/baseline_report_active.json`
- `runtime/state/phase3/baseline_report_active.pointer.json`
- `runtime/state/phase3/CURRENT_POINTERS.json`
- `conf/exec/baseline_report_phase3_active.json`

## Current Phase 4 Result Chain
Treat as protected current outputs:
- `runs/friction_calibration/20260312-021636/`
- `runs/reports/20260312-025222/`
- `runs/reports/20260312-033116/`
- `runs/paper_trading/20260312-182330/`

## Current Report / Ledger Schema Assumptions
Do not casually rename or repurpose these artifact names:
- `run_manifest.json`
- `matrix_report.json`
- `final_optuna_report.json`
- `track_report.json`
- `production_report.json`
- `phase_b_paper_trading_report.json`
- `local_ledger.csv`
- `lean_ledger.csv`
- `weights_bridge.csv`
- `tracking_metrics.json`
- `tracking_error.csv`

## Canonical Data Inputs
Do not casually move or replace without explicit compatibility planning:
- `data/base/ohlcv/adj/`
- `data/base/ohlcv/raw/`
- `data/base/sp100_constituents_history.parquet`
- `data/base/sp100_superset_cleaned.csv`
- `data/intraday/adj/`
- `data/intraday/raw/`
- `data/features/macro/merged_macro_features.parquet`
- `data/benchmark/benchmark_oex.parquet`
- `data/benchmark/OEF.csv`
- `data/lean/Data/`

## Current Path Assumptions Requiring Future Shim / Care
- `runtime/state/phase3/baseline_report_active.json` is now canonical live runtime state
- `conf/exec/baseline_report_phase3_active.json` remains a legacy compatibility copy and is still consumed operationally
- `artifacts/promoted/` is now canonical metadata even though payload trees remain in legacy roots
- report/manifests still embed absolute paths under both `/workspace/Quantitative-Trading/` and `/root/autodl-tmp/Quantitative-Trading/`
- the current locked final report points into `runs/` rather than a dedicated promoted-artifact root

## Practical Rule For Future Waves
- Do not mix path migration and source refactor in the same change set.
- Do not change report payloads while doing structural cleanup.
- Do not archive or move active-lineage runs without a compatibility pointer/shim plan.
