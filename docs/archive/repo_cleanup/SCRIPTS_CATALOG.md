# Scripts Catalog

This file classifies `scripts/` so future agents do not confuse compatibility wrappers with the canonical script implementations.

## Layout Rule
- Canonical script implementations now live under:
  - `scripts/pipeline/`
  - `scripts/maintenance/`
  - `scripts/experiments/`
  - `scripts/legacy/`
- Top-level `scripts/*.py` and `scripts/*.sh` remain as compatibility wrappers/stubs.
- Prefer the grouped subdirectories for new references and future maintenance.

## 1. Official Pipeline Scripts
Use these when you want shell-level helpers around the active pipeline.

- `scripts/pipeline/run_real_pipeline.sh`
  - high-level real pipeline wrapper
- `scripts/pipeline/run_real_pipeline_when_gpu_ready.sh`
  - GPU-waiting wrapper for the real pipeline
- `scripts/pipeline/run_phase3_final_optuna.sh`
  - Phase 3 final-optuna wrapper

Compatibility wrappers still exist at:
- `scripts/run_real_pipeline.sh`
- `scripts/run_real_pipeline_when_gpu_ready.sh`
- `scripts/run_phase3_final_optuna.sh`

## 2. Maintenance / Monitoring
Useful for observing or checking active jobs, but not the source of truth for pipeline semantics.

- `scripts/maintenance/check_phase2_progress.sh`
- `scripts/maintenance/check_phase3_final_optuna_status.sh`
- `scripts/maintenance/monitor_phase3_final_optuna.sh`
- `scripts/maintenance/monitor_best_models_real.sh`
- `scripts/maintenance/watch_phase2_health.sh`
- `scripts/maintenance/monitor_resources.py`
- `scripts/maintenance/codex_autopush.sh`
- `scripts/maintenance/convert_intraday_raw_to_qc_daily.py`

## 3. Sensitivity / Experiment Scripts
These are useful for research, diagnostics, or calibration studies.
Treat them as experiment tooling, not as the primary pipeline contract.

- `scripts/experiments/exec_sensitivity_true_lean.py`
- `scripts/experiments/execution_tuning_grid.py`
- `scripts/experiments/execution_tuning_true_lean_full.py`
- `scripts/experiments/execution_tuning_true_lean_resume.py`
- `scripts/experiments/force_exposure_experiment.py`
- `scripts/experiments/validate_alignment_patchtst_diffusion.py`
- `scripts/experiments/benchmark_phase3_diffusion_efficiency.py`
- `scripts/experiments/benchmark_phase3_diffusion_parallel.py`
- `scripts/experiments/benchmark_phase3_sb3_efficiency.py`
- `scripts/experiments/benchmark_phase3_sb3_parallel.py`

## 4. One-Off / Historical / Risky To Use Directly
These appear tied to historical runs, specific recovery work, or hard-coded paths.
Use only if the task is explicitly about that historical context.

- `scripts/legacy/resume_phase3_scale_probe_tcn.py`
  - contains hard-coded run/log paths tied to historical Phase 3 recovery work

## Practical Rule
- Official way to run the pipeline: start from `src/train.py` + `conf/train/*.yaml`.
- Use grouped script implementations for maintenance.
- Use top-level `scripts/*` only when an old command path must keep working.
