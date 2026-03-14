# Scripts

Canonical grouped script implementations live under:

- `scripts/pipeline/`
- `scripts/maintenance/`
- `scripts/experiments/`
- `scripts/legacy/`

Use those grouped paths in new automation, docs, and operator runbooks.

Top-level `scripts/*.py` and `scripts/*.sh` compatibility wrappers are kept only to preserve historical commands. They are not the preferred entrypoints.

## Compatibility Wrapper Mapping

Pipeline wrappers:

- `scripts/run_real_pipeline.sh` -> `scripts/pipeline/run_real_pipeline.sh`
- `scripts/run_real_pipeline_when_gpu_ready.sh` -> `scripts/pipeline/run_real_pipeline_when_gpu_ready.sh`
- `scripts/run_phase3_final_optuna.sh` -> `scripts/pipeline/run_phase3_final_optuna.sh`
- `scripts/smoke_phase2_matrix_run.py` -> `scripts/pipeline/smoke_phase2_matrix_run.py`
- `scripts/smoke_phase23_run.py` -> `scripts/pipeline/smoke_phase23_run.py`

Maintenance wrappers:

- `scripts/check_phase2_progress.sh` -> `scripts/maintenance/check_phase2_progress.sh`
- `scripts/check_phase3_final_optuna_status.sh` -> `scripts/maintenance/check_phase3_final_optuna_status.sh`
- `scripts/monitor_phase3_final_optuna.sh` -> `scripts/maintenance/monitor_phase3_final_optuna.sh`
- `scripts/monitor_best_models_real.sh` -> `scripts/maintenance/monitor_best_models_real.sh`
- `scripts/watch_phase2_health.sh` -> `scripts/maintenance/watch_phase2_health.sh`
- `scripts/monitor_resources.py` -> `scripts/maintenance/monitor_resources.py`
- `scripts/codex_autopush.sh` -> `scripts/maintenance/codex_autopush.sh`
- `scripts/convert_intraday_raw_to_qc_daily.py` -> `scripts/maintenance/convert_intraday_raw_to_qc_daily.py`
- `scripts/audit_runs_retention.py` -> `scripts/maintenance/audit_runs_retention.py`

Experiment wrappers:

- `scripts/exec_sensitivity_true_lean.py` -> `scripts/experiments/exec_sensitivity_true_lean.py`
- `scripts/execution_tuning_grid.py` -> `scripts/experiments/execution_tuning_grid.py`
- `scripts/execution_tuning_true_lean_full.py` -> `scripts/experiments/execution_tuning_true_lean_full.py`
- `scripts/execution_tuning_true_lean_resume.py` -> `scripts/experiments/execution_tuning_true_lean_resume.py`
- `scripts/force_exposure_experiment.py` -> `scripts/experiments/force_exposure_experiment.py`
- `scripts/validate_alignment_patchtst_diffusion.py` -> `scripts/experiments/validate_alignment_patchtst_diffusion.py`
- `scripts/benchmark_phase3_diffusion_efficiency.py` -> `scripts/experiments/benchmark_phase3_diffusion_efficiency.py`
- `scripts/benchmark_phase3_diffusion_parallel.py` -> `scripts/experiments/benchmark_phase3_diffusion_parallel.py`
- `scripts/benchmark_phase3_sb3_efficiency.py` -> `scripts/experiments/benchmark_phase3_sb3_efficiency.py`
- `scripts/benchmark_phase3_sb3_parallel.py` -> `scripts/experiments/benchmark_phase3_sb3_parallel.py`

Legacy wrappers:

- `scripts/resume_phase3_scale_probe_tcn.py` -> `scripts/legacy/resume_phase3_scale_probe_tcn.py`
