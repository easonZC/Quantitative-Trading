# Legacy Scripts

This directory holds historical training and operator wrappers that are no
longer part of the active project contract.

Use these only for manual archaeology, historical comparison, or a very
specific recovery task.

Do not treat them as the official way to run the project.

## Historical Pipeline Launchers

- `run_real_pipeline.sh`
  - Historical end-to-end shell pipeline wrapper.
  - This is now the single retained implementation for both direct-start and
    optional GPU-wait startup (`--wait-for-gpu`).
  - Not the official entrypoint; use `src/train.py` with active configs instead.
- `run_real_pipeline_when_gpu_ready.sh`
  - Historical GPU-wait alias around `run_real_pipeline.sh`.
  - Now a thin compatibility wrapper only; the actual wait logic lives in
    `run_real_pipeline.sh`.
- `run_phase3_final_optuna.sh`
  - Historical background launcher for Phase 3 final Optuna.
  - Retained because some older operator flows and log conventions still map to it.

## Historical Monitors / Status Helpers

- `check_phase2_progress.sh`
  - Historical Phase 2 log-inspection helper.
- `check_phase3_final_optuna_status.sh`
  - Historical Phase 3 status snapshot helper.
  - Still knows how to read both `runtime/logs/active/` and legacy `logs/`
    pid/logpath files.
- `monitor_phase3_final_optuna.sh`
  - Historical polling wrapper around the Phase 3 status helper.
- `monitor_best_models_real.sh`
  - Historical best-model log watcher for manual operator use.
- `watch_phase2_health.sh`
  - Historical Phase 2 health watcher / fail-stop helper.

## Historical Recovery / Archaeology Helper

- `resume_phase3_scale_probe_tcn.py`
  - Historical Phase 3 recovery helper.
  - Keep only for targeted archaeology or resume analysis.

## Rule

If a task does not explicitly require historical behavior, recovery archaeology,
or old log-path conventions, do not start from this directory.
