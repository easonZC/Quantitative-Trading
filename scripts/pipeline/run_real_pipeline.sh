#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

STAMP="$(date -u +%Y%m%d-%H%M%S)"
LOG_DIR="$ROOT_DIR/runs/history/${STAMP}-real-pipeline"
mkdir -p "$LOG_DIR"

export PYTHONPATH="$ROOT_DIR/.depslite:$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PATH="/tmp/dotnet:$PATH"

# Cap CPU thread fan-out by default to avoid subproc oversubscription in Phase 3/4.
: "${OMP_NUM_THREADS:=1}"
: "${MKL_NUM_THREADS:=1}"
: "${OPENBLAS_NUM_THREADS:=1}"
: "${NUMEXPR_NUM_THREADS:=1}"
: "${QTR_SUBPROC_THREAD_CAP:=1}"
export OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS QTR_SUBPROC_THREAD_CAP

run_step() {
  local name="$1"
  local config_path="$2"
  local log_path="$LOG_DIR/${name}.log"
  echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] START ${name} config=${config_path}" | tee -a "$LOG_DIR/pipeline.log"
  python -u -m src.train --config "$config_path" 2>&1 | tee "$log_path"
  echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] DONE  ${name}" | tee -a "$LOG_DIR/pipeline.log"
}

run_step phase2_matrix_real conf/train/matrix_18_sac_real.yaml
run_step phase2_extract_baseline conf/train/extract_baseline_models.yaml
run_step phase3_structural_real conf/train/structural_auto_iteration_real.yaml
run_step phase3_final_optuna_real conf/train/final_optuna_tuning_real.yaml
run_step phase4_lean_sanity_real conf/train/phase4_lean_sanity_real.yaml
run_step phase4_friction_calibration_real conf/train/phase4_friction_calibration_real.yaml
run_step phase4_four_track_lean_final_real conf/train/phase4_four_track_lean_final_real.yaml
run_step phase4_production_report_real conf/train/phase4_production_report_real.yaml

echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] PIPELINE_DONE" | tee -a "$LOG_DIR/pipeline.log"
