#!/usr/bin/env bash
set -euo pipefail

# Historical script retained for reference and occasional manual reruns.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

usage() {
  cat <<'EOF'
usage: run_real_pipeline.sh [--wait-for-gpu] [--gpu-check-interval SEC]

Historical end-to-end launcher retained for manual archaeology only.

Options:
  --wait-for-gpu              Wait until CUDA looks usable before starting.
  --gpu-check-interval SEC   Poll interval used with --wait-for-gpu. Default: 30.
  -h, --help                 Show this help text.
EOF
}

WAIT_FOR_GPU=0
GPU_CHECK_INTERVAL=30

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wait-for-gpu)
      WAIT_FOR_GPU=1
      shift
      ;;
    --gpu-check-interval)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --gpu-check-interval" >&2
        usage >&2
        exit 2
      fi
      GPU_CHECK_INTERVAL="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! "$GPU_CHECK_INTERVAL" =~ ^[0-9]+$ ]] || [[ "$GPU_CHECK_INTERVAL" -lt 1 ]]; then
  echo "gpu check interval must be a positive integer: $GPU_CHECK_INTERVAL" >&2
  exit 2
fi

STAMP="$(date -u +%Y%m%d-%H%M%S)"
if [[ "$WAIT_FOR_GPU" == "1" ]]; then
  LOG_DIR="$ROOT_DIR/runs/history/${STAMP}-gpu-wait-pipeline"
else
  LOG_DIR="$ROOT_DIR/runs/history/${STAMP}-real-pipeline"
fi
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

check_gpu_ready() {
  python - <<'PY'
import ctypes
import json
import torch

status = {
    "torch": torch.__version__,
    "cuda_available": bool(torch.cuda.is_available()),
    "device_count": int(torch.cuda.device_count()),
    "cuda_version": str(torch.version.cuda),
}

try:
    cuda = ctypes.CDLL("libcuda.so.1")
    cu_init = cuda.cuInit
    cu_init.argtypes = [ctypes.c_uint]
    cu_init.restype = ctypes.c_int
    status["cuInit_rc"] = int(cu_init(0))
except Exception as exc:
    status["cuInit_rc"] = f"error:{exc}"

if status["cuda_available"] and status["device_count"] > 0:
    names = []
    for idx in range(status["device_count"]):
        try:
            names.append(torch.cuda.get_device_name(idx))
        except Exception as exc:
            names.append(f"<error:{exc}>")
    status["device_names"] = names
    print("GPU_READY", json.dumps(status, ensure_ascii=True))
    raise SystemExit(0)

print("GPU_WAIT", json.dumps(status, ensure_ascii=True))
raise SystemExit(1)
PY
}

run_step() {
  local name="$1"
  local config_path="$2"
  local log_path="$LOG_DIR/${name}.log"
  echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] START ${name} config=${config_path}" | tee -a "$LOG_DIR/pipeline.log"
  python -u -m src.train --config "$config_path" 2>&1 | tee "$log_path"
  echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] DONE  ${name}" | tee -a "$LOG_DIR/pipeline.log"
}

run_pipeline() {
  run_step phase2_matrix_real conf/train/matrix_18_sac_real.yaml
  run_step phase2_extract_baseline conf/train/extract_baseline_models.yaml
  run_step phase3_structural_real conf/train/structural_auto_iteration_real.yaml
  run_step phase3_final_optuna_real conf/train/final_optuna_tuning_real.yaml
  run_step phase4_lean_sanity_real conf/train/phase4_lean_sanity_real.yaml
  run_step phase4_friction_calibration_real conf/train/phase4_friction_calibration_real.yaml
  run_step phase4_four_track_lean_final_real conf/train/phase4_four_track_lean_final_real.yaml
  run_step phase4_production_report_real conf/train/phase4_production_report_real.yaml
}

if [[ "$WAIT_FOR_GPU" == "1" ]]; then
  while true; do
    now="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
    if out="$(check_gpu_ready 2>&1)"; then
      echo "[$now] $out" | tee -a "$LOG_DIR/wait_gpu.log"
      echo "[$now] START_REAL_PIPELINE" | tee -a "$LOG_DIR/wait_gpu.log"
      run_pipeline 2>&1 | tee "$LOG_DIR/pipeline_stdout.log"
      echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] PIPELINE_EXIT_OK" | tee -a "$LOG_DIR/wait_gpu.log"
      break
    fi
    echo "[$now] $out" | tee -a "$LOG_DIR/wait_gpu.log"
    sleep "$GPU_CHECK_INTERVAL"
  done
else
  run_pipeline
fi

echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] PIPELINE_DONE" | tee -a "$LOG_DIR/pipeline.log"
