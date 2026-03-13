#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

INTERVAL="${1:-30}"
STAMP="$(date -u +%Y%m%d-%H%M%S)"
LOG_DIR="$ROOT_DIR/runs/history/${STAMP}-gpu-wait-pipeline"
mkdir -p "$LOG_DIR"

export PYTHONPATH="$ROOT_DIR/.depslite:$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PATH="/tmp/dotnet:$PATH"

check_gpu_ready() {
  python - <<'PY'
import json
import ctypes
import torch

status = {
    'torch': torch.__version__,
    'cuda_available': bool(torch.cuda.is_available()),
    'device_count': int(torch.cuda.device_count()),
    'cuda_version': str(torch.version.cuda),
}

# Optional low-level check to avoid false-positive runtime states.
try:
    cuda = ctypes.CDLL('libcuda.so.1')
    cu_init = cuda.cuInit
    cu_init.argtypes = [ctypes.c_uint]
    cu_init.restype = ctypes.c_int
    status['cuInit_rc'] = int(cu_init(0))
except Exception as exc:
    status['cuInit_rc'] = f'error:{exc}'

if status['cuda_available'] and status['device_count'] > 0:
    names = []
    for i in range(status['device_count']):
        try:
            names.append(torch.cuda.get_device_name(i))
        except Exception as exc:
            names.append(f'<error:{exc}>')
    status['device_names'] = names
    print('GPU_READY', json.dumps(status, ensure_ascii=True))
    raise SystemExit(0)

print('GPU_WAIT', json.dumps(status, ensure_ascii=True))
raise SystemExit(1)
PY
}

while true; do
  now="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
  if out="$(check_gpu_ready 2>&1)"; then
    echo "[$now] $out" | tee -a "$LOG_DIR/wait_gpu.log"
    echo "[$now] START_REAL_PIPELINE" | tee -a "$LOG_DIR/wait_gpu.log"
    bash "$ROOT_DIR/scripts/pipeline/run_real_pipeline.sh" 2>&1 | tee "$LOG_DIR/pipeline_stdout.log"
    echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] PIPELINE_EXIT_OK" | tee -a "$LOG_DIR/wait_gpu.log"
    exit 0
  fi
  echo "[$now] $out" | tee -a "$LOG_DIR/wait_gpu.log"
  sleep "$INTERVAL"
done
