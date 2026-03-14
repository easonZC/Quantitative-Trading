#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper. Prefer scripts/pipeline/run_real_pipeline_when_gpu_ready.sh.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ROOT_DIR/scripts/pipeline/run_real_pipeline_when_gpu_ready.sh" "$@"
