#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper. Prefer scripts/pipeline/run_real_pipeline.sh.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ROOT_DIR/scripts/pipeline/run_real_pipeline.sh" "$@"
