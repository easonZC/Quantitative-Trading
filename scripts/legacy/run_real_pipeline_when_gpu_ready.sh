#!/usr/bin/env bash
set -euo pipefail

# Historical script retained for reference and occasional manual reruns.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

usage() {
  cat <<'EOF'
usage: run_real_pipeline_when_gpu_ready.sh [interval_sec]

Historical thin alias for:
  scripts/legacy/run_real_pipeline.sh --wait-for-gpu --gpu-check-interval <interval_sec>
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -gt 1 ]]; then
  usage >&2
  exit 2
fi

INTERVAL="${1:-30}"
if [[ ! "$INTERVAL" =~ ^[0-9]+$ ]] || [[ "$INTERVAL" -lt 1 ]]; then
  echo "interval must be a positive integer: $INTERVAL" >&2
  exit 2
fi

exec bash "$ROOT_DIR/scripts/legacy/run_real_pipeline.sh" \
  --wait-for-gpu \
  --gpu-check-interval "$INTERVAL"
