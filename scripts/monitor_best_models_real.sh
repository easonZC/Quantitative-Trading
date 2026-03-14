#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper. Prefer scripts/maintenance/monitor_best_models_real.sh.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ROOT_DIR/scripts/maintenance/monitor_best_models_real.sh" "$@"
