#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper. Prefer scripts/maintenance/monitor_phase3_final_optuna.sh.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ROOT_DIR/scripts/maintenance/monitor_phase3_final_optuna.sh" "$@"
