#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper. Prefer scripts/maintenance/check_phase3_final_optuna_status.sh.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ROOT_DIR/scripts/maintenance/check_phase3_final_optuna_status.sh" "$@"
