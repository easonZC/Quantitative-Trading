#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper. Prefer scripts/maintenance/watch_phase2_health.sh.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ROOT_DIR/scripts/maintenance/watch_phase2_health.sh" "$@"
