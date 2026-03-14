#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper. Prefer scripts/maintenance/codex_autopush.sh.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ROOT_DIR/scripts/maintenance/codex_autopush.sh" "$@"
