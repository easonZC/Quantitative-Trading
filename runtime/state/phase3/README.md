# Phase 3 Runtime State Canonical Layer

This directory is the canonical live runtime-state layer for the Phase 3 active baseline bridge.

Current status:
- Canonical live state file:
  - `runtime/state/phase3/baseline_report_active.json`
- Canonical pointer manifest:
  - `runtime/state/phase3/baseline_report_active.pointer.json`
- Canonical index:
  - `runtime/state/phase3/CURRENT_POINTERS.json`

Compatibility:
- Readers should prefer the canonical pointer/state here and fall back to:
  - `conf/exec/baseline_report_phase3_active.json`
- Writers now write the canonical state here and keep the legacy `conf/exec/` copy in sync for compatibility.

Important:
- `conf/exec/baseline_report_phase3_active.json` is now legacy compatibility state, not the canonical source of truth.
