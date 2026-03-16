# Promoted Artifacts Canonical Layer

This directory is the canonical metadata layer for promoted artifacts.

Current status:
- Readers should prefer `artifacts/promoted/.../current/pointer_manifest.json` and fall back to legacy payload roots if the canonical pointer is missing.
- Writers now sync canonical metadata here for:
  - Phase 2 baselines
  - Phase 3 winners
  - Phase 4 locked final
  - Phase 4 production report
  - Phase 4 paper report
- Large payload trees remain in their legacy locations for compatibility:
  - `baseline_models/`
  - `best_models/`
  - `runs/reports/...`
  - `runs/paper_trading/...`

Important:
- `metadata.json` is the canonical promoted-artifact metadata record.
- `pointer_manifest.json` is the read-side compatibility/pointer surface.
- `CURRENT_PROMOTED.json` is the canonical index of the currently promoted artifacts.
- No historical payload trees are migrated or duplicated here.
