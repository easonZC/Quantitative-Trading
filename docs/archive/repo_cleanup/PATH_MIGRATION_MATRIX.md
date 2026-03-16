# Path Migration Matrix

This matrix is planning only.
It describes the safest semantic target for important path families without moving anything yet.

Execution addendum:

- on `2026-03-15`, the release-config surface discussed elsewhere in this
  cleanup wave was moved to `conf/release/phase3/`
- on `2026-03-15`, the historical recovery-config surface discussed elsewhere in
  this cleanup wave was moved to `archive/conf/recovery/phase3/`
- on `2026-03-15`, the former `docs/Lean/` duplicate mirror was removed from
  the working tree

| Current Path | Current Semantic Role | Future Target Semantic Role | Proposed Future Location | Migrate Now? | Compatibility Needed? | Compatibility Mechanism | Risk | Notes |
|---|---|---|---|---|---|---|---|---|
| `baseline_models/` | Phase 2 promoted checkpoints + baseline manifest | Canonical promoted Phase 2 bundle | `artifacts/promoted/phase2_baselines/current/` | future only | yes | pointer manifest first; later optional dual-write of small metadata | medium | Keep legacy root live until all readers stop assuming `baseline_models/`. |
| `best_models/` | Phase 3 promoted winner checkpoints + winner manifest | Canonical promoted Phase 3 bundle | `artifacts/promoted/phase3_winners/current/` | future only | yes | pointer manifest first; later optional dual-write of small metadata | medium | Many configs/scripts default to `best_models/best_models_report.json`. |
| locked Phase 4 report bundles under `runs/reports/20260312-025222/` and active successors | Current promoted final result still stored inside `runs/` | Canonical promoted Phase 4 locked / production / paper lineage | `artifacts/promoted/phase4_locked/current/`, `artifacts/promoted/phase4_production/current/`, `artifacts/promoted/phase4_paper/current/` | future only | yes | manifest indirection; avoid moving bundle | medium | Do not copy or symlink large report bundles first. |
| `runs/matrix/` | Phase 2 experiment outputs | Future Phase 2 experiment root | `experiments/phase2/matrix/` | future only | no | leave old history; only redirect new runs later | medium | Historical matrix runs should remain in place. |
| `runs/auto_iteration/` | Phase 3 auto-iteration experiment outputs | Future Phase 3 experiment root | `experiments/phase3/auto_iteration/` | future only | no | leave old history; only redirect new runs later | medium | Includes active lineage `20260308-120421/`. |
| `runs/final_optuna/` | Phase 3 final tuning outputs | Future Phase 3 final tuning root | `experiments/phase3/final_optuna/` | future only | no | leave old history; only redirect new runs later | medium | Includes active lineage `20260311-040209/`. |
| `runs/reports/` | Mixed Phase 4 report bundles, lean sanity outputs, locked finals, production reports | Future Phase 4 report-run root | `experiments/phase4/reports/` | future only | yes | manifest indirection for promoted finals; leave old roots readable | medium | This path should stop being both experiment space and promoted space. |
| `runs/analysis/` | Derived diagnostics and investigation outputs | Canonical derived analysis root | `analysis/phase4/diagnostics/` | yes for new outputs only | no | future-write redirect only | low | Historical analysis directories can stay under `runs/analysis/`. |
| `runs/sensitivity/` | Sensitivity sweeps and execution studies | Canonical sensitivity-analysis root | `analysis/phase4/sensitivity/` | yes for new outputs only | no | future-write redirect only | low | Treat as analysis, not core experiment lineage. |
| `runs/cache/` | Runtime helper caches | Canonical runtime cache root | `runtime/cache/` | yes for new outputs only | no | future-write redirect only | low | Do not migrate old cache blobs. |
| `runs/logs/` | Historical project logs under `runs/` | Canonical runtime log root | `runtime/logs/historical_runs/` | later | no | leave as-is first | low | Mostly legacy/debug trail. |
| `runs/launcher_logs/` | Launcher/watcher logs | Canonical runtime log root | `runtime/logs/launchers/` | later | no | leave as-is first | low | Small files; safe to leave until wrappers are updated. |
| `runs/tmp/` | Scratch outputs and temporary configs/results | Canonical runtime scratch root | `runtime/tmp/` | yes for new outputs only | no | future-write redirect only | low | Existing temp outputs should stay in place. |
| `logs/` | Active top-level operational logs, pid files, logpath files | Canonical runtime log root | `runtime/logs/active/` | later | yes | dual-write or wrapper-level redirect only | medium | Operational scripts may assume this location. |
| `backups/` | Top-level tarballs / backup manifests | Canonical archive root | `archive/backups/` | later | no | leave as-is | low | Not part of active pipeline. |
| `data/backups/` | Archived-in-place data/scripts/docs inside canonical data namespace | Canonical archive root | `archive/legacy_data_backups/` | later | no | leave as-is | medium | Pollutes `data/`; not worth touching before archive pass. |
| `Lean/` | Likely live vendor / external engine tree | Canonical vendor root | `vendor/lean/` | later | yes | explicit canonical selection in docs first; path shim only if code depends on current root | high | Do not move in Wave 2. |
| former `docs/Lean/` | Duplicate LEAN-like tree, not preferred source of truth at audit time | Legacy/archive vendor duplicate | `archive/vendor_docs_lean/` or remove after explicit audit | executed later | no | explicit exact-path deletion after audit | medium | Removed on `2026-03-15`; keep this row only as planning history. |
| `conf/exec/baseline_report_phase3_active.json` | Mutable Phase 3 baseline-selection state stored under config | Canonical runtime state | `runtime/state/phase3/baseline_report_active.json` | yes, metadata/state only | yes | dual-write first; later config fallback/read-prefer-new | medium | Canonical active pointer now exists at `runtime/state/phase3/baseline_report_active.pointer.json`. |
