# Repository Contract

This file defines the current semantic contract of the repository.
It is documentation only. It does not change runtime behavior.

## Search Policy
- High-priority search targets: `src/`, `conf/`, `runtime/state/`, `artifacts/promoted/`, `tests/`, top-level docs.
- Low-priority search targets: `runs/`, `logs/`, `data/backups/`, `docs/Lean/`, local env/cache/noise paths.
- Rule of thumb: search code/config first; search `runs/` only when the task is about historical artifacts, reports, or provenance.

## 1. Canonical Source
- Purpose: live code used by the project.
- Current paths:
  - `src/`
  - `tests/`
  - top-level docs such as `README.md`, `ARCHITECTURE.md`
- Search priority: high.
- Notes:
  - `src/train.py` is the public dispatcher.
  - `src/runners/` contains the named runner entrypoints.
  - `src/train_impl.py` is currently a monolith, but it is still canonical source.

## 2. Canonical Config
- Purpose: active configuration layered into the live pipeline.
- Current paths:
  - `conf/data/`
  - `conf/env/`
  - `conf/model/`
  - `conf/train/`
  - `conf/model_alignment.yaml`
  - most of `conf/exec/`
- Search priority: high.
- Notes:
  - `conf/train/` should be treated as the main run-configuration surface.
  - `conf/exec/baseline_report_phase3_active.json` is no longer canonical config; it is a legacy compatibility copy of runtime state.

## 3. Canonical Promoted Artifacts
- Purpose: promoted outputs intentionally consumed by later stages.
- Current paths:
  - `artifacts/promoted/`
  - legacy payload roots:
    - `baseline_models/`
    - `best_models/`
    - current locked Phase 4 final bundle under `runs/reports/20260312-025222/`
    - current production report under `runs/reports/20260312-033116/`
    - current paper output under `runs/paper_trading/20260312-182330/`
- Search priority:
  - high for artifact/provenance questions
  - low for code changes
- Notes:
  - `artifacts/promoted/` is the canonical promoted-artifact metadata layer.
  - Large payload trees still live in legacy locations for compatibility.

## 4. Canonical Runtime State
- Purpose: live non-config state consumed across phases.
- Current paths:
  - `runtime/state/phase3/`
  - legacy compatibility copy under `conf/exec/baseline_report_phase3_active.json`
- Search priority:
  - high when the task is about active Phase 2 -> Phase 3 state bridging
  - low for general code changes
- Notes:
  - `runtime/state/phase3/baseline_report_active.json` is the canonical live state file.
  - `runtime/state/phase3/baseline_report_active.pointer.json` is the canonical pointer surface.

## 5. Ephemeral Experiment Outputs
- Purpose: run outputs, intermediate experiment bundles, and replay products.
- Current paths:
  - `runs/matrix/`
  - `runs/auto_iteration/`
  - `runs/final_optuna/`
  - `runs/friction_calibration/`
  - `runs/reports/`
  - `runs/paper_trading/`
  - `runs/lean_sanity/`
  - `runs/cache/`
  - `runs/tmp/`
  - `runs/history/`
  - `runs/loop_sessions/`
  - future-only current-phase indexes under `experiments/phase2/`, `experiments/phase3/`, `experiments/phase4/`
- Search priority: low by default.
- Notes:
  - `runs/` is not source code.
  - Generated `.py` files inside `runs/` are outputs, not canonical implementation.
  - Only a small subset of `runs/` currently forms active lineage; see `RUNS_CATALOG.md`.

## 6. Analysis Outputs
- Purpose: derived diagnostics and human-facing analysis built from run artifacts.
- Current paths:
  - `runs/analysis/`
  - `runs/sensitivity/`
  - future-only analysis outputs under `analysis/`
- Search priority:
  - medium for historical/result questions
  - low for code changes
- Notes:
  - New small analysis outputs should prefer `analysis/`.
  - Historical analysis under `runs/analysis/` and `runs/sensitivity/` remains valid lineage.

## 7. Archive / Legacy / Historical Material
- Purpose: old, duplicated, archived-in-place, or historical content that should not drive current development decisions.
- Current paths:
  - `backups/`
  - `data/backups/`
  - old report/run directories under `runs/history/`
  - many older timestamped directories under `runs/reports/`, `runs/auto_iteration/`, `runs/final_optuna/`
  - historical resume/repair configs in `conf/train/`
- Search priority: low.
- Notes:
  - These paths are important for historical preservation, not for current implementation work.

## 8. Vendor / External Code
- Purpose: third-party engine/runtime code.
- Current paths:
  - `Lean/`
- Search priority: low unless the task is specifically about LEAN integration.
- Notes:
  - `Lean/` is the intended canonical LEAN tree.
  - `docs/Lean/` is not the preferred vendor root.

## 9. Local Workspace Noise
- Purpose: local environment, caches, editor metadata, and compiled leftovers.
- Current paths:
  - `.phase3-py311/`
  - `.pytest_cache/`
  - `.vscode/`
  - `.ipynb_checkpoints/`
  - `__pycache__/`
- Search priority: low.
- Notes:
  - Future agents should avoid treating these paths as relevant project content.

## 10. Current Active Lineage Snapshot
- Phase 2 baseline source:
  - `runs/matrix/20260305-084346/`
  - promoted into `baseline_models/`
- Phase 3 winner source:
  - `runs/auto_iteration/20260308-120421/`
  - `runs/final_optuna/20260311-040209/`
  - promoted into `best_models/`
  - canonical metadata indexed under `artifacts/promoted/phase3_winners/current/`
- Phase 4 current result chain:
  - `runs/friction_calibration/20260312-021636/`
  - `runs/reports/20260312-025222/`
  - `runs/reports/20260312-033116/`
  - `runs/paper_trading/20260312-182330/`
  - canonical metadata indexed under `artifacts/promoted/phase4_locked/current/`, `artifacts/promoted/phase4_production/current/`, and `artifacts/promoted/phase4_paper/current/`

## 11. Practical Rule For Future Cleanup
- Treat `src/`, `conf/`, `tests/`, promoted artifacts, and canonical data as protected.
- Treat `runtime/state/`, `artifacts/promoted/`, and `experiments/` as the new semantic layers to extend.
- Treat `runs/`, `logs/`, `data/backups/`, and duplicate vendor trees as documentation- or migration-managed areas, not primary implementation targets.
