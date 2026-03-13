# Runs Catalog

This file is a compact catalog of the most important current `runs/` areas.
A machine-readable companion file is available at `repo_catalog/runs_catalog.json`.

## Active Lineage

| Path | Phase | Purpose | Status | Why It Matters |
|---|---|---|---|---|
| `runs/matrix/20260305-084346/` | Phase 2 | Baseline source matrix run | active lineage | Referenced by `baseline_models/baseline_report.json` |
| `runs/auto_iteration/20260308-120421/` | Phase 3 | Structural auto-iteration source | active lineage | Referenced by `runs/final_optuna/20260311-040209/final_optuna_report.json` |
| `runs/final_optuna/20260311-040209/` | Phase 3 | Final tuning / finalist source | active lineage | Referenced by `best_models/best_models_report.json` |
| `runs/friction_calibration/20260312-021636/` | Phase 4 | Current friction calibration | active lineage | Referenced by locked final and current paper run |
| `runs/reports/20260312-025222/` | Phase 4 | Locked four-track final result | active lineage | Contains `FINAL_LOCK.json` and current final track report |
| `runs/reports/20260312-033116/` | Phase 4 | Current production report | active lineage | Latest production report bundle tied to locked final |
| `runs/paper_trading/20260312-182330/` | Phase B | Current paper continuation | active lineage | Current paper result tied to locked final + friction report |

## Important Analysis

| Path | Phase | Purpose | Status | Why It Matters |
|---|---|---|---|---|
| `runs/analysis/delta_exec_phase_b_20260312-185138/` | Phase 4 analysis | Delta-exec diagnostics | important analysis | Explains whether execution deltas are actually active |
| `runs/analysis/paper_vs_truelean_20260312-185238/` | Phase 4 analysis | Paper vs true LEAN comparison | important analysis | Documents paper/local/true LEAN gap |
| `runs/analysis/regime_diagnostic_20260312-191231/` | Phase 4 analysis | Regime/risk-timing diagnostic | important analysis | Documents current diffusion baseline cash/regime behavior |
| `runs/sensitivity/exec_tuning_grid_20260312-051335/` | Phase 4 sensitivity | Execution parameter sweep | important analysis | Contains the current execution tuning summary tables/heatmaps |
| `runs/sensitivity/force_exposure_20260312-045032/` | Phase 4 sensitivity | Exposure forcing comparison | important analysis | Preserves exposure-effect summary |
| `runs/sensitivity/exec_limits_20260312-041403_lean/` | Phase 4 sensitivity | True LEAN exec-limit comparison | important analysis | Preserves baseline vs permissive true LEAN summary |

## Relevant But Not Primary

| Path | Phase | Purpose | Status | Why It Matters |
|---|---|---|---|---|
| `runs/lean_sanity/20260303-110500/` | Phase 4 | Early/dry-run sanity bundle | legacy | Not in the current locked final lineage |
| `runs/history/` | mixed | Historical snapshots/logical leftovers | legacy | Useful only for older investigations |
| `runs/cache/` | mixed | Prepared env cache | ephemeral | Runtime helper, not report lineage |
| `runs/tmp/` | mixed | Scratch outputs | legacy | Not part of the active artifact chain |
| `runs/logs/` | Phase 3 historical | Older structural/probe logs | legacy | Mostly older debug trail, not active lineage |

## Naming Note
- Current `runs/` naming is mostly timestamp-only.
- For current lineage questions, do not infer meaning from timestamps alone.
- Follow the manifest/report pointers listed in `PROMOTED_ARTIFACTS.md`.
