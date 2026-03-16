# Runs Retention Policy

This document defines how to retain, archive, and dispose of run artifacts
without deleting current evidence needed for the active Phase 2/3/4 chain.

Boundary note:

- `ARTIFACTS.md` explains artifact topology, canonical metadata surfaces, and
  the current lineage map.
- This file is the operational policy for retain/archive/delete decisions.
- `docs/OPERATOR_RUNBOOK.md` is the shorter day-to-day command flow for running
  audits and review commands.
- If the two documents both mention a path, treat `ARTIFACTS.md` as "what it is"
  and this file as "what you may do with it".

## 1. Retained In `runs/`

These runs stay in the live `runs/` tree.

- Any run referenced by:
  - `experiments/phase2|3|4/CURRENT.json`
  - `artifacts/promoted/CURRENT_POINTERS.json`
  - promoted metadata under `artifacts/promoted/*/current/`
  - `runtime/state/phase3/`
- Small set of explicitly pinned high-value analysis bundles:
  - `runs/analysis/delta_exec_phase_b_20260312-185138`
  - `runs/analysis/paper_vs_truelean_20260312-185238`
  - `runs/sensitivity/exec_tuning_grid_20260312-051335`
  - `runs/sensitivity/force_exposure_20260312-045032`
  - `runs/sensitivity/exec_limits_20260312-041403_lean`

Current lineage bundles that are explicitly protected:

- `runs/matrix/20260305-084346`
- `runs/final_optuna/20260311-040209`
- `runs/friction_calibration/20260312-021636`
- `runs/reports/20260312-025222`
- `runs/reports/20260312-033116`
- `runs/paper_trading/20260312-182330`
- `archive/legacy_runs/runs/auto_iteration/20260308-120421`

Current Phase 3 to Phase 4 promotion assets that must also be preserved:

- `best_models/best_models_report.json`
- `best_models/phase3_2_deploy_window.json`
- `best_models/PatchTST_Attn_EntmaxHard_diffusion_ql_final.pth`
- `best_models/Mamba_DeepSets_EntmaxHard_diffusion_ql_final.pth`
- `best_models/Mamba_DeepSets_EntmaxHard_sac_final.pth`
- `best_models/PatchTST_Attn_EntmaxHard_sac_final.pth`
- `runs/final_optuna/20260311-040209/finalists/`

Retention purpose:

- active promotion lineage verification
- current analysis comparison
- current architecture / contract debugging

Everything else should default toward `archive/legacy_runs/`, not toward indefinite residency in `runs/`.

## 2. Archive Runs

These runs should be moved to an archive area instead of being deleted.

- Older completed Phase 2 / Phase 3 / Phase 4 runs that are no longer the active chain
- Historical LEAN/report bundles kept only for archaeology
- Prior tuning batches whose summary artifacts may still be worth inspecting later

Recommended handling:

- move under `archive/legacy_runs/`
- compress large artifact folders after integrity verification
- keep manifests, reports, and summary payloads adjacent to archived checkpoints
- do not treat `archive/legacy_runs/runs/auto_iteration/20260308-120421` as
  disposable; it is the latest preserved structural handoff feeding the current
  Phase 3 promotion chain

## 3. Disposable Runs

These runs may be deleted after confirmation that they are not referenced by
any pointer, report, or promotion record.

- `runs/history/*`
- `runs/loop_sessions/*`
- `runs/alignment_validate/*`
- failed / interrupted / launch-only residue
- debug / smoke / probe / tmp runs whose output has already been summarized elsewhere

Safety checks before disposal:

- confirm the run is not the target of `CURRENT.json`, `CURRENT_POINTERS.json`, or promoted metadata
- confirm no report or promotion payload references the run directory
- confirm the run is not being used as a regression comparison anchor

## Operational Guidance

- Use `scripts/maintenance/audit_control_plane.py` before any cleanup pass that
  depends on `artifacts/promoted/`, `runtime/state/phase3/`,
  `experiments/phase*/CURRENT.json`, or the protected-path lists below.
- Do not delete runs directly from an active migration branch without first classifying them.
- Prefer archive over deletion when run provenance is unclear.
- Keep canonical manifests and summary reports even when large checkpoints are archived.
- Allow exact-path archive overrides to beat coarse root-level rules when a small
  archived residue still carries unique evidence. Current examples:
  `archive/legacy_runs/runs/alignment_validate/20260306-001928` stays
  `keep_for_now`,
  `archive/legacy_runs/runs/analysis/regime_diagnostic_20260312-191231`
  stays `keep_for_now` as the only retained regime-diagnostic analysis bundle,
  while
  `archive/legacy_runs/runs/history/ab_parallel_util_20260305-032052` must be
  exported before any deletion discussion.
- Use `scripts/maintenance/audit_runs_retention.py` for a non-destructive baseline/archive/disposable audit before any cleanup.
- Use `scripts/maintenance/audit_archive_runs_retention.py` for a non-destructive review of `archive/legacy_runs/` before any archive deletion discussion.
- Use `scripts/maintenance/apply_runs_retention.py --apply` when the audit is already acceptable and you want to execute the move.
- Store the current audit snapshot under `runtime/logs/maintenance/` before any cleanup pass.
- Follow `runtime/logs/maintenance/runs_retention_cleanup_checklist.md` when reviewing archive/disposable candidates.
- Treat unreferenced empty directories and launch-only residue as disposable by default; they usually indicate interrupted or failed executions.
- The audit script supports both `runs/<category>/<run>` and legacy flat `runs/<run>` layouts.
- Archive review is a separate decision from live-run review; a path being under
  `archive/legacy_runs/` does not by itself make it safe to delete.

## JSON Path Cleanup Strategy

When auditing JSON path hygiene, treat the repo as layered rather than applying
one rewrite rule everywhere.

Normalize aggressively:

- `artifacts/promoted/**`
- `runtime/state/**`
- tracked phase pointers such as `experiments/phase*/CURRENT.json`
- promoted reports and sidecars under `baseline_models/` and `best_models/`

Rules for those canonical or promoted surfaces:

- prefer repo-relative paths for in-repo references
- treat external temp paths such as `/tmp/pytest-of-root/...` as bugs
- repair or regenerate those files instead of accepting path drift

Keep generated but ignored lineage small:

- `experiments/phase*/runs/**/metadata.json` should stay lightweight
- if such a file is only pytest/temp pollution and does not preserve unique
  lineage evidence, delete that exact file rather than rewriting it

Freeze historical payloads by default:

- `runs/**`
- `analysis/**`
- `archive/**`
- old `runtime/logs/maintenance/**` snapshots

Rules for historical payloads:

- do not bulk rewrite them merely to eliminate repo-absolute paths
- only normalize them when they are being promoted into a canonical surface, or
  when an explicit export/retention task requires a controlled rewrite
- prefer policy review first, content mutation second

Recommended audit interpretation:

- `external_absolute` hits in canonical or promoted surfaces are immediate
  cleanup targets
- `repo_absolute` hits in canonical or promoted surfaces should usually be
  normalized
- `repo_absolute` hits in historical payloads are known debt, not automatic
  rewrite work
