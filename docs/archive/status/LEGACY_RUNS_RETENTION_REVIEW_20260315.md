# Legacy Runs Retention Review

Date: `2026-03-15`

## Scope

This review covers the current state of `archive/legacy_runs/` after the live
`runs/` cleanup wave.

This is a review and prioritization document only:

- no run deletion executed
- no archive move executed
- no training reruns
- no artifact regeneration

## Bottom Line

It is reasonable to review legacy archived runs for future deletion, but the
current active Phase 2 / 3 / 4 chain should not be touched.

The following are explicitly protected:

- `runs/matrix/20260305-084346/`
- `runs/final_optuna/20260311-040209/`
- `runs/friction_calibration/20260312-021636/`
- `runs/reports/20260312-025222/`
- `runs/reports/20260312-033116/`
- `runs/paper_trading/20260312-182330/`
- `archive/legacy_runs/runs/auto_iteration/20260308-120421/`
- `best_models/best_models_report.json`
- `best_models/phase3_2_deploy_window.json`
- `best_models/PatchTST_Attn_EntmaxHard_diffusion_ql_final.pth`
- `best_models/Mamba_DeepSets_EntmaxHard_diffusion_ql_final.pth`
- `best_models/Mamba_DeepSets_EntmaxHard_sac_final.pth`
- `best_models/PatchTST_Attn_EntmaxHard_sac_final.pth`
- `runs/final_optuna/20260311-040209/finalists/`

The protected model assets above are the current Phase 3 winners promoted into
the Phase 4 chain. Their weights, promotion report, and deploy-window metadata
should be treated as non-disposable.

## Automated Audit Snapshot

The repo now has a dedicated non-destructive archive audit entrypoint:

- `scripts/maintenance/audit_archive_runs_retention.py`

Current saved snapshot:

- `runtime/logs/maintenance/archive_runs_retention_audit_20260315.json`
- `runtime/logs/maintenance/archive_runs_review_first_candidates_20260315.md`
- `runtime/logs/maintenance/archive_runs_quick_delete_draft_20260315.md`
- `runtime/logs/maintenance/archive_runs_quick_delete_batches_20260315.md`
- `runtime/logs/maintenance/archive_runs_batch_01_loop_sessions_execution_draft_20260315.md`

Current automated classification result:

- `160` archived run directories total
- `1` `protected`
- `77` `keep_for_now`
- `6` `review_after_export`
- `76` `review_first`

Current `review_first` split from the generated markdown candidate list:

- `75` quick-review candidates
- `1` manual-review candidate

Current draft-only delete batch built from the `quick_review` subset:

- `75` paths included
- roots limited to `history` and `loop_sessions`
- `archive/legacy_runs/runs/alignment_validate/20260306-001928` explicitly excluded

Current batch split for safer future review:

- `4` draft batches total
- first batch: `batch_01_loop_sessions` with `4` paths and `45` files
- remaining batches: `batch_02_history_01`, `batch_03_history_02`, `batch_04_history_03`

Current first-batch execution draft:

- `batch_01_loop_sessions`
- exact-path delete draft only
- no wildcard paths
- manual-review path still excluded

## Post-Review Update

After the approved `loop_sessions` cleanup and a deeper review of the remaining
archive candidates, the current state is:

- `runtime/logs/maintenance/archive_runs_retention_audit_post_review_20260315.json`
- `runtime/logs/maintenance/archive_runs_review_first_candidates_post_review_20260315.md`
- `runtime/logs/maintenance/archive_runs_quick_delete_draft_post_review_20260315.md`
- `runtime/logs/maintenance/archive_runs_quick_delete_batches_post_review_20260315.md`

Current post-review classification result:

- `156` archived run directories total
- `1` `protected`
- `78` `keep_for_now`
- `7` `review_after_export`
- `70` `review_first`

Current post-review `review_first` split:

- `70` quick-review candidates
- `0` manual-review candidates

Review decisions captured in the retention logic:

- `archive/legacy_runs/runs/alignment_validate/20260306-001928` moved to
  `keep_for_now` because it is a tiny but unique alignment evidence report
- `archive/legacy_runs/runs/history/ab_parallel_util_20260305-032052` moved to
  `review_after_export` because it contains structured utilization summaries and
  sample CSV data, not just launch residue

Current draft-only delete batch plan after these decisions:

- `3` history-only batches remain
- `batch_01_history_01` with `25` paths and `100` files
- `batch_02_history_02` with `25` paths and `91` files
- `batch_03_history_03` with `20` paths and `138` files

## Current Archive Size Snapshot

Largest archived categories at review time:

- `archive/legacy_runs/runs/final_optuna`: about `20G`
- `archive/legacy_runs/runs/auto_iteration`: about `7.5G`
- `archive/legacy_runs/runs/tmp`: about `390M`
- `archive/legacy_runs/runs/matrix`: about `221M`
- `archive/legacy_runs/runs/sensitivity`: about `126M`
- `archive/legacy_runs/runs/reports`: about `113M`
- `archive/legacy_runs/runs/history`: about `42M`
- `archive/legacy_runs/runs/loop_sessions`: about `39M`

Small categories exist too, but they are not where disk pressure currently
concentrates.

## Review Outcome By Category

### 1. Safe First Review Candidates

If disk pressure appears later, review these first:

- `archive/legacy_runs/runs/alignment_validate/`
- `archive/legacy_runs/runs/history/`
- `archive/legacy_runs/runs/loop_sessions/`

Reason:

- these are mostly launch residue, operator history, or loop-session artifacts
- they are not the active promotion chain
- they are much smaller than the lineage-critical checkpoint categories

### 2. Review After Exporting Representative Evidence

These are not first-line deletion targets, but they are more negotiable than
the core lineage bundles:

- `archive/legacy_runs/runs/diag_tcn_cuda/`
- `archive/legacy_runs/runs/diag_tcn_patchtst/`
- `archive/legacy_runs/runs/tmp/`

Reason:

- they are diagnostic or benchmark residue
- they may still be useful for archaeology
- if they are ever removed, keep at least a representative summary trail in
  docs or `analysis/`

### 3. Keep For Now

Do not treat these as near-term deletion targets:

- `archive/legacy_runs/runs/auto_iteration/`
- `archive/legacy_runs/runs/final_optuna/`
- `archive/legacy_runs/runs/matrix/`
- `archive/legacy_runs/runs/reports/`
- `archive/legacy_runs/runs/sensitivity/`

Reason:

- they preserve historical training and promotion provenance
- they support architectural archaeology during refactor work
- the latest preserved Phase 3 structural handoff
  `archive/legacy_runs/runs/auto_iteration/20260308-120421/` is still useful
  lineage evidence even though it is archived
- older archived `final_optuna` and `matrix` runs are heavy, but they are also
  the hardest to classify safely without a stricter export-and-prune workflow

## Practical Deletion Order For A Future Disk-Cleanup Pass

If a future pass must actually free disk, use this order:

1. Re-audit `archive/legacy_runs/runs/history/`,
   `archive/legacy_runs/runs/loop_sessions/`, and
   `archive/legacy_runs/runs/alignment_validate/`.
2. Decide whether `archive/legacy_runs/runs/tmp/` and `diag_*` still need to
   exist once representative summaries are preserved.
3. Defer `auto_iteration`, `final_optuna`, and the current Phase 3/4 lineage
   until a stronger archive-compaction/export policy exists.

## What This Review Does Not Recommend

This review does not recommend:

- deleting audit-time active Phase 2 / 3 / 4 runs
- deleting the 4 promoted Phase 3 model checkpoints
- deleting `best_models/best_models_report.json`
- deleting `best_models/phase3_2_deploy_window.json`
- deleting the audit-time active
  `runs/final_optuna/20260311-040209/finalists/` tree
- deleting the archived latest structural handoff
  `archive/legacy_runs/runs/auto_iteration/20260308-120421/`

## Next Sensible Follow-Up

Before any real archive deletion pass:

1. refresh `runtime/logs/maintenance/archive_runs_retention_audit_20260315.json`
   or write a newer dated snapshot
2. review the `review_first` group first
3. keep the `protected` group and the audit-time Phase 3 to Phase 4 promotion
   assets out of any deletion batch entirely
