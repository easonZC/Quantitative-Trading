# Archive Tmp Root Resolution

Date: `2026-03-15`

Execution addendum:

- the preserved recovery snapshots referenced below now live under
  `archive/conf/recovery/phase3/` after the later archive-config namespace
  migration on `2026-03-15`

## Situation

After the archived benchmark-tree deletions, `archive/legacy_runs/runs/tmp/`
still contained three direct files. That caused the retention audit to classify
the `tmp/` root itself as a remaining `review_after_export` item.

## Resolution

- kept the special-purpose Top-K=8 Phase 4 comparison payload, but moved it to
  `artifacts/experimental/phase4/lean_sanity_real_calib_compare/best_models_report_topk8.json`
- updated `conf/train/phase4_lean_sanity_real_calib_compare.yaml` to use the new
  experimental artifact path
- preserved two historical recovery snapshots under the recovery-config archive
  surface; current retained location:
  `archive/conf/recovery/phase3/`:
  - `final_optuna_resume_20260311-040209.yaml`
  - `structural_auto_iteration_real_stage1_resume_20260306.yaml`

## Why These Were Not Deleted Blindly

- `best_models_report_topk8.json` was still live-referenced by a retained
  special-purpose config and differs from the canonical promoted report by
  carrying `topk: 8` profiles
- the two YAML files had no live references, but they were historical recovery
  snapshots and safer to preserve under the recovery-config archive surface
  than to discard immediately

## Expected Outcome

Once the original `archive/legacy_runs/runs/tmp/*` copies are removed and the
empty directory is deleted, the archive retention audit should stop reporting
the `tmp/` root as a remaining archived-run candidate.
