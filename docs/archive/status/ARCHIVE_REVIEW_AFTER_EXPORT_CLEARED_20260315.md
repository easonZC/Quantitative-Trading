# Archive Review-After-Export Cleared

Date: `2026-03-15`

> Historical-only note:
> - this file records a dated retention-review result
> - do not treat it as the only current authority for archive cleanup decisions
> - for active guidance, start from `RUNS_RETENTION_POLICY.md`,
>   `docs/OPERATOR_RUNBOOK.md`, `runtime/logs/maintenance/`, and
>   `docs/archive/status/README.md`

## Result

The archived `review_after_export` backlog is now `0`.

Cleared in this final wave:

- `archive/legacy_runs/runs/history/ab_parallel_util_20260305-032052`
- `archive/legacy_runs/runs/diag_tcn_patchtst`
- `archive/legacy_runs/runs/diag_tcn_cuda`

## Current Archive Retention State

From:

- `runtime/logs/maintenance/archive_runs_retention_audit_post_diag_tcn_cuda_delete_20260315.json`

Summary:

- `total_runs`: `81`
- `protected`: `1`
- `keep_for_now`: `79`
- `review_after_export`: `0`
- `review_first`: `1`

## Remaining Candidate

The remaining non-keep archive cleanup candidate is:

- `archive/legacy_runs/runs/history`

Why it appeared now:

- once `ab_parallel_util_20260305-032052` was deleted, the `history/` root
  became directly discoverable by the retention audit
- it contains five loose historical log files rather than a structured archived
  run subtree

## Next Recommendation

Review `archive/legacy_runs/runs/history` as a standalone `review_first`
candidate before any further archive deletion.
