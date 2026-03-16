# Archive Remaining Review-After-Export Review

Date: `2026-03-15`

> Historical-only note:
> - this file records a dated retention-review snapshot
> - do not treat it as the only current authority for archive cleanup decisions
> - for active guidance, start from `RUNS_RETENTION_POLICY.md`,
>   `docs/OPERATOR_RUNBOOK.md`, `runtime/logs/maintenance/`, and
>   `docs/archive/status/README.md`

## Scope

This note reviews the last three archived paths still classified as
`review_after_export` after the `tmp/` root cleanup.

Targets:

- `archive/legacy_runs/runs/history/ab_parallel_util_20260305-032052`
- `archive/legacy_runs/runs/diag_tcn_patchtst`
- `archive/legacy_runs/runs/diag_tcn_cuda`

## Conclusion

All three remaining paths are now sufficiently documented and can be treated as
`delete-ready after approval`.

They remain small evidence-bearing archive residue, not active lineage.

## Evidence Summary

### `archive/legacy_runs/runs/history/ab_parallel_util_20260305-032052`

- tiny utilization comparison bundle (`48 KiB`, `8` files)
- preserved conclusion:
  - `p1` reached first-target fold completion at about `319.28s`
  - `p4` raised GPU utilization to about `97.57%` but took about `601.31s`
    for the same first-target completion metric
- raw traces remain nice-to-have, not canonical

Supporting review:

- `runtime/logs/maintenance/archive_runs_ab_parallel_util_final_review_20260315.md`

### `archive/legacy_runs/runs/diag_tcn_patchtst`

- tiny diagnostic checkpoint bundle (`2.4 MiB`, `2` files)
- both checkpoints use the non-lineage diagnostic signature
  `structural_id=-999`, `seed=12345`
- no active reference or promoted lineage dependency was found

Supporting review:

- `runtime/logs/maintenance/archive_runs_diag_tcn_patchtst_final_review_20260315.md`

### `archive/legacy_runs/runs/diag_tcn_cuda`

- tiny diagnostic checkpoint bundle (`792 KiB`, `1` file)
- same non-lineage diagnostic signature:
  `structural_id=-999`, `seed=12345`
- no active reference or promoted lineage dependency was found

Supporting review:

- `runtime/logs/maintenance/archive_runs_diag_tcn_cuda_final_review_20260315.md`

## Operational Recommendation

The next deletion wave can focus only on these three exact paths, one by one,
with the existing audit-refresh pattern and no wildcard `rm`.
