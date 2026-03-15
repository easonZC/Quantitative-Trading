# Archive Review-After-Export Triage

Date: `2026-03-15`

## Scope

This note covers the remaining archived runs that still sit in
`review_after_export` after the `history` quick-delete backlog was cleared.

No deletion is executed in this note. This is evidence capture and next-step
triage only.

Execution addendum:

- the temporary `repo_catalog/` root surface mentioned below was removed later
  on `2026-03-15`
- `ARTIFACTS.md` remains the active human-facing reference for the retained
  analysis artifact noted here

Companion benchmark summary note for the large archived tmp bundles:

- `docs/archive/status/ARCHIVE_TMP_BENCHMARK_SUMMARIES_20260315.md`

## Reclassification Decision

`archive/legacy_runs/runs/analysis/regime_diagnostic_20260312-191231/` should
no longer be treated as `review_after_export`.

Reason:

- it is the only retained copy of the current Phase 4 regime diagnostic bundle
- at triage time it was already referenced in `ARTIFACTS.md` and the
  then-existing `repo_catalog/runs_catalog.json`
- it is only about `680K`, so deleting it would save little while discarding
  a real analysis artifact

This path should remain `keep_for_now`.

## Current Snapshot

After the reclassification above, the archive audit should read:

- `86` archived run directories total
- `1` `protected`
- `79` `keep_for_now`
- `6` `review_after_export`
- `0` `review_first`

Approximate remaining `review_after_export` disk footprint:

- about `392 MiB` (`410,889,964` bytes)

## Remaining Review-After-Export Paths

### 1. `archive/legacy_runs/runs/tmp/phase3_parallel_efficiency/`

Approximate size:

- about `219 MiB`

What it preserves:

- Phase 3 parallel scaling experiments for SB3 SAC and diffusion QL
- concurrency versus throughput tradeoffs, not live lineage

Key evidence to preserve before any deletion:

- SB3 SAC `dummy24` fold-1 parallel benchmark
- 1-way: about `26.70 trials/hour`, `133.03s` average trial elapsed, GPU max
  memory about `1121 MB`
- 2-way: about `30.73 trials/hour`, `187.52s` average trial elapsed,
  slowdown about `1.41x`, GPU max memory about `2238 MB`
- 3-way: about `33.94 trials/hour`, `316.32s` average trial elapsed,
  slowdown about `2.38x`, GPU max memory about `3355 MB`
- diffusion `bs128` fold-1 parallel benchmark
- 1-way: about `2.19 trials/hour`, `1641.11s` average trial elapsed, average
  GPU memory about `9020 MB`
- 2-way: about `2.02 trials/hour`, `3562.81s` average trial elapsed, slowdown
  about `2.17x`, average GPU memory about `18164 MB`

Assessment:

- highest-priority future delete candidate once a summary markdown is deemed
  sufficient
- largest disk saver in the remaining `review_after_export` set

### 2. `archive/legacy_runs/runs/tmp/phase3_diffusion_efficiency_20260308/`

Approximate size:

- about `112 MiB`

What it preserves:

- single-run diffusion batch-size efficiency comparisons
- resource traces plus rollout-dataset copies

Key evidence to preserve before any deletion:

- `bs128`: `1641.06s`, `val_sharpe=1.0619`, `total_return=0.2903`
- `bs32`: `1640.67s`, `val_sharpe=0.0`, `total_return=0.0`
- `bs4`: partial run residue only; no `benchmark_summary.json`
- `bs4` `run.log` also records `libgomp: Invalid value for environment variable OMP_NUM_THREADS`
- identical diffusion rollout `.npz` files are duplicated inside this tree and
  reappear under the archived parallel-efficiency bundle

Assessment:

- second-best future delete target after exporting a compact summary
- meaningful because it captures a failed or degenerate configuration
  (`bs32`) and an incomplete launch (`bs4`)

### 3. `archive/legacy_runs/runs/tmp/phase3_efficiency_20260308/`

Approximate size:

- about `59 MiB`

What it preserves:

- single-run Phase 3 SB3 environment-efficiency comparisons
- baseline extraction manifests, benchmark summaries, and monitor summaries

Key evidence to preserve before any deletion:

- fold-1 quality leaders:
  `dummy16` `val_sharpe=0.6021`, `179.66s`;
  `subproc16` `val_sharpe=0.6003`, `192.83s`
- fastest fold-1 run:
  `subproc32` `105.22s`, but only `val_sharpe=0.1519`
- fold-2 comparison:
  `dummy24` `198.31s`, `val_sharpe=0.9571`;
  `subproc24` `193.21s`, `val_sharpe=0.9349`
- monitor summaries show the expected GPU and child-process tradeoff:
  `subproc24` reaches average tree RSS above `25 GB`, while `dummy24` stays
  much lower but does not beat it consistently on quality

Assessment:

- third delete target after summary export
- less urgent than the parallel bundle, but still a non-lineage benchmark tree

### 4. `archive/legacy_runs/runs/diag_tcn_patchtst/`

Approximate size:

- about `2.4 MiB`

What it preserves:

- two standalone diagnostic checkpoints:
  `PatchTST-Attn-EntmaxHard_sac_sid-999_seed12345_ls1_cs1.pt`
  and
  `TCN-DeepSets-EntmaxHard_sac_sid-999_seed12345_ls1_cs1.pt`

Assessment:

- low disk pressure impact
- keep until the larger `tmp/` export pass is complete, then decide whether a
  filename-only note is enough

### 5. `archive/legacy_runs/runs/diag_tcn_cuda/`

Approximate size:

- about `792 KiB`

What it preserves:

- one standalone diagnostic checkpoint:
  `TCN-DeepSets-EntmaxHard_sac_sid-999_seed12345_ls1_cs1.pt`

Assessment:

- same class as `diag_tcn_patchtst/`
- very low priority for any deletion work

### 6. `archive/legacy_runs/runs/history/ab_parallel_util_20260305-032052/`

Approximate size:

- about `48 KiB`

What it preserves:

- a compact utilization comparison between `p1` and `p4` parallel settings

Key evidence to preserve before any deletion:

- `p1`: `1` parallel trial, first-target fold completion about `319.28s`,
  average CPU sum about `97.05`, average GPU utilization about `48.23%`,
  average VRAM use about `538 MB`
- `p4`: `4` parallel trials, first-target fold completion about `601.31s`,
  average CPU sum about `386.98`, average GPU utilization about `97.57%`,
  average VRAM use about `2139 MB`

Assessment:

- tiny but structured
- once this comparison is copied into a maintenance note, the directory itself
  can be reconsidered safely

## Recommended Order For Any Future Export-And-Delete Pass

1. `archive/legacy_runs/runs/tmp/phase3_parallel_efficiency/`
2. `archive/legacy_runs/runs/tmp/phase3_diffusion_efficiency_20260308/`
3. `archive/legacy_runs/runs/tmp/phase3_efficiency_20260308/`
4. `archive/legacy_runs/runs/history/ab_parallel_util_20260305-032052/`
5. `archive/legacy_runs/runs/diag_tcn_patchtst/`
6. `archive/legacy_runs/runs/diag_tcn_cuda/`

## What This Note Recommends Right Now

- keep `archive/legacy_runs/runs/analysis/regime_diagnostic_20260312-191231/`
  in `keep_for_now`
- treat the remaining `6` paths as evidence-bearing but non-lineage archive
  residue
- if disk pressure appears, delete the `tmp/` trees first, but only after this
  note or a successor note is judged sufficient as the retained summary trail
