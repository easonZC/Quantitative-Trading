# Archive Tmp Benchmark Summaries

Date: `2026-03-15`

## Purpose

This note preserves the minimum benchmark conclusions from the three archived
`runs/tmp/` bundles that still sit in `review_after_export`.

It is intended to be the retained evidence trail if the raw archived tmp trees
are ever deleted later. No deletion is executed here.

## Source Bundles

- `archive/legacy_runs/runs/tmp/phase3_efficiency_20260308/`
- `archive/legacy_runs/runs/tmp/phase3_diffusion_efficiency_20260308/`
- `archive/legacy_runs/runs/tmp/phase3_parallel_efficiency/`

Combined size at review time:

- about `391.9 MiB` (`410,889,964` bytes)

## 1. Phase 3 SB3 Environment Efficiency

Source bundle:

- `archive/legacy_runs/runs/tmp/phase3_efficiency_20260308/`

Question answered by this bundle:

- how `dummy` versus `subproc` and environment count trade off wall time and
  validation quality for the `Mamba-DeepSets-EntmaxHard SAC` baseline

Key fold-1 results:

| config | elapsed_sec | val_sharpe | total_return |
|---|---:|---:|---:|
| `dummy16` | `179.66` | `0.6021` | `0.2274` |
| `subproc16` | `192.83` | `0.6003` | `0.2285` |
| `subproc16_treecpu` | `192.11` | `0.5338` | `0.2034` |
| `dummy24` | `132.78` | `0.2802` | `0.1164` |
| `subproc24` | `129.45` | `0.2870` | `0.1198` |
| `subproc32` | `105.22` | `0.1519` | `0.0641` |

Key fold-2 results:

| config | elapsed_sec | val_sharpe | total_return |
|---|---:|---:|---:|
| `dummy24` | `198.31` | `0.9571` | `0.1688` |
| `subproc24` | `193.21` | `0.9349` | `0.1822` |

Operational conclusion:

- `16` env configs were the best fold-1 quality point
- `32` env was the fastest, but quality degraded sharply
- `24` env configs improved speed, but did not dominate on quality
- `subproc` added tree-RSS pressure; monitor summaries showed `subproc24`
  average tree RSS above `25 GB`

Retention conclusion:

- the benchmark value is the comparison table above, not the raw archived
  checkpoints themselves

## 2. Diffusion Batch-Size Efficiency

Source bundle:

- `archive/legacy_runs/runs/tmp/phase3_diffusion_efficiency_20260308/`

Question answered by this bundle:

- how diffusion QL behaved under different batch sizes on the reviewed machine

Completed runs:

| config | elapsed_sec | val_sharpe | total_return | status |
|---|---:|---:|---:|---|
| `bs128` | `1641.06` | `1.0619` | `0.2903` | best completed result |
| `bs32` | `1640.67` | `0.0000` | `0.0000` | degenerate completed result |
| `bs4` | n/a | n/a | n/a | incomplete residue only |

Important residue details:

- the `bs4` run log records:
  `libgomp: Invalid value for environment variable OMP_NUM_THREADS`
- `bs4` still captured a long `resources.csv` trace, but no
  `benchmark_summary.json`
- identical diffusion rollout `.npz` datasets are duplicated within this tree
  and also appear under the archived parallel benchmark tree

Operational conclusion:

- `bs128` was clearly the useful operating point in this archived comparison
- `bs32` preserved evidence that a superficially similar wall time could still
  collapse to zero-quality output
- `bs4` is useful mostly as failure residue, not as a benchmark success

Retention conclusion:

- future deletion only needs the completed result table plus the note that
  `bs4` was incomplete and `bs32` degenerated

## 3. Parallel Throughput Scaling

Source bundle:

- `archive/legacy_runs/runs/tmp/phase3_parallel_efficiency/`

Question answered by this bundle:

- whether concurrent runs improved total throughput enough to justify extra GPU
  memory and per-trial slowdown

### SB3 SAC `dummy24` fold-1 parallel benchmark

| concurrency | wall_sec | trials_per_hour | avg_trial_elapsed_sec | gpu_util_avg | gpu_mem_used_max_mb | slowdown_vs_1way |
|---|---:|---:|---:|---:|---:|---:|
| `1-way` | `404.51` | `26.70` | `133.03` | `67.54` | `1121` | `1.00` |
| `2-way` | `351.48` | `30.73` | `187.52` | `84.03` | `2238` | `1.41` |
| `3-way` | `318.23` | `33.94` | `316.32` | `96.24` | `3355` | `2.38` |

Conclusion:

- higher concurrency improved total throughput
- the gain came with material per-trial slowdown
- `3-way` saturated the GPU much harder and roughly tripled peak memory

### Diffusion `bs128` fold-1 parallel benchmark

| concurrency | wall_sec | trials_per_hour | avg_trial_elapsed_sec | gpu_avg_util_pct | gpu_avg_mem_used_mb | slowdown_vs_1way |
|---|---:|---:|---:|---:|---:|---:|
| `1-way` | `3285.57` | `2.19` | `1641.11` | `98.48` | `9020.06` | `1.00` |
| `2-way` | `3565.02` | `2.02` | `3562.81` | `99.38` | `18163.72` | `2.17` |

Conclusion:

- unlike SAC, diffusion did not benefit from `2-way` concurrency on this setup
- throughput was slightly worse and average trial duration more than doubled
- average GPU memory nearly doubled

Retention conclusion:

- if the raw tree is deleted later, the key retained fact should be:
  SAC concurrency improved throughput with clear slowdown costs, while
  diffusion `2-way` was not worthwhile on the reviewed hardware

## Final Takeaway

The three archived tmp bundles are not lineage-critical, but they do preserve
useful benchmark conclusions:

- SB3: moderate env-count scaling helps speed, but the fastest config was not
  the best quality point
- diffusion batch size: `bs128` worked, `bs32` collapsed, `bs4` remained
  incomplete residue
- parallel scaling: SAC gained throughput; diffusion did not

If disk pressure later requires deletion, this note should be treated as the
minimum summary that must survive even if the raw archived tmp trees do not.
