# Large Keep-For-Now Archive Audit

Date: `2026-03-15`

## Scope

This is a non-destructive review of the current `keep_for_now` archive set
under `archive/legacy_runs/runs/`.

This pass does not:

- delete any archive path
- move any archive path
- rewrite historical reports
- touch live `runs/`, `best_models/`, or promoted manifests

## Source State

Reference audit:

- `runtime/logs/maintenance/archive_runs_retention_audit_post_history_root_delete_20260315.json`

Current final archive retention summary:

- `total_runs`: `80`
- `protected`: `1`
- `keep_for_now`: `79`
- `review_after_export`: `0`
- `review_first`: `0`

## Heaviest Keep-For-Now Roots

These are the archive roots that matter most for future disk-policy work.

| root | size | archived runs | files | reports | manifests | checkpoints | current reading |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `final_optuna` | `20G` | `12` | `339` | `12` | `16` | `24` | heavy Phase 3 finalist / deploy lineage |
| `auto_iteration` | `7.5G` | `21` | `1175` | `27` | `101` | `262` | heavy structural search / champion lineage |
| `matrix` | `221M` | `12` | `173` | `4` | `2` | `162` | checkpoint-heavy Phase 2 screening history |
| `sensitivity` | `126M` | `4` | `123` | `13` | `0` | `0` | LEAN sensitivity / ledger evidence bundles |
| `reports` | `113M` | `21` | `557` | `71` | `14` | `0` | Phase 4-style report outputs and track evidence |

Smaller retained roots still exist, but they are not current disk-pressure
drivers:

- `analysis`: `680K`
- `friction_calibration`: `72K`
- `lean_sanity`: `36K`
- `paper_trading`: `188K`
- `alignment_validate`: `8.0K`

## Why These Are Still Keep-For-Now

The current retention rules classify the following roots as `keep_for_now` by
default:

- `archive/legacy_runs/runs/auto_iteration`
- `archive/legacy_runs/runs/final_optuna`
- `archive/legacy_runs/runs/friction_calibration`
- `archive/legacy_runs/runs/lean_sanity`
- `archive/legacy_runs/runs/matrix`
- `archive/legacy_runs/runs/paper_trading`
- `archive/legacy_runs/runs/reports`
- `archive/legacy_runs/runs/sensitivity`

In practice this is justified by artifact-bearing signal, not by inertia:

- `auto_iteration` contains `run_manifest.json`, `auto_iteration_report.json`,
  `champions_report.json`, and many checkpoints
- `final_optuna` contains `run_manifest.json`, `final_optuna_report.json`,
  `trial_registry.json`, and finalist checkpoints
- `matrix` is mostly checkpoint-bearing historical screening output
- `reports` preserves many final report bundles even without checkpoints
- `sensitivity` preserves LEAN ledger, tracking, and execution-comparison
  evidence

## Immediate Preservation Rules

The following remain clearly non-negotiable:

- do not touch live latest Phase 2 / Phase 3 / Phase 4 runs under `runs/`
- do not touch the archived structural handoff
  `archive/legacy_runs/runs/auto_iteration/20260308-120421`
- do not touch the promoted top-4 Phase 3 winner weights under `best_models/`
- do not touch current promoted pointer manifests or runtime-state pointers

## Root-By-Root Future Stance

### 1. Defer Hardest

- `final_optuna`
- `auto_iteration`

Reason:

- these hold the densest Phase 3 lineage evidence
- they still contain checkpoints, manifests, reports, and registry/state-style
  files
- any future compaction policy would need an explicit rule for what must remain
  reproducible versus what can collapse to summaries

Current recommendation:

- no deletion planning yet
- only consider export-first compaction after a stricter lineage policy exists

### 2. Export-First Candidate Later

- `matrix`

Reason:

- it is smaller than the two Phase 3 roots but still checkpoint-heavy
- archived matrix runs are easier to compact than Phase 3 promotion chains, but
  they still preserve screening provenance and baseline archaeology

Current recommendation:

- no deletion now
- if future disk pressure appears, design a matrix-specific compaction rule
  before removing any checkpoint bundles

### 3. Best Future Summary-Only Candidates

- `reports`
- `sensitivity`

Reason:

- they are artifact-bearing, but they are lighter and more summary-oriented
- they contain many reports, ledgers, tracking metrics, and CSV/parquet outputs
  rather than large model checkpoint families

Current recommendation:

- if a future export-and-prune workflow is introduced, start here first
- representative report preservation would be easier to define than for Phase 3
  checkpoint trees

### 4. Keep Because They Are Tiny

- `analysis`
- `friction_calibration`
- `lean_sanity`
- `paper_trading`
- `alignment_validate`

Reason:

- these are not meaningful disk offenders
- several of them provide unique analysis or operational evidence

Current recommendation:

- do not spend cleanup risk budget here unless a stronger archive policy is in
  place for the larger roots first

## Suggested Next Archive Policy Work

If we want to improve archive architecture later without deleting now, the most
useful next step is:

1. define per-root export requirements for `reports`, `sensitivity`, and
   `matrix`
2. define a stricter lineage contract for `auto_iteration` and `final_optuna`
3. only then discuss whether any archived checkpoint families can be compacted

## Bottom Line

We are at the right stage to review old archived runs, but not yet at the stage
for bulk deletion of `keep_for_now` roots.

The safer posture is:

- archive backlog deletion is finished
- future work should shift from deletion to export/compaction policy design
