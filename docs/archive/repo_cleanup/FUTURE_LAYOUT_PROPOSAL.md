# Future Layout Proposal

Execution addendum:
- this file remains a forward-looking layout proposal
- later cleanup waves already executed some narrower root-surface changes that
  were still pending when this proposal was written:
  - `conf/release/phase3/` now exists as the release-config root
  - `archive/conf/recovery/phase3/` now exists as the historical recovery root
  - the former `docs/Lean/` duplicate mirror was removed

## Goal
The future structure should separate:
- canonical code/config
- promoted artifacts
- experiment outputs
- derived analysis
- mutable runtime state
- logs/cache/tmp
- archive/history
- vendor code

This proposal is specific to this repository and to the current Phase 2 / Phase 3 / Phase 4 pipeline.

## Proposed Semantic Layers
### 1. Source and config
Keep these as the live source-of-truth for code and reusable configuration.
- `src/`
- `conf/`
- `tests/`
- top-level docs

Important rule:
- `conf/` should only contain reusable config, not mutable artifact state.

### 2. Promoted artifacts
Future canonical root:
- `artifacts/promoted/`

Recommended structure:
- `artifacts/promoted/phase2_baselines/current/`
- `artifacts/promoted/phase3_winners/current/`
- `artifacts/promoted/phase4_locked/current/`
- `artifacts/promoted/phase4_production/current/`
- `artifacts/promoted/phase4_paper/current/`

Intended contents:
- canonical pointer manifests
- lineage metadata
- small curated manifests
- eventually, if desired later, curated copies or linked bundles

### 3. Experiment outputs
Future canonical root for new runs only:
- `experiments/`

Recommended structure:
- `experiments/phase2/matrix/`
- `experiments/phase3/auto_iteration/`
- `experiments/phase3/final_optuna/`
- `experiments/phase4/friction_calibration/`
- `experiments/phase4/reports/`
- `experiments/phase4/paper_trading/`

Important rule:
- this applies to new outputs going forward
- old `runs/*` history should remain in place

### 4. Analysis outputs
Future canonical root:
- `analysis/`

Recommended structure:
- `analysis/phase4/diagnostics/`
- `analysis/phase4/sensitivity/`
- `analysis/phase4/paper_vs_truelean/`

This should hold:
- regime diagnostics
- delta-exec investigations
- paper vs true LEAN comparisons
- sensitivity studies

### 5. Runtime state / logs / cache / tmp
Future canonical root:
- `runtime/`

Recommended structure:
- `runtime/state/phase3/`
- `runtime/logs/active/`
- `runtime/logs/launchers/`
- `runtime/cache/`
- `runtime/tmp/`

This is where mutable, operational, non-source data should go.

### 6. Archive / historical leftovers
Future canonical root:
- `archive/`

Recommended structure:
- `archive/backups/`
- `archive/legacy_runs/`
- `archive/legacy_data_backups/`
- `archive/legacy_docs/`

This is where non-live historical material should eventually converge.

### 7. Vendor / external code
Future canonical root:
- `vendor/`

Recommended structure:
- `vendor/lean/`

Important rule:
- do not migrate `Lean/` or the duplicate LEAN mirror during the first Wave 2
  implementation slice
- first establish documentation and compatibility rules only

## Example Target Tree
```text
src/
conf/
tests/
artifacts/
  promoted/
    phase2_baselines/
      current/
    phase3_winners/
      current/
    phase4_locked/
      current/
    phase4_production/
      current/
    phase4_paper/
      current/
experiments/
  phase2/
    matrix/
  phase3/
    auto_iteration/
    final_optuna/
  phase4/
    friction_calibration/
    reports/
    paper_trading/
analysis/
  phase4/
    diagnostics/
    sensitivity/
runtime/
  state/
    phase3/
  logs/
    active/
    launchers/
  cache/
  tmp/
archive/
  backups/
  legacy_runs/
  legacy_data_backups/
vendor/
  lean/
```

## What Should Apply Only To New Outputs
These should be future-write targets only, not retroactive move targets:
- `experiments/phase2/matrix/`
- `experiments/phase3/auto_iteration/`
- `experiments/phase3/final_optuna/`
- `experiments/phase4/friction_calibration/`
- `experiments/phase4/reports/`
- `analysis/phase4/...`
- `runtime/logs/...`
- `runtime/cache/`
- `runtime/tmp/`

## What Should Be Left In Place Historically
These should remain in place for historical stability until a much later archive pass:
- `runs/matrix/`
- `runs/auto_iteration/`
- `runs/final_optuna/`
- `runs/reports/`
- `runs/analysis/`
- `runs/sensitivity/`
- `runs/cache/`
- `runs/logs/`
- `runs/launcher_logs/`
- `runs/tmp/`
- `baseline_models/`
- `best_models/`
- `backups/`
- `data/backups/`
- `Lean/`
- the former `docs/Lean/` duplicate mirror path if referenced in archive docs

## Recommended Interpretation
Wave 2 should create new semantic roots for future outputs while keeping the current historical paths untouched.
That gives the repository a clean forward direction without forcing a risky historical migration.
