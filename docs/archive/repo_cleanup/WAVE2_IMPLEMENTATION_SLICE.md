# Wave 2 Implementation Slice

Execution addendum:
- this file captures the proposed first Wave 2 slice before execution
- later cleanup waves have already completed much of the metadata/state root
  work described here:
  - canonical promoted pointer surfaces under `artifacts/promoted/`
  - canonical active Phase 3 runtime pointer under `runtime/state/phase3/`
  - release configs moved to `conf/release/phase3/`
  - historical recovery configs moved to `archive/conf/recovery/phase3/`
  - the former `docs/Lean/` duplicate mirror was removed in a separate cleanup

## Proposed Next Slice
At proposal time, the next smallest practical implementation slice was:
- introduce a canonical promoted-artifact metadata root under `artifacts/promoted/`
- introduce a canonical mutable-state root under `runtime/state/phase3/`
- keep all existing payloads and historical directories in place
- use pointer manifests for promoted artifacts
- use dual-write only for the small Phase 3 active baseline state file

This is the highest-value low-risk slice because it improves semantics immediately without moving large artifacts.

## 1. Exact Files / Areas Likely To Be Touched
Likely areas in a later implementation step:
- new directories:
  - `artifacts/promoted/phase2_baselines/current/`
  - `artifacts/promoted/phase3_winners/current/`
  - `artifacts/promoted/phase4_locked/current/`
  - `artifacts/promoted/phase4_production/current/`
  - `artifacts/promoted/phase4_paper/current/`
  - `runtime/state/phase3/`
- small new manifest files under those directories
- small compatibility/path-resolution code where promoted metadata is written or read
- the Phase 3 active-baseline state write/read path
- docs that explain the canonical-vs-legacy mapping

Code areas likely involved later:
- the baseline promotion path in `src/train_impl.py`
- the best-model promotion path in `src/train_impl.py`
- the Phase 4 final/prod/paper promotion metadata writing path in `src/train_impl.py`
- baseline-report path resolution logic in `src/train_impl.py`
- possibly a tiny helper for canonical-pointer manifest generation

## 2. Why Risk Is Acceptable
- no historical directories need to move
- no checkpoint filenames need to change
- no report schemas need to change
- old consumers can continue using legacy paths
- new canonical metadata can be added without invalidating legacy manifests
- rollback is easy because the new layer is additive

## 3. Required Compatibility Precautions
### 3.1 Promoted artifacts
- do not stop writing `baseline_models/` or `best_models/` yet
- add canonical pointer manifests instead of moving `.pth` files
- do not require old scripts to resolve `artifacts/promoted/` on day one

### 3.2 Phase 4 final chain
- do not move `runs/reports/20260312-025222/`
- do not move `runs/reports/20260312-033116/`
- do not move `runs/paper_trading/20260312-182330/`
- write promoted pointer manifests that reference these bundles

### 3.3 Runtime state
- do not remove `conf/exec/baseline_report_phase3_active.json`
- if a new writer is added, dual-write the new state file and the old compatibility file
- readers should only prefer the new path after the new writer exists and is tested

## 4. Expected Benefits
- one canonical place to look for current promoted lineage
- one canonical place to look for mutable runtime state
- less ambiguity for future agents and humans
- clearer boundary between source/config and operational outputs
- lower risk when a later wave redirects future outputs away from `runs/`

## 5. Explicit Rollback Strategy
Rollback should be:
- delete the new `artifacts/promoted/` metadata layer
- delete the new `runtime/state/` copy if needed
- leave all legacy payloads and paths untouched

A rollback should not require restoring moved artifacts because the slice should not move any.

## 6. What This Slice Should Not Try To Do
Do not combine this slice with:
- rerouting all new phase runs to `experiments/`
- relocating historical `runs/`
- changing log roots
- changing runner names
- rewriting report payloads
- refactoring `src/train_impl.py`

## Recommendation
Implement the metadata-first canonical roots first.
Once that is stable, the next slice can safely consider redirecting only new analysis/sensitivity/log/tmp outputs to cleaner semantic roots.
