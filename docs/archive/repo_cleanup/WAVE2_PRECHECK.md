# Wave 2 Precheck

Execution addendum:

- this file captures the pre-execution Wave 2 judgment
- later cleanup waves already completed several items that were still pending at
  this checkpoint:
  - canonical promoted pointer surfaces under `artifacts/promoted/`
  - canonical active Phase 3 runtime pointer under `runtime/state/phase3/`
  - release configs moved to `conf/release/phase3/`
  - historical recovery configs moved to `archive/conf/recovery/phase3/`
  - the former `docs/Lean/` duplicate mirror was removed

## 1. Objective
Wave 2 should be the first path-semantics cleanup wave, not a code-refactor wave.
The goal is to introduce clearer semantic layers for promoted artifacts, mutable runtime state, experiment outputs, logs/cache/tmp, and historical material without breaking the current Phase 2 / Phase 3 / Phase 4 pipeline.

The safest framing is:
- leave historical paths in place
- introduce new canonical roots for future use
- add compatibility before redirecting any writers/readers
- treat old paths as legacy-but-still-live until cutover is proven safe

## 2. What Wave 2 Is Allowed To Change
Wave 2 may safely change only path semantics and small compatibility plumbing.

Allowed classes of change:
- introduce new top-level semantic roots such as `artifacts/`, `experiments/`, and `runtime/`
- add pointer manifests / lineage manifests / small metadata files
- add dual-write for small JSON state files
- add fallback path resolution from new canonical roots to old legacy roots
- redirect future outputs only, while leaving historical outputs in place
- add docs explaining the new canonical roots

## 3. What Wave 2 Must Not Change
Wave 2 must not change the meaning of the active pipeline.

Do not change:
- `src/train.py`
- active `src/runners/*.py` behavior beyond path fallback / compatibility
- training logic
- execution logic
- report-generation logic or schemas
- `src/train_impl.py` decomposition
- current promoted artifact payloads under `baseline_models/` and `best_models/`
- current locked Phase 4 bundles under `runs/reports/20260312-025222/`, `runs/reports/20260312-033116/`, and `runs/paper_trading/20260312-182330/`
- historical run directories in `runs/`
- large data trees

## 4. Current Structural Pain Points
### 4.1 Promoted artifacts are split across unrelated roots
- Phase 2 promoted models live in `baseline_models/`.
- Phase 3 promoted models live in `best_models/`.
- Phase 4 locked/final outputs still live under `runs/reports/` and `runs/paper_trading/`.
- Result: there is no single canonical promoted-artifact namespace.

### 4.2 Mutable runtime state sits inside `conf/`
- `conf/exec/baseline_report_phase3_active.json` behaves like state/provenance glue, not static config.
- It points to promoted baselines and embeds environment-specific absolute paths.
- There is no obvious in-repo writer for it, which makes its lifecycle ambiguous.

### 4.3 `runs/` mixes too many semantic roles
Current `runs/` contains:
- active experiment runs
- final report bundles
- analysis outputs
- sensitivity sweeps
- logs/cache/tmp
- legacy/history leftovers

This makes human lookup and agent search noisy.

### 4.4 Timestamp-only naming is weak for human lookup
Examples such as `runs/reports/20260312-025222/` require opening manifests to know whether the directory is:
- a sanity run
- a locked final
- a production report
- a paper run support artifact

### 4.5 Absolute-path contamination reduces portability
Current artifacts reference both:
- `/workspace/Quantitative-Trading/...`
- `/root/autodl-tmp/Quantitative-Trading/...`

This makes later path migration and backup restoration harder.

### 4.6 `Lean/` vs duplicate LEAN mirror was structurally ambiguous at audit time
Both trees looked like full LEAN roots.
Wave 1 documented the ambiguity, but no semantic split existed yet.

Later result:
- active docs and runtime code were aligned on repo-root `Lean/`
- the duplicate mirror was then removed in a separate exact-path cleanup

## 5. Proposed Low-Risk Migration Targets
### 5.1 Introduce a canonical promoted-artifact root
Recommended future root:
- `artifacts/promoted/`

Proposed semantic mapping:
- `baseline_models/` -> `artifacts/promoted/phase2_baselines/current/`
- `best_models/` -> `artifacts/promoted/phase3_winners/current/`
- locked Phase 4 final -> `artifacts/promoted/phase4_locked/current/`
- current production report -> `artifacts/promoted/phase4_production/current/`
- current paper report -> `artifacts/promoted/phase4_paper/current/`

Important constraint:
- do not move the existing payloads first
- introduce metadata/pointer manifests first
- keep legacy roots working until all readers are updated

### 5.2 Separate runtime state from static config
Recommended future mutable-state root:
- `runtime/state/`

Initial target:
- `conf/exec/baseline_report_phase3_active.json` -> `runtime/state/phase3/baseline_report_active.json`

Transition rule:
- dual-write small state JSON first
- keep old config path readable during transition
- only later switch the config default to the new path

### 5.3 Split future outputs by semantic layer
Recommended future roots:
- experiments: `experiments/`
- promoted artifacts: `artifacts/promoted/`
- runtime state/cache/logs/tmp: `runtime/`
- derived analysis: `analysis/`
- archive/history: `archive/`

Recommended future-only routing:
- new phase runs -> `experiments/phase2/`, `experiments/phase3/`, `experiments/phase4/`
- new analysis outputs -> `analysis/phase4/diagnostics/`
- new sensitivity studies -> `analysis/phase4/sensitivity/`
- new logs/cache/tmp -> `runtime/logs/`, `runtime/cache/`, `runtime/tmp/`

### 5.4 Keep historical `runs/` in place
Wave 2 should not retroactively relocate old `runs/*` trees.
Historical movement should wait until:
- compatibility exists
- backup coverage is confirmed
- promoted lineage has a stable canonical home outside `runs/`

## 6. Compatibility Strategy
The key principle is additive migration.

### 6.1 Old paths remain live during transition
- Existing paths stay readable.
- Existing configs keep working.
- Existing scripts that reference `baseline_models/`, `best_models/`, and `runs/reports/` must not break.

### 6.2 Use manifest indirection for promoted artifacts and report bundles
Recommended mechanism:
- small JSON pointer manifests under `artifacts/promoted/...`
- each pointer references the currently authoritative legacy artifact path
- later readers can switch to the new canonical manifest without relocating the big payload

Why manifest indirection is better than symlinks here:
- current report bundles embed absolute paths
- many bundles contain generated Python and nested artifacts
- symlinked directories would still look like source to an agent
- manifests preserve lineage explicitly instead of hiding it in filesystem indirection

### 6.3 Use dual-write for small mutable state
Recommended mechanism for `baseline_report_phase3_active.json`:
- write/update the new state file under `runtime/state/phase3/`
- keep the existing `conf/exec/...` copy during transition
- readers should prefer the new path only after the writer exists and is stable

### 6.4 Redirect future outputs only after compatibility exists
- do not move old run bundles
- do not rename old directories
- only new runs should eventually write to `experiments/`, `analysis/`, or `runtime/`

## 7. Migration Order
1. Define canonical top-level roots in code/docs without changing old readers.
2. Add canonical promoted pointer manifests under `artifacts/promoted/`.
3. Add canonical runtime-state location under `runtime/state/` and dual-write the Phase 3 active baseline state.
4. Add future-only output roots for new analysis/sensitivity/logs/tmp.
5. Only after the above is stable, consider routing new experiment runs away from `runs/`.
6. Historical relocation, archive cleanup, and vendor cleanup come later.

## 8. Rollback / Safety Strategy
Wave 2 should be fully reversible by deletion of newly added canonical roots.

Safe rollback properties to preserve:
- legacy paths remain intact and authoritative
- no historical directories are moved
- old configs remain valid
- old scripts keep reading their current paths
- new canonical metadata can be ignored if a rollback is needed

Avoid any change that requires a rollback of moved artifacts.

## 9. Recommended First Implementation Slice
The best low-risk first slice after this planning pass is:
- introduce `artifacts/promoted/` as a metadata-first canonical layer
- introduce `runtime/state/phase3/` as the future mutable-state root
- keep all existing payloads in place
- add pointer manifests for current promoted Phase 2 / 3 / 4 artifacts
- add dual-write for the small Phase 3 active-baseline state file once an explicit writer is identified or introduced

Why this slice is the best tradeoff:
- it creates a real canonical namespace
- it does not require moving checkpoints or report bundles
- it does not require changing report schemas
- it gives later waves a stable place to target
- it isolates the highest-value semantic cleanup first

## 10. Explicit Out-Of-Scope Items For Later Waves
Not for Wave 2:
- splitting `src/train_impl.py`
- moving old `runs/` trees en masse
- deleting the duplicate LEAN mirror path
- deleting `data/backups/`
- relocating the full LEAN vendor tree
- changing report JSON schemas
- changing active runner names
- removing `baseline_models/` or `best_models/`
- rewriting historical manifests to remove absolute paths

## Recommendation
Wave 2 should touch future outputs and new canonical metadata roots first.
Historical paths should remain in place until compatibility exists and the new canonical roots are proven stable.
