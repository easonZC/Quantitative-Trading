# Compatibility Plan

Execution addendum:
- this file captures the additive-compatibility strategy before later cleanup
  waves completed several root-surface changes
- later cleanup waves already established:
  - `conf/release/phase3/` as the release-config root
  - `archive/conf/recovery/phase3/` as the historical recovery-config root
  - canonical promoted pointer surfaces under `artifacts/promoted/`
  - canonical active Phase 3 runtime pointer under `runtime/state/phase3/`
  - removal of the former `docs/Lean/` duplicate mirror

## Objective
Introduce cleaner canonical roots without breaking existing readers, writers, configs, or scripts.

The transition should be additive and reversible.

## 1. General Compatibility Rules
- Old paths remain readable during the transition.
- New canonical roots are introduced first as metadata or compatibility targets.
- Large historical directories are not moved in the same wave that introduces new roots.
- Prefer explicit manifest indirection over filesystem tricks for promoted artifacts and report bundles.
- Prefer dual-write only for small mutable JSON state.

## 2. Promoted Artifacts
### Current situation
- Phase 2 consumers know `baseline_models/`.
- Phase 3 and Phase 4 consumers know `best_models/`.
- Phase 4 locked/prod/paper outputs still live under `runs/`.

### Recommended compatibility strategy
#### 2.1 Canonical layer
Introduce a canonical metadata layer under `artifacts/promoted/`.

#### 2.2 What should use pointer manifests
Use pointer manifests for:
- current Phase 2 promoted bundle
- current Phase 3 promoted bundle
- current locked Phase 4 final bundle
- current production report bundle
- current paper report bundle

Pointer manifest content should be small and explicit, for example:
- canonical role
- current legacy path
- canonical report path
- source run id
- generated timestamp
- notes on whether the payload is still stored in a legacy root

#### 2.3 Why not symlink the promoted directories first
Avoid symlinks for these cases because:
- the report bundles are nested and path-rich
- artifacts embed absolute paths already
- symlinked directories still look like normal source trees to agents
- manifest indirection gives better auditability

#### 2.4 What future code should treat as canonical
Future code should eventually treat:
- `artifacts/promoted/.../current/...` manifests
as canonical metadata.

During transition, the actual payloads can still remain in:
- `baseline_models/`
- `best_models/`
- `runs/reports/...`
- `runs/paper_trading/...`

## 3. Report Bundles
### Current situation
The current final chain is:
- `runs/friction_calibration/20260312-021636/`
- `runs/reports/20260312-025222/`
- `runs/reports/20260312-033116/`
- `runs/paper_trading/20260312-182330/`

### Recommended strategy
- keep these bundles physically where they are for now
- create canonical promoted pointer manifests that reference them
- avoid copying or moving the whole bundle in the first migration slice

### Why manifest indirection is preferred
- internal relative paths stay intact
- no historical payload is disturbed
- rollback is trivial

## 4. Runtime State
### Current situation
`conf/exec/baseline_report_phase3_active.json` is semantically runtime state.

### Recommended strategy
- introduce `runtime/state/phase3/baseline_report_active.json`
- keep the legacy `conf/exec/...` path readable
- once a writer is explicit, dual-write both copies for one transition window
- later readers can prefer the new location and fall back to the old one

### What should use dual-write
Use dual-write for:
- small mutable JSON state only

Do not dual-write:
- large run bundles
- large report bundles
- checkpoints

## 5. Runs Lineage
### Current situation
Historical lineage lives under timestamped `runs/*` roots.

### Recommended strategy
- do not symlink or relocate historical `runs/*`
- do not try to make old and new experiment roots look identical in the same wave
- if new experiment roots are introduced later, use them for new outputs only

### Future canonical interpretation
- old `runs/*` remains legacy experiment history
- new `experiments/*` becomes the canonical home for newly created experiment outputs

## 6. Logs / Cache / Tmp
### Logs
- leave `logs/`, `runs/logs/`, and `runs/launcher_logs/` in place initially
- later route only new logs to `runtime/logs/...`
- avoid symlinks for pid files or `.logpath` files

### Cache
- leave old cache blobs in `runs/cache/`
- route only new caches to `runtime/cache/`

### Tmp
- leave old scratch outputs in `runs/tmp/`
- route only new scratch outputs to `runtime/tmp/`

## 7. Areas That Should Simply Remain In Place For Now
These should remain where they are until a later wave:
- `Lean/`
- the former duplicate LEAN mirror path if referenced in archive docs
- `data/backups/`
- `backups/`
- all historical `runs/*`

## 8. Recommended Canonical-vs-Legacy Rule
During transition:
- canonical metadata location: new semantic roots (`artifacts/`, `runtime/`)
- legacy payload location: current roots (`baseline_models/`, `best_models/`, `runs/`, `logs/`)

That split keeps the migration incremental and safe.
