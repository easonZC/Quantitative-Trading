# Current Contract And Glossary Bootstrap

Date: `2026-03-15`

## Scope

This pass adds two missing documentation layers:

- a compact current-contract summary
- a small shared repo glossary

No training code, experiment payload, or GPU workflow was changed.

Execution addendum:

- later cleanup waves removed the temporary `repo_catalog/` root surface
- later cleanup waves replaced the old `ops/` config namespace with:
  - `conf/release/phase3/`
  - `archive/conf/recovery/phase3/`

## Why This Was Needed

The repo already had:

- broad system principles in `ARCHITECTURE.md`
- operational ordering in `PIPELINE.md`
- artifact/state layout in `ARTIFACTS.md`

But it did not yet have:

- one short file that answers “what is active right now”
- one short file that answers “what do these similarly named terms/directories actually mean”

That gap made it harder to reason about terms such as:

- `phase23`
- `promoted`
- `runtime state`
- `ops/`
- `repo_catalog/`

## What Was Added

- `docs/CURRENT_CONTRACT.md`
  - compact active workflow / active control-plane / active config-surface summary
- `docs/REPO_GLOSSARY.md`
  - small vocabulary and directory-role glossary

## Related Surface Updates

- `docs/README.md`
  - now points readers to the new current-contract and glossary docs earlier
- `README.md`
  - now includes the same two docs in the recommended read order
- `ARCHITECTURE.md`
  - now references these docs as current companion surfaces
- `ARTIFACTS.md`
  - at bootstrap time, explicitly stated that `repo_catalog/` was a convenience
    catalog rather than a canonical artifact-contract layer

## Clarified Meanings

### `repo_catalog/`

Audit-time meaning:

- machine-readable convenience catalog layer
- audit-time example: `repo_catalog/runs_catalog.json`

Practical use:

- quick orientation
- tooling discovery
- curated index of important run roots

Not its role:

- canonical runtime lineage pointer layer
- replacement for manifests / reports / promoted pointers

Later result:

- the temporary `repo_catalog/` root surface was removed
- the active docs surface no longer treats it as a current repo namespace

### `ops/`

Audit-time meaning:

- special-purpose operator/release config namespace

Audit-time live usage:

- `ops/release/phase3/final_optuna_deploy_only_real.yaml`
- `ops/release/phase3/final_optuna_deploy_only_window_real.yaml`

Audit-time related historical namespace before later migration:

- `archive/ops/recovery/phase3/`

Practical takeaway:

- `ops/` is for non-default operational entrypoints and release-control config
- it is not a source-code module tree and not the default workflow config root
- later execution moved these surfaces to `conf/release/phase3/` and
  `archive/conf/recovery/phase3/`

## Next Sensible Follow-Up

If the doc cleanup continues, the next high-value step is:

1. move more “current contract” facts out of `ARCHITECTURE.md` into dedicated concise docs
2. eventually demote more dated phase notes from `docs/` into `docs/archive/` once their essential rules are fully preserved elsewhere
