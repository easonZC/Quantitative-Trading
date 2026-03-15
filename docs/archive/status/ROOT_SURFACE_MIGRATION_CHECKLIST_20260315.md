# Root Surface Migration Checklist

Date: `2026-03-15`

## Scope

This checklist turns earlier root-surface judgments into an execution-oriented
migration plan.

It covers:

- `ops/`
- `repo_catalog/`
- `docs/Lean/`
- `docs/internal/`

It records the planned sequence and, where already executed, the completed
result.

## Summary Judgment

- `ops/`
  - should be folded back into config namespaces
- `repo_catalog/`
  - should either be removed or moved to a lighter non-canonical home
- `docs/Lean/`
  - is functionally non-canonical and likely removable from the active repo
    surface, but deletion should still be explicit and careful
- `docs/internal/`
  - should stay, but remain intentionally tiny

## 1. `ops/` Migration Checklist

Status:

- completed on `2026-03-15`
- current canonical release-config surface is `conf/release/phase3/`
- the old `ops/` tree has already been removed

Current live files:

- `conf/release/phase3/final_optuna_deploy_only_real.yaml`
- `conf/release/phase3/final_optuna_deploy_only_window_real.yaml`

Preferred target:

- `conf/release/phase3/`

Recommended sequence:

1. Create `conf/release/phase3/` and move the two current release configs there. Done.
2. Update the thin wrappers under `conf/train/` to include the new target paths. Done.
3. Update all non-archive docs that still mentioned `ops/release/phase3/` at
   migration time. Done.
4. Update tests that assert the old path strings. Done.
5. Keep a temporary compatibility layer only if any external scripts still hardcode `ops/release/...`. Not retained.
6. Remove the now-empty `ops/` tree only after references are clean. Done.

Known reference surface to update:

- `README.md`
- `PIPELINE.md`
- `docs/README.md`
- `docs/CURRENT_CONTRACT.md`
- `docs/REPO_GLOSSARY.md`
- `docs/internal/REFACTOR_GUARDRAILS.md`
- `tests/test_conf_layering.py`
- `conf/train/final_optuna_deploy_only_real.yaml`
- `conf/train/final_optuna_deploy_only_window_real.yaml`

Risk:

- low to medium
- mostly a path-rename/docs/test cleanup

## 2. `archive/ops/` Migration Checklist

Status:

- completed on `2026-03-15`
- current canonical recovery-config surface is `archive/conf/recovery/phase3/`
- the old `archive/ops/` tree has already been removed

Current live files:

- `archive/conf/recovery/phase3/final_optuna_resume_20260311-040209.yaml`
- `archive/conf/recovery/phase3/structural_auto_iteration_real_resume_diffusion_20260308_120421.yaml`
- `archive/conf/recovery/phase3/structural_auto_iteration_real_resume_diffusion_repair_20260310_20260308_120421.yaml`
- `archive/conf/recovery/phase3/structural_auto_iteration_real_sb3_first.yaml`
- `archive/conf/recovery/phase3/structural_auto_iteration_real_stage1_resume_20260306.yaml`

Preferred target:

- `archive/conf/recovery/phase3/`

Recommended sequence:

1. Create `archive/conf/recovery/phase3/`. Done.
2. Move the historical recovery configs there. Done.
3. Update the thin wrapper includes in `conf/train/*resume*`. Done.
4. Update docs and tests that still referenced
   `archive/ops/recovery/phase3/` at migration time. Done.
5. Remove the old `archive/ops/` path only after the wrappers and docs are clean. Done.

Known reference surface to update:

- `PIPELINE.md`
- `docs/CURRENT_CONTRACT.md`
- `docs/REPO_GLOSSARY.md`
- `docs/internal/REFACTOR_GUARDRAILS.md`
- `tests/test_conf_layering.py`
- `conf/train/structural_auto_iteration_real_resume_diffusion_20260308_120421.yaml`
- `conf/train/structural_auto_iteration_real_resume_diffusion_repair_20260310_20260308_120421.yaml`
- `conf/train/structural_auto_iteration_real_sb3_first.yaml`
- `archive/conf/recovery/phase3/structural_auto_iteration_real_resume_diffusion_repair_20260310_20260308_120421.yaml`

Risk:

- low to medium
- historical configs only, but path churn touches wrappers/tests/docs

## 3. `repo_catalog/` Migration Checklist

Status:

- completed on `2026-03-15`
- `repo_catalog/runs_catalog.json` was removed
- no replacement root namespace was retained

Current live files:

- none

Chosen outcome:

1. remove it entirely because no tooling depends on it

Recommended decision rule:

- if there is no active code/script/test consumer, prefer removal
- if the file is still useful for human/tooling discovery, prefer `docs/catalog/`
  rather than a dedicated repo-root namespace

Current active reference surface:

- docs only
- no active runtime/code dependency found

Updated references:

- `README.md`
- `PIPELINE.md`
- `ARTIFACTS.md`
- `docs/README.md`
- `docs/CURRENT_CONTRACT.md`
- `docs/REPO_GLOSSARY.md`

Risk:

- low
- current role is descriptive/discovery-only, not canonical runtime state

## 4. `docs/Lean/` Deletion Checklist

Status:

- completed on `2026-03-15`
- exact-path deletion of `docs/Lean/` was executed after one last active-reference check

Current state:

- deleted from the working tree
- it had been ignored by Git via `.gitignore`
- it had not been a tracked docs surface
- active runtime/config code remained aligned on repo-root `Lean/`

Key safety finding:

- from the current active pipeline contract, `docs/Lean/` was functionally
  removable and was removed without touching the canonical `Lean/` root

Deletion note:

- deletion was done as exact-path only
- post-delete docs cleanup was completed in the active docs surface

Executed sequence:

1. Keep the current audit:
   - `docs/archive/status/LEAN_ROOT_AND_INTERNAL_SURFACE_AUDIT_20260315.md`
2. Confirm one last time that active runtime/config references still point only to `Lean/`.
3. Confirm the user wants the actual deletion, not just the deprecation.
4. Delete only the exact path:
   - `docs/Lean/`
5. Re-run search hygiene/docs grep afterward to ensure no non-archive docs still describe it as useful. Done.

Post-delete docs cleanup targets:

- `docs/README.md`
- `docs/REPO_GLOSSARY.md`
- `docs/LEAN_GUIDE.md`
- `docs/internal/REFACTOR_GUARDRAILS.md`
- `docs/archive/status/DOCS_ABSORPTION_AND_ROOT_SURFACE_PLAN_20260315.md`
- `docs/archive/status/LEAN_ROOT_AND_INTERNAL_SURFACE_AUDIT_20260315.md`

Risk:

- medium only because it is an ignored local tree with shared LEAN gitdir
  metadata residue
- low from the perspective of active runtime/code references

## 5. `docs/internal/` Checklist

Current live file:

- `docs/internal/REFACTOR_GUARDRAILS.md`

Current judgment:

- keep it
- do not expand it

Recommended rule:

1. Leave `docs/internal/` in place.
2. Keep only short internal safety docs there.
3. If more internal docs accumulate, re-evaluate whether they belong in
   `docs/archive/repo_cleanup/` or another narrower namespace instead.

Risk:

- low

## Suggested Order

Remaining conservative order:

1. decide whether `repo_catalog/` should move or disappear
2. only then decide whether to actually delete `docs/Lean/`

Reason:

- `ops/` and `archive/ops/` were path-contract cleanup and are now complete
- `repo_catalog/` is the last lightweight root-surface decision
- `docs/Lean/` is a local-tree deletion decision and deserves a separate final go/no-go

## Bottom Line

The repo is now in a state where:

- `ops/` and `repo_catalog/` can be migrated with predictable docs/test cleanup
- `docs/Lean/` looks deletable from the active-contract perspective, but the
  actual delete should still be a deliberate exact-path action
- `docs/internal/` should stay small and remain in place
