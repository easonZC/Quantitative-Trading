# LEAN Root And Internal Surface Audit

Date: `2026-03-15`

## Scope

This pass audits two narrow documentation surfaces:

- `Lean/` vs `docs/Lean/`
- `docs/internal/`

Original audit pass did not move or delete either surface.

Execution addendum:

- on `2026-03-15`, after a final active-reference recheck, exact-path deletion
  of `docs/Lean/` was completed
- active docs were updated so repo-root `Lean/` is the only current LEAN root
  described in the live surface

## Main Findings

### 1. `Lean/` Is The Canonical Repo-Tracked LEAN Root

Evidence:

- `.gitmodules` declares only one LEAN submodule:
  - `path = Lean`
- `git ls-files --stage Lean` shows `Lean` as a tracked submodule entry

Operational meaning:

- the repo-tracked LEAN engine/vendor root is `Lean/`
- active configs and runtime code should continue to treat `Lean/` as canonical

### 2. `docs/Lean/` Is Not A Tracked Docs Surface

Evidence:

- `git check-ignore -v docs/Lean` resolves to `.gitignore:33:docs/Lean/`
- `git status --ignored docs/Lean` reports `!! docs/Lean/`
- `docs/Lean/.git` points to the same LEAN gitdir metadata family as `Lean/.git`

Operational meaning:

- `docs/Lean/` is not a normal tracked documentation tree
- it is a legacy duplicate mirror with LEAN git metadata, not a clean vendor or
  docs surface
- it is a search/refactor hazard and should not be treated as interchangeable
  with `Lean/`

### 3. Active Runtime References Already Prefer `Lean/`

Non-archive active code/config references were checked across:

- `src/`
- `conf/`
- `scripts/`
- top-level canonical docs

Current result:

- active runtime/config code references `Lean/`
- no active runtime/config code references `docs/Lean/`

Concrete examples:

- `conf/exec/lean_local.yaml`
  - `lean.root_dir: Lean`
- `src/pipeline/lean_bridge.py`
  - checks `Lean/Launcher/config.json`
  - checks `Lean/Launcher/bin/Release/QuantConnect.Lean.Launcher.dll`

Conclusion:

- the runtime contract is already aligned on repo-root `Lean/`
- `docs/Lean/` can be treated as non-canonical without breaking the current
  active pipeline contract

### 4. `docs/internal/` Is Narrow But Still Useful

Current content:

- `docs/internal/REFACTOR_GUARDRAILS.md`

Current non-archive references are also narrow:

- `ARTIFACTS.md`
- `docs/README.md`
- `docs/REPO_GLOSSARY.md`

Operational meaning:

- `docs/internal/` is not a second documentation tree
- it currently serves one legitimate role: concise internal guardrails for
  cleanup/refactor work

Conclusion:

- keep `docs/internal/` for now
- keep it intentionally small

## Practical Decisions

### `docs/Lean/`

Current rule after execution:

- it has been removed from the active workspace surface
- do not recreate or rely on that old path
- use repo-root `Lean/` as the only current LEAN root in docs and automation

### `docs/internal/`

Safe current rule:

- keep it
- do not grow it into a general operational-doc surface
- use it only for short internal safety/guardrail notes

## Bottom Line

The current repo already has a stable canonical answer:

- `Lean/` is the real LEAN root
- the former `docs/Lean/` duplicate has been removed
- `docs/internal/` is small but still useful and does not need immediate
  restructuring
