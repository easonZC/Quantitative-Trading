# Agent Safety Guide

This file is a practical guide for future agents working in this repository.

## 1. Search Priority Order
When the task is about code or configuration:
1. Search `src/`
2. Search `conf/`
3. Search `runtime/state/` and `artifacts/promoted/` if the task is about active lineage, promotion, or runtime state
4. Search `tests/`
5. Search top-level docs such as `README.md`, `ARCHITECTURE.md`, `REPO_CONTRACT.md`
6. Search `runs/` only when the question is explicitly about historical artifacts, reports, ledgers, or experiment outputs

## 2. Dangerous Paths
These paths are easy to misuse.

- former duplicate LEAN mirror path (`docs/Lean/` at audit time)
  - this old path was removed later and should only be interpreted as
    historical context if it appears in archive docs
- generated `.py` inside `runs/`
  - especially `phase4_weights_replay_algorithm.py`
  - these are generated replay artifacts, not canonical source
- `data/backups/`
  - contains archived-in-place data, scripts, and notes; not canonical data
- `.phase3-py311/`
  - local environment tree; ignore for code understanding
- log/cache/tmp areas
  - `logs/`
  - `runtime/logs/`
  - `runs/logs/`
  - `runs/launcher_logs/`
  - `runs/cache/`
  - `runs/tmp/`
- top-level `scripts/*`
  - many of these are now compatibility wrappers
  - prefer `scripts/pipeline/`, `scripts/maintenance/`, `scripts/experiments/`, `scripts/legacy/`
- historical resume configs tied to old runs
  - `conf/train/*resume*.yaml`
  - repair/recovery configs should not be assumed to be the main path

## 3. Safe Assumptions
- Safe: `src/` is the primary source tree.
- Safe: `conf/train/` contains the main runnable config families.
- Safe: `artifacts/promoted/` is the canonical promoted-artifact metadata layer.
- Safe: `runtime/state/phase3/` is the canonical Phase 3 live runtime-state layer.
- Safe: `baseline_models/` and `best_models/` remain important legacy payload roots.
- Safe: the current locked Phase 4 result is under `runs/reports/20260312-025222/`.

## 4. Unsafe Assumptions
- Unsafe: any `.py` outside `src/` is canonical implementation.
- Unsafe: the newest timestamped run directory is automatically the one that matters.
- Unsafe: every file in `conf/` is static configuration.
- Unsafe: any old duplicate LEAN path in archive docs is interchangeable with
  the real repo-root `Lean/` tree.
- Unsafe: any file under `data/` is canonical data.
- Unsafe: top-level `scripts/*` always contain the real implementation instead of a wrapper.

## 5. Practical Guidance
- For code changes: stay in `src/`, `conf/`, `tests/` unless the task explicitly requires artifact inspection.
- For lineage/provenance questions: start with `artifacts/promoted/`, `runtime/state/phase3/`, `PROMOTED_ARTIFACTS.md`, and `RUNS_CATALOG.md`.
- For cleanup planning: consult `LEGACY_PATHS.md` and `DO_NOT_BREAK.md` before touching paths.
