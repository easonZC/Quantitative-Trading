# Legacy Paths

This file marks current paths that look duplicated, historical, generated, or non-canonical for future development.
It is documentation only.

## Duplicated / Ambiguous
- `docs/Lean/`
  - looks like a second LEAN code tree
  - should not be treated as the preferred live vendor root
- `Lean/`
  - current intended LEAN root
- Why this matters:
  - searches can hit both trees and confuse agents

## Archived-In-Place / Historical
- `data/backups/`
  - mixes backed-up datasets, old scripts, notes, and LEAN-related files
- `backups/`
  - tarball archives/manifests
- `runs/history/`
  - historical snapshots and old run leftovers

## Generated Code That Looks Like Source
- generated replay algorithms under `runs/reports/.../phase4_weights_replay_algorithm.py`
- generated replay algorithms under `runs/sensitivity/.../phase4_weights_replay_algorithm.py`
- analysis script under `runs/analysis/regime_diagnostic_20260312-191231/diagnose_regime.py`
- Why this matters:
  - these files are outputs and should not be treated as canonical implementation

## Historical / Special-Purpose Configs
- `conf/train/structural_auto_iteration_real_resume_diffusion_20260308_120421.yaml`
- `conf/train/structural_auto_iteration_real_resume_diffusion_repair_20260310_20260308_120421.yaml`
- `conf/train/structural_auto_iteration_real_sb3_first.yaml`
- Why this matters:
  - they represent historical recovery/special-purpose contexts, not the default active path

## Overlapping Log Roots
- `runtime/logs/`
- `logs/`
- `runs/logs/`
- `runs/launcher_logs/`
- `runs/loop_sessions/`
- Why this matters:
  - logs are scattered; `runtime/logs/` is the future semantic root, but legacy log roots still exist
  - do not infer canonical provenance from any one root without checking manifests

## Compatibility Wrappers
- top-level `scripts/*.py`
- top-level `scripts/*.sh`
- Why this matters:
  - many of these now forward into grouped script implementations under `scripts/pipeline/`, `scripts/maintenance/`, `scripts/experiments/`, and `scripts/legacy/`
  - they exist for compatibility and should not be treated as the preferred implementation location

## Workspace Noise / Low-Value Search Targets
- `.phase3-py311/`
- `.pytest_cache/`
- `.ipynb_checkpoints/`
- `.vscode/`
- `logs/0;276;0c/`

## Current Rule
- Do not move or delete these paths casually.
- Do not treat them as primary development targets.
- If cleanup is needed, it should be handled in a migration wave with compatibility review.
