# Runtime State Plan

This file is a cleanup-era planning snapshot.

Execution note:

- the release-config surface discussed below now lives under `conf/release/phase3/`
- the historical recovery-config surface discussed below now lives under
  `archive/conf/recovery/phase3/`

## Goal
Separate mutable operational state from reusable static config without breaking the current pipeline.

## 1. Clear Runtime-State Case
### `conf/exec/baseline_report_phase3_active.json`
Why it is state, not config:
- it points to a specific promoted baseline snapshot
- it contains environment-specific absolute paths
- it acts as active provenance glue for Phase 3
- it is semantically changeable when the active baseline changes
- it is not a reusable parameter set like `cv_folds.yaml` or `friction_grid.yaml`

Current consumer:
- `conf/train/structural_auto_iteration_real.yaml` now sets
  `baseline_report_path: runtime/state/phase3/baseline_report_active.pointer.json`
- `_resolve_baseline_report_path()` in `src/train_impl.py` reads that path

Current ambiguity:
- the canonical pointer path now exists and is consumed directly by the active
  config
- the legacy `conf/exec/baseline_report_phase3_active.json` copy still remains
  for compatibility with older consumers

Recommended future location:
- `runtime/state/phase3/baseline_report_active.json`

Recommended active entry surface:
- `runtime/state/phase3/baseline_report_active.pointer.json`

Recommended safe transition:
1. Make the writer explicit at the promotion/release boundary.
2. Write the canonical state file to `runtime/state/phase3/baseline_report_active.json`.
3. Keep `conf/exec/baseline_report_phase3_active.json` in sync for one transition period.
4. Active configs may switch to the canonical runtime-state pointer once the file is tracked.
5. Later, leave the `conf/exec/...` path as compatibility-only or remove it in a later wave.

Recommended compatibility mechanism:
- dual-write for the state JSON
- reader fallback from new path to old path

## 2. Run-Bound Operational Configs That Are Not Really Canonical Config
These are not pure runtime state, but they are also not stable reusable base config.
They are better treated as run-bound operational/recovery configs.

### `archive/conf/recovery/phase3/structural_auto_iteration_real_resume_diffusion_20260308_120421.yaml`
Why it is semantically special:
- hard-binds to `resume_run_id: 20260308-120421`
- tied to one historical Phase 3 run

Recommended later home:
- `archive/conf/recovery/phase3/`

Current state:
- canonical file moved under `archive/conf/recovery/phase3/`
- old `conf/train/` path remains as a thin include wrapper for compatibility

### `archive/conf/recovery/phase3/structural_auto_iteration_real_resume_diffusion_repair_20260310_20260308_120421.yaml`
Why it is semantically special:
- tied to one historical run and one specific repair event
- contains run-specific retry logic

Recommended later home:
- `archive/conf/recovery/phase3/`

Current state:
- canonical file moved under `archive/conf/recovery/phase3/`
- old `conf/train/` path remains as a thin include wrapper for compatibility

### `conf/release/phase3/final_optuna_deploy_only_real.yaml`
Why it is semantically special:
- hard-binds `resume_dir: runs/final_optuna/20260311-040209`
- acts like a release/deploy control config, not a reusable tuning template

Recommended later home:
- `conf/release/phase3/`

Current state:
- canonical file moved under `conf/release/phase3/`
- old `conf/train/` path remains as a thin include wrapper for compatibility

### `conf/release/phase3/final_optuna_deploy_only_window_real.yaml`
Why it is semantically special:
- hard-binds a specific resume directory and deploy window behavior
- semantically a release/deploy wrapper, not a reusable base family

Recommended later home:
- `conf/release/phase3/`

Current state:
- canonical file moved under `conf/release/phase3/`
- old `conf/train/` path remains as a thin include wrapper for compatibility

### `conf/experimental/phase4/phase4_lean_sanity_real_calib_compare.yaml`
Why it is semantically special:
- points at `artifacts/experimental/phase4/lean_sanity_real_calib_compare/best_models_report_topk8.json`
- tied to an experiment-specific intermediate artifact

Recommended later home:
- `conf/experimental/phase4/`
- or `ops/experiments/phase4/`

Current state:
- canonical file moved under `conf/experimental/phase4/`
- old `conf/train/` path remains as a thin include wrapper for compatibility
- external experiment artifact already moved out of archived `runs/tmp`

## 3. Recommended State Root
Recommended future root:
- `runtime/state/`

Reasoning:
- mutable and operational by design
- sits naturally beside `runtime/logs/`, `runtime/cache/`, and `runtime/tmp/`
- avoids polluting `conf/`

## 4. Transition Rule
Use this rule in later implementation:
- reusable parameters stay in `conf/`
- mutable active selections, current pointers, and release-state snapshots go under `runtime/state/`
- historical recovery configs live under `archive/conf/recovery/`, not under `runtime/state/`

## Recommendation
The highest-value next cleanup after this transition is to reduce remaining
legacy readers of `conf/exec/baseline_report_phase3_active.json` so the
compatibility mirror can eventually become optional.
