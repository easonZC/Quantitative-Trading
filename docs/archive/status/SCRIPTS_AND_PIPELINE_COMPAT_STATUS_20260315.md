# Scripts And Pipeline Compat Status

Date: `2026-03-15`

> Historical-only note:
> - this file records a dated cleanup snapshot for script surfaces and import compatibility
> - do not treat it as the current operational contract by itself
> - for active guidance, start from `PIPELINE.md`, `docs/CURRENT_CONTRACT.md`,
>   `tools/README.md`, and `docs/archive/status/README.md`

## Scope

This snapshot closes the `scripts/` entrypoint cleanup and the `src/pipeline`
legacy-alias reduction work completed after
`CURRENT_PROGRESS_AND_NEXT_STEPS_20260314.md`.

This pass was intentionally limited to repo hygiene:

- no training changes
- no GPU-dependent execution work
- no experiment reruns
- no artifact regeneration

## Final Position

The repo now has a much narrower operational surface:

- grouped script paths are canonical
- top-level `scripts/` executable compatibility wrappers are retired
- historical training and operator shell entrypoints were downgraded into
  `scripts/legacy/`
- `src/pipeline` flat import compatibility was reduced to a small documented set

In practice, the maintained grouped script surface is now:

- `scripts/pipeline/`
- `scripts/maintenance/`
- `scripts/experiments/`

Top-level `scripts/` should be treated as documentation-only surface, not an
entrypoint layer.

`scripts/legacy/` remains present as a historical/manual reference surface, not
as an active runtime layer.

## Completed Cleanup

### 1. Canonical `scripts/` Surface

Canonical project entrypoints now live only under grouped directories such as:

- `scripts/pipeline/smoke_phase2_matrix_run.py`
- `scripts/pipeline/smoke_phase23_run.py`
- `scripts/maintenance/audit_runs_retention.py`
- `scripts/experiments/phase3_benchmark_common.py`

New automation, docs, and tests should reference grouped canonical paths.

Separate note:

- `scripts/maintenance/codex_autopush.sh` remains useful as an operator helper,
  but it is not part of the pipeline runtime contract

### 2. Legacy Script Downgrade

Training-era and operator-era wrappers that are still worth preserving were
moved under `scripts/legacy/` instead of remaining on the active path:

- `run_real_pipeline.sh`
- `run_real_pipeline_when_gpu_ready.sh`
- `run_phase3_final_optuna.sh`
- `check_phase2_progress.sh`
- `check_phase3_final_optuna_status.sh`
- `monitor_phase3_final_optuna.sh`
- `monitor_best_models_real.sh`
- `watch_phase2_health.sh`
- `resume_phase3_scale_probe_tcn.py`

These are preserved for historical reference and occasional manual inspection,
not as the current project contract.

### 3. Top-Level Wrapper Removal

The old compatibility layer of executable files directly under `scripts/` has
been removed.

This eliminates duplicate invocation surfaces such as:

- top-level wrapper path
- grouped canonical path

and leaves the grouped directories as the single maintained source of truth.

### 4. `src/pipeline` Alias Reduction

Legacy flat imports are now compatibility-only and are handled centrally in
`src/pipeline/__init__.py`.

The remaining documented alias set is:

- `src.pipeline.phase23_report_payloads`
- `src.pipeline.phase23_runtime_payloads`
- `src.pipeline.phase4_result_types`
- `src.pipeline.phase4_paper_helpers`
- `src.pipeline.phase4_payloads`
- `src.pipeline.phase4.paper_helpers`
- `src.pipeline.phase4.payloads`

Repo-internal code should import canonical subpackage modules instead:

- `src.pipeline.phase3.*`
- `src.pipeline.phase4.*`

`phase23` should now be read as a narrow compatibility label, not as a live
architectural stage boundary.

### 5. Tests And Docs Moved To Canonical Paths

Targeted repo-internal references were updated to match the new layout.

Examples:

- smoke coverage now loads `scripts/pipeline/smoke_phase23_run.py`
- payload tests were renamed to `tests/test_phase3_report_payloads.py` and
  `tests/test_phase3_runtime_payloads.py`
- Phase 4 tests now prefer canonical `src.pipeline.phase4.*` imports instead of
  old flat aliases

## Current Canonical Rules

Use these rules going forward:

1. Put new script entrypoints under a grouped directory, not directly under
   `scripts/`.
2. Put new implementation modules under `src/pipeline/common/`,
   `src/pipeline/phase2/`, `src/pipeline/phase3/`, or `src/pipeline/phase4/`.
3. Do not add new flat `phase23_*` or `phase4_*` compatibility files under
   `src/pipeline/`.
4. Keep legacy imports limited to the documented compatibility set above.
5. Use dedicated compatibility tests when an alias must remain; do not spread
   legacy imports back into normal repo code.

## Intentionally Preserved

The following were intentionally not reopened:

- training logic and training orchestration
- GPU-ready shell flows as active entrypoints
- existing experiment outputs and historical results
- the user-facing root note
  `SCRIPTS_ARCHITECTURE_STATUS_AND_NEXT_STEPS_20260314.md`

That root note remains useful as session history, but this document supersedes
it as the current closure snapshot for this cleanup pass.

## Validation

Targeted regression command used for this cleanup:

```bash
./.phase3-py311/bin/pytest -q \
  tests/test_smoke_pipeline.py \
  tests/test_phase3_benchmark_common.py \
  tests/test_phase3_report_payloads.py \
  tests/test_phase3_runtime_payloads.py \
  tests/test_pipeline_legacy_aliases.py \
  tests/test_phase4_payload_builders.py \
  tests/test_phase4_local_lean_sanity.py \
  tests/test_phase4_physical_friction_calibration.py \
  tests/test_phase4_runtime_helpers.py \
  tests/test_phase4_trial_runners.py \
  tests/test_phase4_profile_loading.py \
  tests/test_phase4_paper_helpers.py \
  tests/test_phase4_calibration_action.py \
  tests/test_phase4_friction_real_helpers.py \
  tests/test_phase4_four_track_real_modules.py \
  tests/test_matrix_run.py
```

Result:

```text
81 passed
```

Additional alias-focused regression also passed after reducing the compatibility
map.

## What Not To Reopen

Unless a concrete operational need appears, do not restart:

- broad script-surface refactors
- new wrapper proliferation
- expansion of the flat `src/pipeline` alias family
- training reruns just to validate architecture cleanup
- GPU-dependent pipeline execution in the current environment
