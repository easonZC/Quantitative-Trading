# Phase23 Naming And Legacy Entrypoint Audit

Date: `2026-03-15`

## Scope

This pass was limited to naming and entrypoint hygiene:

- no training reruns
- no GPU-dependent execution
- no artifact regeneration
- no change to protected Phase 2 / 3 / 4 lineage assets

## Bottom Line

`phase23` should no longer be interpreted as a live architectural stage.

Current meaning:

- `phase2` = matrix screening and baseline selection
- `phase3` = structural auto-iteration and final Optuna
- `phase23` = legacy compatibility label only

After this pass, the intended remaining `phase23` surface is:

- legacy import aliases:
  `src.pipeline.phase23_report_payloads`,
  `src.pipeline.phase23_runtime_payloads`
- the historical smoke harness name:
  `scripts/pipeline/smoke_phase23_run.py`
- dedicated compatibility / smoke tests
- explanatory docs that record the migration history

The smoke harness keeps the old filename only as a compatibility shell.
Its canonical internal flow and output naming are now Phase 2 specific.

## Entrypoint Position

The repo now has three distinct script roles:

- `scripts/pipeline/`
  - smoke and narrow pipeline wrappers
- `scripts/maintenance/`
  - operational audits, renderers, and utility helpers
- `scripts/legacy/`
  - historical/manual wrappers kept for archaeology, not for active operation

Important clarification:

- `scripts/maintenance/codex_autopush.sh` is an operator helper, not a pipeline
  runtime entrypoint
- `scripts/legacy/run_real_pipeline.sh` and
  `scripts/legacy/run_real_pipeline_when_gpu_ready.sh` are retained historical
  wrappers, not current orchestration surfaces

## Source Cleanup In This Pass

Internal implementation aliases that still used `_phase23_*` naming were
renamed to neutral Phase 3 common-helper names.

This keeps the compatibility label out of active implementation code while
leaving the small supported alias surface intact.

## Guardrail Going Forward

Do not introduce new:

- `phase23_*` module names
- `phase23_*` helper aliases inside `src/`
- script or config names that use `phase23` for new functionality

If a component belongs to one stage, name it after that stage directly.
If a helper is truly cross-stage, use a neutral shared name rather than reviving
`phase23`.
