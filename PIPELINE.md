# Pipeline

This is the operational guide for running the active Phase 2 / Phase 3 / Phase 4 workflow.

For the compact current-state summary and directory vocabulary, pair this file
with:

- `docs/CURRENT_CONTRACT.md`
- `docs/REPO_GLOSSARY.md`

Use this file when the question is:

- what is the active phase order
- which config / runner pair is the official entry for a stage
- which config family is current vs release-only vs recovery-only
- what the current Phase 2 / 3 / 4 stage rules are

Do not use this file as the primary source for:

- artifact lineage and payload roots
- model-registry semantics
- alignment-tier admission rules

For those, prefer:

- `ARTIFACTS.md`
- `docs/MODEL_ZOO.md`
- `docs/ALIGNMENT.md`
- `docs/OPERATOR_RUNBOOK.md`

## Quick Routes

### If you want to run the active stack

Read in this order:

1. `README.md`
2. `PIPELINE.md`
3. `ARTIFACTS.md`

Then go straight to:

- `## Active Phase Order`
- `## Active Config Families`
- `## Current Stage Rules`

### If you want to inspect the current live chain without rerunning anything

This file alone is not enough. Pair it with:

- `ARTIFACTS.md`
- `docs/CURRENT_CONTRACT.md`
- `docs/OPERATOR_RUNBOOK.md`

### If you want model or admission semantics

Start from:

- `docs/MODEL_ZOO.md`
- `docs/ALIGNMENT.md`
- `docs/CROSS_ASSET_MIXER.md` when the task is specifically about mixer semantics

## Official Entrypoint

Run the pipeline through `src/train.py`:

```bash
python -m src.train --config <config.yaml>
```

Public runner names remain stable and are resolved by `src/train.py` via `src/runners/*.py`.

## Active Phase Order

| Stage | Runner / Config | Purpose | Primary Legacy Output |
| --- | --- | --- | --- |
| Phase 2 matrix | `matrix_18_sac` / `conf/train/matrix_18_sac_real.yaml` | screen the fixed 18 baseline variants | `runs/matrix/<run_id>/matrix_report.json` |
| Phase 2 baseline promotion | `extract_baseline_models` / `conf/train/extract_baseline_models.yaml` | promote the Phase 2 baseline set for Phase 3 | `baseline_models/baseline_report.json` |
| Phase 3 auto-iteration | `structural_auto_iteration` / `conf/train/structural_auto_iteration_real.yaml` | CV screening around promoted baselines | `runs/auto_iteration/<run_id>/auto_iteration_report.json` |
| Phase 3 final Optuna | `final_optuna_tuning` / `conf/train/final_optuna_tuning_real.yaml` | tune finalists and promote winners | `runs/final_optuna/<run_id>/final_optuna_report.json`, `best_models/best_models_report.json` |
| Phase 4 LEAN sanity | `phase4_lean_sanity_real` / `conf/train/phase4_lean_sanity_real.yaml` | verify local vs true LEAN reconciliation | `runs/reports/<run_id>/lean_sanity_real_report.json` |
| Phase 4 friction calibration | `phase4_friction_calibration_real` / `conf/train/phase4_friction_calibration_real.yaml` | lock execution/friction parameters | `runs/friction_calibration/<run_id>/friction_report.json` |
| Phase 4 locked final | `phase4_four_track_lean_final_real` / `conf/train/phase4_four_track_lean_final_real.yaml` | run the locked blind-window final and write `FINAL_LOCK.json` | `runs/reports/<run_id>/track_report.json` |
| Phase 4 paper | `phase_b_paper_trading` / `conf/train/phase_b_paper_trading.yaml` | continue the locked winner into paper-style replay | `runs/paper_trading/<run_id>/phase_b_paper_trading_report.json` |
| Phase 4 production report | `phase4_production_report_real` / `conf/train/phase4_production_report_real.yaml` | generate the final production-facing report bundle | `runs/reports/<run_id>/production_report.json` |
| Phase 4 external benchmark report | `phase4_external_benchmark_report_real` / `conf/train/phase4_external_benchmark_report_real.yaml` | generate the formal external `^OEX` / `OEF` comparison bundle | `runs/reports/<run_id>/external_benchmark_report.json` |

Operational reading rule:

- this table answers "what do we run now"
- `ARTIFACTS.md` answers "where does the truth land after it runs"
- `docs/CURRENT_CONTRACT.md` answers "which of those surfaces are active control-plane truth"

## Active Config Families

Prefer these configs unless the task is explicitly about recovery or historical replay.

- Phase 2:
  - `conf/train/matrix_18_sac_real.yaml`
  - `conf/train/extract_baseline_models.yaml`
- Phase 3:
  - `conf/train/structural_auto_iteration_real.yaml`
  - `conf/train/final_optuna_tuning_real.yaml`
- Phase 4:
  - `conf/train/phase4_lean_sanity_real.yaml`
  - `conf/train/phase4_friction_calibration_real.yaml`
  - `conf/train/phase4_four_track_lean_final_real.yaml`
  - `conf/train/phase_b_paper_trading.yaml`
  - `conf/train/phase4_production_report_real.yaml`
  - `conf/train/phase4_external_benchmark_report_real.yaml`

Special-purpose operational release variants live under:

- `conf/release/phase3/final_optuna_deploy_only_real.yaml`
- `conf/release/phase3/final_optuna_deploy_only_window_real.yaml`

Historical recovery / resume configs live under:

- `archive/conf/recovery/phase3/`

Compatibility note:

- old `conf/train/*deploy_only*` and `conf/train/*resume*` paths remain thin wrappers
- prefer `conf/release/` for current release-only configs
- prefer `archive/conf/recovery/` for historical recovery / repair entrypoints

Quick interpretation:

- `conf/train/` is the default active workflow surface
- `conf/release/phase3/` is for narrow operator-facing release flows
- `archive/conf/recovery/phase3/` is for historical repair / resume tasks, not for normal daily execution

## Current Stage Rules

Use this section to answer "what is currently enabled or disabled by contract", not "what is theoretically implemented somewhere in code".

### Phase 2

- REAL-mode `matrix_18_sac` no longer treats the old full Cartesian sweep as the
  default contract.
- The active default is the two-stage reduction introduced in
  `conf/train/matrix_18_sac_real.yaml`:
  - Stage A: pilot logit-scale selection on one reference variant
  - Stage B: fixed-scale comparison across the full 18-variant baseline set
- Current default cost is `9 + 18 = 27` trials, rather than the older
  `18 x 3 x 3 = 162` trial interpretation.
- The old full-grid behavior survives only as a compatibility fallback when the
  reduction path is explicitly disabled; treat that as historical/non-default.

### Phase 3

- The official Phase 3 roster is loaded only from `conf/exec/rl_candidates.yaml`.
- With the current default `enabled_statuses: [implemented]`, the active Phase 3
  keys are:
  - `diffusion_q1` (runtime alias of `diffusion_ql`)
  - `idql`
  - `sac`
  - `ppo`
- `dtql` remains implemented in code, but it is not in the current formal Phase
  3 roster or default scheduling path.
- Current REAL configs pin the default Phase 3 mapping scale to:
  - `logit_scale = 2.0`
  - `cash_scale = 1.0`
- That means the current REAL path disables Phase 3-1 `scale_probe` by default.
  If a future rerun re-enables it, the handoff surface remains
  `runs/auto_iteration/<run_id>/auto_iteration_report.json`.
- Current REAL `structural_auto_iteration` runs with a screening-only artifact
  policy:
  - CV folds, summaries, registries, and leaderboards remain the ranking truth
  - per-trial deploy checkpoints are not the default Phase 3-1 output
  - `checkpoint_path = null` is a legal completed-trial state for
    screening-only trials
- Current REAL `final_optuna_tuning` remains responsible for best-trial deploy
  checkpoint materialization and promotion into `best_models/`.
- The explicit Phase 3-2 deploy window is tracked in:
  - `best_models/phase3_2_deploy_window.json`
- Current REAL Phase 3 diffusion scheduling keeps the full structural manifest
  materialized, but uses a progressive execution policy by default:
  - run diffusion `structural_id=1` for all active diffusion groups
  - run `structural_id=2` only for the top 50%
  - run `structural_id=3` only for the top 4
- Current REAL `structural_auto_iteration` persists stable structural and trial
  artifacts under the run root, including:
  - `structural_specs_manifest.json`
  - `trial_registry.json`
  - per-trial `trial_spec.json`, `trial_state.json`, `trial_summary.json`
  - fold summaries under `folds/`
  - leaderboard bundles under `leaderboards/`
- Current REAL `final_optuna_tuning` also persists stable finalist trial roots:
  - `runs/final_optuna/<run_id>/finalists/<finalist_id>/trials/trial_<id>/`
  - plus a top-level `trial_registry.json`
- For daily inspection of these artifacts rather than rerunning Phase 3, use
  `docs/OPERATOR_RUNBOOK.md`.

### Phase 4

- Phase 4 is not another model-search stage; it is the execution / validation / reporting surface for promoted winners.
- The usual operational sequence is:
  - LEAN sanity
  - friction calibration
  - locked final
  - paper continuation
  - production report
- Current Phase 4 promoted metadata and report pointers are tracked under `artifacts/promoted/`.
- For Phase 4 artifact lineage and protected outputs, pair this section with `ARTIFACTS.md`.

## Script Surface

Maintained script implementations now live under grouped paths:

- `scripts/pipeline/`
- `scripts/maintenance/`
- `scripts/experiments/`

Historical/manual wrappers remain under:

- `scripts/legacy/`

Top-level `scripts/*.py` and `scripts/*.sh` compatibility wrappers have been
retired. New automation and docs should reference the grouped paths directly.

For the current canonical mapping, see `scripts/README.md`.

Practical rule:

- use `scripts/pipeline/` for maintained smoke and narrow run wrappers
- use `scripts/maintenance/` for audits, repair, refresh, and retention review
- use `scripts/experiments/` for focused experiment-driving utilities
- use `scripts/legacy/` only when a task is explicitly historical or manual

## Surface Boundaries

Use this rule of thumb when navigating the repo:

| Surface | Meaning |
| --- | --- |
| `src/runners/` | stable public runner names resolved by `src/train.py` |
| `src/pipeline/` | reusable orchestration logic that runners call |
| `scripts/pipeline/` | operator entry scripts for running or smoke-testing the pipeline |
| `scripts/maintenance/` | audit, refresh, retention, and repair utilities |
| `scripts/experiments/` | experiment-driving scripts and focused analysis helpers |
| `experiments/phase*/` | small tracked lineage pointers and run indexes |
| `conf/release/` | non-default operational and release config surface |
| `runs/**` | large run payloads, reports, and historical outputs |
| `artifacts/promoted/` | canonical promoted artifact metadata |
| `runtime/state/phase3/` | canonical active Phase 3 runtime state |

## Canonical Metadata Sidecars

The pipeline now writes lightweight semantic metadata alongside legacy payloads:

- promoted artifact metadata: `artifacts/promoted/`
- active Phase 3 runtime state: `runtime/state/phase3/`
- phase lineage indexes: `experiments/phase2/`, `experiments/phase3/`, `experiments/phase4/`

These canonical metadata layers do not replace legacy payload roots yet; they make lineage and promotion state explicit.

If the task is "which promoted model is active" or "where is the current Phase 3 handoff", switch to `ARTIFACTS.md` or `docs/OPERATOR_RUNBOOK.md` after this section.

## CURRENT.json Semantics

- `experiments/phase2/CURRENT.json`, `experiments/phase3/CURRENT.json`, and `experiments/phase4/CURRENT.json` are tracked pointer files.
- Their timestamps can move when the tracked live-state surface is refreshed from existing canonical payload roots.
- A newer `updated_at_utc` in those files does not by itself mean Phase 2, 3, or 4 was rerun.
- For review rules and refresh commands, see `docs/LIVE_STATE_GIT_POLICY.md`.

## Reading Order

For a new engineer, read in this order:

1. `README.md`
2. `PIPELINE.md`
3. `ARTIFACTS.md`
4. `docs/CURRENT_CONTRACT.md`
5. `docs/REPO_GLOSSARY.md`
6. `ARCHITECTURE.md`
7. `docs/OPERATOR_RUNBOOK.md` if the task is day-to-day inspection, audit, or promoted-model review
8. `docs/LEAN_GUIDE.md` if the task involves LEAN integration
9. `docs/MODEL_ZOO.md` and `docs/ALIGNMENT.md` if the task involves model keys, registry semantics, or formal admission rules

Point-in-time audits and migration/status snapshots are archived under `docs/archive/status/`.
