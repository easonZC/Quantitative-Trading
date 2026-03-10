# Quantitative-Trading

End-to-end US equities portfolio research and deployment pipeline for a dynamic S&P 100 universe.

The repo is no longer in the old "single SAC matrix demo" state. The active pipeline is:

1. Phase 2 matrix screening
2. Phase 3 baseline extraction
3. Phase 3-1 structural auto-iteration CV screening
4. Phase 3-2 final Optuna tuning
5. Phase 4 LEAN sanity, friction calibration, final backtest, paper/live-style reporting

The current implementation is driven from `src/train.py` and the `conf/train/*.yaml` runners.

## What Is Current

- `Phase 3-1` is now a pure CV screening stage by default.
  - It runs folds, aggregates ranking metrics, and selects finalists.
  - It does not need to deploy or save a checkpoint for every trial.
- `Diffusion` in Phase 3-1 now uses a progressive structural schedule.
  - Stage 1: all groups run `sid=1`
  - Stage 2: top 50% groups run `sid=2`
  - Stage 3: top groups run `sid=3`
- `Diffusion` Phase 3-1 is continue-on-failure.
  - A single failed trial is isolated into `trial_state.json` and `trial_registry.json`
  - The full runner does not abort on one worker exception
- `PatchTST` legality is enforced before expensive tuning in Phase 3-2.
- `Phase 3-2` uses real Optuna with TPE sampling and fold-based pruning.

The main contract changes are documented in:

- [docs/PHASE3_OVERRIDE_20260305.md](docs/PHASE3_OVERRIDE_20260305.md)
- [docs/PHASE3_STATUS_20260308.md](docs/PHASE3_STATUS_20260308.md)
- [docs/PHASE3_DIFFUSION_PROGRESSIVE_SCHEDULE_20260309.md](docs/PHASE3_DIFFUSION_PROGRESSIVE_SCHEDULE_20260309.md)

## Current Reference Snapshot

Reference Phase 3-1 run:

- run id: `20260308-120421`
- path: `runs/auto_iteration/20260308-120421`
- status: `48 / 48 completed`
  - `36` non-diffusion trials
  - `12` diffusion trials under the progressive schedule

Current Phase 3-2 entrants from that run:

- `PatchTST-Attn-EntmaxHard + diffusion_ql`
- `Mamba-DeepSets-EntmaxHard + diffusion_ql`
- `PatchTST-Attn-EntmaxHard + sac`
- `Mamba-DeepSets-EntmaxHard + sac`

The selection source of truth is:

- `runs/auto_iteration/<run_id>/auto_iteration_report.json`
- `runs/auto_iteration/<run_id>/trial_registry.json`
- `runs/auto_iteration/<run_id>/leaderboards/`

## Pipeline Overview

### Phase 2: Matrix Screening

Runner:

- `conf/train/matrix_18_sac_real.yaml`

Purpose:

- evaluate the fixed `3 x 3 x 2` architecture matrix
- rank encoder + mixer + execution mapping combinations
- produce the baseline report used by Phase 3

Key output:

- `runs/matrix/<run_id>/matrix_report.json`

### Phase 3: Baseline Extraction

Runner:

- `conf/train/extract_baseline_models.yaml`

Purpose:

- read the Phase 2 matrix report
- extract one baseline per architecture family
- write the baseline manifest consumed by Phase 3-1

Key output:

- `baseline_models/`
- baseline report referenced by `auto_iteration.baseline_report_path`

### Phase 3-1: Structural Auto-Iteration

Runner:

- `conf/train/structural_auto_iteration_real.yaml`

Purpose:

- search structural variants around the selected baselines
- evaluate each trial on CV folds
- rank trials using aggregated fold metrics
- select 2 diffusion finalists and 2 non-diffusion finalists

Current behavior:

- screening-only by default
- scale probe is still supported
- diffusion uses progressive structural scheduling
- diffusion supports continue-on-failure, retryable OOM fallback, and explicit registry semantics

Important outputs:

- `runs/auto_iteration/<run_id>/auto_iteration_report.json`
- `runs/auto_iteration/<run_id>/trial_registry.json`
- `runs/auto_iteration/<run_id>/leaderboards/`
- `runs/auto_iteration/<run_id>/trials/.../trial_state.json`
- `runs/auto_iteration/<run_id>/trials/.../trial_summary.json`

### Phase 3-2: Final Optuna Tuning

Runner:

- `conf/train/final_optuna_tuning_real.yaml`

Purpose:

- tune only the finalists from Phase 3-1
- use real Optuna studies instead of ad hoc random sampling
- prune weak trials early at the fold level
- output final promoted models for downstream Phase 4 use

Current behavior:

- REAL search cap is `search.max_trials_per_model: 15`, and the runner logs the resolved cap before study launch
- TPE sampler is instantiated in code and attached to the study
- fold-based prune has warmup protection and does not prune at fold 1 by default
- PatchTST structural legality is enforced in the suggest/search stage
- CUDA OOM inside the objective is recorded as `failed`, not `pruned`, and the study continues after fail-safe GPU cleanup
- each Optuna trial is screening-only CV by default; deploy/checkpoint training runs only once on the best trial of each finalist

Important outputs:

- `runs/final_optuna/<run_id>/final_optuna_report.json`
- `runs/final_optuna/<run_id>/trial_registry.json`
- `runs/final_optuna/<run_id>/finalists/<finalist_id>/trials/trial_<id>/`
- `best_models/best_models_report.json`

### Phase 4: Deployment-Style Validation

Runners:

- `conf/train/phase4_lean_sanity_real.yaml`
- `conf/train/phase4_friction_calibration_real.yaml`
- `conf/train/phase4_four_track_lean_final_real.yaml`
- `conf/train/phase_b_paper_trading.yaml`
- `conf/train/phase4_production_report_real.yaml`

Purpose:

- reconcile local policy execution with LEAN
- calibrate friction settings
- run final multi-track evaluation
- generate paper/live-style reports from promoted models

Key outputs:

- `runs/lean_sanity/`
- `runs/friction_calibration/`
- `runs/reports/`
- `runs/paper_trading/`

## Ranking And Selection Semantics

Phase 3-1 ranking is based on aggregated fold metrics, not on deploy artifacts.

The effective ordering contract is:

- primary key: `val_score` ascending
- tie-breaks: `val_sharpe` descending, `total_return` descending, then deterministic id keys

Phase 3 reports also persist:

- `val_sharpe_mean`
- `total_return_mean`
- `max_drawdown_mean`
- `turnover_mean`
- hard-filter pass/fail flags for stage gating and real-mode gating

For diffusion progressive runs, `trial_registry.json` distinguishes:

- `pending_scheduled`
- `pending_unscheduled`
- `dropped_by_progressive_schedule`
- `failed_retryable`

That prevents old snapshots such as `3 done / 3 failed / 30 pending` from being misread as "30 more runnable trials".

## Repository Layout

```text
conf/
  train/                 runner configs for phases 2-4
  exec/                  promotion rules, CV folds, active rosters
src/
  envs/                  environment, masks, TS-only normalization
  models/                temporal encoders, mixers, execution mapping logic
  rl_agents/             SAC, PPO, diffusion-family agents, IDQL
  runners/               stage-specific runner wrappers
  train.py               main CLI entry
tests/                   targeted phase and contract tests
docs/                    architecture notes, overrides, runbooks, LEAN docs
runs/                    generated run artifacts
baseline_models/         Phase 3 extracted baselines
best_models/             Phase 3-2 promoted final models
scripts/                 launch, monitor, and benchmark helpers
```

## Setup

Recommended:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

The repo has also been exercised in a local Python 3.11 environment for the current Phase 3 work.

## Main Commands

```bash
# Phase 2 matrix screening
python -m src.train --config conf/train/matrix_18_sac_real.yaml

# Phase 3 baseline extraction
python -m src.train --config conf/train/extract_baseline_models.yaml

# Phase 3-1 structural auto-iteration
python -m src.train --config conf/train/structural_auto_iteration_real.yaml

# Phase 3-2 final Optuna tuning
python -m src.train --config conf/train/final_optuna_tuning_real.yaml

# Phase 4 LEAN sanity
python -m src.train --config conf/train/phase4_lean_sanity_real.yaml

# Phase 4 friction calibration
python -m src.train --config conf/train/phase4_friction_calibration_real.yaml

# Phase 4 final backtest
python -m src.train --config conf/train/phase4_four_track_lean_final_real.yaml

# Phase B paper trading
python -m src.train --config conf/train/phase_b_paper_trading.yaml

# Production-style report
python -m src.train --config conf/train/phase4_production_report_real.yaml
```

Useful helpers:

- `bash scripts/run_real_pipeline.sh`
- `python scripts/monitor_resources.py`
- `bash scripts/check_phase2_progress.sh`
- `python scripts/validate_alignment_patchtst_diffusion.py`

## Important Documents

- [ARCHITECTURE.md](ARCHITECTURE.md)
- [ALIGNMENT.md](ALIGNMENT.md)
- [docs/MODEL_ZOO.md](docs/MODEL_ZOO.md)
- [docs/CROSS_ASSET_MIXER.md](docs/CROSS_ASSET_MIXER.md)
- [docs/LEAN_GUIDE.md](docs/LEAN_GUIDE.md)
- [docs/CODEX_AUTOPILOT_RUNBOOK.md](docs/CODEX_AUTOPILOT_RUNBOOK.md)

## Notes

- This repository is research and engineering code, not investment advice.
- If you are resuming historical work, prefer the phase-specific reports and override docs over old README-era assumptions.
