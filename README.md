# Quantitative-Trading

End-to-end US equities portfolio research and deployment pipeline for a dynamic S&P 100 universe.

The active stack is:

1. Phase 2 matrix screening
2. Phase 2 baseline promotion
3. Phase 3 structural auto-iteration
4. Phase 3 final Optuna tuning
5. Phase 4 LEAN sanity, friction calibration, locked final, paper, and production reporting

The public Python entrypoint is `src/train.py`.

## Read First

For a new engineer, use this order:

1. `README.md`
2. `PIPELINE.md`
3. `ARTIFACTS.md`
4. `ARCHITECTURE.md`
5. `docs/LEAN_GUIDE.md` when the task involves LEAN

## Current Operational Surface

- code: `src/`
- configs: `conf/train/`
- canonical promoted metadata: `artifacts/promoted/`
- canonical Phase 3 runtime state: `runtime/state/phase3/`
- lightweight phase lineage: `experiments/phase2/`, `experiments/phase3/`, `experiments/phase4/`
- legacy payload roots still in active use: `baseline_models/`, `best_models/`, `runs/...`

## Active Configs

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

## Main Commands

```bash
# Phase 2 matrix screening
python -m src.train --config conf/train/matrix_18_sac_real.yaml

# Phase 2 baseline promotion
python -m src.train --config conf/train/extract_baseline_models.yaml

# Phase 3 structural auto-iteration
python -m src.train --config conf/train/structural_auto_iteration_real.yaml

# Phase 3 final Optuna
python -m src.train --config conf/train/final_optuna_tuning_real.yaml

# Phase 4 locked final
python -m src.train --config conf/train/phase4_four_track_lean_final_real.yaml
```

## Notes

- Top-level `scripts/*.py` and `scripts/*.sh` are compatibility wrappers.
- Canonical script implementations live under grouped subdirectories in `scripts/`.
- Historical cleanup planning docs are archived under `docs/archive/repo_cleanup/`.
