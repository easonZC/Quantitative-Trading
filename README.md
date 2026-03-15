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
4. `docs/CURRENT_CONTRACT.md`
5. `docs/REPO_GLOSSARY.md`
6. `ARCHITECTURE.md`
7. `docs/CROSS_ASSET_MIXER.md` when the task involves cross-asset mixer semantics or macro late-fusion
8. `docs/LEAN_GUIDE.md` when the task involves LEAN

For the current docs surface and archive layout, see `docs/README.md`.

## Current Operational Surface

- code: `src/`
- configs: `conf/train/`
- canonical promoted metadata: `artifacts/promoted/`
- canonical Phase 3 runtime state: `runtime/state/phase3/`
- lightweight phase lineage: `experiments/phase2/`, `experiments/phase3/`, `experiments/phase4/`
- legacy payload roots still in active use: `baseline_models/`, `best_models/`, `runs/...`

## Naming Surface Map

| Surface | Canonical Role | Not The Same As |
| --- | --- | --- |
| `src/` | reusable Python library code and the public entrypoint | `scripts/` operator wrappers |
| `src/pipeline/` | reusable pipeline orchestration modules | `scripts/pipeline/` run/ops entry scripts |
| `scripts/` | operator-facing shell/Python entrypoints and maintenance tools | `src/` importable library code |
| `scripts/experiments/` | experiment-driving helper scripts and analysis sweeps | `experiments/` tracked phase lineage pointers |
| `experiments/` | small repo-tracked phase indexes such as `phase*/CURRENT.json` | `runs/` large historical payload roots |
| `conf/release/` | special-purpose operator/release config namespace | `conf/train/` default active workflow configs |
| `runs/` | heavy reports, backtest outputs, paper outputs, and history | `artifacts/promoted/` small promoted metadata |
| `artifacts/promoted/` | canonical promoted-model pointer surface | `best_models/` and `baseline_models/` legacy payload mirrors |
| `runtime/state/phase3/` | active Phase 3 control-plane state | `runs/auto_iteration/` and `runs/final_optuna/` payload history |

## Live-State Note

- `experiments/phase*/CURRENT.json` is a tracked pointer layer, not a run payload directory.
- Its `updated_at_utc` field can change when tracked pointers are refreshed, even if no new experiment was run.
- Review these diffs as control-plane pointer updates. See `docs/LIVE_STATE_GIT_POLICY.md`.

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

- Maintained script implementations live under grouped subdirectories in `scripts/`.
- Historical/manual wrappers live under `scripts/legacy/`.
- Top-level `scripts/*.py` and `scripts/*.sh` compatibility wrappers have been retired.
- Historical cleanup planning docs are archived under `docs/archive/repo_cleanup/`.
- Historical status / migration snapshots are archived under `docs/archive/status/`.
