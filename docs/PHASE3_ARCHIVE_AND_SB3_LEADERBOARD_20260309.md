# Phase 3 Archive + SB3 Leaderboard — 2026-03-09

## 1. Archive check

- Phase 3-1 structural spec persistence:
  - `runs/auto_iteration/<run_id>/structural_specs_manifest.json`
- Phase 3-1 trial registry:
  - `runs/auto_iteration/<run_id>/trial_registry.json`
- Phase 3-1 per-trial state:
  - `runs/auto_iteration/<run_id>/trials/.../trial_spec.json`
  - `runs/auto_iteration/<run_id>/trials/.../trial_state.json`
  - `runs/auto_iteration/<run_id>/trials/.../trial_summary.json`
  - `runs/auto_iteration/<run_id>/trials/.../folds/<fold_id>_summary.json`
- Phase 3-1 leaderboard archive:
  - `runs/auto_iteration/<run_id>/leaderboards/manifest.json`
  - `runs/auto_iteration/<run_id>/leaderboards/all_trials_leaderboard.{json,csv}`
  - `runs/auto_iteration/<run_id>/leaderboards/non_diffusion_leaderboard.{json,csv}`
  - `runs/auto_iteration/<run_id>/leaderboards/diffusion_leaderboard.{json,csv}`
- Phase 3-2 / final Optuna registry:
  - `runs/final_optuna/<run_id>/trial_registry.json`
  - `runs/final_optuna/<run_id>/finalists/<finalist_id>/trials/trial_<id>/trial_{spec,state,summary}.json`

## 2. Verified current SB3-first run

- Run dir:
  - `runs/auto_iteration/20260308-120421`
- Verified files:
  - `runs/auto_iteration/20260308-120421/structural_specs_manifest.json`
  - `runs/auto_iteration/20260308-120421/trial_registry.json`
  - `runs/auto_iteration/20260308-120421/auto_iteration_report.json`
  - `runs/auto_iteration/20260308-120421/champions_report.json`
  - `runs/auto_iteration/20260308-120421/leaderboards/manifest.json`
  - `runs/auto_iteration/20260308-120421/leaderboards/all_trials_leaderboard.csv`
  - `runs/auto_iteration/20260308-120421/leaderboards/non_diffusion_leaderboard.csv`

## 3. Current SB3 leaderboard snapshot

### 3.1 Top 10 overall trials

| Rank | Variant | Algo | SID | Val Score | Sharpe | Return | MaxDD | Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | PatchTST-Attn-EntmaxHard | sac | 2 | 26.0 | 1.159 | 0.189 | 0.168 | 0.017 |
| 2 | Mamba-DeepSets-EntmaxHard | sac | 1 | 27.0 | 1.181 | 0.200 | 0.144 | 0.047 |
| 3 | Mamba-DeepSets-EntmaxHard | sac | 5 | 37.0 | 1.109 | 0.193 | 0.182 | 0.019 |
| 4 | TCN-DeepSets-EntmaxHard | sac | 3 | 38.0 | 0.912 | 0.139 | 0.156 | 0.021 |
| 5 | PatchTST-Attn-EntmaxHard | sac | 5 | 41.0 | 0.874 | 0.152 | 0.158 | 0.017 |
| 6 | Mamba-DeepSets-EntmaxHard | sac | 2 | 45.0 | 0.903 | 0.160 | 0.164 | 0.035 |
| 7 | TCN-DeepSets-EntmaxHard | ppo | 3 | 45.0 | 0.900 | 0.119 | 0.183 | 0.005 |
| 8 | Mamba-DeepSets-EntmaxHard | sac | 4 | 46.0 | 0.875 | 0.121 | 0.153 | 0.017 |
| 9 | TCN-DeepSets-EntmaxHard | sac | 1 | 54.0 | 0.786 | 0.126 | 0.171 | 0.017 |
| 10 | TCN-DeepSets-EntmaxHard | sac | 2 | 56.0 | 0.983 | 0.100 | 0.174 | 0.031 |

### 3.2 Per family best-of summary

| Family | Algo | Pass Rate | Best SID | Best Val Score | Best Sharpe | Best Return | Best MaxDD | Best Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PatchTST-Attn-EntmaxHard | sac | 6/6 | 2 | 26.0 | 1.159 | 0.189 | 0.168 | 0.017 |
| Mamba-DeepSets-EntmaxHard | sac | 6/6 | 1 | 27.0 | 1.181 | 0.200 | 0.144 | 0.047 |
| TCN-DeepSets-EntmaxHard | sac | 6/6 | 3 | 38.0 | 0.912 | 0.139 | 0.156 | 0.021 |
| TCN-DeepSets-EntmaxHard | ppo | 2/6 | 3 | 45.0 | 0.900 | 0.119 | 0.183 | 0.005 |
| Mamba-DeepSets-EntmaxHard | ppo | 3/6 | 2 | 62.0 | 0.755 | 0.125 | 0.194 | 0.007 |
| PatchTST-Attn-EntmaxHard | ppo | 2/6 | 1 | 97.0 | 0.532 | 0.089 | 0.178 | 0.242 |

## 4. Takeaways

- SB3 archive is in good shape for resume and post-hoc review.
- Current SB3-first leaders are still SAC-dominated.
- Diffusion Phase 3-1 will use the same manifest / registry / leaderboard archive schema once launched, so later comparison stays consistent.

## 5. Locked non-diffusion finalists

- Based on the grouped / de-duplicated SB3 review by `(variant + algorithm)`, the official non-diffusion finalists candidates are locked to:
  - `PatchTST-Attn-EntmaxHard + SAC`
  - `Mamba-DeepSets-EntmaxHard + SAC`
- This is a manual Phase 3 governance decision:
  - it does **not** rewrite any existing run artifacts
  - it does **not** add any extra SB3 finalists
  - diffusion will later compete only for the `2 diffusion finalist slots`
