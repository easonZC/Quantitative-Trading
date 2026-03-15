**Read-Only**
- I only scanned the repository/workspace and inspected files. No files were modified.

**Execution addendum**
- this audit captured the workspace before several later cleanup steps
- later cleanup waves removed the former `docs/Lean/` duplicate mirror, removed
  `repo_catalog/`, and moved root config namespaces to `conf/release/phase3/`
  and `archive/conf/recovery/phase3/`

**Executive Summary**
- The source/config layer is usable, but the workspace layer is carrying too much historical and generated state.
- The biggest structural problems at audit time were `src/train_impl.py`, duplicated LEAN trees (`Lean/` and the later-removed `docs/Lean/`), mixed artifact/cache/log/report locations under `runs/`, and timestamp-only run naming.
- Experiment traceability exists, but it depends on following JSON pointers across multiple directories, and those pointers are polluted by mixed absolute roots (`/workspace/...` and `/root/autodl-tmp/...`).
- For agentic coding, ignored local clutter still matters because search/index tools will still see it unless explicitly pruned.

**1. Repository Tree**
Below is a condensed display of the scanned tree to depth `<= 4`. Repetitive vendor/data leaves are collapsed with `...`.

```text
.
├── ARCHITECTURE.md
├── README.md
├── requirements.txt
├── pytest.ini
├── .gitignore
├── .gitmodules
├── src/
│   ├── backtest/quantconnect/sanity.py
│   ├── data/offline_dataset.py
│   ├── envs/{masks.py,stock_env.py,ts_normalizer.py}
│   ├── metrics/{ledger.py,portfolio.py,scoring.py,trading.py}
│   ├── models/
│   │   ├── encoders/{base_temporal_encoder.py,gated_conv_gru_encoder.py,mamba_ssm_encoder.py,patchtst_encoder.py,tcn_encoder.py}
│   │   ├── fusion/__init__.py
│   │   ├── heads/base_policy_head.py
│   │   └── mixers/{attention_mixer.py,base_cross_asset_mixer.py,deepsets_mixer.py,identity_mixer.py}
│   ├── policies/{base.py,registry.py,sb3_ppo.py,sb3_sac.py}
│   ├── rl_agents/{base.py,diffusion_bc_proxy.py,diffusion_ql.py,diffusion_ql_proxy.py,dtql.py,edp.py,fast_sac.py,idql.py,idql_mid.py}
│   ├── runners/{phase2_matrix.py,phase3_auto_iteration.py,phase3_final_optuna.py,phase4_four_track.py,phase4_four_track_lean_final_real.py,phase4_friction_calibration_real.py,phase4_lean_sanity_real.py,phase4_paper.py,phase4_production_report.py,phase4_production_report_real.py}
│   ├── train.py
│   └── train_impl.py
├── conf/
│   ├── bt/
│   ├── data/{sp100_adj.yaml,sp100_phase_b_raw.yaml,tiny_synth.yaml}
│   ├── env/{eod_real.yaml,eod_smoke.yaml,intraday_baseline.yaml,pseudo_moc_baseline.yaml}
│   ├── exec/{baseline_report_phase3_active.json,cv_folds.yaml,friction_grid.yaml,lean_local.yaml,moomoo_fee.yaml,price_stage_b.yaml,promotion_rules.yaml,rl_candidates*.yaml}
│   ├── model/{matrix_core.yaml,tcn_baseline.yaml}
│   ├── model_alignment.yaml
│   └── train/{extract_baseline_models.yaml,final_optuna*.yaml,matrix_18_sac_real.yaml,phase4*.yaml,phase_b_paper_trading.yaml,structural_auto_iteration*.yaml}
├── data/
│   ├── base/ohlcv/{adj,raw}
│   ├── base/{sp100_constituents_history.parquet,sp100_superset_cleaned.csv}
│   ├── benchmark/{OEF.csv,benchmark_oex.parquet}
│   ├── features/macro/merged_macro_features.parquet
│   ├── intraday/{adj,raw}
│   ├── lean/Data/{alternative,equity,market-hours,symbol-properties}
│   └── backups/{Other_backup,data_backup,scripts_backup}
├── runs/
│   ├── analysis/{delta_exec_...,paper_vs_truelean_...,regime_diagnostic_...}
│   ├── auto_iteration/<timestamp>/
│   ├── cache/{env_prepared,phase2_env_prepared}
│   ├── final_optuna/<timestamp>/
│   ├── friction_calibration/<timestamp>/
│   ├── history/<timestamp[-suffix]>/
│   ├── launcher_logs/*.log
│   ├── lean_sanity/<timestamp>/
│   ├── logs/*.log
│   ├── loop_sessions/<timestamp>/
│   ├── matrix/<timestamp>/
│   ├── paper_trading/<timestamp>/
│   ├── reports/<timestamp>/
│   ├── sensitivity/{exec_limits...,exec_tuning_grid...,force_exposure...}
│   └── tmp/phase3_efficiency_20260308/
├── scripts/{benchmark_phase3_*.py,check_*.sh,codex_autopush.sh,convert_intraday_raw_to_qc_daily.py,exec_sensitivity_true_lean.py,execution_tuning_*.py,force_exposure_experiment.py,monitor_*.sh,monitor_resources.py,resume_phase3_scale_probe_tcn.py,run_*.sh,validate_alignment_patchtst_diffusion.py,watch_phase2_health.sh}
├── tests/test_*.py
├── baseline_models/{*.pth,baseline_report.json}
├── best_models/{*.pth,best_models_report.json,phase3_2_deploy_window.json}
├── Lean/...
├── docs/{ALIGNMENT.md,CODEX_AUTOPILOT_RUNBOOK.md,CROSS_ASSET_MIXER.md,LEAN_GUIDE.md,Lean/...}
├── logs/{*.log,*.pid,0;276;0c/...}
├── backups/{*.tar.gz,*.sha256,*_manifest.txt}
├── tools/{make_context_pack.sh,run_agent_loop.sh}
├── .phase3-py311/...
├── .ipynb_checkpoints/
└── .vscode/
```

**2. Directory Audit**
- `src/`: contains the real Python codebase. Role is canonical source. This is consistent with a normal ML/RL repo, but orchestration is overly centralized in `src/train_impl.py`.
- `conf/`: contains layered configs for data/env/exec/model/train. Role is mostly static configuration, which is correct, but `conf/exec/baseline_report_phase3_active.json` is runtime artifact/state, not config.
- `data/`: canonical datasets are mostly organized well by `base/`, `intraday/`, `features/`, `benchmark/`, and `lean/`. The problem is `data/backups/`, which contains scripts and markdown, so `data/` no longer means “canonical data only”.
- `runs/`: contains experiments, reports, caches, logs, sensitivity analysis, tmp files, and historical leftovers. This is the most overloaded directory in the repo and is not consistent with a clean experiment layout.
- `scripts/`: contains a mix of official pipeline wrappers, monitoring shells, one-off benchmarks, repair utilities, and historical experiment helpers. Responsibilities are mixed.
- `tests/`: broad phase-oriented and component-oriented tests. This is consistent and one of the cleaner parts of the repo.
- `docs/`: at audit time, markdown documentation plus a large LEAN code copy
  under `docs/Lean/`. That was not consistent; `docs/` should not also behave
  like a vendored code root.
- `Lean/`: actual LEAN submodule. This is a reasonable vendor/dependency directory; `.gitmodules` confirms it is the intended submodule.
- `baseline_models/`: promoted Phase 2 baseline checkpoints plus `baseline_report.json`. Semantically useful, but this is really a promoted artifact area, not source.
- `best_models/`: promoted winner checkpoints plus `best_models_report.json`. Same comment as `baseline_models/`.
- `logs/`: active logs, pid files, logpath files, plus a malformed-looking subdirectory `logs/0;276;0c`. This overlaps with `runs/logs/` and `runs/launcher_logs/`.
- `backups/`: tarball archives of runs/logs. This is an archive area, not source. It overlaps conceptually with `data/backups/`.
- `tools/`: small operational/agent scripts. Fine, but separate from the ML pipeline itself.
- `.phase3-py311/`, `.ipynb_checkpoints/`, `.vscode/`: local workspace noise. They are ignored in `.gitignore`, but they still increase agent/search noise.

Directories whose names no longer match real usage:
- `docs/Lean/`: at audit time, not docs; it was a second LEAN code tree.
- `data/backups/`: not just data backups; it includes scripts and docs.
- `runs/reports/`: not only human-facing reports; it also stores generated algorithms and per-track runtime artifacts.
- `conf/exec/baseline_report_phase3_active.json`: not execution config; it is active artifact state.
- `src/runners/phase4_paper.py`: wrapper name says “phase4”, but the runner contract is actually `phase_b_paper_trading`.

There is no top-level `analysis/`, `reports/`, or `notebooks/`. In practice, analysis/reporting lives under `runs/`.

**3. Experiment Artifact Management**
- `runs/` is about `45G` locally.
- `runs/final_optuna/` is about `36G`, mostly `.npz`.
- `runs/auto_iteration/` is about `7.5G`, also mostly `.npz` and `.pt`.
- `runs/sensitivity/` is about `649M`.
- `runs/reports/` is about `162M`.

`runs/` currently mixes:
- experiment outputs
- long-lived reports
- sensitivity studies
- caches
- logs
- tmp utilities
- loop session logs
- history snapshots

That directly harms reproducibility and human inspection.

Timestamp-only naming:
- Yes in `runs/auto_iteration/`, `runs/final_optuna/`, `runs/friction_calibration/`, `runs/paper_trading/`, and much of `runs/reports/`.
- Meaning is usually not inferable from the directory name alone.
- `runs/sensitivity/` is better because it uses semantic prefixes like `exec_tuning_grid_...` and `force_exposure_...`.

Problems with pure date-based naming:
- You cannot tell phase, model family, benchmark, or intent from the name.
- Resuming or comparing runs requires opening manifest JSONs.
- It encourages hard-coded resume configs like `conf/train/structural_auto_iteration_real_resume_diffusion_20260308_120421.yaml`.
- It is poor for agentic tooling because the file path itself carries little meaning.

Can a human determine lineage?
- Which run produced a given promoted model: partially yes, by following JSON manifests such as `baseline_models/baseline_report.json:18` and `best_models/best_models_report.json:47`.
- Which run is the current winner: partially yes, because `runs/reports/20260312-025222/FINAL_LOCK.json:5` marks a locked final report.
- Which runs correspond to Phase 2 / Phase 3 / Phase 4: only partially. Parent folders help, but `runs/history/` and `runs/tmp/` mix eras and purposes.
- Which runs correspond to model families: only partially. This is clearer inside artifact filenames and sensitivity subdirs, not in major run roots.

Traceability positives:
- `baseline_models/baseline_report.json`
- `best_models/best_models_report.json`
- `runs/reports/20260312-025222/track_report.json`
- `runs/reports/20260312-025222/FINAL_LOCK.json`

Traceability weaknesses:
- Absolute paths are embedded everywhere.
- Old and new roots are mixed: `/workspace/Quantitative-Trading/...` in `baseline_models/baseline_report.json:18` and `conf/exec/baseline_report_phase3_active.json:18`, but `/root/autodl-tmp/Quantitative-Trading/...` in `best_models/best_models_report.json:47`.
- This makes artifacts less portable and harder to replay on another machine.

Analysis/report duplication is real:
- `runs/analysis/` has diagnostic outputs.
- `runs/sensitivity/` has large analysis-style sweeps.
- `runs/reports/` contains report bundles and generated replay code.
- `runs/tmp/` contains benchmark utilities and scratch outputs.
- This means “analysis” is not a single place.

**4. Data File Organization**
What is good:
- `data/base/ohlcv/{adj,raw}` cleanly separates adjusted and raw OHLCV.
- `data/intraday/{adj,raw}` is similarly separated.
- `data/features/macro/merged_macro_features.parquet` gives macro its own area.
- `data/benchmark/` is separate from training data.
- `data/lean/Data/` is clearly LEAN runtime data.

What is not good:
- `data/backups/` mixes datasets, scripts, markdown notes, and a LEAN-like backup subtree.
- `data/backups/scripts_backup/` contains Python scripts in the data directory.
- `data/backups/Other_backup/` contains docs like `AGENT_STATE.md` and `MODEL_ZOO.md`.
- `data/backups/data_backup/goog_debug.csv` looks like a temporary/debug artifact living in a permanent area.
- There are backup duplicates of canonical data such as `sp100_constituents_history.parquet` and macro-related parquet files.

Verdict:
- Canonical data organization is decent.
- Archive/backup pollution inside `data/` is a real structural problem.

**5. Code File Size And Modularity**
Largest Python files in `src/`:

| File | LOC | Audit verdict |
|---|---:|---|
| `src/train_impl.py` | 22196 | Critical monolith |
| `src/envs/stock_env.py` | 1308 | Too large, mixed responsibilities |
| `src/backtest/quantconnect/sanity.py` | 376 | Moderate, acceptable for now |
| `src/rl_agents/diffusion_ql.py` | 522 | Moderate, acceptable |
| `src/rl_agents/idql.py` | 493 | Moderate, acceptable |
| `src/rl_agents/idql_mid.py` | 399 | Moderate, acceptable |
| `src/data/offline_dataset.py` | 306 | Moderate, acceptable |

`src/train_impl.py` is the main structural issue:
- It has `294` top-level functions and `12` top-level classes.
- It contains multiple phase runners in one file: `run_matrix_18_sac` at `src/train_impl.py:6258`, `run_structural_auto_iteration` at `src/train_impl.py:11391`, `run_final_optuna_tuning` at `src/train_impl.py:14603`, `run_phase4_four_track_lean_final_real` at `src/train_impl.py:20402`, `run_phase_b_paper_trading` at `src/train_impl.py:21232`, and `run_phase4_production_report_real` at `src/train_impl.py:21809`.
- It appears to hold config loading, run dispatch support, training loops, evaluation, friction calibration, LEAN replay, and report generation.
- This is hard to maintain because any change risks cross-phase regression.

`src/envs/stock_env.py` is the second split candidate:
- `StockEnv` starts at `src/envs/stock_env.py:53`.
- It handles reset/step logic at `src/envs/stock_env.py:297` and `src/envs/stock_env.py:339`.
- It also handles data preparation and caching at `src/envs/stock_env.py:424`, `src/envs/stock_env.py:477`, `src/envs/stock_env.py:507`, `src/envs/stock_env.py:556`, `src/envs/stock_env.py:632`.
- It loads macro at `src/envs/stock_env.py:777`.
- It maps actions and execution logic at `src/envs/stock_env.py:813`, `src/envs/stock_env.py:865`, `src/envs/stock_env.py:913`, `src/envs/stock_env.py:945`.
- It computes fees and NAV at `src/envs/stock_env.py:1035`, `src/envs/stock_env.py:1069`, `src/envs/stock_env.py:1082`.
- That is too many responsibilities for one environment file.

A subtle architectural smell:
- `src/train.py` is a clean dispatcher, but the `src/runners/*.py` files are only 9–11 line wrappers. The apparent modularity is thin; the real implementation still lives in `src/train_impl.py`.

**6. One-Off / Experimental Scripts**
Likely official pipeline wrappers:
- `scripts/run_real_pipeline.sh`
- `scripts/run_real_pipeline_when_gpu_ready.sh`
- `scripts/run_phase3_final_optuna.sh`
- `scripts/check_phase3_final_optuna_status.sh`
- `scripts/monitor_phase3_final_optuna.sh`

Likely experiment/sensitivity utilities:
- `scripts/exec_sensitivity_true_lean.py`
- `scripts/execution_tuning_grid.py`
- `scripts/execution_tuning_true_lean_full.py`
- `scripts/execution_tuning_true_lean_resume.py`
- `scripts/force_exposure_experiment.py`
- `scripts/validate_alignment_patchtst_diffusion.py`
- `scripts/benchmark_phase3_diffusion_efficiency.py`
- `scripts/benchmark_phase3_diffusion_parallel.py`
- `scripts/benchmark_phase3_sb3_efficiency.py`
- `scripts/benchmark_phase3_sb3_parallel.py`

Likely historical or hard-coded leftovers:
- `scripts/resume_phase3_scale_probe_tcn.py:36` hard-codes `runs/auto_iteration/20260306-051410`.
- `scripts/resume_phase3_scale_probe_tcn.py:37` hard-codes a specific log path in `runs/logs/`.
- `scripts/benchmark_phase3_sb3_efficiency.py:135` defaults output under `runs/tmp/phase3_efficiency_bench`.
- `runs/tmp/phase3_efficiency_20260308/monitor_resources.py`
- `runs/tmp/phase3_efficiency_20260308/summarize_monitor.py`
- `data/backups/scripts_backup/*.py`

Files that could confuse an agent into treating them as official entrypoints:
- generated `phase4_weights_replay_algorithm.py` copies under `runs/reports/...` and `runs/sensitivity/...`
- diagnostic script `runs/analysis/regime_diagnostic_20260312-191231/diagnose_regime.py`
- backup scripts under `data/backups/scripts_backup/`

**7. Phase Pipeline Interface Stability**
What looks stable enough to treat as a contract:
- Config-driven dispatch in `src/train.py:16`.
- `conf/train/*.yaml` layered includes.
- Thin named runner wrappers in `src/runners/`.
- Recurrent artifact schemas like `run_manifest.json`, `track_report.json`, `tracking_metrics.json`, `weights_bridge.csv`, `local_ledger.csv`, `lean_ledger.csv`.
- Promoted artifact manifests in `baseline_models/baseline_report.json` and `best_models/best_models_report.json`.

What still looks fragile:
- `src/train_impl.py` centralizes too many phase behaviors.
- Phase 4 naming is overlapping and inconsistent: `src/runners/phase4_four_track.py`, `src/runners/phase4_four_track_lean_final_real.py`, `src/runners/phase4_paper.py`, `src/runners/phase4_production_report.py`, `src/runners/phase4_production_report_real.py`.
- Some configs inherit a runner through includes instead of stating it explicitly, for example `conf/train/final_optuna_deploy_only_real.yaml`.
- Resume configs encode timestamps directly in filenames, for example `conf/train/structural_auto_iteration_real_resume_diffusion_20260308_120421.yaml`.
- Mutable artifact state is stored in config space via `conf/exec/baseline_report_phase3_active.json`.

Historical evolution has clearly left redundant or obsolete paths:
- multiple logging roots
- multiple report-like roots
- `runs/history/` mixed naming conventions
- duplicated LEAN trees
- generated source-like files inside artifact directories

**8. Agent Misuse Risk**
Highest-risk confusion points:
- `Lean/` vs `docs/Lean/`: at audit time, two large LEAN trees; one was the real
  submodule, one was a duplicate vendor copy.
- `src/` vs generated `.py` in `runs/reports/...` and `runs/sensitivity/...`: naive searches can hit generated artifacts first.
- `data/backups/scripts_backup/`: code living under data.
- `logs/`, `runs/logs/`, `runs/launcher_logs/`, `runs/loop_sessions/`: four logging areas with overlapping semantics.
- `backups/` vs `data/backups/`: same name, different meanings.
- `.phase3-py311/`: root-local environment tree can pollute search results.
- `conf/train/*resume*.yaml`: filenames tied to historical runs make them look active even when they are one-off recovery configs.
- `src/runners/phase4_paper.py` vs `conf/train/phase_b_paper_trading.yaml`: naming mismatch between file and runner concept.
- `runs/cache/`: derived cache stored inside the same namespace as experiment runs.

A key point for agentic coding:
- `.gitignore` ignored many heavy local paths like `runs/`, `logs/`,
  `backups/`, the later-removed duplicate LEAN mirror, `*.npz`, `*.pth`, and
  `data/lean/Data/`, but local agents still see them unless tools explicitly
  prune ignored paths. Ignore rules help Git hygiene, not search hygiene.

**9. Suggested Target Structure**
Do not implement this yet; this is just the target shape I would recommend.

```text
repo/
├── src/
├── tests/
├── conf/
│   ├── data/
│   ├── env/
│   ├── exec/
│   ├── model/
│   └── pipeline/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   ├── benchmark/
│   └── lean_runtime/
├── experiments/
│   ├── runs/
│   │   ├── phase2/
│   │   ├── phase3/
│   │   └── phase4/
│   ├── analysis/
│   ├── sensitivity/
│   ├── cache/
│   └── logs/
├── artifacts/
│   ├── promoted/
│   │   ├── baseline_models/
│   │   ├── best_models/
│   │   └── final_reports/
│   └── manifests/
├── scripts/
│   ├── pipeline/
│   ├── maintenance/
│   └── one_off/
├── docs/
├── vendor/
│   └── lean/
└── archive/
    ├── backups/
    ├── historical_reports/
    └── old_scripts/
```

What this would fix:
- `src/` becomes the only source of truth for executable code.
- `conf/` becomes static-only.
- `experiments/` becomes the only place for ephemeral run outputs.
- `artifacts/promoted/` becomes the canonical place for winners/baselines/final reports.
- `archive/` holds backups and historical leftovers without polluting live data/code namespaces.
- `vendor/lean/` would remove the `Lean/` vs duplicate-LEAN-tree ambiguity.

**10. Prioritized Problem List**

`P0 — critical structural problems`
- `src/train_impl.py` is a 22k-line monolith spanning multiple phases and concerns.
- Duplicate LEAN trees at audit time: `Lean/` and `docs/Lean/`.
- Generated Python files inside `runs/` look like source code and are easy for agents to misuse.
- `conf/` contains mutable artifact state via `conf/exec/baseline_report_phase3_active.json`.
- `runs/` mixes runs, reports, logs, caches, tmp outputs, and sensitivity studies in one namespace.

`P1 — maintainability problems`
- Timestamp-only run naming in major experiment directories.
- Absolute-path contamination across manifests and reports.
- `data/backups/` pollutes the canonical data namespace with scripts/docs/debug files.
- Multiple logging roots with overlapping purposes.
- Timestamp-bound resume configs in `conf/train/`.
- `src/envs/stock_env.py` mixes data loading, caching, macro loading, execution, and accounting.
- `runs/cache/` is a cache but lives under the experiment run namespace.

`P2 — cosmetic / optional improvements`
- Root-local clutter such as `.phase3-py311/`, `.ipynb_checkpoints/`, and `.vscode/` increases search noise.
- Odd directory name `logs/0;276;0c`.
- Empty or placeholder areas like `src/models/fusion/`, `src/utils/`, and `conf/bt/`.
- `baseline_models/` and `best_models/` are useful, but a generic promoted-artifacts root would scale better.

**Bottom Line**
- The repository is not structurally broken, but it is currently a hybrid of source repo, experiment workspace, vendor mirror, and archive.
- The code/config contracts are more stable than the artifact layout.
- If you want the single highest-value cleanup direction, it is this: separate `source/config` from `ephemeral experiments/promoted artifacts/archive`, then split `src/train_impl.py`.
