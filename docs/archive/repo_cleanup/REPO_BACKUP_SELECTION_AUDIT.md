**Scope**
- This is a backup-selection audit only.
- It does not move, compress, archive, or delete anything.
- The goal is minimum backup size with maximum preservation of the audit-time
  active Phase 2 / Phase 3 / Phase 4 lineage and results.

**Execution addendum**
- Wording such as `current`, `live`, or `latest` below should be read as
  "active at audit time".
- Later root-surface cleanup removed the temporary `repo_catalog/` namespace
  and the duplicate `docs/Lean/` mirror, but those changes did not alter the
  run/artifact lineage judged here.

**Summary**
- The smallest high-value backup set I recommend is a **safer-minimum** bundle of about **161 MB**.
- That recommendation preserves:
  - promoted Phase 2 baselines
  - promoted Phase 3 winners
  - the exact audit-time locked Phase 4 result
  - the latest paper/production outputs
  - the small Phase 4 analysis outputs that explain the audit-time
    conclusions
  - enough Phase 2 / Phase 3 source-run metadata to preserve lineage without backing up multi-GB rollout datasets
- The main space savings come from **not** backing up:
  - all of `runs/final_optuna/20260311-040209`
  - all of `runs/auto_iteration/20260308-120421`
  - per-case sensitivity replay directories
  - `runs/logs/`
  - old superseded `runs/reports/`

---

**Section A — Recommended Backup Set**

**Final recommended backup set**

**Promoted artifacts**
- `baseline_models/`
- `best_models/`

**Phase 2 source run**
- `runs/matrix/20260305-084346/`

**Phase 3 lineage metadata**
- `runs/auto_iteration/20260308-120421/auto_iteration_report.json`
- `runs/auto_iteration/20260308-120421/run_manifest.json`
- `runs/auto_iteration/20260308-120421/champions_report.json`
- `runs/auto_iteration/20260308-120421/structural_specs_manifest.json`
- `runs/auto_iteration/20260308-120421/trial_registry.json`
- `runs/auto_iteration/20260308-120421/leaderboards/`

**Phase 3 selected auto-iteration champion checkpoints and summaries**
- the four champion checkpoint files and their small JSON summaries/fold summaries only
- do **not** include the `offline_datasets/` subtrees

**Phase 3 final optuna lineage metadata**
- `runs/final_optuna/20260311-040209/run_manifest.json`
- `runs/final_optuna/20260311-040209/final_optuna_report.json`
- `runs/final_optuna/20260311-040209/trial_registry.json`

**Phase 3 selected finalist provenance only**
- the four selected finalist checkpoints and their small JSON summaries/fold summaries only
- do **not** include the giant finalist `offline_datasets/` subtrees

**Phase 4 audit-time active result chain**
- `runs/friction_calibration/20260312-021636/`
- `runs/reports/20260312-025222/`
- `runs/reports/20260312-033116/`
- `runs/paper_trading/20260312-182330/`

**Phase 4 supporting analysis**
- `runs/analysis/`
- summary-only sensitivity outputs:
  - coarse exec limits CSVs
  - force-exposure summary CSV
  - execution-tuning summary CSV/JSON files
  - execution-tuning heatmaps

**Logs worth preserving**
- selected top-level Phase 3 / Phase 4 log files
- `runs/launcher_logs/`

**Why this is the right minimum**
- It keeps all promoted artifacts and audit-time final outputs intact.
- It keeps the exact referenced source run IDs and manifests.
- It avoids multi-GB rollout datasets that are not needed once promoted checkpoints and report manifests are already preserved.

---

**Section B — Phase 2 Rationale**

**Audit-time active Phase 2 run**
- `runs/matrix/20260305-084346/`

**Why this is the right Phase 2 source**
- `baseline_models/baseline_report.json` points to:
  - `runs/matrix/20260305-084346/matrix_report.json`
- `conf/exec/baseline_report_phase3_active.json` also points back to checkpoints under:
  - `runs/matrix/20260305-084346/checkpoints/...`
- This is also the latest timestamped matrix run in `runs/matrix/`.

**What to back up for Phase 2**
- `baseline_models/`
  - contains the promoted baseline checkpoints actually consumed later
- `runs/matrix/20260305-084346/`
  - small enough to preserve whole
  - includes:
    - `matrix_report.json`
    - `run_manifest.json`
    - `timing.jsonl`
    - source checkpoints referenced by the baseline report

**Why not back up older matrix runs**
- They are not referenced by the audit-time baseline promotion chain.
- The active Phase 2 contract at audit time already resolved to
  `20260305-084346`.

---

**Section C — Phase 3 Rationale**

**Relevant auto-iteration run**
- `runs/auto_iteration/20260308-120421/`

**Why this auto-iteration run matters**
- `runs/final_optuna/20260311-040209/final_optuna_report.json` points to:
  - `runs/auto_iteration/20260308-120421/auto_iteration_report.json`
- No other `runs/auto_iteration/...` directory is referenced by the audit-time
  promoted winner chain.

**What is actually needed from auto-iteration**
- Needed:
  - run/report/registry metadata
  - leaderboards
  - champion report
  - the four champion checkpoint files and their summary/spec/fold JSONs
- Not needed:
  - `scale_probe/`
  - the full `trials/` tree
  - rollout `offline_datasets/*.npz`

**Why only a subset of `runs/auto_iteration/20260308-120421/`**
- The full directory is about `6.5G`.
- Almost all of that bulk is in trial artifacts and rollout datasets.
- The promoted Phase 3 winners are already copied into `best_models/`.
- For lineage, the metadata plus the exact champion checkpoint/summaries are sufficient.

**Relevant final-optuna run**
- `runs/final_optuna/20260311-040209/`

**Why this was the audit-time active Phase 3 tuning run**
- `best_models/best_models_report.json` points to:
  - `runs/final_optuna/20260311-040209/final_optuna_report.json`
  - `runs/final_optuna/20260311-040209/trial_registry.json`
- The selected promoted winner checkpoints all point into:
  - `runs/final_optuna/20260311-040209/finalists/...`
- I did not find audit-time promoted artifacts pointing to:
  - `runs/final_optuna/20260310-093924`
  - `runs/final_optuna/20260310-180807`
  - `runs/final_optuna/20260311-034328`
  - `runs/final_optuna/20260311-034722`
  - earlier March 3–6 report runs

**Do older final-optuna runs still need backup?**
- For current lineage: **no**
- For historical debugging only: maybe
- For minimum-size backup preserving the audit-time promoted winner chain:
  **exclude them**

**What to back up for Phase 3**

**Auto-iteration**
- `runs/auto_iteration/20260308-120421/auto_iteration_report.json`
- `runs/auto_iteration/20260308-120421/run_manifest.json`
- `runs/auto_iteration/20260308-120421/champions_report.json`
- `runs/auto_iteration/20260308-120421/structural_specs_manifest.json`
- `runs/auto_iteration/20260308-120421/trial_registry.json`
- `runs/auto_iteration/20260308-120421/leaderboards/`

**Selected auto-iteration champion subsets**
- diffusion PatchTST champion checkpoint + `trial_spec.json` + `trial_state.json` + `trial_summary.json` + `folds/`
- diffusion Mamba champion checkpoint + `trial_spec.json` + `trial_state.json` + `trial_summary.json` + `folds/`
- non-diffusion PatchTST champion checkpoint + `trial_spec.json` + `trial_state.json` + `trial_summary.json` + `folds/`
- non-diffusion Mamba champion checkpoint + `trial_spec.json` + `trial_state.json` + `trial_summary.json` + `folds/`

**Final-optuna**
- `runs/final_optuna/20260311-040209/run_manifest.json`
- `runs/final_optuna/20260311-040209/final_optuna_report.json`
- `runs/final_optuna/20260311-040209/trial_registry.json`

**Selected finalist provenance subsets**
- diffusion PatchTST selected trial:
  - checkpoint
  - top-level trial JSONs
  - `seed_1_20270437` summary/fold JSONs
  - `best_trial_deploy` summary JSONs
- diffusion Mamba selected trial:
  - checkpoint
  - top-level trial JSONs
  - `seed_1_20280699` summary/fold JSONs
  - `best_trial_deploy` summary JSONs
- non-diffusion Mamba selected trial:
  - whole `trial_003/` is acceptable because it is only about `3.4M`
- non-diffusion PatchTST selected trial:
  - whole `trial_002/` is acceptable because it is only about `3.3M`

**Why I am not recommending the full `runs/final_optuna/20260311-040209/`**
- The directory is about `17G`.
- The bulk is rollout/offline datasets under finalist trial trees.
- The promoted checkpoints already exist in `best_models/`.
- The run-level provenance is preserved by:
  - `best_models/best_models_report.json`
  - `final_optuna_report.json`
  - `trial_registry.json`
  - the selected trial checkpoint/summary subset

**Phase 3 ambiguity note**
- If you want maximum forensic reproducibility of the diffusion finalists beyond the promoted checkpoints, the safer-but-larger option is to back up the two selected diffusion trial directories in full.
- I am **not** recommending that here because it adds roughly `1.9G` while giving limited extra value relative to the current goal.

---

**Section D — Phase 4 Rationale**

**Audit-time locked final Phase 4 result**
- `runs/reports/20260312-025222/`

**Why this was the audit-time final result**
- `runs/reports/20260312-025222/FINAL_LOCK.json` explicitly marks it as the locked final run.
- `runs/reports/20260312-025222/track_report.json` points to:
  - `best_models/best_models_report.json`
  - `runs/friction_calibration/20260312-021636/friction_report.json`
- The best track inside that report is:
  - `track_01`
  - `diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql`

**Relevant friction-calibration run**
- `runs/friction_calibration/20260312-021636/`

**Why it matters**
- The locked final report points directly to its `friction_report.json`.
- The retained paper run also points to the same friction report.
- The directory is small enough that the whole thing should be preserved.

**Relevant paper-trading run**
- `runs/paper_trading/20260312-182330/`

**Why it matters**
- It was the latest paper run at audit time.
- Its `phase_b_paper_trading_report.json` points to:
  - `runs/reports/20260312-025222/track_report.json`
  - `runs/friction_calibration/20260312-021636/friction_report.json`
- It is only about `4.6M`, so the whole run should be preserved.

**Relevant production report**
- `runs/reports/20260312-033116/`

**Why this is the right production report to keep**
- It is the latest production report directory.
- It points back to:
  - `runs/reports/20260312-025222/track_report.json`
- It supersedes:
  - `runs/reports/20260312-025339/`
  - `runs/reports/20260312-032113/`

**Relevant lean-sanity directory**
- `runs/lean_sanity/20260303-110500/` is **not** relevant enough to include.

**Why it can be skipped**
- Its report is `dry_run: True`.
- It is not referenced by the audit-time locked Phase 4 result, paper run, or
  production report.
- The audit-time active Phase 4 chain was captured by:
  - friction calibration
  - locked final report
  - production report
  - paper run

**Relevant analysis to preserve**
- `runs/analysis/delta_exec_phase_b_20260312-185138/`
- `runs/analysis/paper_vs_truelean_20260312-185238/`
- `runs/analysis/regime_diagnostic_20260312-191231/`

**Why keep all of `runs/analysis/`**
- The entire directory is very small.
- All three analysis dirs reference the audit-time final candidate or its paper
  continuation.
- These are exactly the kinds of high-value human-facing diagnostic results that are hard to recreate later if the raw run layout changes.

**Relevant sensitivity to preserve**

**Keep summary outputs only**
- `runs/sensitivity/exec_limits_20260312-035946/exec_sensitivity_results.csv`
- `runs/sensitivity/exec_limits_20260312-041403_lean/exec_sensitivity_true_lean.csv`
- `runs/sensitivity/force_exposure_20260312-045032/force_exposure_results.csv`
- `runs/sensitivity/exec_tuning_grid_20260312-051335/execution_tuning_local.csv`
- `runs/sensitivity/exec_tuning_grid_20260312-051335/execution_tuning_local.json`
- `runs/sensitivity/exec_tuning_grid_20260312-051335/execution_tuning_true_lean.csv`
- `runs/sensitivity/exec_tuning_grid_20260312-051335/execution_tuning_true_lean.json`
- `runs/sensitivity/exec_tuning_grid_20260312-051335/execution_tuning_true_lean_full.csv`
- `runs/sensitivity/exec_tuning_grid_20260312-051335/execution_tuning_true_lean_full.json`
- `runs/sensitivity/exec_tuning_grid_20260312-051335/heatmaps/`
- `runs/sensitivity/exec_tuning_grid_20260312-051335/heatmaps_true_lean/`

**Why these are the right sensitivity artifacts**
- The `exec_tuning_grid_20260312-051335` summaries preserve the later 19-combination `k_live` / band study without keeping all per-case replay directories.
- `force_exposure_results.csv` preserves the key force-exposure study.
- the coarse exec-limit CSVs are tiny and preserve the earlier baseline/permissive comparison tables.

**Why not keep the per-case sensitivity run subdirectories**
- They are large and mostly duplicate ledgers, local/LEAN outputs, generated replay algorithms, and tracking files.
- The top-level summary tables and heatmaps preserve the useful conclusion set at a fraction of the size.

---

**Section E — Logs Rationale**

**Logs worth preserving**

**Top-level `logs/`**
- `logs/phase3_final_optuna_20260310-180806.log`
- `logs/phase3_final_optuna_resume_20260311-061751.log`
- `logs/phase3_final_optuna_prune_fix_20260311-120208.log`
- `logs/phase3_final_optuna_deploy_window_20260312-001038.log`
- `logs/phase4_lean_sanity_20260312-014445.log`
- `logs/phase4_friction_calibration_20260312-021220.log`
- `logs/phase4_four_track_lean_final_20260312-022501.log`

**`runs/launcher_logs/`**
- keep the whole directory

**Why these logs are enough**
- They cover the audit-time Phase 3 source run progression:
  - main optuna run
  - resume
  - prune fix
  - deploy-window generation
- They cover the audit-time Phase 4 execution chain:
  - final lean sanity gate
  - friction calibration
  - locked final replay
- `runs/launcher_logs/` is small and captures the auto-iteration lineage around
  the audit-time referenced `20260308-120421` run.

**What is not needed**
- `runs/logs/`
  - these mostly correspond to older `20260306` structural/probe/resume
    activity not used by the audit-time promoted winner chain
- `logs/*.pid`
- `logs/*.logpath`
- `logs/0;276;0c/`
  - mostly Phase 2 launch/monitor leftovers; useful only if you want operational shell history, not result lineage

**Answer to “Are `logs/`, `runs/logs/`, and `runs/launcher_logs/` all needed?”**
- No.
- Recommended:
  - keep a **small selected subset** from `logs/`
  - keep **all** of `runs/launcher_logs/`
  - skip **all** of `runs/logs/`

---

**Section F — Exclusions**

**Largest directories that appear safe to exclude now**

**Phase 3 heavy artifacts**
- `runs/final_optuna/20260311-040209/finalists/`
  - exclude almost all of it
  - keep only the selected trial provenance subset listed above
  - reason: this is the main 17G sink
- `runs/auto_iteration/20260308-120421/trials/`
  - exclude almost all of it
  - keep only the four selected champion subsets listed above
  - reason: this is the main 6.4G sink inside auto-iteration
- `runs/auto_iteration/20260308-120421/scale_probe/`
  - reason: not directly needed once report/champion metadata is preserved

**Old or unreferenced Phase 3 runs**
- all `runs/final_optuna/...` except `20260311-040209` selected subset
- all `runs/auto_iteration/...` except `20260308-120421` selected subset
  - reason: not referenced by audit-time promoted artifacts

**Phase 4 superseded report runs**
- all `runs/reports/...` except:
  - `runs/reports/20260312-025222/`
  - `runs/reports/20260312-033116/`
  - reason: older report directories are superseded and not needed for the current locked result chain

**Lean sanity**
- `runs/lean_sanity/20260303-110500/`
  - reason: dry-run only and unreferenced by the audit-time final chain

**Sensitivity per-case replay directories**
- all per-case subdirectories under:
  - `runs/sensitivity/exec_tuning_grid_20260312-051335/`
  - `runs/sensitivity/force_exposure_20260312-045032/`
  - `runs/sensitivity/exec_limits_20260312-041403_lean/`
  - `runs/sensitivity/exec_limits_20260312-035946/`
  - reason: summary CSV/JSON/heatmaps are enough

**Logs**
- `runs/logs/`
- `logs/*.pid`
- `logs/*.logpath`
- `logs/0;276;0c/`
  - reason: low lineage value relative to size/noise

---

**Section G — Backup Manifest**

```text
BACKUP_INCLUDE:
baseline_models
best_models
runs/matrix/20260305-084346
runs/auto_iteration/20260308-120421/auto_iteration_report.json
runs/auto_iteration/20260308-120421/run_manifest.json
runs/auto_iteration/20260308-120421/champions_report.json
runs/auto_iteration/20260308-120421/structural_specs_manifest.json
runs/auto_iteration/20260308-120421/trial_registry.json
runs/auto_iteration/20260308-120421/leaderboards
runs/auto_iteration/20260308-120421/trials/patchtst_attn_entmaxhard/diffusion_ql/sid_1_seed_20262337_ls_1_cs_2/checkpoints/PatchTST-Attn-EntmaxHard_diffusion_ql_sid1_seed20262337_ls1_cs2.pt
runs/auto_iteration/20260308-120421/trials/patchtst_attn_entmaxhard/diffusion_ql/sid_1_seed_20262337_ls_1_cs_2/trial_spec.json
runs/auto_iteration/20260308-120421/trials/patchtst_attn_entmaxhard/diffusion_ql/sid_1_seed_20262337_ls_1_cs_2/trial_state.json
runs/auto_iteration/20260308-120421/trials/patchtst_attn_entmaxhard/diffusion_ql/sid_1_seed_20262337_ls_1_cs_2/trial_summary.json
runs/auto_iteration/20260308-120421/trials/patchtst_attn_entmaxhard/diffusion_ql/sid_1_seed_20262337_ls_1_cs_2/folds
runs/auto_iteration/20260308-120421/trials/mamba_deepsets_entmaxhard/diffusion_ql/sid_2_seed_20261368_ls_1_cs_2/checkpoints/Mamba-DeepSets-EntmaxHard_diffusion_ql_sid2_seed20261368_ls1_cs2.pt
runs/auto_iteration/20260308-120421/trials/mamba_deepsets_entmaxhard/diffusion_ql/sid_2_seed_20261368_ls_1_cs_2/trial_spec.json
runs/auto_iteration/20260308-120421/trials/mamba_deepsets_entmaxhard/diffusion_ql/sid_2_seed_20261368_ls_1_cs_2/trial_state.json
runs/auto_iteration/20260308-120421/trials/mamba_deepsets_entmaxhard/diffusion_ql/sid_2_seed_20261368_ls_1_cs_2/trial_summary.json
runs/auto_iteration/20260308-120421/trials/mamba_deepsets_entmaxhard/diffusion_ql/sid_2_seed_20261368_ls_1_cs_2/folds
runs/auto_iteration/20260308-120421/trials/patchtst_attn_entmaxhard/sac/sid_2_seed_20262366_ls_1_cs_2/checkpoints/PatchTST-Attn-EntmaxHard_sac_sid2_seed20262366_ls1_cs2.pt
runs/auto_iteration/20260308-120421/trials/patchtst_attn_entmaxhard/sac/sid_2_seed_20262366_ls_1_cs_2/trial_spec.json
runs/auto_iteration/20260308-120421/trials/patchtst_attn_entmaxhard/sac/sid_2_seed_20262366_ls_1_cs_2/trial_state.json
runs/auto_iteration/20260308-120421/trials/patchtst_attn_entmaxhard/sac/sid_2_seed_20262366_ls_1_cs_2/trial_summary.json
runs/auto_iteration/20260308-120421/trials/patchtst_attn_entmaxhard/sac/sid_2_seed_20262366_ls_1_cs_2/folds
runs/auto_iteration/20260308-120421/trials/mamba_deepsets_entmaxhard/sac/sid_1_seed_20261335_ls_1_cs_2/checkpoints/Mamba-DeepSets-EntmaxHard_sac_sid1_seed20261335_ls1_cs2.pt
runs/auto_iteration/20260308-120421/trials/mamba_deepsets_entmaxhard/sac/sid_1_seed_20261335_ls_1_cs_2/trial_spec.json
runs/auto_iteration/20260308-120421/trials/mamba_deepsets_entmaxhard/sac/sid_1_seed_20261335_ls_1_cs_2/trial_state.json
runs/auto_iteration/20260308-120421/trials/mamba_deepsets_entmaxhard/sac/sid_1_seed_20261335_ls_1_cs_2/trial_summary.json
runs/auto_iteration/20260308-120421/trials/mamba_deepsets_entmaxhard/sac/sid_1_seed_20261335_ls_1_cs_2/folds
runs/final_optuna/20260311-040209/run_manifest.json
runs/final_optuna/20260311-040209/final_optuna_report.json
runs/final_optuna/20260311-040209/trial_registry.json
runs/final_optuna/20260311-040209/finalists/diffusion_r1_patchtst_attn_entmaxhard_diffusion_ql/trials/trial_001/trial_spec.json
runs/final_optuna/20260311-040209/finalists/diffusion_r1_patchtst_attn_entmaxhard_diffusion_ql/trials/trial_001/trial_state.json
runs/final_optuna/20260311-040209/finalists/diffusion_r1_patchtst_attn_entmaxhard_diffusion_ql/trials/trial_001/trial_summary.json
runs/final_optuna/20260311-040209/finalists/diffusion_r1_patchtst_attn_entmaxhard_diffusion_ql/trials/trial_001/seed_1_20270437/trial_state.json
runs/final_optuna/20260311-040209/finalists/diffusion_r1_patchtst_attn_entmaxhard_diffusion_ql/trials/trial_001/seed_1_20270437/trial_summary.json
runs/final_optuna/20260311-040209/finalists/diffusion_r1_patchtst_attn_entmaxhard_diffusion_ql/trials/trial_001/seed_1_20270437/folds
runs/final_optuna/20260311-040209/finalists/diffusion_r1_patchtst_attn_entmaxhard_diffusion_ql/trials/trial_001/best_trial_deploy/trial_state.json
runs/final_optuna/20260311-040209/finalists/diffusion_r1_patchtst_attn_entmaxhard_diffusion_ql/trials/trial_001/best_trial_deploy/trial_summary.json
runs/final_optuna/20260311-040209/finalists/diffusion_r1_patchtst_attn_entmaxhard_diffusion_ql/trials/trial_001/best_trial_deploy/checkpoints/PatchTST-Attn-EntmaxHard_diffusion_ql_sid1_seed20270437_ls2_cs1.pt
runs/final_optuna/20260311-040209/finalists/diffusion_r2_mamba_deepsets_entmaxhard_diffusion_ql/trials/trial_003/trial_spec.json
runs/final_optuna/20260311-040209/finalists/diffusion_r2_mamba_deepsets_entmaxhard_diffusion_ql/trials/trial_003/trial_state.json
runs/final_optuna/20260311-040209/finalists/diffusion_r2_mamba_deepsets_entmaxhard_diffusion_ql/trials/trial_003/trial_summary.json
runs/final_optuna/20260311-040209/finalists/diffusion_r2_mamba_deepsets_entmaxhard_diffusion_ql/trials/trial_003/seed_1_20280699/trial_state.json
runs/final_optuna/20260311-040209/finalists/diffusion_r2_mamba_deepsets_entmaxhard_diffusion_ql/trials/trial_003/seed_1_20280699/trial_summary.json
runs/final_optuna/20260311-040209/finalists/diffusion_r2_mamba_deepsets_entmaxhard_diffusion_ql/trials/trial_003/seed_1_20280699/folds
runs/final_optuna/20260311-040209/finalists/diffusion_r2_mamba_deepsets_entmaxhard_diffusion_ql/trials/trial_003/best_trial_deploy/trial_state.json
runs/final_optuna/20260311-040209/finalists/diffusion_r2_mamba_deepsets_entmaxhard_diffusion_ql/trials/trial_003/best_trial_deploy/trial_summary.json
runs/final_optuna/20260311-040209/finalists/diffusion_r2_mamba_deepsets_entmaxhard_diffusion_ql/trials/trial_003/best_trial_deploy/checkpoints/Mamba-DeepSets-EntmaxHard_diffusion_ql_sid3_seed20280699_ls1p98178_cs0p772537.pt
runs/final_optuna/20260311-040209/finalists/non_diffusion_r1_mamba_deepsets_entmaxhard_sac/trials/trial_003
runs/final_optuna/20260311-040209/finalists/non_diffusion_r2_patchtst_attn_entmaxhard_sac/trials/trial_002
runs/friction_calibration/20260312-021636
runs/reports/20260312-025222
runs/reports/20260312-033116
runs/paper_trading/20260312-182330
runs/analysis
runs/sensitivity/exec_limits_20260312-035946/exec_sensitivity_results.csv
runs/sensitivity/exec_limits_20260312-041403_lean/exec_sensitivity_true_lean.csv
runs/sensitivity/force_exposure_20260312-045032/force_exposure_results.csv
runs/sensitivity/exec_tuning_grid_20260312-051335/execution_tuning_local.csv
runs/sensitivity/exec_tuning_grid_20260312-051335/execution_tuning_local.json
runs/sensitivity/exec_tuning_grid_20260312-051335/execution_tuning_true_lean.csv
runs/sensitivity/exec_tuning_grid_20260312-051335/execution_tuning_true_lean.json
runs/sensitivity/exec_tuning_grid_20260312-051335/execution_tuning_true_lean_full.csv
runs/sensitivity/exec_tuning_grid_20260312-051335/execution_tuning_true_lean_full.json
runs/sensitivity/exec_tuning_grid_20260312-051335/heatmaps
runs/sensitivity/exec_tuning_grid_20260312-051335/heatmaps_true_lean
logs/phase3_final_optuna_20260310-180806.log
logs/phase3_final_optuna_resume_20260311-061751.log
logs/phase3_final_optuna_prune_fix_20260311-120208.log
logs/phase3_final_optuna_deploy_window_20260312-001038.log
logs/phase4_lean_sanity_20260312-014445.log
logs/phase4_friction_calibration_20260312-021220.log
logs/phase4_four_track_lean_final_20260312-022501.log
runs/launcher_logs

BACKUP_EXCLUDE:
runs/auto_iteration/20260308-120421/scale_probe
runs/auto_iteration/20260308-120421/trials/*/*/*/offline_datasets
runs/auto_iteration/20260303-104249
runs/auto_iteration/20260304-004104
runs/auto_iteration/20260304-004712
runs/auto_iteration/20260304-013856
runs/auto_iteration/20260304-014928
runs/auto_iteration/20260304-015627
runs/auto_iteration/20260304-022903
runs/auto_iteration/20260306-020707
runs/auto_iteration/20260306-020417
runs/auto_iteration/20260306-020537
runs/auto_iteration/20260306-020607
runs/auto_iteration/20260306-023019
runs/auto_iteration/20260306-024107
runs/auto_iteration/20260306-050903
runs/auto_iteration/20260306-051410
runs/auto_iteration/20260306-174500
runs/auto_iteration/20260307-132206
runs/auto_iteration/20260308-004125
runs/auto_iteration/20260308-005045
runs/auto_iteration/20260308-010858
runs/auto_iteration/20260308-013242
runs/auto_iteration/20260308-021702
runs/auto_iteration/20260308-120224
runs/auto_iteration/20260309-063318
runs/auto_iteration/20260309-081237
runs/auto_iteration/20260311-034108
runs/final_optuna/20260311-040209/finalists/*/trials/*/best_trial_deploy/offline_datasets
runs/final_optuna/20260311-040209/finalists/*/trials/*/seed_1_*/offline_datasets
runs/final_optuna/20260303-105330
runs/final_optuna/20260304-020509
runs/final_optuna/20260304-024859
runs/final_optuna/20260304-030032
runs/final_optuna/20260304-031630
runs/final_optuna/20260306-020937
runs/final_optuna/20260310-093924
runs/final_optuna/20260310-180807
runs/final_optuna/20260311-034328
runs/final_optuna/20260311-034722
runs/lean_sanity/20260303-110500
runs/reports/20260303-112835
runs/reports/20260303-112919
runs/reports/20260303-113233
runs/reports/20260303-113246
runs/reports/20260303-115425
runs/reports/20260304-005906
runs/reports/20260304-005924
runs/reports/20260304-010929
runs/reports/20260312-011125
runs/reports/20260312-011359
runs/reports/20260312-011801
runs/reports/20260312-014245
runs/reports/20260312-014449
runs/reports/20260312-020345
runs/reports/20260312-020546
runs/reports/20260312-020659
runs/reports/20260312-020804
runs/reports/20260312-022505
runs/reports/20260312-023442
runs/reports/20260312-025131
runs/reports/20260312-025339
runs/reports/20260312-032113
runs/sensitivity/exec_limits_20260312-035851
runs/sensitivity/exec_limits_20260312-035946/diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql_A_baseline
runs/sensitivity/exec_limits_20260312-035946/diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql_B_wider
runs/sensitivity/exec_limits_20260312-035946/diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql_C_permissive
runs/sensitivity/exec_limits_20260312-035946/diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql_D_wider_perm
runs/sensitivity/exec_limits_20260312-035946/diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql_E_wider16
runs/sensitivity/exec_limits_20260312-035946/diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql_F_wider16_perm
runs/sensitivity/exec_limits_20260312-035946/non_diffusion_r2_PatchTST-Attn-EntmaxHard_sac_A_baseline
runs/sensitivity/exec_limits_20260312-035946/non_diffusion_r2_PatchTST-Attn-EntmaxHard_sac_B_wider
runs/sensitivity/exec_limits_20260312-035946/non_diffusion_r2_PatchTST-Attn-EntmaxHard_sac_C_permissive
runs/sensitivity/exec_limits_20260312-035946/non_diffusion_r2_PatchTST-Attn-EntmaxHard_sac_D_wider_perm
runs/sensitivity/exec_limits_20260312-035946/non_diffusion_r2_PatchTST-Attn-EntmaxHard_sac_E_wider16
runs/sensitivity/exec_limits_20260312-035946/non_diffusion_r2_PatchTST-Attn-EntmaxHard_sac_F_wider16_perm
runs/sensitivity/exec_limits_20260312-040234_lean
runs/sensitivity/exec_limits_20260312-041115_lean
runs/sensitivity/exec_limits_20260312-041313_lean
runs/sensitivity/exec_limits_20260312-041403_lean/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_A_baseline_lean
runs/sensitivity/exec_limits_20260312-041403_lean/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_C_permissive_lean
runs/sensitivity/exec_limits_20260312-041403_lean/non_diffusion_r2_PatchTST_Attn_EntmaxHard_sac_A_baseline_lean
runs/sensitivity/exec_limits_20260312-041403_lean/non_diffusion_r2_PatchTST_Attn_EntmaxHard_sac_C_permissive_lean
runs/sensitivity/force_exposure_20260312-045032/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_A_baseline_lean
runs/sensitivity/force_exposure_20260312-045032/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_A_baseline_local
runs/sensitivity/force_exposure_20260312-045032/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_B_force_full_lean
runs/sensitivity/force_exposure_20260312-045032/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_B_force_full_local
runs/sensitivity/force_exposure_20260312-045032/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_C_force_0_95_lean
runs/sensitivity/force_exposure_20260312-045032/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_C_force_0_95_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_baseline_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_baseline_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.80_k10_bw0.0025_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.80_k10_bw0.0025_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.80_k10_bw0.0050_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.80_k10_bw0.0050_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.80_k12_bw0.0025_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.80_k12_bw0.0025_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.80_k12_bw0.0050_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.80_k12_bw0.0050_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.80_k8_bw0.0025_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.80_k8_bw0.0025_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.80_k8_bw0.0050_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.80_k8_bw0.0050_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.90_k10_bw0.0025_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.90_k10_bw0.0025_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.90_k10_bw0.0050_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.90_k10_bw0.0050_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.90_k12_bw0.0025_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.90_k12_bw0.0025_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.90_k12_bw0.0050_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.90_k12_bw0.0050_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.90_k8_bw0.0025_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.90_k8_bw0.0025_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.90_k8_bw0.0050_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.90_k8_bw0.0050_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.95_k10_bw0.0025_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.95_k10_bw0.0025_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.95_k10_bw0.0050_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.95_k10_bw0.0050_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.95_k12_bw0.0025_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.95_k12_bw0.0025_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.95_k12_bw0.0050_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.95_k12_bw0.0050_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.95_k8_bw0.0025_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.95_k8_bw0.0025_local
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.95_k8_bw0.0050_lean
runs/sensitivity/exec_tuning_grid_20260312-051335/diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql_g0.95_k8_bw0.0050_local
runs/logs
logs/*.pid
logs/*.logpath
logs/0;276;0c
```
