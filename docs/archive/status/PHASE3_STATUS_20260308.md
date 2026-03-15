# Phase 3 Status — 2026-03-08

## What changed today

- Formal Phase 3 defaults are now aligned with the validated benchmark winners:
  - SB3: `vec_env=dummy`, `n_envs=24`, `trial_parallel=2`
  - diffusion: `batch_size=128`, `hidden_dim=64`, `diffusion_steps=4`, `epochs=32`, `utd_ratio=1`, `trial_parallel=1`
- `dtql` remains implemented in code, but has been removed from the formal Phase 3 roster / scheduling path.
- Phase 3-1 structural specs are now persisted once and reused from:
  - `runs/auto_iteration/<run_id>/structural_specs_manifest.json`
- Phase 3-1 trials now persist stable per-trial state:
  - `trial_spec.json`
  - `trial_state.json`
  - `trial_summary.json`
  - `folds/<fold_id>_summary.json`
- Final Optuna trials now also write stable aggregate trial roots under:
  - `runs/final_optuna/<run_id>/finalists/<finalist_id>/trials/trial_<id>/`
- Both Phase 3-1 and final tuning now maintain a top-level:
  - `trial_registry.json`
- Phase 3-1 now also writes explicit leaderboard artifacts under:
  - `runs/auto_iteration/<run_id>/leaderboards/`
  - including `all_trials_leaderboard.{json,csv}`, `non_diffusion_leaderboard.{json,csv}`, `diffusion_leaderboard.{json,csv}`

## Resume behavior

- If `structural_specs_manifest.json` already exists, Phase 3-1 loads it and does **not** reshuffle.
- If a trial already has a valid `trial_summary.json`, that trial is reused and skipped.
  - `deploy_after_trial` mode still requires a resolvable checkpoint.
  - `screening_only` mode treats `checkpoint_path=null` as a valid completed trial.
- If a trial only partially finished folds, restart reuses completed fold summaries and only fills the missing folds.
- Final Optuna aggregate trial directories reuse existing `trial_summary.json`; seed subruns keep fold-level summaries in their own subdirectories.

## Screening-only contract

- Phase 3-1 now supports an explicit per-trial artifact policy:
  - `auto_iteration.trial_artifacts.screening_only`
  - `auto_iteration.trial_artifacts.deploy_after_trial`
- In screening-only mode, Phase 3-1 still runs full CV folds, aggregates `val_score / val_sharpe / total_return`, writes leaderboard / registry / summary, and performs the same champion-finalist selection.
- In screening-only mode, Phase 3-1 does **not** do the extra post-fold deploy training and does **not** require `checkpoint_path` for a completed trial.
- `trial_state.json`, `trial_summary.json`, and `trial_registry.json` now treat `status=done` + `checkpoint_path=null` as a legal screening result, with extra fields:
  - `artifact_policy.mode`
  - `artifact_policy.checkpoint_expected`
  - `artifact_policy.checkpoint_generated`
  - `deploy.status=skipped`
- Checkpoint responsibility is now narrower:
  - Phase 3-1 source trials may finish without checkpoints
  - Phase 3-2 final Optuna trials still produce their own checkpoints
  - final promoted models / post-selection paths consume those narrower Phase 3-2 artifacts rather than requiring every Phase 3-1 trial to deploy once

## Phase 3-2 deploy window (explicit)

- Deploy window: `2011-01-03` → `2023-12-29`
- Start source: `data/base/sp100_constituents_history.parquet` (earliest calendar date)
- End source: `conf/exec/cv_folds.yaml` (`fold_4.val_end`)
- Tracking file: `best_models/phase3_2_deploy_window.json`

## SB3-first launch

- Temporary SB3-first roster:
  - `conf/exec/rl_candidates_phase3_sb3_first.yaml`
- Temporary Phase 3-1 launch config:
  - `conf/train/structural_auto_iteration_real_sb3_first.yaml`

### Active run

- Started at: `2026-03-08 12:04:21 UTC`
- PID: `195357`
- Config: `conf/train/structural_auto_iteration_real_sb3_first.yaml`
- Log: `runs/launcher_logs/phase3_1_sb3_first_20260308-120421.log`
- Run dir: `runs/auto_iteration/20260308-120421`
- Launch env fix:
  - `OMP_NUM_THREADS=1`
  - `MKL_NUM_THREADS=1`
  - `OPENBLAS_NUM_THREADS=1`
  - `NUMEXPR_NUM_THREADS=1`
- Note:
  - 第一版后台进程因宿主环境里 `OMP_NUM_THREADS=0` 触发 `libgomp` 警告，已主动重启为当前这版线程环境修正后的进程。

### Current observed stage at launch check

- Runner reached:
  - `AUTO_SCALE_PROBE_CONFIG`
  - `PHASE3_PARALLEL_STAGE stage=Phase3 structural_auto_iteration.scale_probe[sb3] workers=2 tasks=27`
- First SB3 scale-probe trials started:
  - `Mamba-DeepSets-EntmaxHard / sac / structural_id=-10001`
  - `Mamba-DeepSets-EntmaxHard / sac / structural_id=-10002`

## Tomorrow check list

- Tail the live log:
  - `tail -n 100 runs/launcher_logs/phase3_1_sb3_first_20260308-120421.log`
- Check process:
  - `ps -p 195357 -o pid,etime,pcpu,pmem,cmd`
- Inspect persisted manifests:
  - `runs/auto_iteration/20260308-120421/structural_specs_manifest.json`
  - `runs/auto_iteration/20260308-120421/trial_registry.json`
  - `runs/auto_iteration/20260308-120421/leaderboards/manifest.json`

## Latest progress snapshot

- Snapshot time:
  - `2026-03-09 ~02:16 UTC`
- Current SB3-first Phase 3-1 trial status:
  - `31 done`
  - `2 running`
  - `2 pending`
  - `1 failed`
- Remaining active work is now concentrated in the last `TCN-DeepSets-EntmaxHard` block:
  - `ppo`: one trial at `fold_4`, one trial at `fold_1`, one pending
  - `sac`: one pending
- Rough wall-clock ETA to finish SB3-first:
  - about `25–35 minutes` from this snapshot
  - rationale:
    - recent `TCN-DeepSets` summaries were completing at roughly `10+ trials/hour` effective throughput under `trial_parallel=2`
    - remaining queue is approximately `3.25–3.5` trial-equivalents

## Deferred rerun item

- After SB3 family finishes, and **before diffusion starts**, queue one targeted rerun for:
  - `PatchTST-Attn-EntmaxHard / ppo / structural_id=6`
- Current failure reason:
  - CUDA OOM during Phase 3-1 SB3-first run
- Intent:
  - do **not** interrupt the current SB3-first queue
  - revisit this failed SB3 candidate once the rest of the SB3 family has cleared

## Final SB3-first status

- Final SB3-first completion status:
  - `36 done`
  - `0 running`
  - `0 pending`
  - `0 failed`
- Final per-family completion:
  - `Mamba-DeepSets-EntmaxHard / sac`: `6 done`
  - `Mamba-DeepSets-EntmaxHard / ppo`: `6 done`
  - `PatchTST-Attn-EntmaxHard / sac`: `6 done`
  - `PatchTST-Attn-EntmaxHard / ppo`: `6 done`
  - `TCN-DeepSets-EntmaxHard / sac`: `6 done`
  - `TCN-DeepSets-EntmaxHard / ppo`: `6 done`
- Rerun outcome for the previously failed OOM item:
  - resumed the same run `20260308-120421`
  - all cached completed trials were reused
  - only the missing `PatchTST-Attn-EntmaxHard / ppo / structural_id=6` trial was re-executed
  - rerun succeeded and wrote:
    - `runs/auto_iteration/20260308-120421/trials/patchtst_attn_entmaxhard/ppo/sid_6_seed_20262491_ls_1_cs_2/trial_summary.json`

## OOM diagnosis note

- The `PatchTST-Attn-EntmaxHard / ppo / structural_id=6` OOM appears to have been caused primarily by **concurrent GPU pressure** under SB3 trial-level parallel execution, not by a universally invalid configuration:
  - the original OOM error explicitly reported another process already using `14.65 GiB` of GPU memory
  - the failed trial itself had already allocated about `9.63 GiB` and then attempted another `11.50 GiB`
  - the same exact trial spec later succeeded when resumed by itself after the rest of the SB3 queue had finished
- Only **one** PatchTST+PPO structural spec failed:
  - `structural_id=6`
- The other PatchTST+PPO structural specs completed successfully in the original SB3-first run.

## Diffusion resume reinterpretation

- For the later diffusion Phase 3-1 state under the same run `20260308-120421`, the raw snapshot:
  - `3 done`
  - `3 failed`
  - `30 pending`
- should now be read using the new progressive semantics as:
  - `3 done`
  - `1 failed_retryable`
    - `Mamba-DeepSets-EntmaxHard / idql / structural_id=1`
    - reason: `cuda_oom`
    - resume action: rerun once with the explicit `idql` batch-size fallback
  - `2 failed`
    - `PatchTST-Attn-EntmaxHard / diffusion_ql / structural_id=1`
    - `PatchTST-Attn-EntmaxHard / idql / structural_id=1`
    - reason: `cuda_invalid_config`
    - resume action: do not auto-retry
  - `12 pending_unscheduled`
    - all `sid=2/3` diffusion slots remain materialized but are waiting for stage1 to close cleanly
  - `18 dropped_by_progressive_schedule`
    - all `sid=4/5/6` diffusion slots are manifest-preserved audit slots and are never runnable under the current progressive cap

## Diffusion status

- Diffusion has **not** been started yet.
- Current hold point:
  - SB3-first is fully complete
  - PatchTST+PPO OOM rerun is complete
  - waiting for manual review / next instruction before entering diffusion
- Diffusion Phase 3-1 scheduling policy is now updated to a progressive spec schedule:
  - all diffusion `(variant + algorithm)` groups run `structural_id=1`
  - top `50%` then run `structural_id=2`
  - top `4` then run `structural_id=3`
- Diffusion execution path now also has a future multi-GPU dispatch switch:
  - default today: single-GPU-safe per-trial process isolation
  - future option: assign diffusion queues across explicit GPU ids once more GPUs are available
- Current diffusion budget view under the active roster:
  - groups: `6`
  - old fixed `3 specs/group`: `18 trials`
  - new progressive schedule estimate: `12 trials`

## Non-diffusion finalists lock

- Decision time:
  - `2026-03-09`
- Decision type:
  - manual Phase 3 governance lock based on the aggregated SB3 leaderboard grouped by `(variant + algorithm)`
- Official non-diffusion finalists candidates are now fixed to:
  - `PatchTST-Attn-EntmaxHard + SAC`
  - `Mamba-DeepSets-EntmaxHard + SAC`
- Why:
  - `PatchTST-Attn-EntmaxHard + SAC` has the strongest single structural spec
  - `Mamba-DeepSets-EntmaxHard + SAC` has the strongest cross-spec stability and group-average strength
- Scope:
  - no existing trial results were modified
  - no trial/champion registry files were rewritten
  - no additional SB3 groups will be added as finalists
- Consequence for the rest of Phase 3:
  - non-diffusion finalist slots are considered closed
  - diffusion experiments proceed independently to compete for the `2 diffusion finalist slots`
  - overall Phase 3 finalist target remains:
    - `2 non-diffusion finalists`
    - `2 diffusion finalists`
