# Phase3 Override (2026-03-05)

Current status note (2026-03-15):

- the key active Phase 3 contract has now been summarized in `PIPELINE.md`,
  `ARCHITECTURE.md`, `docs/MODEL_ZOO.md`, and `docs/ALIGNMENT.md`
- this file remains the detailed migration / rollout log for the Phase 3
  contract changes
- if a high-level rule conflicts with the current contract docs or active
  configs, prefer the current contract docs and config files

## 0) 目标
本次 override 目标：
- 清理 Phase3 候选算法口径（按 `conf/exec/rl_candidates.yaml` 单一来源）。
- 用真实 IDQL 取代 `diffusion_bc_proxy` 的 Phase3 配置占位。
- 把 Phase3-2 从“随机 trial 采样”改为真实 Optuna。
- 增加 Phase3-1 显式 `scale_probe` 阶段，并把赢家 scale 写入 `auto_iteration_report.json`，供 Phase3-2 读取。

## 1) 候选算法口径收敛

### 1.1 Roster 文件
- 文件：`conf/exec/rl_candidates.yaml`
- 当前保留：
  - diffusion：`diffusion_q1`(implemented), `dtql`(implemented), `idql`(implemented)
  - non-diffusion：`sac`(implemented), `ppo`(implemented)
- 备注：`diffusion_q1` 在运行时归一化为 canonical key `diffusion_ql`。

### 1.2 归一化与别名
- `src/train_impl.py`:
  - `RL_AGENT_REGISTRY` 加入 `diffusion_q1 -> diffusion_ql` 与 `idql`。
  - `_normalize_algorithm_name` 增加 alias：`diffusion_q1 -> diffusion_ql`。
- `src/rl_agents/__init__.py`:
  - `RL_AGENT_ALIASES` 增加 `diffusion_q1 -> diffusion_ql`。
  - `IMPLEMENTED_RL_AGENT_KEYS` 增加 `idql`。

## 2) IDQL 落地实现

### 2.1 新实现内容
- 文件：`src/rl_agents/idql.py`
- 现在已实现：
  - `fit/predict/save/load/state_dict/load_state_dict`
  - 网络结构：
    - Diffusion actor（复用 `_DiffusionPolicyNetwork`）
    - Twin critic（复用 `_TwinCriticNetwork`）
    - Value network（新增 `_ValueNetwork`）
  - 训练核心：
    - critic TD 目标：`r + gamma * (1-done) * V(s')`
    - value expectile regression（`expectile`）
    - actor advantage-weighted diffusion BC（`awr_temperature`, `max_adv_weight`）

### 2.2 训练入口接线
- 文件：`src/train_impl.py`
- `_run_single_diffusion_trial` 已支持 `idql` 参数注入与 checkpoint 保存字段：
  - `gamma`, `expectile`, `awr_temperature`, `max_adv_weight`
- `_build_offline_diffusion_policy_from_checkpoint` 已支持从 checkpoint 恢复 `idql`。

### 2.3 配置替换
- `conf/train/structural_auto_iteration_real.yaml`
  - 删除 `diffusion_bc_proxy` 配置块，改为 `idql` 配置块。
- `conf/train/final_optuna_tuning_real.yaml`
  - 删除 `diffusion_bc_proxy` 配置块，改为 `idql` 配置块。
  - `search.rl.idql` 增加可调空间。

## 3) Phase3-1 新增 scale_probe

### 3.1 显式阶段
- 文件：`src/train_impl.py` (`run_structural_auto_iteration`)
- 新增 `scale_probe` 子阶段：
  - 在结构搜索前执行。
  - 默认网格：`logit_scales=[0.5,1.0,2.0]` × `cash_scales=[0.5,1.0,2.0]`。
  - 对 selected baselines × enabled algorithms 全跑该 9 组映射组合。

### 3.2 赢家写回
- 结果写入 `auto_iteration_report.json`：
  - 字段：`scale_probe`, `n_scale_probe_trials`
  - `scale_probe.winner` 包含：`logit_scale`, `cash_scale`, `winner_objective` 等
- 新增函数：
  - `_resolve_phase3_scale_probe_config`
  - `_build_phase3_scale_probe_summary`

## 4) Phase3-2 真实 Optuna 落地

### 4.1 核心变更
- 文件：`src/train_impl.py` (`run_final_optuna_tuning`)
- 由“随机 trial spec 抽样”升级为 Optuna study：
  - Sampler：`TPESampler(multivariate=True, group=True, seed=...)`
  - Pruner：`HyperbandPruner`（可切 `SuccessiveHalving`）
  - Scale：`logit_scale` / `cash_scale` 用 `suggest_float(..., log=True)`
  - DRL 超参：按 algorithm 条件读取 `search.rl.<algo>` 逐维采样

### 4.2 Phase3-1 -> Phase3-2 对接
- `run_final_optuna_tuning` 会读取 `auto_iteration_report.json` 中的 `scale_probe.winner`。
- 再将 Phase3-2 scale 搜索范围收敛为 winner 周围：
  - `low = winner * 0.5`
  - `high = winner * 2.0`

### 4.3 多 seed 聚合 Objective
- 新增配置：`search.optuna.seed_aggregation`
- 支持：
  - `method=median`
  - `method=mean_std`（`mean - std_penalty*std`）
- `n_seeds` 目前限制 `1~3`。

## 5) 配置新增项

### 5.1 structural_auto_iteration_real.yaml
- `auto_iteration.scale_probe`:
  - `enabled`
  - `logit_scales`
  - `cash_scales`
  - `winner_method`
  - `std_penalty`

### 5.2 final_optuna_tuning_real.yaml
- `search.optuna`:
  - `enabled`
  - `sampler_seed`
  - `pruner`
  - `enqueue_base_trial`
  - `seed_aggregation.{n_seeds, method, std_penalty}`

## 6) 依赖与测试

### 6.1 新依赖
- `requirements.txt` 新增：`optuna>=3.6`

### 6.2 新测试
- 新增：`tests/test_idql_agent.py`
  - 覆盖 IDQL 的 `fit/predict/save/load` 基础可用性。

### 6.3 本地验证
- 通过：
  - `python -m py_compile src/train_impl.py src/rl_agents/idql.py src/rl_agents/__init__.py`
  - `pytest -q tests/test_idql_agent.py tests/test_rl_code_archiving.py tests/test_registry_matches_model_zoo.py tests/test_real_mode_forbids_tiny.py tests/test_final_optuna_tuning.py tests/test_structural_auto_iteration.py`
- 备注：`tests/test_conf_layering.py` 仍引用历史已删除配置 `conf/train/matrix_18_sac.yaml`，属于仓库既有遗留。

## 7) 当前状态与建议
- 当前默认运行（`enabled_statuses: [implemented]`）会启用 `idql`。
- `idql_mid` 仅用于 smoke/回归，不进入 Phase3。
- `diffusion_bc_proxy` 已被 alignment 硬禁（Phase3 会直接拒绝）。

## 8) 2026-03-05 追加（对齐分层制度）
- 新增统一对齐注册表：`conf/model_alignment.yaml`
  - 覆盖 `encoders` / `mixers` / `rl_agents`
  - 字段：`alignment_tier` / `impl_mode` / `impl_mode_version`
- 新增 Phase3 硬门禁：
  - `banned` / `smoke` 算法在 Phase3 入口直接拒绝
- 报告注入元数据：
  - `algo_key` / `encoder_key` / `mixer_key`
  - `alignment_tier` / `impl_mode` / `impl_mode_version`
  - `data_mode` / `eval_protocol_id` / `seed` / `git_sha` / `config_hash`
- IDQL 拆分：
  - `idql`：official-faithful（`idql_official_v1`）
  - `idql_mid`：project-adapted smoke-only

## 9) 2026-03-07 追加（default_scale 规则改版：跨 baseline 稳健优先）
- 变更目标：
  - `default_scale` 不再走“baseline winner 二段选择”。
  - 改为“同一 scale 直接跨 baseline 聚合”，优先保证最差 baseline 不掉队。
- 新规则（maximin）：
  - baseline 内：每个 `(baseline, scale)` 先取 `baseline_metric = median(fold val_sharpe)`。
  - 跨 baseline：每个 scale 计算
    - `cross_baseline_metric_min = min(baseline_metric_list)`
    - `cross_baseline_metric_mean = mean(baseline_metric_list)`
  - 排序：`cross_baseline_metric_min desc -> cross_baseline_metric_mean desc`。
  - 第一名作为 `default_scale`。
- 落地位置：
  - `src/train_impl.py::_build_phase3_scale_probe_summary`
  - 输出新增字段：
    - `default_scale_selection_rule`
    - `scale_probe_cross_baseline_summary`
    - `scale_probe_winner_by_baseline`（保留并补充 `baseline_metric`）
- 运行约束：
  - 本次仅用已完成 probe 结果重算，不重新训练、不重跑 probe。

## 10) 2026-03-08 追加（Phase3-1 计算效率基准：SB3）
- 目标：
  - 为正式 Phase3-1 选择更快、更稳的 SB3 运行配置，再单独评估 diffusion。
  - 基准均走真实 Phase3-1 trial 核心路径，但先裁到 `fold_1` / `fold_1~2` 做效率测试。
- 基准脚本：
  - 单 trial：`scripts/experiments/benchmark_phase3_sb3_efficiency.py`
  - trial 并发：`scripts/experiments/benchmark_phase3_sb3_parallel.py`

### 10.1 单 trial：`dummy` / `subproc` 与 `n_envs`
- 测试对象：
  - `Mamba-DeepSets-EntmaxHard` + `SAC`
  - 固定 `logit_scale=2.0`, `cash_scale=1.0`
  - 先跑 `fold_1`，再用 `fold_1~2` 验证。
- 结果摘要：
  - `dummy16`：约 `179.7s`
  - `subproc16`：约 `192.1s`（慢于 `dummy16`）
  - `dummy24`：约 `132.8s`
  - `subproc24`：约 `129.5s`
  - `subproc32`：约 `105.2s`，但单 fold 指标明显劣化，不适合作为正式默认。
- 资源观察：
  - GPU 利用率大致在 `64%~70%`。
  - VRAM 峰值约 `1.1GB`，不是当前瓶颈。
  - 真正的差异来自 RAM：
    - `dummy24` 进程树 RSS 峰值约 `3GB`
    - `subproc24` 进程树 RSS 峰值约 `41GB`
- 2-fold 验证：
  - `dummy24`：约 `198.3s`，`val_sharpe_mean≈0.9571`
  - `subproc24`：约 `193.2s`，`val_sharpe_mean≈0.9349`
  - 速度差仅约 `2.6%`，但 `subproc24` RAM 成本高很多。
- 结论：
  - 正式 Phase3-1 的 SB3 单 trial 默认推荐改为：
    - `vec_env=dummy`
    - `n_envs=24`
  - `subproc24` 仅作为备选，不作为默认。

### 10.2 SB3 trial 并发：`dummy24` 基线上测 `1-way / 2-way / 3-way`
- 固定单 trial 配置：
  - `vec_env=dummy`
  - `n_envs=24`
  - `fold_1`
- 并发基准结果：
  - `1-way`
    - `trials/hour ≈ 26.70`
    - `GPU avg/max ≈ 67.5% / 80.0%`
    - 单 trial 平均耗时约 `133.0s`
  - `2-way`
    - `trials/hour ≈ 30.73`
    - `GPU avg/max ≈ 84.0% / 98.0%`
    - 单 trial slowdown 约 `1.41x`
  - `3-way`
    - `trials/hour ≈ 33.94`
    - `GPU avg/max ≈ 96.2% / 99.0%`
    - 单 trial slowdown 约 `2.38x`
- 结论：
  - 正式默认推荐：
    - `dummy24 + SB3 2-way trial parallel`
  - 冲刺模式：
    - `dummy24 + SB3 3-way trial parallel`
  - 原因：
    - `2-way` 已经明显提升吞吐，且仍保留一定 GPU 缓冲。
    - `3-way` 虽然吞吐更高，但 GPU 基本打满，更适合手动冲刺而不是默认。

### 10.3 Diffusion-QL：单 trial 优先吃满 GPU，不建议再做 trial 并发
- 基准脚本：
  - 单 trial：`scripts/experiments/benchmark_phase3_diffusion_efficiency.py`
  - trial 并发：`scripts/experiments/benchmark_phase3_diffusion_parallel.py`
  - 资源监控：`scripts/maintenance/monitor_resources.py`
- 测试对象：
  - `Mamba-DeepSets-EntmaxHard` + `diffusion_ql`
  - `fold_1`
  - 固定 `hidden_dim=64`, `diffusion_steps=4`, `epochs=32`, `utd_ratio=1`
  - 当前机器：`RTX 5090 32GB`
- 关键观察：
  - diffusion 没有类似 SB3 的 `n_envs / vec_env` 并行入口。
  - 当前真正可调的 trial 内吞吐杠杆，主要是 `batch_size`。
  - 预热探针中，守卫版 `batch_size=4` 在本机上明显过于保守：`1h` 内未跑完，VRAM 仍不到 `1GB`，不适合作为本机正式配置。
- 单 trial 对比：
  - `batch_size=32`
    - 耗时约 `1640.7s`
    - `GPU avg/max ≈ 97.7% / 100%`
    - `VRAM max ≈ 2.8GB`
    - `CPU` 进程树平均约 `100%`（约等于只吃 `1` 个逻辑核，约占整机 `208` 线程的 `0.48%`）
    - 本次 `fold_1` 指标退化为近乎全现金：`val_sharpe=0.0`
  - `batch_size=128`
    - 耗时约 `1641.1s`
    - `GPU avg/max ≈ 98.5% / 100%`
    - `VRAM max ≈ 9.2GB`
    - `CPU` 进程树平均仍约 `100%`（同样只吃约 `1` 个逻辑核）
    - 本次 `fold_1` 指标恢复正常：`val_sharpe≈1.0619`, `total_return≈0.2903`
- 单 trial 结论：
  - 在这台 `5090 32GB` 机器上，diffusion 的正式瓶颈不是 CPU，也不是 VRAM，而是单 trial 已经基本吃满 GPU 算力。
  - `batch_size=128` 相比 `32` 并没有明显增加 wall time，但显著抬高了 VRAM 利用率，并避免了本次 `batch_size=32` 的退化表现。
  - 因此本机若要跑正式 Phase3-1 diffusion，推荐优先把 trial 内配置改成：
    - `batch_size=128`
    - `hidden_dim=64`
    - `diffusion_steps=4`
    - `epochs=32`
    - `utd_ratio=1`
  - 这意味着若要把该建议落到本机正式运行，需要单独放宽 `phase3_stage1_diffusion_guard.max_batch_size`（当前 guard 还是 `4`）。

### 10.4 Diffusion-QL trial 并发：`1-way` 优于 `2-way`
- 固定单 trial 配置：
  - `batch_size=128`
  - `hidden_dim=64`
  - `diffusion_steps=4`
  - `epochs=32`
  - `fold_1`
- 并发基准结果（`2` 个 trial）：
  - `1-way`
    - `wall_sec ≈ 3285.6`
    - `trials/hour ≈ 2.19`
    - 单 trial 平均耗时约 `1641.1s`
    - `GPU avg/max ≈ 98.5% / 100%`
    - `VRAM max ≈ 9.2GB`
  - `2-way`
    - `wall_sec ≈ 3565.0`
    - `trials/hour ≈ 2.02`
    - 单 trial 平均耗时约 `3562.8s`
    - 相比 `1-way` 的单 trial slowdown 约 `2.17x`
    - `GPU avg/max ≈ 99.4% / 100%`
    - `VRAM max ≈ 18.3GB`
- 结论：
  - diffusion 不像 SB3 那样适合靠 trial 并发榨吞吐。
  - 在本机上，`2-way` 不仅没有提升 `trials/hour`，反而更慢，并把 VRAM 近乎线性翻倍。
  - 因此 diffusion 当前默认建议是：
    - `1-way` 串行 trial
    - 不启用默认 trial 并发
  - 若后续要再冲刺 diffusion，优先继续做单 trial 内部优化，而不是复制更多并发 trial。

## 11) 2026-03-08 正式化落地（进入 Phase 3-1 / 后续阶段前）

本节在与前文冲突时优先，作为当前正式执行口径。

### 11.1 SB3 正式默认值
- 正式 Phase 3-1 及后续阶段的 SB3 默认配置已经切到：
  - `vec_env: dummy`
  - `n_envs: 24`
  - `trial_parallel.sb3: 2`
- 已同步落地到正式 runner 读取的真实配置：
  - `conf/train/structural_auto_iteration_real.yaml`
  - `conf/train/final_optuna_tuning_real.yaml`
- 原因：
  - `dummy24` 在本机上兼顾 wall-clock、RAM 成本与稳定性。
  - `2-way` SB3 trial-level parallel 已验证能提高吞吐，同时保留比 `3-way` 更安全的 GPU 裕量。

### 11.2 Diffusion 正式默认值
- 正式 Phase 3-1 的 diffusion 家族默认配置已经切到：
  - `batch_size: 128`
  - `hidden_dim: 64`
  - `diffusion_steps: 4`
  - `epochs: 32`
  - `utd_ratio: 1`
  - `trial_parallel.diffusion: 1`
- Stage 3-1 diffusion guard 已同步放宽到允许这套正式参数通过：
  - `max_batch_size: 128`
  - `max_hidden_dim: 64`
  - `max_diffusion_steps: 4`
  - `max_epochs: 32`
  - `max_utd_ratio: 1`
- 原因：
  - 本机 diffusion 单 trial 已基本吃满 GPU。
  - `2-way` diffusion 并发未提升吞吐，反而增加 wall-clock 与 VRAM。

### 11.3 `dtql` 退出后续 Phase 3 roster
- `dtql` 代码实现保留，不删除：
  - `src/rl_agents/dtql.py`
  - 相关 alias / registry /测试继续保留
- 但从后续正式 Phase 3 roster / 调度 / 搜索中移除：
  - `conf/exec/rl_candidates.yaml`
  - `conf/train/final_optuna_tuning_real.yaml`
- 现在后续正式 diffusion roster 只包含：
  - `diffusion_q1`（运行时归一化为 `diffusion_ql`）
  - `idql`
- 结果：
  - Phase 3-1 / 3-2 正式调度不会再自动把 `dtql` 塞回去。

### 11.4 Structural specs 固定、落盘、恢复
- Phase 3-1 一旦完成 structural shuffle / sampling，就会把最终选中的完整结构写入：
  - `runs/auto_iteration/<run_id>/structural_specs_manifest.json`
- 文件内容不再只是 `structural_id=1..6`，而是完整记录每个选中结构的：
  - `baseline_index`
  - `baseline_variant`
  - `baseline_temporal_family`
  - `baseline_mixer_family`
  - `baseline_execution_mapping`
  - `variant`
  - `structural_id`
  - `temporal`
  - `mixer`
  - `mapping`
  - `env.lookback`
- 恢复逻辑：
  - 若 `structural_specs_manifest.json` 已存在，则直接加载并复用。
  - 不再重新 shuffle / 不再重新采样。
  - 因此同一个 `run_id` 的结构集合在中断重启后保持稳定，不发生 structure drift。

### 11.5 Trial / model 状态记录与续跑
- Phase 3-1 顶层试验清单：
  - `runs/auto_iteration/<run_id>/trial_registry.json`
- Phase 3-1 每个 trial 的 source of truth：
  - `runs/auto_iteration/<run_id>/trials/.../trial_spec.json`
  - `runs/auto_iteration/<run_id>/trials/.../trial_state.json`
  - `runs/auto_iteration/<run_id>/trials/.../trial_summary.json`
  - `runs/auto_iteration/<run_id>/trials/.../folds/<fold_id>_summary.json`
- `trial_state.json` / registry 记录：
  - `baseline / variant`
  - `algorithm`
  - `seed`
  - `structural_id`
  - `status` (`pending/running/done/failed/pruned`)
  - `status_semantic` (`pending_scheduled/pending_unscheduled/dropped_by_progressive_schedule/failed_retryable/...`)
  - `checkpoint_path`
  - `trial_summary_path`
  - `artifact_policy.mode / checkpoint_expected / checkpoint_generated`
  - `deploy.status`
  - `failure_type / failure_stage / failure_context`
  - `retry / oom_fallback`
  - `progressive_schedule.disposition / progressive_schedule.reason`
  - `fold` 级状态与 summary 路径
- 续跑规则：
  - 若某 trial 的 `trial_summary.json` 已存在，则按 artifact policy 判定是否可直接复用：
    - `deploy_after_trial` trial 仍要求 checkpoint 可解析存在。
    - `screening_only` trial 允许 `checkpoint_path=null`，不会因为缺少 checkpoint 被判成未完成。
  - 若 trial 中部分 fold 已完成，则复用已存在的 `folds/<fold_id>_summary.json`，只补跑剩余 fold。
  - diffusion trial 若已 `failed`，只有 `retryable OOM` 且自动 retry 预算仍剩余时才会被重新放回队列。
  - `cuda_invalid_config` 等终态失败不会在 resume 时反复重跑。
  - 同一 `run_id` 下已成功的 diffusion trial 不会被重新执行。

### 11.5.1 Leaderboard 归档
- Phase 3-1 现在额外把排行榜显式归档到：
  - `runs/auto_iteration/<run_id>/leaderboards/manifest.json`
  - `runs/auto_iteration/<run_id>/leaderboards/all_trials_leaderboard.json`
  - `runs/auto_iteration/<run_id>/leaderboards/all_trials_leaderboard.csv`
  - `runs/auto_iteration/<run_id>/leaderboards/non_diffusion_leaderboard.json`
  - `runs/auto_iteration/<run_id>/leaderboards/non_diffusion_leaderboard.csv`
  - `runs/auto_iteration/<run_id>/leaderboards/diffusion_leaderboard.json`
  - `runs/auto_iteration/<run_id>/leaderboards/diffusion_leaderboard.csv`
- 归档内容包括：
  - `overall_rank / group_rank`
  - `group`（`diffusion` 或 `non_diffusion`）
  - `variant / algorithm / seed / structural_id`
  - `val_score / val_sharpe / total_return / max_drawdown_mean / turnover_mean / n_folds`
  - `logit_scale / cash_scale / topk`
  - `passes_stage1_hard_filters / passes_real_hard_filters`
  - `checkpoint_path`
- 这样 SB3-first 当前榜单与后续 diffusion Phase 3-1 榜单都会按同一 schema 固化，后续查 leaderboard 不必重新从大 report 手工抽取。

### 11.6 Final Optuna / 后续阶段续跑口径
- Final Optuna 也改成了稳定 trial-root 目录：
  - `runs/final_optuna/<run_id>/finalists/<finalist_id>/trials/trial_<id>/`
- 每个 final trial 会写：
  - `trial_spec.json`
  - `trial_state.json`
  - `trial_summary.json`
  - `seed_*` 子目录（每个 seed 子运行继续使用与 Phase 3-1 相同的 per-fold resume 文件）
- 顶层清单：
  - `runs/final_optuna/<run_id>/trial_registry.json`
- 恢复逻辑：
  - 若 aggregate `trial_summary.json` 已存在，则该 final trial 直接视为完成并复用。
  - 若 aggregate summary 未完成，但 seed 子目录里已有完成 fold / 完成 seed 的状态文件，则在重跑到相同 `trial_id` 时继续复用，不重复训练已完成部分。

### 11.7 中断后如何恢复
- Phase 3-1 / Final Optuna 都支持通过固定 `run_id` 或 `resume_run_id` 恢复到同一 run 目录。
- 恢复时 runner 会：
  - 复用既有 `run_manifest.json`
  - 复用 `structural_specs_manifest.json`（Phase 3-1）
  - 复用 `trial_registry.json`
  - 跳过已有 `trial_summary.json` 的已完成 trial
  - 复用已有 `fold` summary，不重新训练已完成 fold
  - diffusion 侧会把 manifest 中未入围 progressive 的 slot 继续保留，但在 `status_semantic` 中明确标成 `pending_unscheduled` 或 `dropped_by_progressive_schedule`
  - diffusion 侧单个 worker 异常不会再中断整个 Phase 3-1 run；失败 trial 会在 state / registry 中落盘后继续后续 trial

### 11.8 SB3-first 启动配置
- 为了先跑 non-diffusion / SB3 family，新增临时正式启动口径：
  - `conf/exec/rl_candidates_phase3_sb3_first.yaml`
  - `conf/train/structural_auto_iteration_real_sb3_first.yaml`
- 该配置只启用：
  - `sac`
  - `ppo`
- diffusion candidate 保留在文件中但标记为 `parked`，不会进入本轮 SB3-first 调度。

## 12. 2026-03-09：Phase 3-2 finalists refinement 修正

### 12.1 范围与原则
- 本次修改只作用于 Phase 3-2：
  - `conf/train/final_optuna_tuning_real.yaml`
  - `src/train_impl.py` 中 `build_final_optuna_trial_specs` / `run_final_optuna_tuning`
- 不影响已经在跑的 Phase 3-1：
  - 不改 `conf/train/structural_auto_iteration_real.yaml`
  - 不改当前 `runs/auto_iteration/...` 已经生成的 structural specs / trial 进度
- 本次仍是 finalists refinement，不是重新开始 Phase 3-1：
  - 只做 lookback / PatchTST / Mamba / DeepSets 的合理补救
  - 不把 lookback 扩到 `64+`
  - RL 搜索空间不做大改

### 12.2 Lookback 小幅补救
- `search.env.lookback` 从：
  - `[8, 12, 16]`
- 改为：
  - `[12, 16, 24, 32, 64]`
- 原因：
  - 旧区间对 finalists 偏短，对 `PatchTST` / `Mamba` 都不太公平
  - `12/16/24/32/64` 是小范围补救；`64` 作为上界保留，但 3-2 仍不是重新做大规模结构搜索
- 同时修复了 Final Optuna 的一个隐藏回流问题：
  - finalist/base 的旧默认 `lookback=8` 不会再被自动插回 3-2 搜索空间
  - 结构维度采样现在严格受配置 `choices` 约束

### 12.3 PatchTST 搜索空间收敛
- `search.patchtst.patch_len` 从：
  - `[8, 16, 32]`
- 改为：
  - `[4, 8, 12, 16]`
- `search.patchtst.stride_ratio` 从：
  - `[0.25, 0.5, 1.0]`
- 改为：
  - `[0.25, 0.5]`
- `search.patchtst.d_model` 从：
  - `[64, 128, 256]`
- 改为：
  - `[64, 128]`
- `search.patchtst.n_heads_by_d_model` 改为：
  - `"64": [4, 8]`
  - `"128": [8]`
- 原因：
  - 旧配置在短 lookback 下经常出现 `patch_len > lookback` 或只有 `1 patch`
  - `stride_ratio=1.0` 在当前序列长度下很容易导致 patching collapse
  - finalists refinement 阶段没有必要再把 `d_model=256` 拉进来消耗 trial
- 额外修正：
  - Final Optuna 现在会实际采样 `enc_n_heads`
  - 不再只是沿用 finalist/base 的 head 数

### 12.4 Mamba / DeepSets 轻量化
- `search.mamba.d_model` 从：
  - `[64, 128, 256]`
- 改为：
  - `[64, 128]`
- `search.mamba.n_layers` 从：
  - `[2, 4, 6, 8]`
- 改为：
  - `[2, 4, 6]`
- 保留：
  - `d_conv: [2, 4]`
  - `dropout: [0.05, 0.15, 0.25]`
- `search.mixer_deepsets.hidden_dim` 从：
  - `[64, 128, 256]`
- 改为：
  - `[64, 128]`
- 原因：
  - 在当前 finalists refinement 区间里，`Mamba d_model=256 / n_layers=8` 仍然偏重、性价比低
  - `DeepSets hidden_dim=256` 在 finalists refinement 阶段也偏重，容易浪费 trial 预算

### 12.5 PatchTST legality guard
- Phase 3-2 新增 PatchTST 合法性检查，至少保证：
  - `patch_len <= lookback`
  - 有效 patch token 数量 `>= 2`
  - `1 patch + CLS` 不视为合法结构
- 同时增加软优选口径：
  - `patch_tokens >= 3` 记为“正常优选”
  - `patch_tokens == 2` 仍然允许进入 3-2，但会被标记为 `borderline`
- 加入位置：
  - `build_final_optuna_trial_specs`
    - 非-Optuna fallback / dry-run 构造阶段
    - 非法 spec 会被直接 `skip`
  - `run_final_optuna_tuning`
    - Optuna objective 在训练前检查
    - 非法 trial 会直接 `prune`
    - 不进入训练
- 记录方式：
  - 控制台打印：
    - `FINAL_OPTUNA_INVALID_PATCH_CONFIG ...`
    - `FINAL_OPTUNA_BORDERLINE_PATCH_CONFIG ...`
  - `trial_state.json` 记录：
    - `status: pruned`
    - `last_error: invalid_patch_config:...`
  - `trial_spec.json` 会额外写入：
    - `patchtst_validation.patch_tokens`
    - `patchtst_validation.preferred`
  - `trial_registry.json` 会同步反映该 trial 已被 prune
- `enqueue_base_trial` 也增加检查：
  - 如果 finalist/base PatchTST 自身非法，则不会 enqueue 进入 study

### 12.6 为什么这不会把 3-2 变成新的 3-1
- 搜索空间整体是收敛而不是扩张：
  - lookback 只到 `32`
  - PatchTST 容量收敛到 `d_model <= 128`
  - Mamba 收敛到 `d_model <= 128` 且 `n_layers <= 6`
  - DeepSets 收敛到 `hidden_dim <= 128`
- RL 搜索空间没有做结构性放大
- 修改重点是修正 finalists refinement 中已经暴露出的明显偏置，而不是重新全面洗牌 structural search

## 13. 2026-03-09：Non-diffusion finalists 手动锁定

### 13.1 决策范围
- 这是一条 **Phase 3 pipeline state** 决策，用于在 diffusion 组开始前先锁定 non-diffusion finalists。
- 本决策：
  - **不修改** 已有 trial 记录
  - **不修改** 已有训练结果
  - **不重跑** SB3
  - **不改写** 当前 champion selection / finalist selection 训练逻辑
- 本决策只是在 Phase 3 状态文档中把 non-diffusion finalists 口径显式固定下来，保证后续人工 review / pipeline handoff 可复现。

### 13.2 决策依据
- 数据来源：
  - `runs/auto_iteration/20260308-120421/leaderboards/non_diffusion_leaderboard.csv`
  - `docs/archive/status/PHASE3_ARCHIVE_AND_SB3_LEADERBOARD_20260309.md`
- 评估口径：
  - 不是按 `structural_id` 单条 trial 直接占榜
  - 而是先按 `(variant + algorithm)` 聚合 / 去重后再审阅
- 采用的判断原则：
  - `PatchTST-Attn-EntmaxHard + SAC`：
    - 当前拥有最强单个 structural spec
  - `Mamba-DeepSets-EntmaxHard + SAC`：
    - 在同组多个 structural specs 上表现最稳
    - 组均值 `sharpe / return` 最强

### 13.3 已锁定的 non-diffusion finalists
- 从现在开始，Phase 3 的 **official non-diffusion finalists candidates** 固定为：
  - `PatchTST-Attn-EntmaxHard + SAC`
  - `Mamba-DeepSets-EntmaxHard + SAC`

### 13.4 后续执行口径
- 不再新增其他 SB3 组进入 finalists 名单。
- diffusion 实验继续独立进行，并只竞争：
  - `2 diffusion finalist slots`
- 因此本轮 Phase 3 最终 finalists 目标口径为：
  - `2 non-diffusion finalists`（已锁定）
  - `2 diffusion finalists`（待 diffusion Phase 3-1 完成后选出）

### 13.5 可复现性说明
- 此锁定是 **文档化的治理决策**，而不是重写历史结果：
  - `runs/auto_iteration/20260308-120421/auto_iteration_report.json`
  - `runs/auto_iteration/20260308-120421/champions_report.json`
  - `runs/auto_iteration/20260308-120421/trial_registry.json`
  - 以上文件保持原样不变
- 后续若需要解释为什么 non-diffusion finalists 不是简单按 spec-level raw top slots 产生，应以本节为准。

## 14. 2026-03-09：Diffusion Phase 3-1 渐进式 spec schedule

### 14.1 目标
- 不改变 structural spec 生成逻辑：
  - 仍然完整生成 / shuffle / 分配 `structural_id`
  - 仍然完整落盘到 `structural_specs_manifest.json`
- 不改变 trial / registry / summary 文件结构
- 只改变 **diffusion trial 的实际调度顺序和调度数量**

### 14.2 执行策略
- diffusion `(variant + algorithm)` 组合统一走渐进式 schedule：
  - **Stage 1**：所有 diffusion 组合先运行 `structural_id=1`
  - **Stage 2**：按当前 pipeline 既有排序逻辑做一次中间排名，只保留前 `50%` 组合继续运行 `structural_id=2`
  - **Stage 3**：再次按既有排序逻辑排名，只保留前 `4` 个组合继续运行 `structural_id=3`
- 排序逻辑不引入新指标，仍沿用：
  - hard filters
  - `val_score`
  - `val_sharpe`
  - `total_return`

### 14.3 不变的部分
- 已执行的 spec 仍然是标准 Phase 3 trial：
  - `trial_spec.json`
  - `trial_state.json`
  - `trial_summary.json`
  - `folds/<fold_id>_summary.json`
- 未执行的 spec：
  - 仍保留在 manifest / registry 对应列表中
  - 但不会被调度运行
- SB3 已完成结果保持完全不变。

### 14.4 当前正式配置
- 新增配置位于：
  - `conf/train/structural_auto_iteration_real.yaml`
- 默认值：
  - `auto_iteration.diffusion_progressive_spec_schedule.enabled: true`
  - `max_structural_specs: 3`
  - `stage2_top_fraction: 0.5`
  - `stage3_top_k: 4`

### 14.5 当前 active roster 下的预算变化
- 当前 diffusion `(variant + algorithm)` 组合数：
  - `6`
  - 来源：`3` 个 active baselines × `2` 个 active diffusion algorithms（`diffusion_ql`, `idql`）
- 旧 diffusion 固定 `3 specs / group` 预算：
  - `18 trials`
- 新渐进式 schedule 预算：
  - `6 + 3 + 3 = 12 trials`
- 说明：
  - 这里比较的是 diffusion 原本的 `3 specs / group` 执行预算
  - structural manifest / registry 仍会完整 materialize 更大的 spec 列表，方便恢复与追踪

### 14.6 可恢复性
- schedule 状态会写入：
  - `run_manifest.json`
  - `auto_iteration_report.json`
  - `champions_report.json`
- 恢复时不会重新 shuffle structural specs：
  - 仍以 `structural_specs_manifest.json` 为唯一真值
- 恢复时 schedule 会根据已完成 diffusion trial 的标准 summary 文件自动推导当前 stage，并继续补跑剩余 stage。

## 15. 2026-03-10：Phase 3-2 PatchTST legality 前移与 Optuna 执行语义核查

### 15.1 PatchTST legality 前移到 suggest/search
- 适用阶段：
  - `Phase 3-2 final_optuna_tuning`
- 修正目标：
  - 不再让 PatchTST 非法结构先进入完整 trial，再靠训练前 validator / prune 才发现问题
  - 直接在 3-2 的 suggest/search 阶段按 `lookback` 采样合法子空间
- 当前强制约束：
  - `patch_len <= lookback`
  - 有效 patch token 数 `>= 2`
  - 若存在可选空间，则优先采样 `patch_tokens >= 3` 的 preferred 子空间
- 落地方式：
  - `run_final_optuna_tuning` 中先采样 `lookback`
  - 再通过 `src/train_impl.py::_phase3_resolve_patchtst_legal_sampling_space(...)`
    生成当前 `lookback` 下的合法 PatchTST 采样子空间
  - `_phase3_sample_temporal_override(...)` 对 PatchTST 只从该合法子空间做 Optuna suggest
- 结果：
  - Optuna trial 不再把预算浪费在 `patch_len > lookback` 或 `patch_tokens < 2` 的 PatchTST 配置上
  - 训练前 PatchTST validator 仍保留为 defensive check，但正常路径下不应再命中

### 15.2 TPE sampler 与 fold-based pruner 的实际代码路径
- TPE sampler 实例化位置：
  - `src/train_impl.py::_resolve_phase3_final_optuna_sampler_and_pruner(...)`
  - 在 `run_final_optuna_tuning(...)` 内被调用，然后传给 `optuna.create_study(...)`
  - 当前实际 sampler：
    - `optuna.samplers.TPESampler(multivariate=True, group=True, seed=...)`
- pruner 实例化位置：
  - 同一个 helper `_resolve_phase3_final_optuna_sampler_and_pruner(...)`
  - 默认：
    - `optuna.pruners.HyperbandPruner()`
  - 若配置写 `successivehalving / sha`：
    - `optuna.pruners.SuccessiveHalvingPruner()`
- fold-based prune 触发位置：
  - `run_final_optuna_tuning(...)` 内 `_fold_prune_hook`
  - `_fold_prune_hook` 现在委托给
    `src/train_impl.py::_phase3_final_optuna_fold_prune_decision(...)`
  - 每个 fold 完成后都会先 `trial.report(...)`
  - 但 prune warmup 现在显式要求：
    - 默认至少完成前 `2` 个 folds 后，才允许进入 `trial.should_prune()` 与 gap-rule
    - 因此 `fold1` 不会因为 Hyperband / gap-rule 的噪声直接被剪掉
  - 当前最早允许 prune 的 fold：
    - `fold2`
  - 配置入口：
    - `run_final_optuna_tuning(...)` 读取 `optuna.min_prune_folds`
    - 默认值为 `2`
- 真正停止后续 folds 的位置：
  - `_run_single_structural_sb3_trial(...)` 与 `_run_single_diffusion_trial(...)`
    在每个 fold 完成后调用 `fold_prune_hook`
  - 若返回 prune，则立即 `raise _Phase3FoldPruned(...)`
  - `run_final_optuna_tuning(...)` 捕获该异常后立刻转换成
    `optuna.TrialPruned(...)`
  - 因此后续 folds / seeds 不会继续执行，不是“最后才补标记”

### 15.3 prune 后状态语义
- Optuna study 内：
  - trial 状态为 `PRUNED`
- 本地 `trial_state.json` / `trial_registry.json`：
  - trial 状态写为 `pruned`
  - `last_error` 记录 prune reason
  - `seed_runs.<seed_k>.status` 也会写成 `pruned`

### 15.4 final_optuna objective 与最终排序对齐
- 修复前：
  - `run_final_optuna_tuning(...)::_objective(...)` 返回的是 seed 聚合 Sharpe 目标
  - 但 runner 收尾阶段会再调用
    `src/train_impl.py::_apply_soft_scores_to_final_optuna_trials(...)`
    / `compute_rank_val_scores(...)`
    重写 `val_score`
  - 这会形成：
    - Optuna optimize 的是 A
    - 最终 `best_by_finalist / best_overall` 排序用的是 B
- 修复后：
  - 新增统一 helper：
    - `src/train_impl.py::_phase3_final_optuna_score_payload(...)`
    - `src/train_impl.py::_phase3_final_optuna_resolve_raw_objective_score(...)`
  - `_objective(...)` 训练结束后直接用该 helper 生成最终 `val_score`
  - `trial_summary.json` / `metrics_agg` 会显式记录：
    - `final_optuna_objective_formula`
    - `final_optuna_objective_raw`
    - `final_optuna_objective_value`
    - `final_optuna_objective_hard_filters_passed`
    - `final_optuna_objective_hard_filter_reason`
  - resume 读取已有 `trial_summary.json` 时也会通过同一 helper 回填旧 summary，避免新旧 trial 混用两套语义
  - runner 收尾阶段不再对 final_optuna trial 重新做 rank-based soft-score 覆写
- 当前 final_optuna 的实际主排序：
  - 主键：
    - `val_score` 升序
  - 次键：
    - `val_sharpe` 降序
    - `total_return` 降序
    - `seed` 升序
    - `trial_id` 升序
- 当前 `val_score` 的语义：
  - `median` 聚合时：
    - `val_score = -median(seed val_sharpe)`
  - `mean_std` 聚合时：
    - `val_score = -(mean(seed val_sharpe) - std_penalty * std(seed val_sharpe))`
  - 若最终聚合指标未通过 REAL hard filters：
    - 在上述 raw objective 上额外加固定 penalty
    - 这样 Optuna optimize 与最终 best/champion selection 会优先选择 hard-filter-passing trial

### 15.5 最小验证
- 新增 / 更新测试：
  - `tests/test_final_optuna_tuning.py`
- 已验证：
  - PatchTST legality 子空间会过滤非法 `patch_len / stride_ratio`
  - PatchTST Optuna temporal sampling 不再暴露非法选项
  - TPE sampler / Hyperband pruner 会被实际创建并装入 study
  - fold prune 决策在 `fold1` 不会过早触发，在 `fold2` 之后才允许 Hyperband / gap-rule
  - final_optuna objective 对 hard-filter failure 会加 penalty，且与最终 `best_by_finalist / best_overall` 的 `val_score` 使用同一来源

## 16. 2026-03-10：Phase 3-1 screening-only artifact contract

### 16.1 目标
- Phase 3-1 现在可以按 screening-only 运行：
  - 只做 CV folds
  - 聚合 `val_score / val_sharpe / total_return`
  - 输出 leaderboard / champions / finalists 所需状态
- 不再默认让每个 Phase 3-1 trial 在 folds 结束后额外做一次 deploy / checkpoint 产物训练。
- 该改动不改变：
  - Phase 3-1 排名逻辑
  - hard filters
  - champion / finalist 选择逻辑
  - Phase 3-2 final Optuna trial 自身产 checkpoint 的逻辑

### 16.2 配置入口
- 新增 Phase 3-1 artifact policy：
  - `auto_iteration.trial_artifacts.screening_only`
  - `auto_iteration.trial_artifacts.deploy_after_trial`
- 当前 REAL Phase 3-1 默认口径：
  - `conf/train/structural_auto_iteration_real.yaml`
  - `screening_only: true`
  - `deploy_after_trial: false`

### 16.3 Phase 3-1 screening-only 现在会产出什么
- 仍然产出：
  - `trial_spec.json`
  - `trial_state.json`
  - `trial_summary.json`
  - `folds/<fold_id>_summary.json`
  - `trial_registry.json`
  - `leaderboards/*`
  - `auto_iteration_report.json`
- 默认不再产出：
  - 每个 trial 的 deploy checkpoint
  - 每个 trial 的额外 post-fold deploy artifact

### 16.4 trial_state / summary / registry 的新语义
- `status=done` 但 `checkpoint_path=null` 现在是合法状态，只要该 trial 的 artifact policy 为 screening-only。
- Phase 3-1 状态文件新增 / 强化：
  - `artifact_policy.mode`
  - `artifact_policy.deploy_after_trial`
  - `artifact_policy.checkpoint_expected`
  - `artifact_policy.checkpoint_generated`
  - `deploy.status`
- resume 语义：
  - `deploy_after_trial` trial 仍要求 checkpoint 存在，缺失则不视为可复用完成态。
  - `screening_only` trial 则允许 `checkpoint_path=null` 并直接复用，不会重跑已完成 folds。

### 16.5 下游 checkpoint 责任重分配
- Phase 3-2 finalist materialization：
  - 不再强制要求每个 Phase 3-1 finalist 都有 source checkpoint
  - `source_checkpoint_path` 可以为空
- Phase 3-2 final Optuna trial：
  - 默认先以 screening-only 方式只跑 CV folds，不再为每个 Optuna trial 额外做 deploy
  - `trial_summary.json` / `trial_state.json` 允许 `checkpoint_path=null`
  - 只有每个 finalist 的 best trial 才会在 promotion 前补做一次显式 deploy，并生成 checkpoint
  - `best_by_finalist / best_overall / best_models` 最终使用的是这些 best-trial deploy checkpoint
- Phase 4 / post-selection：
  - 继续读取 final Optuna promoted `best_model_path`
  - 不依赖每个 Phase 3-1 source trial 都先 deploy 一遍

### 16.6 最小兼容性修复
- `_load_phase3_trial_summary(...)` 现在按 `artifact_policy.checkpoint_expected` 判定 summary 是否完整：
  - screening-only summary 可无 checkpoint
  - deploy-mode summary 仍要求 checkpoint 可解析存在
- `select_final_optuna_finalists(...)` 现在允许从 screening-only Phase 3-1 报告中选 finalist：
  - `checkpoint_path` 可为空
  - 若 source checkpoint 为空则不会报错
  - 若明确给了 checkpoint path 但文件不存在，仍然报错

## 17. 2026-03-10：Phase 3-2 best-trial-only deploy / 15-trial cap / OOM fail-safe

### 17.1 目标
- 本次只修正 `Phase 3-2 final_optuna_tuning` 的执行契约，不改变：
  - objective
  - hard-filter penalty
  - fold pruner / Hyperband / TPE sampler
  - 最终 ranking / champion selection 逻辑
- 目标是把 `Phase 3-2` 从：
  - 每个 Optuna trial 都额外做一次 deploy 训练
- 改成：
  - 每个 Optuna trial 只做 CV folds
  - 每个 finalist 只在其 best trial 上做一次 deploy

### 17.2 真实 search cap 现在固定为 15
- 配置文件：
  - `conf/train/final_optuna_tuning_real.yaml`
  - `search.max_trials_per_model: 15`
- 运行时读取统一收口到：
  - `src/train_impl.py::_resolve_phase3_final_optuna_max_trials_per_model(...)`
- runner 启动 study 前会打印：
  - `FINAL_OPTUNA_SEARCH_CAP max_trials_per_model=15`
- 这样可以避免旧默认值或局部 hard-coded trial cap 覆盖配置。

### 17.3 Optuna trial 现在是 screening-only
- `run_final_optuna_tuning(...)` 中真实调用：
  - `_run_single_diffusion_trial(..., deploy_after_trial=False)`
  - `_run_single_structural_sb3_trial(..., deploy_after_trial=False)`
- 这意味着每个 final Optuna trial 现在只会：
  - 运行 folds
  - 聚合 `metrics_by_fold / metrics_agg / val_score`
  - 写 `trial_summary.json` / `trial_state.json` / `trial_registry.json`
- 不再默认执行：
  - post-fold deploy 训练
  - per-trial checkpoint 产出
- trial 日志会显式打印：
  - `FINAL_OPTUNA_TRIAL ... deploy_after_trial=0`

### 17.4 checkpoint / summary / registry 新语义
- `Phase 3-2` trial 现在允许：
  - `status=done`
  - `checkpoint_path=null`
  - `artifact_policy.mode=screening_only`
- 新增 / 强化兼容逻辑：
  - `src/train_impl.py::_normalize_final_optuna_trial_summary_payload(...)`
- 语义是：
  - screening-only final Optuna trial 的 summary 仍然是合法完成态，可 resume / 可进入 registry
  - 只有当 `artifact_policy.checkpoint_expected=true` 时，缺失 checkpoint 才会被视为无效 summary

### 17.5 best trial 才做 deploy
- 新增 best-trial materialization helper：
  - `src/train_impl.py::_materialize_final_optuna_best_trial_checkpoint(...)`
- 触发时机：
  - `best_by_finalist` 选出后
  - 正式 promotion / 复制到 `best_models/` 之前
- 行为：
  - 若 best trial 还没有 checkpoint，则对该 best trial 再跑一次显式 deploy
  - deploy 产物写在：
    - `runs/final_optuna/<run_id>/finalists/<finalist_id>/trials/trial_<id>/best_trial_deploy/`
  - 成功后将该 checkpoint 回填到该 trial 的：
    - `trial_summary.json`
    - `trial_state.json`
    - `trial_registry.json`
- 运行时日志：
  - `FINAL_OPTUNA_BEST_TRIAL_DEPLOY_START`
  - `FINAL_OPTUNA_BEST_TRIAL_DEPLOY_DONE`

### 17.6 OOM 不再中断整个 study
- `Phase 3-2` objective 内若出现 CUDA OOM：
  - 会被分类为 `failure_type=cuda_oom`
  - 写入 `trial_state / trial_summary / trial_registry / Optuna user_attrs`
  - 该 Optuna trial 会记为 `FAIL`，不是 `PRUNED`
  - `study.optimize(..., catch=(...cuda oom...))` 会继续后续 trial
- OOM 后还会执行 fail-safe 清理：
  - `torch.cuda.empty_cache()`
  - `gc.collect()`
- 这样可降低：
  - trial A OOM 后残留显存导致 trial B 立即再次 OOM 的概率

### 17.7 最小验证
- 已更新 / 新增测试：
  - `tests/test_final_optuna_tuning.py`
- 已验证：
  - `max_trials_per_model` 读取使用配置值
  - screening-only final Optuna summary 允许 `checkpoint_path=null`
  - 若 summary 声明 checkpoint 必须存在但文件缺失，则不会被错误地当成完成态
  - `python -m py_compile src/train_impl.py tests/test_final_optuna_tuning.py`
  - `./.phase3-py311/bin/pytest -q tests/test_final_optuna_tuning.py tests/test_structural_auto_iteration.py`
