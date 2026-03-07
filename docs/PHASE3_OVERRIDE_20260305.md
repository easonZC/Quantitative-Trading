# Phase3 Override (2026-03-05)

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
