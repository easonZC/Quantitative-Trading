# MODEL_ZOO 对齐审计（2026-03-05）

> Note (2026-03-15):
> 当前生效的高层 contract 已沉淀到 `docs/MODEL_ZOO.md` 与
> `docs/ALIGNMENT.md`。本文件保留为详细审计证据与历史推理记录。

## 0. 范围
本审计覆盖当前项目里实际可用的：
- Encoder: `tcn`, `patchtst`, `mamba_ssm`（及 `fallback_gru`）
- Mixer: `attn`, `deepsets`, `none`
- RL: `sac`, `ppo`, `diffusion_ql`, `dtql`, `idql`, `idql_mid`（`diffusion_bc_proxy` 已禁用）

审计目标：对照 `docs/MODEL_ZOO.md` 与官方论文/官方仓库实现，判断“是否同一类算法、是否有关键偏差、偏差风险”。

## 1. 外部锚点（官方来源）
- [R1] TCN 官方代码（locuslab/TCN）: https://github.com/locuslab/TCN
- [R2] PatchTST 官方仓库: https://github.com/yuqinie98/PatchTST
- [R3] PatchTST 论文: https://arxiv.org/abs/2211.14730
- [R4] Mamba 官方仓库: https://github.com/state-spaces/mamba
- [R5] DeepSets 论文: https://arxiv.org/abs/1703.06114
- [R6] Transformer 论文: https://arxiv.org/abs/1706.03762
- [R7] SB3 文档: https://stable-baselines3.readthedocs.io/
- [R8] Diffusion-QL 论文: https://arxiv.org/abs/2208.06193
- [R9] Diffusion-QL 官方仓库: https://github.com/Zhendong-Wang/Diffusion-Policies-for-Offline-RL
- [R10] DTQL 论文: https://arxiv.org/abs/2405.19690
- [R11] DTQL 官方仓库: https://github.com/TianyuCodings/Diffusion_Trusted_Q_Learning
- [R12] IDQL 论文: https://arxiv.org/abs/2304.10573
- [R13] IDQL 官方仓库: https://github.com/philippe-eecs/IDQL

## 2. 对齐结论（摘要）
- `tcn`: **高对齐**（核心 block 与官方 TCN 结构一致）。
- `mamba_ssm`: **高对齐**（调用官方 `mamba-ssm` block，外加 CPU fallback 补丁）。
- `patchtst`: **中高对齐**（有 patching+Transformer 主体，但输出头简化为表示学习池化，不是原论文 forecast head）。
- `attn mixer`: **中高对齐**（标准多头注意力 + mask；属于 Transformer 家族实现）。
- `deepsets mixer`: **高对齐**（`phi -> pool -> rho` 结构明确）。
- `sac/ppo`: **高对齐**（直接封装 SB3 加载与预测）。
- `diffusion_ql`: **中对齐**（核心是 diffusion actor + Q-learning + BC 组合；但训练数据/训练流程是项目化简版）。
- `dtql`: **中对齐**（在 `DiffusionQL` 基础上加入 trust regularization；与论文完整训练细节仍有差距）。
- `idql`: **高对齐**（official-faithful 路线：expectile value、advantage-weighted actor、weight clip、语义ID可审计）。
- `idql_mid`: **smoke-only**（保留旧工程版用于回归/烟测，不进入 Phase3）。
- `diffusion_bc_proxy`: **banned**（禁止进入 Phase3）。

## 3. 逐项审计

### 3.1 TCN
- 本地实现证据：
  - `src/models/encoders/tcn_encoder.py:35-71`（双卷积 + Chomp + 残差）
  - `src/models/encoders/tcn_encoder.py:95-107`（dilation=`2**idx`）
- 对齐判断：高。
- 说明：与 [R1] 的 TemporalBlock 设计同族，属于标准 causal TCN。

### 3.2 PatchTST
- 本地实现证据：
  - `src/models/encoders/patchtst_encoder.py:77-85`（patch unfold）
  - `src/models/encoders/patchtst_encoder.py:50-63`（TransformerEncoder）
  - `src/models/encoders/patchtst_encoder.py:93`（mean pooling 输出表示）
- 对齐判断：中高。
- 差异点：
  - 与 [R2][R3] 相比，本地更偏“特征提取器”，而非原版监督预测头。
- 风险：低到中（用于 RL state encoder 合理，但不等价于论文 forecasting 实验设置）。

### 3.3 Mamba
- 本地实现证据：
  - `src/models/encoders/mamba_ssm_encoder.py:79-91`（导入官方 `Mamba`）
  - `src/models/encoders/mamba_ssm_encoder.py:115-121`（`d_state/d_conv/expand/use_fast_path`）
  - `src/models/encoders/mamba_ssm_encoder.py:20-76`（CPU 路径补丁）
- 对齐判断：高。
- 差异点：CPU fallback patch 是工程增强，不是论文核心差异。

### 3.4 Mixer（Attn / DeepSets）
- Attn 本地实现：`src/models/mixers/attention_mixer.py:28-57`
  - 标准 MHSA + FFN + 残差层；使用 `key_padding_mask` 处理不可交易资产。
  - 对齐来源：Transformer 机制 [R6]。
- DeepSets 本地实现：`src/models/mixers/deepsets_mixer.py:30-55`
  - 清晰 `phi -> masked pool(mean/sum) -> rho`。
  - 对齐来源：DeepSets 论文 [R5]。
- 对齐判断：高。

### 3.5 SAC / PPO
- 本地实现证据：
  - `src/policies/sb3_sac.py:20-37`
  - `src/policies/sb3_ppo.py:20-37`
- 对齐判断：高。
- 说明：直接通过 SB3 `load/predict`，与 [R7] 一致。

### 3.6 Diffusion-QL
- 本地实现证据：
  - `src/rl_agents/diffusion_ql.py:251-262`（actor 目标：`BC - Q`）
  - `src/rl_agents/diffusion_ql.py:341-372`（critic TD + actor 训练）
  - `src/train_impl.py:5882-5920`（离线数据由环境行为策略采样构建）
- 对齐判断：中。
- 差异点：
  - 官方 [R8][R9] 常见离线基准数据与训练 recipe 更复杂；本地使用项目内 rollout dataset，且 pipeline 更轻量。

### 3.7 DTQL
- 本地实现证据：
  - `src/rl_agents/dtql.py:32-48`（在 BC-Q 目标上增加 trust loss）
- 对齐判断：中。
- 差异点：
  - 与 [R10][R11] 完整论文/官方实验设置相比，当前实现是“核心思想映射版”，不是逐模块 1:1 复刻。

### 3.8 IDQL（`idql`，官方高对齐）
- 本地实现证据：
  - `src/rl_agents/idql.py`（expectile value regression）
  - `src/rl_agents/idql.py`（advantage-weighted actor update）
  - `src/rl_agents/idql.py`（weight clip / 语义ID / 可审计配置字段）
- 对齐判断：高。
- 与 [R12][R13] 对比：
  - 已按本项目约束对齐 IDQL 核心语义：`expectile`、`exp(A/temperature)`（兼容 beta）、`weight_clip`。
  - 报告口径固定写入：`algo_semantics_id=idql_official_v1`。

### 3.9 IDQL 中对齐回归版本（`idql_mid`）
- 本地实现证据：`src/rl_agents/idql_mid.py`
- 结论：保留旧工程实现用于回归/烟测，不参与 Phase3 排名与正式训练。

### 3.10 diffusion_bc_proxy
- 本地实现证据：`src/rl_agents/diffusion_bc_proxy.py`
- 结论：`banned`，Phase3 代码层面硬拒绝。

## 4. 与 MODEL_ZOO 一致性
- `docs/MODEL_ZOO.md` 的 machine-readable registry 已补齐 `idql`。
- Runtime alias 处理已支持 `diffusion_q1 -> diffusion_ql`：
  - `src/train_impl.py:4852-4862`
  - `src/rl_agents/__init__.py:19-22`

## 5. 关键风险与建议
- 风险 A：离线 diffusion 系列当前训练数据来源是项目内 rollout，不是论文常用标准离线数据集；跨论文表格对比会有口径偏差。
- 风险 B：`dtql/idql` 目前属于“核心思想实现”而非“官方 repo 完整训练 recipe 复刻”。
- 建议：
  1. 若要做“论文级可比”，新增 `official_mode`（数据、归一化、训练步数、loss细节对齐官方脚本）。
  2. 在报告里明确区分 `official-faithful` vs `project-adapted` 两种实现标签。
