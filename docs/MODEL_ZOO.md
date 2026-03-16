## Executive summary

本报告总结并补全了 `ARCHITECTURE.md` 中提到的模型族（时序表征 Backbones、截面交互 Mixers、在线/离线/生成式 RL Agents、稀疏权重映射 entmax/sparsemax），并给出：

- **模型清单**：逐一列出文档中出现的所有模型/变体。
- **权威实现锚点**：对应论文（arXiv/会议）与官方/主流开源实现仓库（GitHub），以及可直接用的 Python 库入口（SB3 / d3rlpy / HuggingFace / pytorch-forecasting 等）。
- **Canonical 配置**：尽量提供“原论文/官方脚本/权威库默认”中可复现的一组超参数（注意：许多 RL/OfflineRL/Diffusion 方法对任务敏感，真正复现通常以官方 repo 的 config/脚本为唯一真值）。
- **Network Topology**：用模块级结构拆解每个模型（输入→核心 block→输出），并指出做金融时序（stock price / OHLCV / returns）时常见的口径偏移与注意事项。

> 重要：本项目主线采用 **SchemeA（Logits Action）**：Policy 输出连续动作 `a_t∈[-1,1]^(N+1)`（logits/偏好分），环境/执行层将 logits 映射为可执行权重（entmax/sparsemax + hard TopK + band/min_notional 等执行约束）。  
> 这保证了与 SB3/Tianshou 等标准 RL 工具链兼容，同时把“可执行约束”统一放在执行端，避免口径漂移。

## How To Use This Doc

优先把这份文档理解为：

- 模型 registry
- 实现状态登记簿
- 外部锚点和本地实现路径对照表
- 结构级调参合同

不是：

- 当前 active phase 的运行手册
- artifact lineage 手册
- mixer 实现细节全文档

与其他文档的分工：

- `README.md` / `PIPELINE.md`
  - 讲当前 active workflow 和入口
- `docs/ALIGNMENT.md`
  - 讲哪些 key 允许进入正式 Phase 3 比较
- `docs/CROSS_ASSET_MIXER.md`
  - 讲 mixer 的真实实现边界、mask 契约和扩展方向
- `docs/OPERATOR_RUNBOOK.md`
  - 讲日常 inspection / promoted model / audit / retention review

如果任务只是：

- 看当前晋级了哪几个 best models
- 看某个 `.pth` 的 sidecar
- 跑 preflight 或 retention audit

那么不应该先从这份文档开始，应优先看 `docs/OPERATOR_RUNBOOK.md`。

## 🚨 Agent Global Rules (MUST FOLLOW)

1) **MODEL_ZOO is the single source of truth.** Any new `encoder/mixer/mapping/rl_agent` key must be registered here (with external anchor + project path + status) **before** it is used in code.  
2) **No improvisation on algorithm names.** Phase 3 “Plug-and-play RL” must read candidates from `conf/exec/rl_candidates.yaml` only.  
3) **Online vs Offline/Generative placement rule:**  
   - Online RL inference wrappers (SB3 SAC/PPO) live in `src/policies/` and are loaded via `PolicyLoader`.  
   - Offline/Generative RL implementations (Diffusion‑QL/DTQL/IDQL/EDP/TD3+BC/IQL/DT) live in `src/rl_agents/`.

## Registry IDs (Machine Readable, enforced by tests)

> Source: runtime registry constants in `src/train.py`.

```yaml
registry_ids:
  encoder:
    - tcn
    - mamba_ssm
    - fallback_gru
    - patchtst
  mixer:
    - none
    - attn
    - deepsets
  mapping:
    - entmax_only
    - entmax_hard
  rl_agent:
    - sac
    - ppo
    - diffusion_ql
    - dtql
    - idql
    - idql_mid
    - diffusion_bc_proxy
```

> `idql_mid` is `SMOKE_ONLY`; `diffusion_bc_proxy` is `BANNED` and cannot enter Phase3.

## Project Implementation Status (Single Source of Truth)

> **Rule:** Any model/agent used in `REAL` runs must appear in this table with `Implemented=True`, a repo-verified reference, and a concrete path in this project.

| Category | Key (registry id) | Implemented | Project Path (must exist) | External Anchor |
|---|---:|---:|---|---|
| Encoder | `mamba_ssm` | ✅ | `src/models/encoders/mamba_ssm_encoder.py` | Official repo: `state-spaces/mamba`; Paper: `arXiv:2312.00752`; pip: `mamba-ssm` |
| Encoder | `fallback_gru` | ✅ | `src/models/encoders/gated_conv_gru_encoder.py` | Internal fallback (SMOKE ok; REAL discouraged) |
| Diffusion RL | `diffusion_ql` | ✅ | `src/rl_agents/diffusion_ql.py` | Repo: `Zhendong-Wang/Diffusion-Policies-for-Offline-RL`; Paper: `arXiv:2208.06193` |
| Diffusion RL | `dtql` | ✅ | `src/rl_agents/dtql.py` | Repo: `TianyuCodings/Diffusion_Trusted_Q_Learning`; Paper: `arXiv:2405.19690` |
| Diffusion RL | `diffusion_bc_proxy` | ✅ (BANNED for Phase3) | `src/rl_agents/diffusion_bc_proxy.py` | Internal proxy; Phase3 hard-forbidden |
| Diffusion RL | `idql` | ✅ | `src/rl_agents/idql.py` | Repo: `philippe-eecs/IDQL`; Paper: `arXiv:2304.10573` |
| Diffusion RL | `idql_mid` | ✅ (SMOKE_ONLY) | `src/rl_agents/idql_mid.py` | Legacy project-adapted IDQL for regression/smoke only |
| Diffusion RL | `edp` | ⏳ | `src/rl_agents/edp.py` | (planned; add repo+paper when ready) |
| Online RL | `sac` | ✅ | `src/policies/sb3_sac.py` | Stable-Baselines3 |
| Online RL | `ppo` | ✅ | `src/policies/sb3_ppo.py` | Stable-Baselines3 |
| Offline RL | `td3_bc` | ⏳ | `src/rl_agents/td3_bc.py` | Planned baseline (recommended) |
| Offline RL | `iql` | ⏳ | `src/rl_agents/iql.py` | Planned baseline |

> **Note:** Any `*_proxy` (e.g., diffusion proxies) must be labeled explicitly as `SMOKE_ONLY` and must not participate in promotion to `best_models/`.

## Alignment Contract Snapshot

Primary contract surfaces:

- `conf/model_alignment.yaml`
- `docs/ALIGNMENT.md`

Detailed historical reasoning remains available in:

- `docs/archive/status/MODEL_ZOO_ALIGNMENT_AUDIT_20260305.md`

Naming note:

- alignment-registry keys are not always identical to runtime registry ids
- example: runtime encoder id `mamba_ssm` maps to alignment key `mamba`

Current alignment status for the active registry:

| Group | Key | alignment_tier | impl_mode | Practical meaning |
|---|---|---|---|---|
| encoder | `tcn` | `high` | `official-faithful` | Phase3-safe |
| encoder | `mamba` | `mid` | `project-adapted` | allowed, but not official-faithful |
| encoder | `patchtst` | `high` | `official-faithful` | Phase3-safe |
| mixer | `none` | `high` | `project-adapted` | Phase3-safe |
| mixer | `attn` | `high` | `project-adapted` | Phase3-safe |
| mixer | `deepsets` | `high` | `official-faithful` | Phase3-safe |
| rl_agent | `sac` | `high` | `official-faithful` | Phase3-safe |
| rl_agent | `ppo` | `high` | `official-faithful` | Phase3-safe |
| rl_agent | `diffusion_ql` | `mid` | `project-adapted` | Phase3-safe with explicit semantics tagging |
| rl_agent | `dtql` | `mid` | `project-adapted` | Phase3-safe with explicit semantics tagging |
| rl_agent | `idql` | `high` | `official-faithful` | preferred official-faithful diffusion candidate |
| rl_agent | `idql_mid` | `smoke` | `project-adapted` | smoke/regression only |
| rl_agent | `diffusion_bc_proxy` | `banned` | `project-adapted` | forbidden in Phase3 |
| rl_agent | `edp` | `low` | `project-adapted` | planned / not Phase3-safe by default |

Operational rule:

- `smoke` and `banned` entries must not enter Phase 3 ranking.
- `mid` entries are allowed only with explicit semantics/version metadata in reports.
- Any change that affects comparability must bump `impl_mode_version`.

Interpretation rule:

- `MODEL_ZOO.md` tells you the registry and implementation surface
- `docs/ALIGNMENT.md` tells you the admission boundary for formal comparison
- the two documents are complementary, not interchangeable

## Phase 3 RL Roster (Do not improvise)

**Official roster (single source of truth):** `conf/exec/rl_candidates.yaml`

### Official keys (exactly aligned with `rl_candidates.yaml`)

| Group | Key | Status in roster | Official meaning |
|---|---|---|---|
| diffusion_candidates | `diffusion_q1` | `implemented` | ✅ Alias to `diffusion_ql` (runtime canonical key) |
| diffusion_candidates | `idql` | `implemented` | ✅ Official IDQL candidate (Phase3 enabled) |
| non_diffusion_candidates | `sac` | `implemented` | ✅ Official non-diffusion candidate |
| non_diffusion_candidates | `ppo` | `implemented` | ✅ Official non-diffusion candidate |

### Activation rule (for real trial loops)

- Runtime must load candidates only from `conf/exec/rl_candidates.yaml`.
- Only keys whose `status` is included in `enabled_statuses` are activated for Phase 3 loops.
- With current default `enabled_statuses: [implemented]`, active keys are:
  - `diffusion_q1` (alias to `diffusion_ql`), `idql`, `sac`, `ppo`

Roster note:

- `dtql` remains implemented and registered in the broader runtime/model-alignment
  surface, but it is not part of the current official Phase 3 roster declared in
  `conf/exec/rl_candidates.yaml`.

**Hard rule:** Phase 3 “Plug-and-play RL” may only use keys in this official roster. Do not improvise algorithm names in code/config/report.

If the question is "what is active now", pair this section with `PIPELINE.md`.
If the question is "what is allowed in principle", pair it with `docs/ALIGNMENT.md`.

## Reference Links (paper + repo + pip)

```text
Mamba (official)
- GitHub: https://github.com/state-spaces/mamba
- Paper:  https://arxiv.org/abs/2312.00752
- Paper:  https://arxiv.org/abs/2405.21060
- pip:    https://pypi.org/project/mamba-ssm/

Diffusion-QL (official)
- GitHub: https://github.com/Zhendong-Wang/Diffusion-Policies-for-Offline-RL
- Paper:  https://arxiv.org/abs/2208.06193

DTQL (official)
- GitHub: https://github.com/TianyuCodings/Diffusion_Trusted_Q_Learning
- Paper:  https://arxiv.org/abs/2405.19690

IDQL (official)
- GitHub: https://github.com/philippe-eecs/IDQL
- Paper:  https://arxiv.org/abs/2304.10573
```

## 🔥 Phase 3 自驱迭代：Optuna 调参靶点（Tuning Targets v2）

当 `ARCHITECTURE.md` 进入 Phase 3（自驱型迭代）时，**不要**把搜索空间写成“随便加深/加宽”。在本项目（动态成分股、`mask[B,N]`、SchemeA logits→entmax/sparsemax→hard TopK→交易约束）里，最容易决定胜负的往往是 **结构级超参** 与 **执行映射端超参**。

> 先后顺序建议（收益从大到小）：
> 1) **Lookback 窗口 L** → 2) Backbone 的“有效感受野/切块方式” → 3) Cross-asset mixer 的层数/聚合 → 4) **logits→稀疏权重** 的温度/稀疏度 → 5) RL 算法侧细节（SAC/PPO/TD3）

### 0) 全模型通用（优先搜，收益最大）
- **Lookback `L`（结构级超参）**：`L ∈ {63, 126, 189, 252}`（约 3/6/9/12 个月交易日）
- **统一输出维度**：`d_model / d_feat ∈ {64, 128, 256}`（先别默认 512）
- **优化器/正则（别盲目把 dropout 拉到 0.5）**
  - `lr`：log-uniform `[1e-5, 3e-4]`（Transformer/SSM）；Conv/TCN 可放宽到 `[3e-4, 3e-3]`
  - `weight_decay`：log-uniform `[1e-6, 5e-2]`
  - `grad_clip_norm ∈ {0.5, 1.0, 2.0}`
  - `dropout ∈ [0.05, 0.25]`（金融易过拟合，但 0.5 常直接学不动/不稳）
- **条件采样必须写清楚**：例如 `n_heads | d_model`、`stride` 依赖 `patch_len` 等（避免无效 trial）

---

### 1) Temporal backbones（按本 Model Zoo 清单逐一给第一优先级）

#### TCN（Temporal Convolutional Network）
**第一优先级搜索：**
- `kernel_size ∈ {2, 3, 5}`（7 对日频往往过粗，除非你明确要“月度形态”）
- `num_layers ∈ {4, 5, 6, 7, 8}` + `dilation = 2^i`（核心：保证有效感受野能覆盖 L 的 0.6×~1.2×）
- `channels ∈ {32, 64, 128}`（先别上 256，噪声大时更易记忆）
- `dropout ∈ [0.05, 0.30]`

#### InceptionTime
**第一优先级搜索：**
- `depth ∈ {3, 6, 9}`（日频金融不建议上 12+）
- `nb_filters ∈ {16, 32, 64}`
- `kernel_size_max ∈ {21, 41, 61}`（41 是经典中心点；更适配“2个月局部形态”）
- `bottleneck_channels ∈ {0, 16, 32}`（0 表示禁用 bottleneck）
- `proj_dropout ∈ [0.0, 0.2]`（建议放在 head，而不是乱改 module 内 BN 逻辑）

#### PatchTST（切块 Transformer）
**第一优先级搜索（最敏感）：**
- `patch_len ∈ {8, 16, 32}`（16 通常是良好中心点）
- `stride ∈ {patch_len//4, patch_len//2, patch_len}`（用条件空间，不要写死 4/8/16）
- `e_layers ∈ {2, 3, 4}`（再深容易过拟合/训练不稳）
- `d_model ∈ {64, 128, 256}`
- `n_heads`（条件）：
  - `d_model=64`：`{4, 8}`
  - `d_model=128`：`{8, 16}`
  - `d_model=256`：`{8, 16}`
- `d_ff_ratio ∈ {2, 4}`（即 `d_ff = ratio * d_model`）
- `dropout, fc_dropout ∈ [0.05, 0.30]`

#### Mamba / TSMamba（Selective SSM）
**第一优先级搜索：**
- `d_model ∈ {64, 128, 256}`（先调这个再调 d_state）
- `d_state ∈ {8, 16, 32, 64}`（16 通常是良好中心点）
- `d_conv ∈ {2, 4}`
- `expand ∈ {2, 3, 4}`
- `n_layers ∈ {2, 4, 6, 8}`（4~6 常更像“甜点区”）
- **数值稳定开关（建议纳入搜索）**：`use_fp32_scan / rmsnorm / fused_kernels`（不同实现字段名可能不同）

#### iTransformer（inverted dims 的 Transformer 族）
**第一优先级搜索：**
- `d_model ∈ {128, 256, 512}`（512 作为上限保留）
- `e_layers ∈ {2, 4}`（别一上来 6）
- `n_heads`（条件）：
  - `d_model=128`：`{4, 8}`
  - `d_model=256`：`{4, 8}`
  - `d_model=512`：`{8}`
- `d_ff_ratio ∈ {2, 4}`
- `attn_dropout, resid_dropout ∈ [0.05, 0.20]`
- `mask_fill_value ∈ {-1e4, -1e9}`（动态成分股/缺失下对数值稳定有影响）

#### TFT（Temporal Fusion Transformer）
**第一优先级搜索（TFT 很重，只搜关键的）：**
- `hidden_size ∈ {16, 32, 64, 128, 256}`
- `lstm_layers ∈ {1, 2}`
- `attention_head_size ∈ {2, 4, 8}`
- `dropout ∈ [0.05, 0.30]`
- `hidden_continuous_size ∈ {8, 16, 32}`（若你引入宏观/静态旁路特征更敏感）
- `share_single_variable_networks ∈ {True, False}`（VSN 参数共享与否会改变过拟合形态）

#### Autoformer（分解 + AutoCorrelation）
**第一优先级搜索：**
- `moving_avg ∈ {9, 13, 25}`（分解窗口，常比“多加一层”更敏感）
- `factor ∈ {1, 3, 5}`（AutoCorrelation 采样因子）
- `e_layers ∈ {2, 3}`
- `d_model ∈ {128, 256, 512}`
- `n_heads`（条件）：与 Transformer 族一致
- `dropout ∈ [0.05, 0.20]`

---

### 2) Cross-asset mixer（别只调 backbone；截面交互经常更关键）
> 重要：在 Optuna 之前必须对 `mask = in_index & data_ok & hist_ok` 做 hard check，否则会在 bug 上“调出最优”。

#### AssetAttention（N×N 自注意力 / TopK-token attention）
- `mixer_layers ∈ {1, 2, 3}`（先别 6）
- `mixer_heads`（条件）：同 `d_model` 整除规则
- `mixer_dropout ∈ [0.0, 0.20]`
- 若做 TopK-token：`K_attn ∈ {64, 128, 256}`（并强制包含“当前持仓资产”以抑制换手）

#### DeepSets（phi→pool→rho）
- `phi_hidden ∈ {64, 128, 256}`, `phi_layers ∈ {1, 2, 3}`
- `rho_hidden ∈ {64, 128, 256}`, `rho_layers ∈ {1, 2, 3}`
- `pool ∈ {mean, sum}`（N 波动较大时 mean 往往更稳）
- `dropout ∈ [0.0, 0.20]`

---

### 3) Sparse mapping / Execution mapping（本项目里的“胜负手”）
本项目主线是 SchemeA：Policy 输出 logits（Box），执行端用 `entmax/sparsemax + hard TopK + band/min_notional` 做最终可执行权重。

**第一优先级搜索：**
- `logit_scale ∈ [1.0, 20.0]`（log-uniform；控制“排名锐度/温度”，对换手和稀疏度极敏感）
- `entmax_mode ∈ {entmax15, sparsemax, entmax_bisect}`
- 若 `entmax_bisect`：`alpha ∈ [1.2, 2.0]`（alpha 越大越稀疏）
- `K_train`（REAL Phase2/3）固定为 `15`；`K_live` 仅在 Phase4 LEAN 校准 `K ∈ {8,10,12,15,18}`。
  - 历史 `K_train ∈ {20,30,50}` 仅允许用于 SMOKE/历史对照，不可用于 REAL 选拔与出榜。
- `rebalance_band ∈ {0.0, 0.001, 0.0025, 0.005}`
- `min_trade_notional ∈ {0, 5, 10, 20}`（小资金账户敏感）

---

### 4) RL agent（可选纳入 Phase 3：只搜“最关键”）
#### SAC
- `gamma ∈ {0.97, 0.99}`
- `tau ∈ [0.005, 0.02]`
- `lr ∈ [1e-5, 3e-4]`（log-uniform）
- `batch_size ∈ {256, 512, 1024}`
- `ent_coef ∈ {auto, auto_0.1, auto_0.2}`（优先 auto）

#### PPO
- `clip_range ∈ [0.1, 0.3]`
- `gae_lambda ∈ [0.90, 0.98]`
- `ent_coef ∈ [0.0, 0.02]`
- `n_steps ∈ {128, 256, 512}`, `batch_size ∈ {128, 256}`

#### TD3
- `policy_delay ∈ {2, 3}`
- `policy_noise ∈ [0.1, 0.3]`, `noise_clip ∈ [0.2, 0.5]`
- `tau, lr, batch_size` 同 SAC 的量级

---

### 5) Sequence modeling baseline：Decision Transformer（若做 Offline/序列化策略）
**第一优先级搜索：**
- `context_len ∈ {64, 128, 256}`
- `hidden_size ∈ {128, 256}`
- `n_layer ∈ {2, 3, 4, 6}`
- `n_head ∈ {1, 2, 4}`（别强上 16）
- `dropout ∈ [0.05, 0.20]`
- `lr ∈ [1e-5, 3e-4]`, `weight_decay ∈ [1e-6, 1e-1]`

---

## 从 ARCHITECTURE.md 提取的模型清单

### 明确提到的模型与变体（清单）

**时序表征（Temporal Backbones / Encoders）**
- **TCN** (CNN-style temporal encoder).
- **InceptionTime** (multi-scale CNN modules).
- **TFT** (Temporal Fusion Transformer).
- **iTransformer** (inverted dimension Transformer for MTS).
- **PatchTST** (patching + channel-independence Transformer).
- **Mamba** (selective state space model).
- **Autoformer** (decomposition + autocorrelation).

**截面交互层（Cross-Asset Mixers）**
- **None** (no cross-sectional interaction; ablation).
- **Asset Attention** (cross-sectional self-attention across assets; optionally after Top‑M filtering). This is structurally standard Transformer attention.
- **DeepSets (集合池化 / permutation-invariant pooling)**

**动作头/稀疏映射原语（Action Head & Sparse Mapping）**
- **entmax15** (sparse simplex mapping).
- **TopK-Masked entmax15** (entmax + execution truncation / differentiability not assumed at env level).
- **sparsemax** (2‑entmax).

**训练协议/基线（Training Protocols / Baselines）**
- **Behavior Cloning (“BC” pretraining stage)** (supervised imitation of a baseline expert, e.g., 1/N equal-weight) before switching to RL.

**RL 算法族（RL Agents）**
- Online: **SAC**, **TD3**, **PPO**.
- Offline (non-diffusion): **CQL**, **IQL**, **TD3+BC**.
- Diffusion-based offline RL: **Diffusion‑QL**, **IDQL**, **EDP**.
- Sequence modeling control baseline: **Decision Transformer**.


## 统一引用与开源实现锚点（便于 Agent 自行检索）

> 说明：这里给的是“最权威/最常用”的入口组合：论文（arXiv/会议）+ 官方/作者仓库（GitHub）+ 可直接用的 Python 库（如 SB3 / d3rlpy / HuggingFace / pytorch-forecasting）。  
> 具体超参以各条目“Canonical config”或官方脚本为准。

| 类别 | 模型 | 论文/主页 | 官方/主流 GitHub | 可直接用的库/文档 |
|---|---|---|---|---|
| Temporal Backbone | TCN | https://arxiv.org/abs/1803.01271 | https://github.com/locuslab/TCN | （自写/参考 repo） |
| Temporal Backbone | InceptionTime | https://arxiv.org/abs/1909.04939 | https://github.com/hfawaz/InceptionTime | （自写/参考 repo） |
| Temporal Backbone | PatchTST | https://arxiv.org/abs/2211.14730 | https://github.com/yuqinie98/PatchTST | （自写/参考 repo） |
| Temporal Backbone | Mamba | https://arxiv.org/abs/2312.00752 | https://github.com/state-spaces/mamba | pip/源码 |
| Temporal Backbone | Autoformer | https://arxiv.org/abs/2106.13008 | https://github.com/thuml/Autoformer | （自写/参考 repo） |
| Temporal Backbone | iTransformer | https://arxiv.org/abs/2310.06625 | https://github.com/thuml/iTransformer | （自写/参考 repo） |
| Temporal Backbone | TFT | https://arxiv.org/abs/1912.09363 | （参考实现）https://github.com/google-research/google-research/tree/master/tft | https://pytorch-forecasting.readthedocs.io/ |
| Mixer | Transformer Attention | https://arxiv.org/abs/1706.03762 | https://github.com/tensorflow/tensor2tensor (历史) / 各框架实现 | PyTorch/TF 内建 |
| Mixer | DeepSets (集合池化 / permutation-invariant pooling) | https://arxiv.org/abs/1703.06114 | https://github.com/manzilzaheer/DeepSets | PyTorch Geometric：DeepSetsAggregation（phi->sum->rho） https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.aggr.DeepSetsAggregation.html |
| Sparse mapping | entmax/sparsemax | https://arxiv.org/abs/1905.05702 / https://arxiv.org/abs/1602.02068 | https://github.com/deep-spin/entmax | pip install entmax |
| Online RL | SAC / TD3 / PPO | SAC: https://arxiv.org/abs/1812.05905；TD3: https://arxiv.org/abs/1802.09477；PPO: https://arxiv.org/abs/1707.06347 | SB3: https://github.com/DLR-RM/stable-baselines3 | https://stable-baselines3.readthedocs.io/ |
| Offline RL | CQL | https://arxiv.org/abs/2006.04779 | https://github.com/aviralkumar2907/CQL | d3rlpy: https://github.com/takuseno/d3rlpy |
| Offline RL | IQL | https://arxiv.org/abs/2110.06169 | https://github.com/ikostrikov/implicit_q_learning | d3rlpy IQL |
| Offline RL | TD3+BC | https://arxiv.org/abs/2106.06860 | https://github.com/sfujim/TD3_BC | d3rlpy TD3+BC |
| Diffusion RL | Diffusion-QL | https://arxiv.org/abs/2208.06193 | https://github.com/Zhendong-Wang/Diffusion-Policies-for-Offline-RL | 参照官方脚本 |
| Diffusion RL | IDQL | https://arxiv.org/abs/2304.10573 | https://github.com/philippe-eecs/IDQL | 参照官方脚本 |
| Diffusion RL | EDP | https://arxiv.org/abs/2305.20081 | https://github.com/sail-sg/edp | 参照官方脚本 |
| Seq-model RL | Decision Transformer | https://arxiv.org/abs/2106.01345 | https://github.com/kzl/decision-transformer | HF: https://huggingface.co/docs/transformers/model_doc/decision_transformer |


## Canonical 参考卡（论文/超参/拓扑/金融适配）

本节提供：(a) 权威来源（论文/官方 repo），(b) 可复现的 canonical 超参（来自论文/官方脚本/权威库默认），(c) 模块级网络拓扑拆解，以及 (d) 与 **SchemeA（policy 输出 logits Box）/ SchemeB（policy 输出 simplex weights）** 的集成说明。

### Temporal backbones

**TCN (Temporal Convolutional Network)**
Primary sources: empirical sequence modeling paper popularizing TCN design + official `locuslab/TCN` implementation.

Canonical config (from official module defaults; task-specific widths are set by caller):
- `kernel_size=2`, `dropout=0.2`
- dilation per layer: `2**i`
- each TemporalBlock uses 2 × (weight-norm Conv1d + Chomp + ReLU + Dropout) with residual/1×1 downsample if channels differ.

Topology (block diagram, per layer):
1. Input: `x ∈ R[B, C_in, L]`
2. For level i:
   - Conv1d(`C_i → C_{i+1}`, kernel=k, dilation=2^i, padding=(k−1)*d)
   - Chomp to remove right-padding
   - ReLU → Dropout
   - Conv1d(`C_{i+1} → C_{i+1}`, same k,d)
   - Chomp → ReLU → Dropout
   - Residual add (with 1×1 downsample if needed) → ReLU

Finance adaptation notes:
- Use causal padding (already implied by Chomp) to avoid leakage.
- For cross-asset time series, treat “asset slots” separately (TCN per asset) and optionally add a later cross-asset mixer.

Scheme compatibility:
- **SchemeA**: Yes (TCN outputs features; actor head produces logits Box).
- **SchemeB**: Also possible, but would require policy head to output simplex weights directly.

---

**InceptionTime**
Primary sources: InceptionTime paper + official `hfawaz/InceptionTime` code.

Canonical config (from official code defaults):
- `batch_size=64`, `nb_filters=32`, `depth=6`, `kernel_size=41` (code sets `self.kernel_size = kernel_size - 1`)
- `nb_epochs=1500`, optimizer Adam, loss categorical cross-entropy, ReLU activations; residual shortcut every 3 modules.

Topology (official code logic):
1. Inception module: optional 1×1 bottleneck Conv1D → parallel Conv1D branches with decreasing kernel sizes + maxpool→1×1 conv branch → concat → BN → ReLU.
2. Stack `depth` modules; if residual enabled, apply shortcut every 3 modules.
3. GlobalAveragePooling1D → Dense head.

Finance adaptation notes:
- InceptionTime is optimized for classification in the canonical repo; for representation learning, replace the final Dense classifier with a projection head (MLP/linear).
- Multi-scale kernels can be useful for capturing short/medium regime patterns (volatility bursts vs. drift).

Scheme compatibility:
- **SchemeA**: Yes (features → logits actor).
- **SchemeB**: Possible with explicit simplex head.

---

**TFT (Temporal Fusion Transformer)**
Primary source: TFT paper.

Canonical implementation defaults: `pytorch-forecasting` explicitly recommends `hidden_size` around 8~512, `lstm_layers`="2 mostly optimal", and `attention_head_size`="4 good default".

Topology (paper-level block structure):
1. Input embeddings for static, known-future, observed-past covariates.
2. Variable Selection Networks (VSN) for feature selection with gating.
3. Sequence encoder (often LSTM-based) for local processing.
4. Interpretable multi-head attention for long-range dependencies.
5. Gated residual networks and output head (quantile forecasting in canonical usage).

Finance adaptation notes:
- TFT’s strength is *structured covariates + interpretability*. It is most valuable if you actually provide (a) static features (sector, size), (b) known-future covariates (calendar, scheduled events), and (c) observed covariates (prices/volumes).
- If your feature set is only OHLCV-like and you already use cross-asset attention, TFT may be heavier than necessary.

Scheme compatibility:
- **SchemeA**: Yes (TFT produces features).
- **SchemeB**: Yes.

---

**iTransformer (Inverted Transformer)**
Primary sources: iTransformer paper + official repo/scripts.

Canonical hyperparameters (official script example on Traffic):
- `seq_len=96`, `pred_len ∈ {96,192,336,720}`
- `e_layers=4`, `d_model=512`, `d_ff=512`, `batch_size=16`, `learning_rate=0.001`.

Topology (core idea from paper):
- “Variates as tokens”: transpose the multivariate series so that attention runs over **variables**, not time tokens.
- Pipeline: per-variate time embedding → multi-head attention across variates → FFN per variate token.

Finance adaptation notes:
- For a changing daily universe, iTransformer’s “variate tokens” interpretation maps well to *asset tokens* if you treat each asset as a variate-like entity.
- You must manage missing/invalid assets via an availability mask before attention (or use a fixed “slot” dictionary with padding).

Scheme compatibility:
- **SchemeA**: Yes (features → logits actor).
- **SchemeB**: Yes.

---

**PatchTST**
Primary sources: PatchTST paper + official scripts.

Canonical hyperparameters (official supervised script example “weather”):
- `seq_len=336`, `pred_len ∈ {96,192,336,720}`
- `e_layers=3`, `n_heads=16`, `d_model=128`, `d_ff=256`
- `patch_len=16`, `stride=8`
- `dropout=0.2`, `fc_dropout=0.2`, `train_epochs=100`, `patience=20`, `batch_size=128`, `learning_rate=1e-4`.

Topology (block-level):
1. Patchify each univariate channel (or each asset’s series) into overlapping “patch tokens”.
2. Shared embedding + Transformer encoder applied across patch tokens.
3. Output head for forecasting/classification; for your system, replace with a pooling + projection to the RL state embedding.

Finance adaptation notes:
- PatchTST’s patching reduces attention quadratic cost in lookback length; it is particularly attractive when you consider longer windows.
- For portfolio RL, you typically want a *state embedding* rather than a forecast; use the encoder outputs (CLS/pool) as the per-asset representation.

Scheme compatibility:
- **SchemeA**: Yes.
- **SchemeB**: Yes.

---

**Mamba (Selective State Space Model)**
Primary sources: Mamba paper page + official `state-spaces/mamba` documentation.

Canonical hyperparameters (official README usage snippet):
- `d_model = dim`, `d_state=16` (or broader like 64/128 in variants), `d_conv=4`, `expand=2`.

Topology (Mamba block, per README):
1. Local causal Conv1D (width `d_conv`) inside the block.
2. Selective SSM “scan” (input-dependent parameters) for long context with linear complexity in sequence length.
3. Residual connection + normalization (implementation-dependent; see repo modules).

Finance adaptation notes:
- Mamba is attractive if you want longer history without quadratic attention cost; it is sensitive to numeric stability (the official README explicitly notes precision/initialization sensitivity).
- For daily data, you can treat each asset’s L-length series as the sequence and run Mamba per asset, then mix cross-asset later.

Scheme compatibility:
- **SchemeA**: Yes.
- **SchemeB**: Yes.

---

**Autoformer**
Primary sources: Autoformer paper + official scripts/repo.

Canonical hyperparameters (official ETTm1 script):
- `seq_len=96`, `label_len=48`, `pred_len ∈ {24,48,96,288,672}`
- `e_layers=2`, `d_layers=1`, `factor=3` (attention-related factor), multivariate settings `enc_in=7`, `dec_in=7`, `c_out=7`.

Topology (paper-level):
1. Progressive **series decomposition** into trend/seasonal components within each layer.
2. Auto‑Correlation mechanism (period-based dependency discovery) as an alternative to pointwise self-attention.

Finance adaptation notes:
- Decomposition can be helpful when trend/seasonality priors are meaningful; but equity returns are often closer to stationary/noisy processes than load/traffic series, so validate carefully.
- Autoformer may be more useful on price-level or log-price features than on pure returns.

Scheme compatibility:
- **SchemeA**: Yes.
- **SchemeB**: Yes.

### Cross-asset mixer

**None (no cross-sectional interaction)**
- This is the key ablation baseline in the MD: per-asset features are learned independently; the RL layer is expected to learn cross-asset selection implicitly.

**Asset Attention (cross-sectional self-attention over assets)**
Primary source for the mechanism: Transformer attention.

Canonical topology (for cross-asset tokens):
- Input tokens: `E_t ∈ R[B, N, d]` (asset embeddings at time t)
- Multi-Head Self-Attention across the N tokens
- Residual + LayerNorm
- FFN + Residual + LayerNorm

Finance adaptation notes:
- Use an availability mask to prevent padded/untradeable assets from contributing to attention scores.
- If N is large, consider “Top‑M prefilter then attention” (explicitly mentioned in MD’s mixer description).

Compatibility: independent of SchemeA/SchemeB (it sits in representation pipeline).

### RL agents and offline variants

**SAC (Soft Actor-Critic)**
Primary sources: SAC paper(s) + widely used reference implementations.

Canonical hyperparameters (SB3 default, continuous Box):
- `learning_rate=3e-4`, `buffer_size=1_000_000`, `batch_size=256`
- `gamma=0.99`, `tau=0.005`, `train_freq=1`, `gradient_steps=1`
- `ent_coef='auto'`, `target_entropy='auto'`.

Topology (canonical SAC networks):
- Actor: MLP → mean/logstd (Gaussian) → squashed (tanh) action sample.
- Critics: two Q networks `Q1(s,a), Q2(s,a)`; target networks for Bellman backup.

Finance adaptation notes:
- SAC is typically robust in continuous control; for day-frequency portfolio RL, reward scaling and transaction-cost accounting dominate stability more than SAC-specific tweaks.
- Your logits-action contract is naturally a Box action space, which SAC supports.

Scheme compatibility:
- **SchemeA**: Native fit (actor outputs Box action).
- **SchemeB**: Would require a simplex policy class (nonstandard for SAC).

---

**PPO (Proximal Policy Optimization)**
Primary sources: PPO paper + SB3 defaults.

Canonical hyperparameters (SB3 default):
- `learning_rate=3e-4`, `n_steps=2048`, `batch_size=64`, `n_epochs=10`
- `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`
- `ent_coef=0.0`, `vf_coef=0.5`, `max_grad_norm=0.5`.

Topology:
- Actor-Critic shared or separate MLP trunk; policy head outputs action distribution parameters; value head outputs scalar V(s).

Scheme compatibility:
- **SchemeA**: Works (continuous control PPO supports Box actions in common implementations).
- **SchemeB**: Needs custom distribution (Dirichlet / simplex).

---

**TD3 (Twin Delayed DDPG)**
Primary source: TD3 paper. 官方实现锚点：OpenAI Spinning Up 的 TD3。

Canonical Hyperparams (Spinning Up defaults):
- `replay_size=1_000_000`, `gamma=0.99`, `polyak=0.995`
- `pi_lr=1e-3`, `q_lr=1e-3`, `batch_size=100`
- `start_steps=10_000`, `update_after=1_000`, `update_every=50`
- `act_noise=0.1`, `target_noise=0.2`, `noise_clip=0.5`, `policy_delay=2`

Topology:
- Actor (deterministic): `π(s)` outputs action (MLP + tanh).
- Critic: Twin Q networks `Q1(s,a), Q2(s,a)`.
- Scheme compatibility: **SchemeA** works well (deterministic Box action).

---

**TD3+BC (Minimalist offline RL baseline)**
Primary sources: NeurIPS 2021 ("Minimalist Approach…") + official repo + d3rlpy.

Canonical Hyperparams (d3rlpy `TD3PlusBCConfig` defaults):
- `batch_size=256`, `gamma=0.99`, `tau=0.005`, `n_critics=2`
- `actor_lr=3e-4`, `critic_lr=3e-4`, `alpha=2.5`, `update_actor_interval=2`
- `target_smoothing_sigma=0.2`, `target_smoothing_clip=0.5`

Topology:
- Same as TD3, but actor loss adds a behavior cloning term: `λ Q(s, π(s)) - (a_data - π(s))^2`.
- Scheme compatibility: **SchemeA** Yes.

---

**CQL (Conservative Q-Learning)**
Primary sources: CQL paper + official repo + d3rlpy `CQLConfig`.

Canonical Hyperparams (d3rlpy defaults for continuous SAC-based CQL):
- `batch_size=256`, `gamma=0.99`, `tau=0.005`, `n_critics=2`
- `initial_temperature=1.0`, `initial_alpha=1.0`, `alpha_threshold=10.0`
- `conservative_weight=5.0`, `n_action_samples=10`
- `soft_q_backup=False`, `max_q_backup=False`

Topology:
- Actor: Gaussian policy (tanh-squashed). Critic: Q ensemble. 
- Critic loss = Bellman error + conservative regularizer (logsumexp sampling).
- Scheme compatibility: **SchemeA** Yes (SAC-based CQL).

---

**IQL (Implicit Q-Learning)**
Primary sources: IQL paper + official repo + d3rlpy `IQLConfig`.

Canonical Hyperparams (d3rlpy defaults):
- `batch_size=256`, `gamma=0.99`, `tau=0.005`, `n_critics=2`
- `actor_lr=3e-4`, `critic_lr=3e-4`
- `expectile=0.7`, `weight_temp=3.0`, `max_weight=100.0`

Topology:
- V(s): expectile regression. Q(s,a): target uses `r + γ V(s')`.
- Actor: Advantage-Weighted Regression (weights `exp(β(Q−V))` and clipped).
- Scheme compatibility: **SchemeA** Yes (continuous actions).

### Diffusion-based RL policy classes

A key point: **Diffusion‑QL / IDQL / EDP are designed for continuous action spaces**, because the diffusion model is a continuous denoising process generating real-valued actions. This maps perfectly to SchemeA logits Box.

**Diffusion‑QL**
Primary sources: Diffusion‑QL paper + official repo.
- **Topology**: Conditional diffusion model `π(a|s)` acting as the policy. Critic `Q(s,a)` is used for Q-guidance/policy improvement. Training combines BC + Q-guided terms.
- **Canonical config**: Official repo relies on environment-specific hard-coded dicts in `main.py` (lr/epochs/eta/gn/top_k). The official repo's `main.py` serves as the absolute ground truth.

**IDQL (IQL + Diffusion Policies)**
Primary sources: IDQL paper + official repo.
- **Topology**: Reinterprets IQL as actor-critic with an implicit actor. Uses DDPM parameterization (`εθ`) coupled with IQL's Q/V updates. Extracts a multimodal policy via diffuision. 

**EDP (Efficient Diffusion Policies)**
Primary sources: EDP paper + official repo.
- **Key Idea**: Faster training/sampling while retaining expressive diffusion capabilities. Acts as a "diffusion policy plug-in" compatible with multiple RL critic losses (like TD3-loss or IQL-loss).
- **Scheme compatibility** (All Three): **SchemeA** (Strong fit — generates continuous logits actions in `[-1,1]^(N+1)`).

### Sequence modeling baseline

**Decision Transformer (DT)**
Primary sources: paper + official repo + HF `DecisionTransformerConfig`.

Canonical config & Topology:
- `hidden_size=128`, `n_layer=3`, `n_head=1`, `dropout=0.1`
- Tokens are interleaved: `(Return-to-go, state, action)` using causal mask.
- Transformer (GPT-style) predicts the next action autoregressively (often with `action_tanh=True` bounds).
- **SchemeA compatibility**: Yes — outputs continuous action tokens perfectly matching your logits Box.

### Sparse probability mapping operators

**entmax / entmax15 and sparsemax**
Primary sources: α-entmax and sparsemax papers + deep-spin implementation.

Key implementation detail (why you should use the standard library):
- The deep-spin repo provides efficient exact algorithms for entmax15 and sparsemax and supports gradients and even gradients w.r.t. α for learned sparsity.

## Finance-specific adaptation notes and SchemeA vs SchemeB integration

### Scheme definitions used in this report

- **SchemeA (recommended by your MD):** Policy outputs **logits actions** in a Gymnasium Box; the environment (or an execution wrapper) maps logits to simplex weights using entmax/sparsemax + top‑K execution constraints. This is fully compatible with SAC/PPO/TD3 and diffusion policies because those algorithms only require a valid action space, not differentiability through the environment.
- **SchemeB:** Policy outputs **simplex weights** directly (constrained action distribution). This requires custom policy distributions and is less plug-and-play with mainstream continuous-control RL implementations.

### Portfolio action mapping: key “gotchas” for finance

**Cash dimension**
Your action space is `(N+1)` (cash + N assets). In SchemeA, keep cash as a normal dimension in the logits vector; the mapping step should ensure the resulting weights are nonnegative and sum to one (simplex). entmax/sparsemax naturally output simplex vectors.

**Tradeability and missing data**
For cross-asset attention and for action mapping, enforce an availability mask (e.g., set logits of untradeable assets to a large negative before entmax, or zero their weights after mapping and renormalize). This prevents selection of padded assets in dynamic universes. (The MD highlights availability masks as a first-class input.)

**Diffusion and offline RL in finance**
Offline RL methods are very sensitive to distribution shift; finance datasets are regime-changing and often nonstationary, which makes offline RL “hard mode.” CQL explicitly targets OOD action overestimation via conservative regularization.
Diffusion policies help when the behavior/action distribution is multimodal; in finance portfolios, multimodality can arise from multiple “good” allocations in the dataset. Diffusion‑QL and IDQL specifically motivate diffusion as a more expressive policy class than unimodal Gaussians.

**Two-stage BC → RL**
Your MD recommends a 2-stage protocol: first imitate a stable baseline (e.g., equal weight) using supervised loss, then switch to RL (SAC/PPO etc.). This is conceptually aligned with the “offline pretrain then fine-tune” pattern seen in AWAC and IQL-style pipelines, though your Stage‑1 BC target is a rule-based baseline rather than demonstrations.

## Comparative tables and tradeoffs

### Backbone compute and modeling tradeoffs

Estimates here are qualitative and based on each model’s known asymptotic behavior (you will tune embedding sizes and window length separately, per your note).

| Backbone | Core inductive bias | Time complexity vs. history length | Strengths | Risks in finance |
|---|---|---:|---|---|
| TCN | causal dilated conv | **O(L)** | stable, fast, strong baseline  | may underfit long-range patterns |
| InceptionTime | multi-scale conv | **O(L)** | learns multi-scale cues  | canonical code is classification-focused |
| PatchTST | patch tokens + Transformer | ~O((L/p)^2) tokens | long-window efficiency via patching  | patch choices can be brittle |
| iTransformer | attention over variates | ~O(N^2) token mixing | strong cross-variate modeling  | needs careful masking with dynamic universes |
| TFT | covariate + gating | mixed | interpretability, covariate selection  | heavy, best when covariates are rich |
| Autoformer | decomposition + autocorr | ~log-linear mechanisms | periodicity/trend structure  | equity returns may not match assumptions well |
| Mamba | selective SSM | **O(L)** | long context with linear scaling  | numerical sensitivity; stability care needed |

### RL agent tradeoffs in your logits-action setting

| Agent | Online/offline | Typical sample efficiency | Stability | Notes for logits-action |
|---|---|---:|---:|---|
| SAC | online | high | high | very compatible with Box logits; widely used defaults  |
| PPO | online | medium | high | stable but can be data-hungry; still works with Box logits  |
| TD3 | online | high | medium | deterministic policy; sensitive to noise/scaling  |
| CQL | offline | varies | medium–high | conservative regularization combats OOD actions  |
| IQL | offline | high | high | avoids querying unseen actions; strong offline baseline  |
| TD3+BC | offline | medium | high | strong minimalist baseline; easy to implement  |
| Diffusion‑QL | offline | high | medium | expressive action distribution; heavier compute  |
| IDQL | offline | high | high | diffusion extraction for IQL; robust to hyperparams claims  |
| EDP | offline | high | high | reduces diffusion cost; repo claims broad RL compatibility  |
| Decision Transformer | offline | dataset-dependent | medium | reframes RL as sequence modeling  |

## Implementation snippets and integration patterns

### Policy head: producing `(N+1)` logits in a Box

Use a standard actor head (MLP) ending with `tanh` to satisfy `[-1,1]` bounds (common in SAC continuous policies).

```python
# PyTorch pseudo-code (batch-safe)
class LogitsActorHead(nn.Module):
    def __init__(self, d_in: int, n_assets: int):
        super().__init__()
        self.n_actions = n_assets + 1  # +cash
        self.net = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, self.n_actions),
            nn.Tanh(),  # enforce [-1, 1]
        )

    def forward(self, z):  # z: [B, d_in]
        return self.net(z)  # a_t logits: [B, N+1] in [-1,1]
```

### Mapping logits → sparse simplex weights with entmax

Use the official deep-spin `entmax15` / `sparsemax` operators (fast, tested).

```python
# Pseudo-code: env-side (SchemeA) mapping
# Requires: pip install entmax
from entmax import entmax15  # or sparsemax

def logits_to_weights(a_t, tradeable_mask, logit_scale=5.0, eps=1e-12, topk=None):
    """
    a_t:            [B, N+1] in [-1, 1]
    tradeable_mask: [B, N] boolean for stocks only (cash always tradeable)
    """
    # scale logits for sharper ranking
    logits = a_t * logit_scale  # [B, N+1]

    # build a full mask including cash token at index 0
    cash_mask = torch.ones((a_t.shape[0], 1), device=a_t.device, dtype=torch.bool)
    full_mask = torch.cat([cash_mask, tradeable_mask], dim=1)  # [B, N+1]

    # mask out untradeable assets BEFORE entmax
    logits = logits.masked_fill(~full_mask, -1e9)

    # sparse simplex mapping
    w = entmax15(logits, dim=-1)  # [B, N+1], sum=1, sparse

    # optional hard TopK on stock legs (not including cash)
    if topk is not None:
        w_cash = w[:, :1]
        w_stock = w[:, 1:]

        idx = torch.topk(w_stock, k=topk, dim=-1).indices
        keep = torch.zeros_like(w_stock).scatter_(1, idx, 1.0)
        w_stock = w_stock * keep

        # renormalize (cash + kept stocks)
        w = torch.cat([w_cash, w_stock], dim=1)
        w = w / (w.sum(dim=-1, keepdim=True) + eps)

    return w
```



### Diffusion policy sampling logits (Diffusion‑QL / EDP style)

Diffusion‑QL represents the policy as a conditional diffusion model over actions (continuous), making it a natural fit for generating Box logits vectors.
EDP targets faster training/sampling while retaining diffusion expressiveness.

```python
# High-level pseudo-code (not tied to a specific repo)
# eps_model predicts noise given (x_t, state, t)

def sample_logits_ddpm(eps_model, state_emb, T=50):
    x = torch.randn(state_emb.shape[0], N_plus_1, device=state_emb.device)  # start noise
    for t in reversed(range(1, T+1)):
        eps = eps_model(x, state_emb, t)
        x = ddpm_step(x, eps, t)  # standard DDPM reverse step
    return x.tanh()  # enforce [-1,1] logits
```

### Decision Transformer as logits generator

Decision Transformer outputs actions autoregressively conditioned on returns and history. For continuous actions, the output token can be your logits vector.

```python
# Pseudo-code outline
# tokens: [R_t, s_t, a_t, R_{t+1}, s_{t+1}, ...]
# model outputs next action token a_t (logits)

a_t = decision_transformer(tokens)           # [B, N+1]
a_t = torch.tanh(a_t)                        # [-1,1]
w_t = logits_to_weights(a_t, tradeable_mask) # execute in env
```

### Timeline of your model families (useful for “Top‑N after Round‑1” planning)

```mermaid
timeline
  title Key papers/repos used by the ARCHITECTURE.md model zoo
  2016 : Sparsemax (simplex projection activation)
  2017 : Transformer attention
  2018 : TCN-style empirical seq modeling; TD3; early SAC
  2019 : entmax (alpha-entmax); TFT
  2020 : InceptionTime paper lineage; CQL; AWAC
  2021 : Autoformer; Decision Transformer; TD3+BC; IQL
  2022 : Diffusion-QL (diffusion policies for offline RL)
  2023 : PatchTST; Mamba; IDQL; EDP
  2024 : iTransformer spotlight; continued iTransformer scripts
```

Key citations: sparsemax , Transformer , TD3 , SAC , entmax , TFT , Autoformer , Decision Transformer , TD3+BC , IQL , Diffusion‑QL , PatchTST , Mamba , IDQL , EDP , iTransformer .
