# 美股/ETF 实盘自营交易｜端到端深度强化学习研究与回测架构（ARCHITECTURE.md）

> 版本目标：以 **端到端（End-to-End）** 为主线：主输入来自 **OHLCV 窗口序列**，但允许最小、可复现、防泄漏的通道级变换（如 log-return、log(1+V)）与 TS-only rolling 标准化；添加少量全市场 context（如 VIX/T10Y2Y/OEX动量）。避免把“技术指标/Alpha因子库堆叠”作为主输入；策略为 **long-only + 可持有现金** 的权重分配。

---

## 📖 架构全景导读 (Executive Summary & TOC)
本架构文档分为五个核心工程域（Domains）与两份硬核附录。此导读为后续接手的研究者 / 工程者（含 Agent）提供系统级的心智模型：

- **Part I: 战略蓝图与边界 (Strategy & Scope)**
  涵盖项目的宏观目标、微型账户约束、防 Sim-to-Real 漂移的权重三态定义（soft/target/hard）以及双轨制价格口径。
  *(包含第 1、2、3、4 节)*
- **Part II: 数据与交易法则 (Data & Trading Physics)**
  最核心的数据清洗区。定义了时序标准化 (TS-only) 底座、动态宇宙槽位系统 (Universe Slot System) 以及基于 PIT membership 的三层联立掩码规则。
  *(包含第 5、6 节)*
- **Part III: 模型算法与执行回测 (Algorithms & Backtesting)**
  深度学习兵器库与量化特制物理回测台。包含了 18组 基线强对比矩阵、多阶扩展组合（特别包括当前在役的 diffusion 路线）、晚期融合设计边界（当前主线为简化 late concat / 晚期直接拼接）以及高保真 Gymnasium 映射逻辑。
  *(包含第 7、8、9 节，详情参考 `[docs/CROSS_ASSET_MIXER.md]`) *
- **Part IV: 工业级架构与工程实践 (Production Engineering)**
  全面指导项目级树形目录结构、基于类型签名的 OOP 封装法、日志断点与防爆显存避坑。确保代码具备工业级扩展健壮性。
  *(包含第 10、11、12、13 节)*
- **Part V: 落地执行流与总结 (Milestones & Conclusion)**
  汇总当前阶段状态、Phase 2/3/4 的收口规则与系统级结论，明确从研究到 LEAN 验证链的当前真实落点。
  *(包含第 14、15 节)*
- **附录 (Appendices)**
  提供项目内所有核心数据与基准资产的字典索引，以及交付前必须逐项清点的架构合规生死线单测。
  *(包含附录 A、B)*

> **🧩 权威模型拆解与实现外挂库 (Supplementary Deep Research)**：
> 在真正展开模型实现或结构比较前，建议优先检索同目录下的补充手册：`[docs/MODEL_ZOO.md](docs/MODEL_ZOO.md)`。
> 这份外挂手册包含了本项目所有时序骨干网络 (TCN/Mamba/PatchTST等)、离线RL算法 (CQL/Diffusion-QL) 的 **官方 GitHub 锚点、论文引用、 Canonical 超参默认值以及神经网络模块拆解图**，可以极大防止你出现神经网络的结构级幻觉！

> **📌 当前 companion docs（2026-03-23）**：
> - `PIPELINE.md`：当前 Phase 2 / 3 / 4 的运行顺序、公开入口与主配置族。
> - `ARTIFACTS.md` + `docs/CURRENT_CONTRACT.md` + `docs/REPO_GLOSSARY.md`：当前控制面、活动状态、路径语义与目录边界。
> - `docs/MODEL_ZOO.md` + `docs/ALIGNMENT.md` + `docs/CROSS_ASSET_MIXER.md`：模型注册表、对齐约束与 mixer 边界。
> - `docs/LEAN_GUIDE.md` + `docs/OPERATOR_RUNBOOK.md` + `docs/PHASE4_CALIBRATION_PLAYBOOK.md`：当前 LEAN 语义、巡检/审计/保留策略与 Phase 4 校准手册。
> - `docs/archive/status/README.md` + `docs/archive/repo_cleanup/README.md`：历史迁移理由、override 吸收地图与 cleanup 证据入口。

> **📐 本文档当前角色（2026-03-23）**：
> - `ARCHITECTURE.md` 优先承载长期稳定的系统原则、研究边界、模块责任与高层设计理由。
> - “现在该怎么跑、当前哪些状态文件 / 指针文件才是有效控制面、目录名在当前 repo 中分别表示什么”，优先看 `PIPELINE.md`、`ARTIFACTS.md`、`docs/CURRENT_CONTRACT.md`、`docs/REPO_GLOSSARY.md`。
> - 若 dated override / audit 文档与这些当前 docs 冲突，应优先以当前 docs 为准；archive 主要保留为迁移理由与历史证据。

---

# Part I: 战略蓝图与边界 (Strategy & Scope)

## 1. 研究目标与边界

### 1.1 交易任务
- 市场：美股（**S&P 100 / OEX 成分股集合**，高度适配微型 AUM 交易摩擦）
- 频率：日频；可选周频调仓
- 动作：输出组合权重
  - `w_t = [w_cash, w_1, ..., w_{N_max}]`
  - 约束：`w_i >= 0`，`sum(w_t)=1`
- 可选约束：`Entmax + Hard TopK` 稀疏持仓（训练期建议采用原生软分布 T1 [Entmax-only] 或与实盘对齐的 T2 [K_train=15]；评估与实盘执行阶段强制硬截断 `Hard TopK(K_live)`）、单票上限 `w_max`

### 1.2 本阶段设计原则（强约束）
- **端到端优先**：不依赖人工 alpha 因子库（不做 ATR、技术指标堆叠作为主输入）
- **只喂序列主干**：输入以 OHLCV 窗口为主，额外上下文最小化
- **先可复现，再复杂化**：先跑通稳定训练/回测链路，再扩展离线 RL 与生成式方法

---

## 2. 输入输出协议（E2E）

### 2.1 Observation（观测）
默认每个时点输入：
- `X_t ∈ R^{N_max×L×5}`：N_max 个固定槽位资产、L 天窗口、5 维特征张量。语义流转为：`raw_ohlcv -> (通道级变换) -> TS-only rolling 标准化 -> X_t`
- `mask_t ∈ R^{N_max}`：**核心可用性掩码**。这是一个在 `t` 时点计算的、决定资产是否可用于模型交互与交易的最终布尔掩码。它由多个逻辑层与运算(&)而成：
  - `mask_t = availability_mask & data_valid_mask & min_history_mask`
    - `availability_mask`：来自 `sp100_constituents_history.parquet`，表示当天该资产是否为 S&P 100 指数成分股。
    - `data_valid_mask`：表示当天该资产是否有有效的 OHLCV 数据（用于规避停牌、数据缺失、退市等情况）。
    - `min_history_mask`：表示该资产自入池以来，是否已积累了至少 `L` 期的历史数据。
- `w_{t-1} ∈ R^{N_max+1}`：上期权重（长度为槽位数 + 1个现金位）。**【环境规则】`w_{t-1}` 需等于上一期 Ledger 输出的 `w_hard_{t-1}`（真实持仓权重），不建议使用 `w_soft` 或 `w_target` 替代。** 理由：否则在 Test/实盘中出现拒单/部分成交时，状态将与真实组合不一致，导致策略漂移。

可选上下文分支 (Context Branch，用于打破日频 OHLCV 的信息孤岛，实施 Soft Contextualization，**关于此处特征如何通过跳接与晚期融合拼接入网络，请详见 `[docs/CROSS_ASSET_MIXER.md]` 中的 "Late-Fusion & Skip Connection" 章节**)：
- **（必选）宏观状态 (5个维度)**：为了给模型提供市场的宏观视角，我们引入以下5个关键指标（来自合并的 `merged_macro_features.parquet`）：
     1. **`oex_log_return_1d`**: S&P 100 指数 (通过 OEX) 的日度对数收益率，代表市场的核心日度动量。
     2. **`VIX`**: CBOE 波动率指数，作为市场的“恐慌指数”。
     3. **`T10Y2Y`**: 10年期与2年期美国国债的收益率差，是经济周期的强大领先指标。
     4. **`oex_mom_20d`**: OEX 的20日动量，捕捉市场的短期情绪（月度趋势）。
     5. **`oex_mom_60d`**: OEX 的60日动量，捕捉市场的中期情绪（季度趋势）。
- **【当前代码实现说明，避免误读】**：截至当前主线实现（含当前 Phase 4 默认收口的 diffusion 基线），`macro` 的落地方式是：先在 Env 侧和 OHLCV 一样做 **Rolling TS 标准化**，再以 `obs["macro"]` 的全局向量形式输入网络。`macro` **当前没有** 单独经过 `MLP(x_macro)` 编码，也**没有**在 `Temporal Encoder` / `Cross-Asset Mixer` 内参与联合建模；实际实现是 `x_adj -> Temporal Encoder -> Mixer -> pooled` 之后，再与 `macro, w_prev, delta_exec` 直接拼接做 late concat。本文后续若出现 `MLP(x_macro)`、`h_macro`、`Gate(orig, macro)` 等描述，应理解为**架构设想 / 可选扩展**，不是当前已落地代码路径。
- **微观衍生特征 (榨取日内/盘外信息)**：日内偏度 `(High-Low)/Open`、隔夜跳空收益 `Open/Close[-1]-1` (反映机构盘外抢筹意愿)、成交量冲击率 (当期Volume/20日均量)。
- **规模与流动性表征 (OHLCV-Proxy, 强制方案)**：为了在不依赖静态市值标签的前提下感知流动性层级，只能使用利用纯净 OHLCV 序列构造的滚动指标：如 `rolling_mean(close*volume, 60d)` (滚动 60 日美元成交额)、收盘价绝对分位数等。

> **【调整】静态元数据 (Meta Features) 的使用声明**：
> 在当前实盘落地版本中，**默认禁用股票层面的静态元数据特征（`use_meta = False`）**，这包括市值的绝对标尺（mktcap、shares outstanding）以及行业分类标签（GICS、SIC、Sector 等）。
> **禁用原因：** 此类特征在实盘与回测中的口径不易对齐。要在实盘中做到低延迟、防穿越、Point-in-Time 的逐股票每日准确更新维护（应对财报分红发股或板块划变），工程复杂度较高，易引发数据泄漏或实盘状态断层（Drift）。
> **替代路段：** 我们采取纯序列路线（OHLCV-only + 稳定宏观通道）。如遇需要风控隔离，交由环境物理约束（Top-K / rebalance_band / min_trade_notional）兜底。
> **附录：可选的 Meta 旁路 (Optional Meta Channel)**：
> 架构设计仍保留行业静态锚点 (Soft Embedding) 接口逻辑：`h_cat = nn.Embedding(GICS_Vocab, 16)(x_cat)`。但这仅仅是作为离线报告/未来扩展的一个封存槽位，只有当未来成功接入了高可用性、可全自动校勘、极低延迟的 Meta 特征订阅端点时，才考虑解冻开启 `use_meta=True`，且届时需配齐 `meta_stale/meta_missing` 监控标签矩阵。当前，该通道默认关闭。

### 2.2 Action（动作）与 Gymnasium 空间约束
- **Gymnasium Action Space 约束**：由于标准 RL 算法（如 SAC 子模块末端的 Tanh 激活）的要求，环境层的 `env.action_space` 需定义为 `gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(N_max+1,), dtype=np.float32)`，以防 SB3 或 Tianshou 库报错。

- **连续动作与放大机制**：策略网络输出介于 `[-1, 1]` 之间的动作向量 $a_t$（代表未归一化的偏好）。为了提升后续执行映射时的梯度锐度与稀疏度可控性，由环境层 (Env) 接收后统一使用 `logit_scale` 放大：`logits = a_t * logit_scale` (可配常量，默认 5~10)。

- **【关键设计】状态依赖型现金 Logit (State-dependent Cash Logit)**：
  - **核心逻辑**：现金通道（index 0）的 Logit **必须是状态感知的 (State-dependent)**。它不应仅仅是一个静态偏置或单纯的随机输出，而应通过 `PolicyHead` 结合当前的**宏观状态 (Macro)**、**账本状态 (w_prev)** 以及 **个股整体动量摘要** 进行联合决策。
  - **意义**：这允许模型在市场极端环境（如 VIX 飙升）下，主动通过增大现金 Logit 来引导组合进入避险模式，而非仅仅在股票内部分配。

- **第三方稀疏库约束 (Env 端计算)**：在环境端将 logits 转化为权重矩阵时，代码实现**建议**使用库 `deep-spin/entmax` (即 `pip install entmax`)。避免基于 `autograd` 自己写循环截断算子。

- **权重流转三层结构（防 Sim-to-Real 漂移核心）**：
  为减少 Sim-to-Real 漂移，需遵守以下三层权重定义：
  - **`w_soft_t`**：模型原始输出的组合偏好（如 entmax 初步归一化后的 dense 权重）。
  - **`w_target_t`**：对 `w_soft_t` 施加环境物理约束后的**目标可执行权重**。主动降维行为（包括 Top-K 截断、极小权重抹除、单票上限等）应发生于此阶段。
  - **`w_hard_t`**：经过 Ledger（账本）摩擦与撮合后，真实持仓的最终权重（含未成交拖累、现金盈余、整数碎股等摩擦造成的被动偏离）。
  - **【状态逻辑】**：下一轮模型输入的观测状态 `w_{t-1}` **需使用 `w_hard_{t-1}` (真实物理状态)**，避免用 `w_soft` 或 `w_target` 代替；一旦生成了物理结果 `w_hard`，**避免对 `w_hard_t` 再度做任何的 Top-K 截断**（因为真实未被平仓的标的需如实反映在状态中）。
  - **【可选增强】**：可将账本带来的执行偏差 `delta_t = w_hard_t - w_target_t` 提取出单独作为模型下一步的 Context observation，以提升代理面对摩擦和现金拖累时的反脆弱鲁棒性。

- **稀疏 Top-K 执行映射（方案A：Logits Action → Env 执行映射；无 STE 幻觉）**：  
  我们采用 **方案A**：Actor 输出的是 **logits（偏好分）**，而非最终仓位；Env 在 `step(a_t)` 内部将 logits 映射为可执行权重并执行撮合/记账。  
  > 重要说明：PPO/SAC 等标准 RL 的 actor 更新主要来自 `adv * ∇logπ(a|s)`，不依赖 env 可微；因此**不要在文档中宣称 entmax/topK 的梯度会从 env 链式回传**。本节的 entmax/topK 属于“执行映射/约束”，核心目的是保证 train/backtest/live 口径一致与实盘可执行。

  为保证可执行，执行映射应遵循以下原则：

  1) **Tradeable Mask 与 Top-K 强分离**：先应用交易状态掩码 `tradeable_mask_t ∈ {0,1}^{N_max}`（由 availability_mask 与其他可交易条件决定）。需先做  
     `logits_stock = logits_stock.masked_fill(~tradeable_mask_t, -1e9)`。
     *(注：此处的 `tradeable_mask` 即为 `mask_t` 的最终体现。即使 Mixer 内部已做过屏蔽，在 Action 端再次执行 `masked_fill` 可作保障，防止因实现细节遗漏导致分配错误)*  
     所有空槽（Reserve slots）与不可交易标的在此步权重置为 0，下游的 Top-K **仅在 tradeable 集合上生效**，防止无效资产被选入。

  2) **Top-K 不包含 Cash**：`env.action_space` 为 `(N_max+1,)`。执行 Top-K 掩码时，**只约束股票腿 `w_stock` (长度 N_max)**，现金维度 `w_cash` 不参与排序截断。

  3) **执行映射伪代码（Batch-safe；默认在 Env 执行）**：
  ```python
  # Env.step(a_t) 内部执行（方案A）
  logits = a_t * logit_scale
  a_cash, logits_stock = logits[..., 0], logits[..., 1:]

  # cash in [0, 1]（本架构为 long-only + cash，保留防御性现金池，避免直接置 0）
  w_cash = torch.sigmoid(a_cash * cash_scale)  # cash_scale 默认 3（可配）

  # 1) tradeable mask（空槽与不可交易予以 -1e9）
  # 严格对齐 2.1 和 6.2 节的三层掩码流转：
  # mask_t = availability_mask(成分股) & data_valid_mask(当天非停牌非缺失) & min_history_mask(满足L长度冷启动)
  tradeable_mask = mask_t
  logits_stock = logits_stock.masked_fill(~tradeable_mask, -1e9)

  # 2) soft pass：股票腿稀疏归一化（sum=1 over stocks）。
  # 这里产出原始 w_soft_t 层级。在训练期 (Train) 的 T1 协议下，推荐直接使用 w_stock_soft 作为目标环境交互动作，避免硬顶截断污染梯度。
  w_stock_soft = entmax15(logits_stock)

  # 3) hard pass：股票腿硬 TopK（<=K_live 非零），再归一化。
  # NOTE: 产出 w_target_t 层级，仅在此处做主动降维 (如 K_live 截断)。
  idx = torch.topk(w_stock_soft, K_live, dim=-1).indices
  mask = torch.zeros_like(w_stock_soft).scatter_(dim=-1, index=idx, value=1.0)
  w_stock_target = w_stock_soft * mask
  w_stock_target = w_stock_target / (w_stock_target.sum(dim=-1, keepdim=True) + 1e-12)

  # 4) 合并 cash + stock（sum=1）
  w_target = torch.cat([w_cash.unsqueeze(-1),
                 (1 - w_cash).unsqueeze(-1) * w_stock_target], dim=-1)

  # 5) 后续再接 min_weight / rebalance_band / min_trade_notional 等物理执行约束微调 w_target。
  # 最终将 w_target 移交 Ledger 账本底层撮合，它受摩擦和拒单影响产出的客观事实才是真正的 w_hard_t，并传递给下一期 state。
  ```

### 2.2.1 Weight Semantics（权重三态字典）
为防止状态重叠导致 Sim-to-Real 漂移，全局环境与模型层的权重流转交互建议遵守以下三态定义字典：

* **`w_soft_t`**：Policy Head 的原始输出权重（例如 `entmax15(logits_stock)` 与现金 logit 组成的分布），代表“模型意图”，不保证可执行/可成交。
* **`w_target_t`**：执行意图权重（由 `w_soft_t` 经过 `HardTopK(K_live)`、mask、归一化、min_weight、rebalance_band、min_trade_notional 等 *执行前* 约束投影得到）。
* **`w_hard_t`**：Ledger 结算后的真实持仓权重（由实际成交/拒单/部分成交/碎股/现金不足等决定），计算逻辑须基于 (现金 + 持仓股数×raw mtm 价) ，代表“现实状态”。

**【注意事项】**：
1. **避免将 `w_hard` 再度做 TopK 截断来充当 state**：真实物理残留仓位建议如实可见，不再强行施加抹除。
2. **中间变量命名限制**：诸如 `w_stock_hard` 等局部变量仅作过渡；对外、状态字典、环境接口上，建议统一使用 `w_target` 或 `w_hard` 命名。

### 2.3 Reward（奖励）与数值稳定（方案A）

`reward_t = (r_log_t - c_risk * risk_penalty_t) * reward_scale`

- `r_log_t`：建议使用 ledger 输出的 `ln(NAV_t / NAV_{t-1})`。  
  **说明**：`close-to-close` 收益率仅作为实验组的离线指标；训练 Reward 口径为 Ledger log NAV return（内含成本）。避免在 reward 端重复扣减 turnover 成本。

- `reward_scale`：用于把日频微小收益放大到更适合学习的量级。  
  **默认建议 100~1000**（使 reward 常落在 O(0.1~2)），过大（如 10000）容易导致 value 学习不稳。  
  PPO/SAC 训练中建议同时启用 advantage 标准化/价值函数稳定化（实现侧）。

- `risk_penalty_t`：可选（rolling vol、drawdown 增量、CVaR 近似等），与 `c_risk` 一并配置。

---

## 3. 收益与净值口径（训练/回测）

### 3.1 净值变化计算规则（账本法，必须统一）
定义（`t` 为交易后时点）：
- `u_{i,t}`：`t` 时点 **实际成交股数**（买入为正，卖出为负）
- `q_{i,t}`：资产 `i` 在 `t` 时点收盘后的理论持仓数量
- `C_t`：`t` 时点收盘后现金
- `p_fill_{i,t}`：`t` 时点成交价（由执行引擎决定）
- `p_mtm_{i,t}`：`t` 时点估值价（mark-to-market）

持仓与净值递推（仅针对本地跑通 MVP 阶段，实盘由 LEAN 接管）：
- `q_{i,t} = q_{i,t-1} + u_{i,t}`（注：本地阶段默认使用 `Adj` 价格处理，价格连续无间断，无需显式调增减股份以对冲拆/合股）
- `fee_t = Σ_i fee_i(u_{i,t}, p_fill_{i,t})`
- `C_t = C_{t-1} - Σ_i(u_{i,t} * p_fill_{i,t}) - fee_t`（注：因使用 `Adj`，分红已内化于除息日前方的价格抬升中，严禁在此手动计入现金股利以防复算）
- `NAV_t = C_t + Σ_i(q_{i,t} * p_mtm_{i,t})`
- `r_simple_t = NAV_t / NAV_{t-1} - 1`
- `r_log_t = ln(NAV_t / NAV_{t-1})`

落地规则：
1. 训练 reward 默认使用 `r_log_t`（可加性好、数值稳定）。
2. 绩效展示以 `r_simple_t` 为主，同时输出 log/normal 两套统计。
3. **账本计算**：避免直接使用 $w_t \cdot r_t$ 累加代替净值（无法处理 Weight Drift）。需用账本递推持仓股数 $q_{i,t}$ 计算。

### 3.2 价格口径与分红阶段计划、执行真值双轨制

基于未来防泄漏与执行精度，所有模型数据的流转必须遵循严格的**双轨制**：

- **阶段A（跑通阶段，MVP）**：训练 + 回测 **统一使用全程后复权口径（“data\base\ohlcv\adj”）**。
- **阶段B（真实实盘迁移，红线约束）**：
  - **特性归特征：Observation 的价格序列特征 Train/Test 使用 Adj（平滑序列）计算；交易机制（Ledger/撮合/下单）使用 Raw + corporate actions。**
  - **特征抽取 (Train/Val/Test/Live)**：深度学习骨干网络的输入 (Observation) **基于 `adj` (后复权) 特征流**。这是因为拆股等行为会导致价格在时序上发生断层假摔，神经网络必须观察连续平滑的绝对收益动能。
  - **执行与账本 (Test/Live Env)**：在跑回测引擎、计算订单成交金额、扣除手续费、购买微型碎股、以及计算真实净值时，统一切换使用 **`raw price`（未复权裸价）**。
  - **Corporate Actions（分红与拆合股）**：由于阶段 B 会将全物理逻辑移交至 QuantConnect LEAN，此处**不再需要人工在 Python 端用补丁拆分 `settled_cash` 与应收股息时差**。LEAN 引擎会自动基于 Raw 数据并内置的数据源（如 Coarse Universe 的 `HasFundamentalData` 及红利发放日），精确处理按除息日计算及真实可用现金流的入账逻辑。
  - **数据异常与结构事件处理 (Fail-Fast vs Fail-Soft)**：
    - **Fail-Fast (报错机制)**：用于工程错误、数据损坏或未来函数泄漏（例如时间戳倒序、价格跳空、特征缺失）。此类情况应抛出异常。
    - **Fail-Soft (平滑降维) 【针对真实结构事件】**：针对真实市场的 退市、并购、破产 等，**避免长周期本地训练中断，可采用平滑策略**：
      1. 该标的立刻从选股池与交易集合中剔除（`mask_t=0`）。
      2. 估值清零并在资金不返还的保守假设下释放可用槽位。而在最终的 **LEAN Test 阶段**，此类证券清算会完全由于 LEAN 内置的安全垫或 Delisting 事件拦截来处理并返还实际剩余残值。
- 阶段切换后，报告中建议显式标注 `price_mode_train` 与 `price_mode_exec`。
---

## 4. 基准与对照（按你的要求调整）

### 4.1 指数基准
- **本阶段基准：`^OEX`（S&P 100 指数路径）**
- `OEF` (SPDR S&P 100 ETF) 仅作为“可交易 ETF 近似”可选输出，不再作为强制项

### 4.2 基准集合（最小集）
- B0：Equal Weight（全风险资产等权，不持现金）
- B1：Equal Weight + Cash（允许现金）
- B2：Buy & Hold `^OEX`（指数路径交易对照）

### 4.3 指数可交易性说明
- `^OEX` 不可直接交易，仅用于策略是否跑赢市场的方向性判断

---

# Part II: 数据与交易法则 (Data & Trading Physics)

## 5. 数据层规范（重点补全：截面/时序标准化）

### 5.1 离线数据底座（已就绪）
> **核心现状**：所有的底层资产行情、PIT 成分表、日度与日内特征，甚至 LEAN 所需的 corporate actions 因子文件，**均已完全下载并处理完毕**，存放在 `data/` 目录中。
- **工程实现提示**：**运行时环境与回测引擎避免**调用外网 API (如 Tiingo, yfinance, WRDS)。所有并行环境需直接读取本地 `data/` 目录下的 Parquet/CSV 缓存。（数据更新应由且仅由独立的离线数据 Pipeline 脚本负责刷盘预备）。

### 5.2 必要数据处理（允许项）
- 复权/原始口径一致性（按阶段切换）：
  - 阶段A：训练与回测统一后复权（`auto_adjust=True`）
  - 阶段B：训练后复权，回测/模拟盘/实盘 `raw`
- 统一交易日历并对齐（美股交易日）
- 停牌/缺失处理（剔除或 mask）
- 流动性过滤（如最近 20 日 ADV、价格下限）
- 去极值

### 5.3 标准化协议（核心）
端到端不等于“直接喂原始绝对数值”。默认采用 **最小但严格防泄漏** 的标准化。

#### A. 默认选择（先给结论）
- **默认主线：TS-only（时序标准化）**

#### B. 时序标准化（TS，核心底座）
- 对每只资产、每个通道分别做 rolling 标准化：
  - `z_{i,t} = (x_{i,t} - μ_{i,t-1}^{(W)}) / (σ_{i,t-1}^{(W)} + ε)`
- 统计窗口 `W` 默认 60（可调 20/60/120）。均值方差只使用 `t-1` 及以前数据，严格禁止看未来。
- **TS 核心作用**：保留绝对动能（股灾时一致呈现深偏负数，维持宏观 Beta 感知）。

#### C. 不推荐横截面标准化（CS）作为主干输入
- 横截面标准化（Cross-Sectional, CS）定义：`z^{cs} = (x - μ^{cs}) / σ^{cs}`。
- **使用原则**：CS 抹除截面均值，降低网络对 Systemic Beta（系统性崩盘/暴涨）的感知能力。
- **配置建议**：默认主架构不推荐在 Input Tensor 输入特征层使用纯 CS。可依赖 TS 水平输入。CS 仅限作为验证消融对比组（`CS-only` 模型）。

#### D. 通道级最小变换
- 价格通道：优先使用 log-price diff 或 close-to-close return
- 成交量通道：`log(1+V)` 后再做时序标准化
- **标准化**：
  1) **OHLCV 主干**：TS rolling（使用 `t-1` 及以前窗口数据）。
  2) **Macro/Context（如 VIX）**：在线动态计算，使用 `t-1` 及以前窗口数据

### 5.4 防未来函数与输入异常的检查清单
- 任何滚动统计都需 `shift(1)`
- 资产池筛选使用当期可见数据
- 不允许按全样本标准化
- **缺失与异常兜底**：碰到停牌或因成分池更替尚未上市的数据段，特征全面进行 **Zero-Padding**，避免 `NaN` 渗入张量，逻辑断开交由 $t$ 时点的 `mask_t` 处理。

---

## 6. Universe Slot System (宇宙槽位系统)

### 6.1 统一术语与核心不变量
将“成分股进出与动态扩容”的设计收敛为 **固定 N_max + 预留空槽位** 的模式。
- **定义**：
  - **`N_max`**：训练/回测/仿真/未来上线，模型输入输出的资产股票维度 **固定为上限 `N_max = 192`**。（模型 Logits 和 Action 输出的总维度则为 `N_max + 1`，包含现金占位）。
  - **`slot_id`**：`0 .. N_max-1` 的固定槽位索引。
  - **`slot_map`**：`slot_id -> ticker`（或 `None` 表示空槽）。
  - **`reserve slots`**：`slot_map` 中 `ticker=None` 的闲置槽位集合。
- **维度约束**：
  - **模型 Input Shape 为 `[B, N_max, L, F]`**。
  - 各模块不应改变 N_max 维。
  - **避免槽位重写回收**：不建议在模型内部做“按当季 Universe 改变 slot 语义”的操作；`slot_id` 语义一旦绑定，默认不回收。
- **【当前实现澄清】**：上述 `N_max / reserve slots / slot_map` 仍可作为长期架构设计语言和扩展上限，但当前 repo 的在役主线环境实现已经更偏向 **“当前 ticker 面板 + PIT 掩码”** 的合同：`src/envs/stock_env.py` 中 `num_assets = len(tickers)`，并依靠 `availability_mask & data_valid_mask & min_history_mask` 形成 `tradeable_mask`。因此，本节更应理解为**架构上限与语义设计**，而不是“当前每一条在役代码路径都严格依赖永久固定槽位”的字面描述。

### 6.2 历史进出与掩码屏蔽 (Training / Backtest)
- **固定槽位与动态成分**：我们采用固定宽度的 `N_max` 设计。历史上的 S&P 100 成分股总数并非恒定为 100，它会在 100 上下浮动（如 101, 102）。这对本架构不是结构性问题。模型输入和输出的维度 `N_max` 保持不变，而每天实际可用的资产集合 (`active set`) 由 `mask_t` 动态决定。
- **特征填充 (Zero-padding)**：对于 `mask_t=0` 的资产（无论是空槽、停牌、退市还是数据缺失），其输入特征 `X_t` 的相应部分将全部用 `0` 填充。
- **屏蔽隔离带 (Masking Mechanism)**：`0-padding` 仅仅是占位符。真正的防泄漏和逻辑隔离依赖于在模型和环境中的多层 `mask` 应用。
  - **三层掩码构建 (Mask Construction Protocol)**：最终的 `mask_t` 由多个布尔掩码逻辑与(&)而成，确保模型只在“有效资产集合”上进行交互：
    - **A. `availability_mask` (成员合法性)**：
      - **数据来源**：纯净的每日事件/历史成分表（如 `sp100_constituents_history.parquet`）。
      - **构建逻辑**：确认“在 `t` 时点，这只股票是不是 S&P 100 / OEX 的客观一员”。只有当成员资格在生效日（`effective_date`）且状态为 `active` 时，当前交易日及之后的掩码才置为 `1`。如果某标的被踢出指数，其掩码需在剔除日当即置为 `0`。
      - **重点意义**：这是实现 PIT（Point-in-Time）最核心的锚点，完美规避了幸存者偏差（Survivor Bias）。
    - **B. `data_valid_mask` (数据有效性/防异常)**：
      - **数据来源**：每日拉取的历史或实时 OHLCV 行情数据验证。
      - **构建逻辑**：在 `t` 时点判断该资产当天是否有有效的 OHLCV 数据。检测到 `NaN`、停牌 (halt) 将其置为 `0`。对应的特征数据层强制使用 `0` 填充（Zero-padding），避免 `NaN` 进入张量。
    - **C. `min_history_mask` (最小历史窗口/冷启动壁垒)**：
      - **数据来源**：本地特征工程流水线中的滚动计数器（Rolling Count）。
      - **构建逻辑**：判断该资产自首次出现数据以来，是否已经连续积累了至少 `L` 期（Lookback 面向模型的可回溯长度）的有效历史数据。例如 `L=60`，那么即使刚纳入指数，前 59 天内该掩码也置为 `0`。
      - **重点意义**：由于新入池或刚上市的股票历史可能存在 `0` 填充空白期，如果不加限制直接投喂，前面时序可能会影响网络（如 Mamba/TCN）。有了此掩码，股票可以入池这几天“旁观积攒 K 线”，累积满后激活。
  - **在 Cross-Asset Mixer 中的应用**：
    - **Self-Attention 架构** (如 Transformer, Asset Attention)：将 `mask_t=0` 的无效资产通过 `attention_mask` 或 `key_padding_mask` 在注意力计算中屏蔽掉，保证它们不会被其他资产“注意到”，也不会贡献任何信息。
    - **DeepSets / Global-Token 架构**：在进行全局信息聚合时（如求和、求平均），只对 `mask_t=1` 的资产进行操作 (masked sum/mean)。
  - **在 Action 端的应用**：如 `2.2` 节所述，在 `env.step` 中，`mask_t` (作为 `tradeable_mask` 的一部分) 会被用于 `logits.masked_fill(~mask_t, -1e9)`，确保无效资产的最终输出权重为零。
  - > *关于以上屏蔽机制的具体 PyTorch 实现伪代码，请参考 `[docs/CROSS_ASSET_MIXER.md](docs/CROSS_ASSET_MIXER.md)`。*

### 6.3 Universe Drift SOP (实盘期动态新股加入)
> **当前口径澄清**：本小节更适合作为**长期固定槽位体系的目标态 SOP** 来理解。当前 repo 在役主线仍以 `ticker panel + PIT 掩码 + tradeable_mask` 为主，因此这里描述的是未来若继续收敛到固定 `slot_map` 体系时的标准化接入预案，而不是当前所有线上/验证路径都严格执行的唯一路径。
在实盘期，当指数成分更新导致遇到不在 `slot_map` 中的新标的时，采取以下标准流程：
- **A. 检测**：发现指数成分更新中有 ticker 不在当前 `slot_map` 中。
- **B. 分配槽位**：从 `reserve slots` 中取出一个闲置的 `slot_id`，写入 `slot_map`（版本化保存）。
- **C. 数据关联 (Data Alignment)**：由于我们使用的是预先准备好的全历史数据底座，这一步仅需在环境初始化（或生成 `availability_mask` 时）关联该新 ticker 对应前 `L` 天的已有历史观测数据即可（这与 TS rolling 的 `min_history_mask` 冷启动互为表里）。
- **D. 激活时点与最小历史窗口**：
  - **`min_history_mask` 约束**：即使股票已入池，但在其历史数据积累满 `L` 天之前，其 `min_history_mask` 始终为 `0`。这意味着它暂时不会参与到 `mixer` 的计算中，也不会被分配任何权重。
  - **`availability_mask` 生效**：只有当 `effective_date` 到达、数据质量通过校验、**且历史长度 >= `L`** 后，该 `slot_id` 对应的 `mask_t` 最终才可能为 `1`。
- **E. 交易约束**：在 Env 与 execution mapping 中对 `mask=0` 的 slot 施加 `logits_stock.masked_fill(~tradeable_mask, -1e9)`。
- **F. 可选微调 (Optional Fine-tune)**：如果希望模型更快“认识”新 ticker，可在不改结构的前提下做 Rolling Fine-tune（冻结 backbone，仅微调 head+critic，使用最近 1-3 年窗口，小学习率，少 epoch）。注意，这一步是可选增强，并非新 ticker 接通交易的必要条件！

### 6.4 文件规范 / 数据落盘规范
数据层推荐落地并维护以下两大基准文件描述：
1. **`sp100_constituents_history.parquet`** (覆盖 2004 至今真实的每日 S&P 100 成分股明细)
2. **`sp100_superset_cleaned.csv`** (从中提取的、唯一的 147 支股票去重集合，用于快速初始化固定的 N_max Universe Slot Map)
3. (可选) **`universe_slot_map.csv`** (用于固定 `slot_id` 到 `ticker` 的映射关系，可基于 2 自动生成并锁定)

**掩码联合生成**：在实际装载期间，通过 `(slot_map + membership)` 联合生成布尔量 `in_index[t, slot_id]`；同时叠加退市及异常等状态生成最终 `mask_t[t, slot_id]`。

---

# Part III: 模型算法与执行回测 (Algorithms & Backtesting)

## 7. 模型与算法路线（按落地优先级）

### 7.1 表征 Backbone
- `TCN`（强基线）
- `InceptionTime`（多尺度）
- `TFT`（解释性较好）
- `iTransformer`（跨变量相关结构）
- `PatchTST`（patch token，长窗口效率高）
- `Mamba`（线性复杂度，长序列友好）
- `Autoformer`（分解机制，趋势/季节结构友好）
- 口径说明：首轮 `3×3×2` 强烈建议使用涵盖三大流派的最强代表：`TCN(卷积类) / Mamba(SSM类) / PatchTST(Transformer类)`；其余 backbone 作为 Top-N 阶段扩展模块。
- **【当前实现状态提醒】**：就当前 repo 的正式主线与高频维护面而言，真正进入在役矩阵、promotion 链与 Phase 4 验证链的 temporal backbone 仍以 `TCN / Mamba / PatchTST` 为准；`InceptionTime / TFT / iTransformer / Autoformer` 更适合作为模型库级参考与未来扩展备忘，不应误读为当前默认主实验面。

### 7.2 RL 算法与样本增强 (Data Augmentation)
- 强化学习样本极度匮乏（如15年仅约3700个交易日），建议在 DataLoader 对接 RL Buffer 时，引入**时序数据增强**来翻倍泛化能力：
  1.  **微随机噪声 (Gaussian Noise Injection)**：对标准化特征叠加极微小噪声 ($\sigma=1e-4$)，增强抗干扰。
  2.  **特征掩码重打乱 (Random Masking)**：随机将个别历史时间步 `mask=0`。
  3.  **块自举 (Block Bootstrapping)**：打破按年遍历，随机抽取长度为 $L$ 的时间窗拼成 Batch。
  - **数据生成提示**：避免用 GAN/Diffusion 生成伪造量价数据。
- **两阶段冷启动协议 (Two-Stage Protocol)**：
  - **Stage 1 (BC 预训练)**：建议先用 MSE 拟合基准专家（如 `1/N` 等权），获取初始合理表征权重。
  - **Stage 2 (RL 探索)**：解绑 MSE Loss，加载 Actor-Critic 进行 SAC/PPO 探索。
  - **【当前主线语义提醒】**：这条 two-stage 冷启动更适合作为**可选兼容路段或专项预训练入口**来理解。当前正式 Phase 2 / 3 / 4 workflow 的默认 contract 仍是 `matrix -> baseline promotion -> structural auto-iteration -> final optuna -> phase4`，并不要求所有在役模型先经过 BC 预训练。
- 在线：`SAC`（主力）、`PPO`（对照）
- 在线扩展备忘：`TD3` 可作为理论对照，但不属于当前正式默认路线。
- 离线 / 生成式（当前 repo 中真正需要区分“已实现”与“在役”）：
  - `Diffusion-QL`（离线 diffusion 强基线；当前正式 roster 中以 `diffusion_q1` 运行时别名接入）
  - `IDQL`（IQL + diffusion policy extraction，稳定性较好；当前正式 roster 在役）
  - `DTQL`（已实现，但**不在**当前正式默认 roster）
  - `EDP`（当前 registry 中仍属 planned，不应在本文里表述成已在役能力）
- 模型库级离线参考（保留为方法字典，不视为当前默认主线）：
  - `CQL`、`IQL`、`TD3+BC`
- **大后期探索武器 (Phase 3 Late-Stage)**：
  - `Decision Transformer (DT)`：抛弃传统 RL 求解 Q 值的思路，将强化学习转变为类似 NLP 的序列预测任务（根据给定的高回报率 Prompt 续写持仓动作）。
- **使用建议**：当前保留为模型库末端探索，不作为正式 Phase 3 默认路线。

### 7.3 核心开发流提示
> 当前阶段状态与优先级摘要已收敛至文档末尾的 **「14. 当前阶段里程碑与收口状态」**，阅读本节时请直接对齐第 14 节，避免把历史操作手册和当前 contract 混读。
- **`turnover_rate`**：日均换手率。这是重要参数。通过监控它，可以判断策略到底是在做选择，还是被 `temperature=2` 的探索噪声裹挟着疯狂换仓交手续费。

### 7.3.1 对比实验矩阵（18组，首轮纯净基线，末端固定接 SAC）
- **核心澄清**：首轮实验**为端到端强化学习**！为了“控制变量”公正评判底层网络的特征提取能力，所有 18 组架构在输出特征后，**统一交由 SAC (Soft Actor-Critic) 算法层进行连续动作派发与探索**，避免 RL 算法差异干扰评估。
- **矩阵控制法则 (Matrix Control)**：在这个最小可复现实验矩阵测试期间，**首轮建议只修改 Backbone/Mixer/Head 这三个架构骨架**！其余层面的超参设定建议**固定**，以避免归因混淆。（注：K_live 等物理执行参数在首轮矩阵阶段均保持配置一致；若训练采用 T1/T2 松弛，则评估截断必须保持一致对齐）。
- 矩阵定义：`Temporal Encoder(3) × Cross-Asset Mixer(3) × Execution Mapping(2) = 18`
- `Temporal Encoder (3)`：`TCN` (CNN) / `Mamba` (SSM) / `PatchTST` (Transformer)
- `Cross-Asset Mixer (3)`：`None` / `Asset Attention (全局注意力)` / `DeepSets (集合池化)`
  - > *注：关于 `Asset Attention` 和 `DeepSets` 的具体 PyTorch 实现伪代码、`mask` 传递方式以及 `masked_mean` 的详细写法，请参考配套的 `[docs/CROSS_ASSET_MIXER.md](docs/CROSS_ASSET_MIXER.md)` 文档。*
- `Execution Mapping (2)`：`Entmax-only` (train soft) / `Entmax + Hard TopK` (eval/live hard)
- 18 组组合（涵盖三大纯粹流派，作为第一阶段的锚点定盘星）：
  - TCN 组：
    - `TCN-None-EntmaxOnly`, `TCN-None-EntmaxHard`
    - `TCN-Attn-EntmaxOnly`, `TCN-Attn-EntmaxHard`
    - `TCN-DeepSets-EntmaxOnly`, `TCN-DeepSets-EntmaxHard`
  - Mamba 组：
    - `Mamba-None-EntmaxOnly`, `Mamba-None-EntmaxHard`
    - `Mamba-Attn-EntmaxOnly`, `Mamba-Attn-EntmaxHard`
    - `Mamba-DeepSets-EntmaxOnly`, `Mamba-DeepSets-EntmaxHard`
  - PatchTST 组：
    - `PatchTST-None-EntmaxOnly`, `PatchTST-None-EntmaxHard`
    - `PatchTST-Attn-EntmaxOnly`, `PatchTST-Attn-EntmaxHard`
    - `PatchTST-DeepSets-EntmaxOnly`, `PatchTST-DeepSets-EntmaxHard`
- 扩展规则：
  - 若后续确有充分理由替换 Transformer 代表模型，必须先同步更新 `docs/MODEL_ZOO.md`、`docs/ALIGNMENT.md` 与正式 registry / roster；当前不再默认把 `PatchTST` 直接替换为 `iTransformer`
  - 纯硬 `topK` 不进首轮矩阵，默认关闭，仅执行层兜底

### 7.4 融合架构模板（面向工程落地）

#### A. 统一接口约定（先定协议，防止 Shape Mismatch 与 API 幻觉）
- **Gymnasium 现代 API (Farama 标准)**：环境必须继承 `gymnasium.Env`（而非已废弃的旧版 `gym`），确保 `env.step(action)` 严格返回 5 元组：`obs, reward, terminated, truncated, info` 避免所有第三方库崩溃。
- Gymnasium Env 吐出的 Observation 必须为严格的字典张量：
  ```python
  {
      "x_adj": Tensor[Batch, N_max, L, 5],      # 时序OHLCV (z-scored)
      "tradeable_mask": Tensor[Batch, N_max],    # 1=valid/可交易
      "macro": Tensor[Batch, D_macro],           # 全局宏观状态 (标量向量)
      "w_prev": Tensor[Batch, N_max+1],          # 必须锚定 w_hard
      "delta_exec": Tensor[Batch, N_max+1],      # (可选) 执行偏差上下文
  }
  ```
- 输入解包：`x_adj, mask, macro, w_prev, delta_exec`
- 分支编码器输出：`h_stock_orig ∈ R^{N_max×d_stock}`（Temporal Identity）
- 晚期融合输出：`h_final ∈ R^{N_max×(D_stock*2 + D_macro)}`（目标态的三位一体拼接层；**当前主线实现更接近** `pooling -> concat([macro, w_prev, delta_exec])` 的简化 late concat）
- 策略头输出：纯净语义的 `logits ∈ R^{N_max+1}`
- 约束层（masking/entmax/topk/band/min_trade_notional）完全下沉至 Env/Execution Mapping 中实现 (`env.step` 时点)。PolicyHead **不应**越权对不可交易股票自行叠加 `-1e9` 或擅做归一化截断。

#### B. 核心网络拓扑与梯度流纪律 (Gradient Flow & Network Rules)
*本小节为编写代码时的逻辑边界，建议遵循*
- **梯度流向 (Gradient Propagation)**：Encoder（TCN/Mamba等）与 Mixer 接在 RL Agent（SAC/TD3等）前面时，**梯度非由 env 的 reward里跨越 Simulator 链式传导过来的！** 梯度由 RL 本身的损失函数（Critic Q-loss / Actor Policy-loss / Diffusion Denoise-loss）计算，并在 Actor/Critic 网络内部反向传播回 Encoder。
  * *开发推论*：Environment 是一个前向黑箱 (No-Grad)，不要试图去把 `env.step()` 变得可导。
- **Mixer 放置定式**：Cross-Asset Mixer **通常固定在** Temporal Encoder 之后、RL Actor/Critic MLP Heads 之前。
  * 形状流转必须维持 `[B, N_max, d_model]` 不变。Mixer 内部计算必须使用 Env 传递的 `mask_t`（屏蔽退市/未上市幽灵股票），但进出 Mixer 前后 **建议不改变张量宽度 N_max**，否则后续矩阵相乘必崩。

- **模型设计的约束提示**：
  为了保证新标的动态填入 slot 时不会引起原有架构彻底语义错位，建议尽量遵循：
  1. **Cross-Asset Mixer 避免使用 Asset Positional Encoding**：不允许给不同槽位引入位置编码，避免网络对 slot_id 的空间位置产生过拟合（我们依赖特征本身区分股票）。
  2. **避免依赖按 Ticker 学习的独立 Embedding**：避免直接用 Embedding 模块映射 slot_id，除非明确绑定且该 slot_id 不被回收替换。
  3. **静态软中性化锚点必须 PIT (Point-in-Time)**：若使用 GICS 行业、市值分位等静态 embedding 附加在 token 上，建议遵守历史截面的 as-of 真实信息，避免使用“未来行业划分”穿越回填。
- **谁自带网络结构？** SB3 / d3rlpy 等标准库会提供默认的 MLP Actor/Critic，当我们使用自定义的 Temporal Backbone 时，本质上是在做 **Custom Feature Extractor 替换**。

#### C. 组合方式（按优先级）
- Sequential Composition（默认主线序列组合，对应我们的首轮矩阵）
  - 适用形态：`时序编码 (Temp-Enc) + 截面交互 (Mixer) + 晚期融合 (当前主线更接近 late concat) + RL优化 (SAC)`
  - 示例形态：`PatchTST + DeepSets + EntmaxOnly -> SAC`
  - 数据流：`x_adj` -> `Encoder` -> `h_stock_orig` -> `Mixer` -> `h_mixed` -> `pooling` -> `Concat(macro, w_prev, delta_exec)` -> `PolicyHead / Policy` -> `logits` -> `Env(Entmax)` -> `Action`
  - 执行建议：这正是前 18 组矩阵的铁律。建议优先在该范式内完成代码接口组装。
- Early Fusion（输入级融合）
  - 融合对象：原始输入张量与基础上下文
  - 典型输入：`[x_price, x_volume, x_context, x_mask, w_prev]`
  - 形式：`h = Enc(concat_inputs)` 或 `h = Enc([x_price || x_volume || x_context])`
  - 解释：先“把数据拼起来”再统一编码，融合发生在特征抽取之前。*不推荐，时序特征容易被宏观标量冲刷。*
- **Context-Aware Gated Residual Late-Fusion (宏观感知门控残差晚期融合，★★★★★ 极度推荐，但当前属于目标态备忘而非默认主线)**
  - **实现状态注记**：本小节描述的是目标态 / 推荐态拓扑。**当前代码尚未落地 `h_macro = MLP(x_macro)` 与 `MLPGate` 这一路径**。当前实现的 `macro` 是经 Env 侧 Rolling TS 标准化后的全局向量，在 `Temporal Encoder + Mixer + pooling` 之后，与 `macro, w_prev, delta_exec` 直接拼接；因此它属于**简化版 late concat**，不是本文这里描述的 gated late-fusion。
  - **痛点**：若把 Macro 等全局因子在最初拼入（Early-Fusion），或是进入 Mixer 前拼入（Mid-Fusion），宏观张量在截面 (N) 维度上的极度同质性会彻底摧毁并污染所有试图寻找“个股微差”的注意力/Mixer层。图神经网络容易被相同因子直接 Over-smoothing 卷死。
  - **前向传播 (The Holy Trinity Tensor Flow)**：
    1. **主路 (OHLCV 时序本体特征抽取)**：`a = h_stock_orig = TemporalEncoder(x_price_vol)` 
       *(代表这 N_max 只股票最原汁原味的横跨 L 期的纯量价时序动量，输出尺度 [N_max, D_stock])*
    2. **截面交互抽象 (只做横向同侪比较)**：`b = h_mixed = CrossAssetMixer(LN(a))` 
       *(代表个股在全宇宙横轴上的相对站位与转移特征，输出尺度 [N_max, D_mixed])*
    3. **旁路 1 (全局上帝视角宏观状态)**：`c = h_macro = MLP(x_macro)` -> 广播展开至 `[N_max, D_macro]`
       *(代表全市场共享同一个恐慌或流动性水位，等待最后关头指导)*
    4. **Context-Aware 门控过滤 (The MLPGate)**：`g = sigmoid(MLP(concat[a, c]))`
       *(根据纯粹个体动量 `a` 和全局大盘环境 `c` 共判，决定本次该信自己还是随大流 `b`)*
    5. **三位一体终极拼接**：`b_prime = a + g * b` （带投影残差）。随后最终决斗口：
       `h_final = Concat([LN(a), LN(b_prime), LN(c)], dim=-1)`
  - 数据流向：把融汇原生时序动量、门控洗礼过的同侪信息、宏观上帝视角的巨无霸向量喂给下游的 Policy Head 打分计算 Logits。实现了最优的隔离与防塌陷结构流。
- Late Fusion（决策级融合组合层）
  - 融合对象：不同独立训练好的模型的最终 `w_target` 输出
  - 典型形式：`w_final = Σ_m α_m * w_m`
  - 解释：当前架构默认不启用此层，组合权重视为二期超发研究项目。

#### C. 模板库（统一口径：主线必跑 + 扩展可选）
- C0（口径统一）
  - 首轮实验不做“自由拼装模板”，统一执行 `7.3.1` 的 `3×3×2` 矩阵（RL 固定 `SAC`）
  - 模板化组合只在 `Top-N` 产生后启用，用于二阶段扩展
- C1（主线起步，单模型 sanity check）
  - 测试目标：从 18 组矩阵中挑出计算量较小的一个进行对角线验证测试。
  - 示例形态：`TCN-None-EntmaxOnly + SAC` 
  - 作用：先验证训练链路（Forward/Backward 无形变报错）、Gymnasium Env 的执行约束流（Entmax）以及实盘回测接口逻辑对账。打通这一根“最简单的链路”后，再循环展开执行剩余的 17 组矩阵。
- C2（二阶段扩展模板，仅在验证集筛出 Top-N Backbone 后进行交叉组合）
  - **【当前正式可行的 RL 切换组 (Current Formal RL Alternatives)】**
    - F_RL_1（On-policy 对照）：`[Top-N Encoder] -> PPO`
      - 逻辑：对比基于策略梯度的 PPO 在金融低信噪比下的样本效率与收敛性，对照 SAC 的离策略路径。
    - F_RL_2（扩散主线）：`[Top-N Encoder] -> diffusion_q1(alias diffusion_ql)`
      - 逻辑：利用扩散模型的多步去噪，生成更稳健的连续 logits / 权重偏好，是当前正式 roster 中最重要的生成式主线。
    - F_RL_3（保守稳定抽取）：`[Top-N Encoder] -> IDQL (Implicit Diffusion Q-Learning)`
      - 逻辑：用 IQL 的底层框架进行稳健的在轨策略抽取，兼顾保守外推与较强的策略表达力。
    - F_RL_4（已实现但非默认 roster）：`[Top-N Encoder] -> DTQL`
      - 逻辑：作为已实现但未进入当前正式默认调度面的离线扩展对照，适合在明确追加实验预算时单列验证。
  - **【当前在役结构 refinement 组 (Structure Refinement Within Current Families)】**
    - F_Mix_1（Transformer 主线）：`PatchTST + Attn + EntmaxHard -> SAC / diffusion_q1`
      - 逻辑：这是当前 Phase 3/4 真正跑出高权重结果的一条结构族，应优先做 logit_scale / cash_scale / execution profile 的细抠，而不是继续横向发散到旧模型清单。
    - F_Mix_2（SSM 主线）：`Mamba + DeepSets + EntmaxHard -> SAC / diffusion_q1`
      - 逻辑：这是另一条已经进入 promoted winner set 的结构族，价值在于对比 PatchTST 主线的长序列表征与集合式截面聚合能力。
    - F_Mix_3（轻量卷积对照）：`TCN + Attn / DeepSets + EntmaxHard -> SAC / PPO`
      - 逻辑：保留 TCN 作为轻量强基线，用于约束“更复杂骨干是否真的带来额外信息量”。
  - **【模型库级旧扩展模板的当前处理方式】**
    - `InceptionTime / TFT / iTransformer / Autoformer / CQL / EDP / Decision Transformer` 仍可保留在 `docs/MODEL_ZOO.md` 中作为方法库与未来扩展字典。
    - 但在当前 repo contract 下，这些条目**不再默认出现在 C2 模板的正式实验清单里**；若未来重新启用，必须先补齐实现状态、alignment tier、registry 与 roster 边界，再回到本文。
  - **【集成兜底组 (Ensemble)】**
    - F_Ensemble：`[TCN-SAC, PatchTST-SAC, Mamba-SAC] -> Early/Late Ensemble`
      - 逻辑：三足鼎立。集成决策防风险，在单策略方差过高时启用；当前仍不属于正式默认主线。
- C3（当前不进主线报告）
  - `Late Fusion/Ensemble` 仅在单策略明显不稳定时作为补救实验，不进入首轮主报告

#### D. 最小落地步骤
> 本小节保留原章节锚点；当前阶段的收口摘要已合并至文档末尾 **「14. 当前阶段里程碑与收口状态」**。

#### E. 面向对象 (OOP) 接口封装
为提高代码质量，深度学习特征抽取器与强化学习中枢建议遵循面向对象 (OOP) 编程规范：
1. **模型定义 (DL Backbones)**：所有在 `src/models/` 中的时序/交互模块必须继承 `torch.nn.Module`。前向传播 (`forward`)、参数初始化 (`init_weights`)、以及 Mask 注意力屏蔽逻辑必须封装为类属方法，避免在主训练循环脚本里直接做复杂的张量拼接。
2. **强化学习中枢 (RL Agents)**：当前 repo 的真实分层已更接近“双轨接口”而不是单一 `BaseTradingAgent` 占位类：在线策略包装器位于 `src/policies/`，以 `Policy` 接口统一 `predict()`；离线/生成式强化学习位于 `src/rl_agents/`，以 `OfflineRLAgent` 统一 `fit()/predict()/save()/load()` 等方法。若后续继续抽象更高层公共接口，也应建立在这两条已在役主线之上。
3. **环境适配 (Envs)**：Gymnasium 核心类的主循环需隔离逻辑（例如单独成方法 `_calculate_nav`, `_apply_corporate_actions`），保证单测覆盖率。

### 7.5 PatchTST / Mamba / Transformer 变种（优先级）
> **【当前活跃性澄清】**：本节保留模型族级的详细设计提示，目的是作为架构层备忘与后续扩展字典；但这**不等于**这些模型都在当前正式 roster 或维护主线上。当前在役/高频出现的主线家族，仍以 `TCN / Mamba / PatchTST`、`None / Attn / DeepSets`、`diffusion_q1(alias diffusion_ql) / idql / sac / ppo` 为准；`dtql` 已实现但不在当前正式默认 roster 中。
- `PatchTST-Supervised`：监督学习直接训练，先做主线对照
- `PatchTST-Self-Supervised`：先预训练再微调，适合小样本或跨市场迁移（当前更适合作为研究支线，而非正式 promotion 默认主线）
- `Mamba`：通用 SSM 基线
- `TSMamba`：时间序列导向 Mamba 变体（当前保留为模型库级扩展备忘；repo 现行正式矩阵与 promotion 链并未把它作为在役默认骨干）
- `Autoformer`：序列分解 + 自相关机制，适合趋势/季节结构（当前保留为模型库级扩展，不应误读为正式默认实验面）

### 7.6 逐模型关键提示（必须检查）
- **口径提醒**：以下关于 `InceptionTime / TFT / iTransformer / Autoformer / EDP / CQL` 的条目，当前都应按“若未来显式启用该模型时必须检查”的方法库规则理解，而不是“这些模型已经进入当前正式主实验面”的字面陈述。
- `TCN`
  - 感受野必须覆盖有效窗口（dilation + depth 共同决定）
  - 使用因果卷积，禁止未来信息泄漏
  - 残差与归一化建议开启，提升深层稳定性
- `InceptionTime`
  - 核大小要覆盖短/中/长周期，避免只学到单一频段
  - 通道数和 bottleneck 要控参，防止在小样本阶段过拟合
  - 与 TS 标准化联用，通常比原始尺度更稳
- `TFT`
  - 必须保留时间位置编码（absolute 或 relative）
  - 变量选择网络与门控层需监控稀疏性，避免全部变量被等权使用
  - 若做多资产交互，资产标识 embedding 不能缺失
- `iTransformer`
  - 变量作为 token 时，需确保资产维 embedding 一致且可扩展
  - 时间维依然要有位置/顺序信息注入
  - Universe 变化大时要配合 availability mask
- `PatchTST`
  - 关键超参是 `patch_len` 与 `stride`，需在 8/16/32 等尺度做消融
  - patch 切分后仍需时间位置编码，不能默认省略
  - 训练/推理窗口对齐要严格一致，避免 patch 边界错位
- `Mamba / TSMamba`
  - 在线交易主路径使用单向因果扫描；双向结构仅限离线实验
  - 序列长度增加时优先利用线性复杂度优势，避免无意义堆深
  - 若叠加注意力分支，注意力分支仍需位置编码与 causal mask
- `Autoformer`
  - 分解窗口（trend/seasonal）需与调仓周期匹配，避免过度平滑
  - 周期性不明显的数据段要做鲁棒性检查，防止分解假设失效
- `Diffusion-QL / IDQL`
  - 关键超参：denoising steps、Q-guidance 强度、行为正则权重
  - 先做行为策略覆盖检查，覆盖不足时避免过强策略改进
- `EDP`
  - 适合作为低延迟替代，优先用于推理速度敏感场景
  - 加速后要单独做性能回归，避免“快但退化”
- `CQL`（若使用）
  - 保守项权重需网格搜索，过强会过度保守、过弱会外推失真
  - 行为策略分布覆盖不足时，先补数据再加大保守约束

### 7.7 通用建模提示（全模型共享）
- 输入与标签对齐固定：`t` 可见信息，`t+1` 执行成交
- 注意力类结构建议配 causal mask；缺失资产需配 availability mask
- **【约束】时间位置编码 (Positional Encoding)**：凡是包含注意力机制 (Attention) 或对时间序列进行 Token 化的架构（如 PatchTST、iTransformer、TFT 等），**建议默认使用可学习的绝对位置编码 (Learnable Absolute PE，即 `nn.Parameter`)** 添加在输入 Token 上。未来若发现泛化瓶颈或极长序列外推需求，再考虑更替为旋转位置编码 (RoPE) 等相对位置编码方式。
- 训练稳定性建议：`Pre-LN`（Transformer 系）、gradient clipping、动作熵监控
- **策略边界纪律 (Scheme A)**：PolicyHead 只输出 Logits；`long-only + simplex` 的物理合法性完全包给 Env 的执行端点 (Entmax -> Hard TopK) 来兜底闭环。
- 融合模型先单模型收敛，再融合；若收益提升不显著且换手上升，优先保留简单模型

---

## 8. 物理环境映射与回测架构设置 (Simulation & Ledger)

### 8.1 回测引擎双轨制 (E1 / E2)
本架构必须支持本地向量化回测与 QuantConnect LEAN 双引擎无缝切换，以确保“算法迭代极速性”与“实盘摩擦保真度”的兼顾。
- **E1：本地张量化回测 (Local Vectorized Backtester)**
  - **核心定位**：训练期 (Train) 和超参搜索期的算力支柱。由于其极度纯净的矩阵相乘设计，支持单秒上万步的 Rollout。
  - **物理假设**：在此阶段，默认订单全额成交，不牵扯复杂的拆合股运算（由输入端提供后复权 Adj 序列规避缺口）。
- **E2：QuantConnect LEAN 撮合核心 (High-Fidelity Simulator)**
  - **核心定位**：测试期 (Test) 盲测与实盘仿真 (Paper Trading) 的重要选择。
  - **物理真值**：作为通往交易所的最终验证，它使用真实的 Raw Price（裸价），需适应滑点、碎股门槛、流动性等摩擦，以及股息红利事件 (Corporate Actions)。

### 8.2 工程模块与生命周期
- **统一算力桥接**：当前 repo 的 LEAN / 本地对账桥接面，已经不再是历史上设想的 `src/trading_rl/backtest/quantconnect/` 单一路径。当前主线应以 `src/backtest/quantconnect/`、`src/pipeline/lean_bridge.py` 以及 `src/pipeline/phase4/` 下的 sanity / friction / four-track / paper / production 模块为准，从而保证同一个模型 `w_target` 输出可以被分别丢进 E1 和 E2 进行偏差对账诊断。
- **验证区间与走势融合**：
  在绝大多数早期快速验证和代码跑通期（MVP），我们采取一段固定的静态切分（例如 `Train 2011-2021 | Val 2022-2023 | Test 2024-01-02 至今`）。
  **但在最终给资方的报告中，建议按照 `第 9.5 节` 的 Walk-Forward 扩展窗口验证，将每一段 OOS (Out-of-Sample) 拼接成连贯的测试走势。避免仅在静态测试集上进行评估。**

### 8.3 数据断层切面与日内时序防爆 (EOD vs INTRADAY)
必须基于全局变量 `execution_mode` 实行两条断崖式隔绝的数据流水线，防止未来函数泄漏：

**模式 A: `EOD` (日线收盘模式，训练模式)**
- `t_obs_cutoff`: 16:00 (Observation 允许包含完整的当天日线特征)。
- `t_trade_submit`: 16:00+ (闭盘结束后的虚空静默期统一进行 Tensor 运算决策)。
- `t_fill` / `t_mtm`: 直接使用 `t日` 16:00 Close 静态价在账本内瞬间结算。

**模式 B: `INTRADAY` (日内快照模式，路线C推荐实战形态与高保真引擎专用)**
- `t_obs_cutoff`: 15:45 (网络吞入的所有张量，必须且只能基于分钟线聚合而生，**避免引入当天的 16:00 Close 线**)。
- `t_trade_submit`: 15:55 开始发起目标下单指令序列。
- `t_fill` / `t_mtm`: **黄金 5 分钟成交序列 (The Golden 5-Minute Sequence)**。
  - **核心协议**：不再依赖单点价格或模拟，而是直接从 `data/intraday/raw/exec_sequence_v2.parquet` 检索 **15:55:00 - 15:59:00** 的逐分钟成交价。
  - **成交匹配**：执行引擎将订单映射到这 5 分钟内进行撮合。15:59 为“最后尝试窗口”，通常使用较大的价格容忍度以力保成交，但允许极端情况下出现执行失败（计入“现金拖累”）。
  - **碎股支持**：该模式完美支持 **Fractional Shares (碎股)**。按当前 `docs/LEAN_GUIDE.md` 的正式口径，更准确的理解应是 **Pseudo-MOC / Marketable Limit + Retry** 的近收盘执行主线；传统 `MOC_CLOSE` 更适合作为 LEAN 基准对照，而不是当前碎股主执行语义。
  - **真值对账**：回测中的成交价必须与该分钟序列中的真实价格挂钩，避免使用 16:00 的后验价格进行“脑补”撮合。

### 8.4 针对 S&P 100 / $4k 微型账户物理极限锁（Env 层）
由于我们的实盘启动账户 AUM 仅为约 `$4,000` 美元，面对覆盖 100 只标的 S&P 100 宇宙，交易摩擦（哪怕是 $0.99 保底或者按笔结算的 SEC/TAF 费用和小数位点差）也会在频繁调仓中带来成本。**微型账户的核心是：先活下去（少订单、少 churn、少执行失败），再谈 Alpha**。建议在 `env.step` 控制流中固定以下参数：

1. **`K_live ∈ [8, 18]` (针对 S&P 100 + $4k + 碎股窄窗口执行)**：
   * 默认建议：**`K_live = 12 ~ 15`**（容错与集中度的最佳平衡点），并允许通过验证集在 8~18 内微调。
   * **三方权衡物理学**：
     * **K 太小 (<8)**：截断过于猛烈，持仓过度集中，若单票遭遇盘后/盘前财报暴雷，账户回撤不可挽回。
     * **K 太大 (>18)**：Alpha 信号被过度稀释；直接导致每日订单数与可能挂单失败的点位激增；同时，被平摊的极小金额权重会轻易被下面的惰性装甲和面值门槛卡死，导致虚假买入信号，目标永远无法完全落地。
   * **定真 K 协议 (Phase 4 专属行动)**：出于对实盘碎股与拒单环境的极度敬畏，`K_live` 的实物定真应以后置到 **Phase 4 LEAN 验证链** 的结果为准，而不是仅靠本地环境拍板。在进入 blind-window 验证前，可先切出一段 Val 验证集，探索 `K ∈ {8, 10, 12, 15, 18}` 的综合摩擦代价。选拔标准不是看绝对收益，而是**优先选择达成合理风险分散下，订单更少、滑点失败率更低的最小 K**。（注意：前置的本地 Phase 2/3 训练期**统锁为 K_train = 15**，禁止网络提前适应由于 K 过小而带来的局部过拟合）。

2. **名单滞回缓冲条款 (持仓粘性 Hysteresis)**：
   为进一步削减底层 Churn 换手并防范撮合问题，建议开启名单滞回防抖：
   * **入池 (Entry)**：需打入前 Top-K 才允许建立新头寸。
   * **出池 (Exit)**：只有当其预测排位跌出 **Top-(K + buffer)** 可考虑清仓卖出。
   * **推荐参数**：`buffer = 3 ~ 5`。
   * **目的**：减少因分数微小差异导致的频繁换仓。

3. **`min_weight = 0.01` (1%)**：限制微小配额。单票占比若沦落至 1%（对应本金的极微小切面 $40）则可考虑清零。

4. **双阈值美元化惰性装甲 `rebalance_band`**：
   百分比阈值由于 $4k 本金的微缩效应往往显得过于娇贵敏感。建议采用百分比与绝对美元的双层门控机制：
   * **公式推演**：`rebalance_band = max(band_weight, band_notional / NAV)`
   * **初始锚定**：默认推荐 `band_weight = 1%`, **`band_notional = $50`**。
   * **物理法则**：若当日目标偏位价值绝对额 `abs(w_target_i - w_hard_i) * NAV < max(band_notional, min_trade_notional)`（即微调面值小于 50 刀或极值闸门），则**暂缓下单**，以控制交易成本。

5. **`min_trade_notional = $25 ~ $50` (推荐初始额度)**：
   物理发单的绝对终极闸门。如果订单计算得到的美元面额微小，它不仅会几何级放大点差和碎股剥削，容易触发券商按单笔收费机制的主导权（如 $0.01 per order）。通过设置此下限阈值，限制碎步换仓的订单数量和 Turnover。

6. **T+1 交割与现金账户合规 (GFV 防御)**：
   * 美股已进入 **T+1** 结算周期（2024-05-28 起）。真实风险在于：若微型账户为 Cash Account (现金账户)，**使用未结算资金买入后又在结算前卖出，可能触发 GFV (Good Faith Violation) 现金违规**，可能导致小账户被拔除交易权限。
   * **Env/Ledger 轻量级防线要求**：
     1. 记录每笔买入动作的流水 `settlement_date = trade_date + 1`。
     2. 在 `settlement_date` 之前，建议限制对该批刚买入股票又发起卖出的操作，以避免 GFV 违规。
     3. 建议实施 per-symbol 的净额合并 (netting) 层审查，避免模型对同一标的产生同日内多起买卖往反的幻象。
   * *注：当前日频策略以“每日一次收盘调仓、隔夜持有”为主阵脚，此轻量拦截锁已足够覆盖主线合规风险；若未来演化出同日内多次调仓下单体系，需将账本升级为 settled_cash / unsettled_cash 日内并联双池模式。*

7. **资金流优先级 (Priority Sequencing) 物理时序保证**：
   - **核心约束**：由于 $4k 本金极低且涉及碎股，建议通过 **“先腾地方（卖）、后按需入座（买）”** 的指令序列。
   - **逻辑**：在 `rebalance` 逻辑中，建议优先执行 **权重大幅下降（Reduce/Liquidate）** 的卖单，以归还流动性现金。随后再根据释放出的现金池执行 **权重上升（Increase/Open）** 的买单行为。
   - **目的**：通过腾挪出的现金最大化释放购买力，防止因单向买单先行导致的“现金不足/保证金拒绝”虚假执行失败。建议在 LEAN Algorithm 中处理该逻辑。

### 8.5 温度双旋钮与执行诊断标尺
在 Scheme A 中，Policy 吐出的原始偏好必须经过双层软硬放缩（Scale）来控制它的激进程度。**【注意：建议避免全局锁死】**：这两个参数严密依赖于具体的 Backbone 神经元激活分布（如 TCN 与 Mamba 的原生 logits 方差极大不同），建议作为模型解耦参数，随不同模型独立调整，以防止模式崩溃：
- **`logit_scale` (特征头锐化温度)**：控制个股之间的相互挤压烈度。`logits_stock = a_t_stock * logit_scale`。在 Phase 2.4 需要给它开放 `[1.0, 5.0, 15.0]` 的粗筛伴随模型同行。
- **`cash_scale` (现金保留温度)**：衡量大盘深渊时刻全面转投现金的怂缩敏锐度。`w_cash = torch.sigmoid(a_t_cash * cash_scale)`。允许与 logit_scale 联合配置粗筛。

与此同时，建议在 Logger 端输出评测指标。建议区分 Soft (模型意图) 与 Hard (执行结果) 的指标：
- **TopK 保留质量 (mass_topK)**：`sum(topK(w_soft_stock, K_live))`。越大越好，评估原始网络保留度。
- **软分布意图分散度 (N_eff_soft)**：`1 / sum(w_soft_stock^2)`。单独基于 `w_soft`（或硬截断之前的未执行目标分布）计算。只具备一种诊断意义：衡量系统在截断之前主观构思的“向宽分散投资的潜能意愿”。
- **硬落地物理集中度 (HHI_hard)**：`sum(w_hard^2)`。只基于碾压进市场底层后历经被拒单、满额度门槛过滤等物理事实强行沉淀出来的持仓占比计算（含现金流积压）。仅具备一种诊断意义：衡量“系统真实落地满城物理防线后，实际上所暴露的最凶险的现金拖累版块聚拢度”。
  *(注：如果日志内同时配置了抛出 N_eff 与 HHI 监控面板，建议在描述上明确区分两个切面的 Soft/Hard 倒数关联，避免分析混淆。)*
- **【核心日志建议】同时抛出对比**：**推荐同时记录 `N_eff_soft` 与 `HHI_hard`**，用于直观区分“模型想分散”与“落地后真实集中/现金拖累”。
- **截断偏差 (Truncation_gap)**：`||w_target - w_soft||_1`。反映截断带来的偏差。
- **执行滑移 (Execution_slip)**：`||w_hard - w_target||_1`。反映交易摩擦造成的偏差 (Sim-to-Real gap)。
- **边界抖动 (Jaccard)**：每日 TopK 集合的迁移距离。建议予以控制以降低换手。

### 8.6 实证交易成本体系 (Moomoo US / 碎股)
基于我们的微缩账户所挂靠的美国规则，默认搭载 Moomoo 的摩擦齿轮建模法则：
- `commission`: $0 (美股)
- `SEC fee` (仅对卖出征收): 依法规为 `0.0000278 * 面值`, min $0.01；（**自 2025-05-14 起为 0**，建议在配置档中保留开关机制以备调整）。
- `TAF` (仅对卖出征收): `$0.000195/股`, min $0.01, 最高收 $9.79。**注意，即使由于 K 较大产生微小卖单订单，min $0.01 费用和滑点在频繁换仓中也会累积显著成本。这也是设置 rebalance_band / min_trade_notional 控制小额订单数的原因。**
- `Slippage`: 
  - **阶段 A**：采用常量 BPS 滑点进行估算（如设定 `c_tc = 0.0005`，即万分之五的手续费加滑点成本）。公式为：`slippage_t = c_tc * turnover_dollar`。**【建模注意】** 纯 bps-only 成比例缩放模型对于小微订单容易高估容忍度，低估实际成本，因此在文档和架构意识层面，建议包含 “per-order floor (单笔保底滑点成本)” 的前瞻性扣罚思想余粮。
  - **阶段 B**：实盘模拟前再接入真实量能约束，尤其要重点考虑碎股所遭遇的买卖 spread 劣势会导致滑点模型存在显著增加。
- 本地引擎 vs LEAN：年化收益差异、换手、回撤偏差需出对账报告
- 偏差阈值建议：关键指标绝对误差不超过 10%（超阈值需定位原因）
- Test 阶段以 LEAN 结果作为最终报告口径，不推荐仅依赖本地回测

---

## 9. 调参与实验协议

### 9.1 原则与定榜机制 (RL Checkpointing)
- 分层调参：先环境，再模型，再算法。
- **训练环境松弛化选配 (T1/T2)**：为了使 PPO/SAC 等标准 RL 在早期更易学习目标表征地貌，不被极度苛刻的硬截断门槛连杀，训练阶段允许开放松弛口径。
- **不可持续性**：随着规模做大或者账户较小（微型账户），Soft 分布造成的全局碎片化持仓会因为交易佣金（Tick 级门槛）、Bid-Ask 摩擦以及券商 API 调用频次限制而受影响。
- **【调整】避免引入 Curriculum 退火协议**：早先考虑过让 $K_{train}$ 极大，随后向 $K_{live}$ 退火。但这会引入极高的环境状态非平稳性（Non-stationarity），导致 RL 的 Value 网络在训练中途崩溃。**建议：不使用 $K_{train}$ 动态退火。训练期要么全程使用 T1 (Entmax-Only)，要么全程使用 T2 (固定的 $K_{train}=15$)**。
- **soft→target→hard 漂移控制协议**：无论训练期如何松弛（T1/T2），在评估与 Test 环境中均建议采用 Hard-only（即基于 `K_live` 截断后的 `w_target`/`w_hard` 口径）作为最终排名依据，确保训练与测试闭环一致，减轻 Sim-to-Real 漂移。
- 禁止在 test 上调参，每组至少跑 3~5 个固定随机种子。
- **Checkpointing 原则**：不建议仅依据 RL Loss 触发模型保存。
  - 建议设定一个 `eval_freq` 监控点，定期执行 **确定性回测 (Deterministic Rollout = True)** 遍历验证集全貌。
  - **硬执行门控 (Eval Hard-Only)**：无论你在训练期 (Train) 何等松弛（T1/T2），整个验证归因流程用于评估的 `val_sharpe` 动作，**建议先经过评估级的硬截断 `Hard TopK(K_live)` 形成精准的执行目标 `w_target`，再经过叠加了 `band / min_weight / min_notional` 物理门阀过滤的账本中撮合。最终真正用于计算净值并打分的，建议使用真实物理口径 `w_hard`！** 所有蕴含试探成分且未过账本摩擦检验的软分布或理想目标，不推荐作为早停依据。
  - 仅当此纯净条件跑通录得的 **投资组合夏普比率 (Val-Sharpe) 或全区间 累计净值** 出现新高值，系统可考虑替换记录点并写入当前 run root 的 best checkpoint（例如 finalist trial 下的 `best_trial_deploy/checkpoints/*.pt`，以及后续 promotion 到 `best_models/*.pth` 的产物）。

### 9.2 优先调参项与锁定期 (Env First!)
环境层面的调校，本质上是重塑 RL 所处的物理生存空间。**建议按顺序调优以便于归因。**

**【调整】：执行参数与模型参数解绑**
在正式让 18 组骨干网络模型铺开盲跑（Phase 2.4）之前，建议分离物理约束与神经映射的调优：

1. **物理执行参数锁定 (`K_live` 与 `rebalance_band`)**：
   * 这些是纯粹的阻力摩擦开关。训练与初筛期间（Phase 2/3），**不建议在初筛选期间进行网格搜索，可固定为安全容错值**（如 `K_live = 15`, `band_notional = $50`），并确保所有架构在同一个相对宽容的物理规则下赛跑。
   * **延迟定真**：它们真正的精细化探测（即 8.4 节要求的失败率与 Churn 权衡），**建议后置到 Phase 4 的 LEAN 实盘模拟阶段进行**，因为本地的 `env.step` 较难完美重现实盘级的资金滑点与截断。

2. **架构依赖项解绑 (`logit_scale` 与 `cash_scale`)**：
   * **【调整】：避免在所有架构中过早固定 Scale**：这两个尺度直接决定了资金分布的温度/极端化程度，且严密依赖于**前方具体网络骨干吐出 Logits 的原生方差**（例如 TCN 和 Mamba 吐出的数值量级天差地别）。
   * 如果用模型 A 锁死 Scale 后再套给模型 B，可能引发输出坍塌。
   * **决策调整**：这两个参数**从 Env 物理层通用锁定名单中移除**。它们降级为“模型解耦参数”，建议参考上方 Phase 2.4 的指令，跟随具体的各路神经网络在初跑中进行粗筛，并在 Phase 3 中随 Optuna 分别独立进化。也就是确保“每一匹骨干赛马都拥有最适配自身温度的发令枪”。

### 9.3 Backbone 架构与内源超参搜索
- 环境锚定后，各大 Backbone 开始入场。调优分为：
- 第一阶段：随机/网格小范围搜索网络超参（`L`, hidden dim, learning rate）。
- 第二阶段：Optuna/贝叶斯优化聚焦优区间。
- 每个 trial 固定落盘：配置、种子、指标、净值图、换手、成本、回撤。

### 9.4 实验筛选与迭代协议

#### A. 淘汰与评分机制（针对 18 组首轮矩阵）
1. **参考过滤门槛**：
   - `MaxDD > 预设绝对阈值 (如 20%)` -> 淘汰
   - 跨种子极大极差 `CV(Sharpe) > 0.5` -> 淘汰
   - `Turnover > 容量上限` -> 淘汰
2. **极简排名积分法 (Rank Scoring)**：
   - 按 `Sharpe`, `Calmar`, `稳定性 (1-CV)` 进行绝对排名。
   - 综合得分 = `Rank(Sharpe)*0.6 + Rank(Calmar)*0.3 + Rank(Stability)*0.1` (越小越好)。
   - **优化逻辑**：大幅提升 `Sharpe` 的权重（0.6）以追求单单位风险下的绝对超额动能；保留 0.3 的 `Calmar` 防止出现“高 Sharpe 但回撤一波崩”的情况。
3. **模型定型与入库 (Model Registry)**：
  - 每次无人值守训练，原始权重都会自然散落在各自的 `runs/<run_id>/checkpoints/` 中。
  - **【当前实现口径修正】**：当前 repo 已不再维护一个游离于主 promotion 链之外的顶层 `models/` 注册中心。首轮矩阵的定型结果应首先沉淀到 `baseline_models/`（并配套 `.spec.json` / `baseline_report.json`），随后经 `artifacts/promoted/phase2_baselines/current/` 进入 canonical pointer 链；Phase 3 优胜结构则进入 `best_models/` 与 `artifacts/promoted/phase3_winners/current/`。这样后续 LEAN / Phase 4 / 审计流程都能沿同一条 pointer/manifest 合同取数，而不是再额外维护一份手工 `models/README.md`。

#### B. 扩展流程
1. **首轮基线**：执行 18 组矩阵（统一默认基准参数，跑 3 个固定种子）。
2. **提取 Top-N**：结合 Val 表现，从首轮矩阵中提取各架构分类下的 Top 结构组合。
3. **自驱迭代与高阶 RL**：对提拔出的基础模型进行前端拓扑定标，并尝试接入更高阶的强化学习基座（如 Diffusion-QL、PPO）。
4. **四轨联调 (Optuna)**：选出 4 个终极模型（如 2 个 Diffusion 类与 2 个基础类），全员同时进入 Optuna 开启全栈联合超参搜索。
5. **部署与盲测**：挂载定格后的架构进入 LEAN 摸索出物理系数后，四轨模型统一在 LEAN 的独立固化 Test 测试域进行全周期回测。

### 9.5 交叉验证与防泄漏协议 (Walk-Forward / Expanding Window)

金融序列存在概念漂移 (Concept Drift)，为了充分评估模型在缩表、疫情等不同 Regime 下的适应力并提取稳健的超参数，建议在调参阶段引入时序滚动验证 (Expanding Window Validation)。同时，为了杜绝在最终测试期进行参数过拟合，**实盘交付级的 Test 测试期必须设定为一段且唯一一段固定的死前盲区，并在全物理环境的 LEAN 中执行**。

#### A. 核心骨架：扩展窗口验证模板 (Expanding Window Validation)
我们设定 **Train 与 Val 必须在 `2011-01-01` 至 `2023-12-31` 期间进行时序滚动验证 (Walk-Forward)**，从而彻底断绝与最终测试集的任何数据泄漏。实盘验收的最终 Test 被固化剥离：
- **Fold 1 (前哨期)**: Train (2011年初-2016年末) -> Val (2017年初-2018年末)
- **Fold 2 (缩表期)**: Train (2011年初-2018年末) -> Val (2019年初-2020年末)
- **Fold 3 (疫情期)**: Train (2011年初-2020年末) -> Val (2021年初-2022年末)
- **Fold 4 (加息期)**: Train (2011年初-2022年末) -> Val (2023年初-2023年末)

**全局固化测试 (Fixed LEAN Test)**：
- **单独的最高级测试**：请求窗可写作 `2024-01-01` 至 `2026-02-20`，但按当前实际交易日解析与 Phase 4 产物口径，**实际生效的 blind window** 应理解为 **`2024-01-02` 至 `2026-02-20`**；该窗口专供选拔出的 4 强模型进入 QuantConnect LEAN 引擎进行带碎股、真实滑点的高保真对账盲测。

*(注意：每次 Fold 跃迁时，虽然验证 Val 窗口顺延滚动，但所有从起点起算的训练集样本仍必须一脉相传使用**单向扩展堆叠 (Expanding) 流水**而非双向滑走截断！以此保住历年特大型回撤暴跌的结构性深层记忆！)*

对于每一次完整的阶段性推进或发版，建议执行 **$\ge$ 3 个并行随机种子组**测算极限表现。结果建议对比：**整体收益走势 / 年化最深回撤 / 资产换手效率 / 成本吞噬占比 / 持仓高度集中度**。建议在提高滑点设定后进行压力测试以验证鲁棒性。

#### B. 应对 Sim-to-Real 漂移的核心对策 (Train/Val/Test 闭环一致性)
由于我们在 Test 阶段引入了 Raw Price 和复杂的拒单摩擦池，而 Train 阶段为了速度常常使用后复权（Adj）与简化的撮合假设，这是策略漂移的重要防线。建议：
1. **统一权重流转拓扑**：建议在训练与验证期间保持一致的权重流转，即使使用简化账本，也不推荐直接将 `w_target` 作为下期状态。
2. **注意环境假设差异**：在纯理论训练期，我们可以容忍 `w_target ≈ w_hard` 作为极大降低运算开销的替代方案；但需意识到进入 Test 阶段时可能存在的执行差异。
3. **【可选增强】摩擦噪声注入**：为了让网络本身长出抵抗执行失败的抗体，可以在 Train 阶段的 `step()` 执行器中，引入模拟执行失败/滑点的噪声（例如以 5% 的概率把某只股票的 Target Weight 强行只成交一半），以此训练 Actor 适应 `w_hard` 与预期严重脱轨的逆风盘面（先不考虑）。

#### C. 分阶段实景运用
- **阶段一：海选过滤期 (Validation 选秀)**
  - 用各大 Fold (2011-2023) 的本地 `Val` 区间打分，评估核心架构在全历史长短周期、缩表/疫情等极端 Regime 下的一致性。
  - 用此结果提拔出具有明显代差优势的 Top-2 扩散类 与 Top-2 基础类架构大基座。
- **阶段二：四轨并行与终极调参 (Expanding Val Optuna)**
  - 将大规模的 Optuna 全栈级联调试验同时倾注于最终入选的 4 个终极模型。
  - Optuna 调参的目标函数 (Objective) 建议设为最大化模型在**所有 `2011-01-01 ~ 2023-12-31` Fold 的本地 `Val` 扩展盲区打分均值**（或综合稳定性）。
- **阶段三：最终高保真验证 (Fixed LEAN Test)**
  - 废弃分段拼接的理论向 Test！取出 Optuna 调优定格后的 4 个最终架构，装配全局物理摩擦系数（`K_live`、滑点、手续费）后，**集体送入 LEAN 终局测试场**。
  - 在 **固定的 `2024-01-02 ~ 2026-02-20`** OOS 期间跑完全周期的高保真回测。此区间包含 RAW 原生价格、精确的日内撮合及全量损耗。
  - **LEAN 产出的 4 条真实净值战报即最终比拼与交付口径，严禁根据此曲线再在本地实施参数回拨调优！**

### 9.6 实盘换股与增量微调法则 (Retraining Protocol for Universe Drift)
对于 S&P 100 等成分股动态调整的指数，在实盘运行中会面临 **宇宙漂移 (Universe Drift)**。不推荐因为成分股的进入而重置 `N_max` 或者进行全量重训。
- **日常免疫**：依赖 `Universe Slot System` 的 `availability_mask`。对于被踢出指数的股票，其掩码置为 `0`，模型最终输出权重必受 `-1e9` 压制而归零（释放资金回流现金），模型也无需感知或重训。
- **新股分配与微调 (Rolling Fine-Tune)**：建议参考 **6.3 Universe Drift SOP**。分配新空槽激活后，如非必须，不必立刻重训。
  - **可选的局部解冻**：若选择微调，**建议冻结底层的 Backbone**（时序特征抽取器，如 Mamba/TCN），仅解冻最后的 **Policy Head (动作打分头) 和 Critic 网络**。使用最近 1-3 年的最新窗口数据，以极小学习率微调 (Fine-tune) 数个 Epoch 即可。这能让决策层快速自适应新加入 slot 的个体特征偏差，同时保全长周期的量价时序直觉。

---

# Part IV: 工业级架构与工程实践 (Production Engineering)

## 10. 工程目录与配置规范 (Production Engineering)

> 此目录树是当前 repo 的工程骨架。命名已对齐生产级 Python 项目标准。
> **分布式文档协议 (Decentralized Documentation Protocol)**：为了保持本架构文档的宏观纯洁性，《ARCHITECTURE.md》仅作为战略宪法（定义数学口径、环境边界、模型矩阵）。具体实现规范通常下放至各模块的指南文件。建议编写前查阅。

```text
project_root/
  ARCHITECTURE.md        # 战略宪法、数学口径、工程架构约束
  README.md              # 新工程师入口
  PIPELINE.md            # 当前 Phase 2/3/4 运行手册
  ARTIFACTS.md           # 当前 canonical metadata / legacy payload 说明
  docs/                  # 设计文档、运行手册、审计归档
    LEAN_GUIDE.md
    LIVE_STATE_GIT_POLICY.md
    archive/status/
  conf/                  # 当前主配置入口仍集中在 conf/train/
    data/                # 活跃：数据路径 / 价格口径 / 数据版本配置
    env/                 # 活跃：环境与执行时序配置
    model/               # 活跃：模型族与对齐注册配置
    train/               # 真实运行使用的 phase2 / phase3 / phase4 config
    exec/                # 兼容层与执行桥接配置
  data/                  # 已预处理的 S&P 100 / benchmark / LEAN 数据资产
  baseline_models/       # Phase 2 promoted baselines 的兼容 payload 根
  best_models/           # Phase 3 promoted winners 的兼容 payload 根
  artifacts/
    promoted/            # 当前 canonical promoted metadata / pointer 层
      CURRENT_PROMOTED.json
      CURRENT_POINTERS.json
      phase2_baselines/current/
      phase3_winners/current/
      phase4_locked/current/
      phase4_paper/current/
      phase4_production/current/
  runtime/
    state/phase3/        # 当前 canonical Phase 3 live state
    logs/active/         # 当前小型运行日志、pid、logpath 等活动日志根
    logs/maintenance/    # 小型维护日志与清理审计输出
  analysis/              # 当前 analysis 输出根（如 phase4/sensitivity）
  experiments/
    phase2/              # Phase-level current index + lightweight lineage
    phase3/
    phase4/
  runs/                  # 大型 legacy payload / 报告 bundle / 历史运行结果
    matrix/
    final_optuna/
    friction_calibration/
    reports/
    paper_trading/
    sensitivity/
    analysis/
  archive/
    legacy_runs/
      runs/
        auto_iteration/  # 当前保留的 structural handoff 历史根
  src/
    train.py             # 当前唯一公开 Python 入口
    train_impl.py        # 仍在役的历史兼容层 / 大型实现面
    backtest/            # LEAN sanity / quantconnect 对账桥
    runners/             # 稳定 runner 名称到具体 pipeline 的适配层
    pipeline/
      common/            # 跨阶段共享流程与协议
      phase2/            # matrix / baseline promotion
      phase3/            # auto_iteration / final_optuna + canonical helpers
      phase4/            # LEAN sanity / friction / locked final / paper / production
    envs/
    models/
    policies/            # 在线 policy wrapper / SB3 适配层
    rl_agents/
    runtime/             # preflight / audit / live-state policy 等运行时模块
  scripts/
    pipeline/            # 当前推荐的 pipeline 类脚本落点
    maintenance/         # 审计、状态刷新、监控类脚本
    experiments/         # 一次性分析 / 对照实验脚本
    legacy/              # 兼容性恢复脚本
  tools/
    run_agent_loop.sh
  tests/
```

### 10.1 Config 设置规范（必须）
- 配置系统：统一使用 `Hydra/OmegaConf`（或等价分层配置系统）。
- 配置分层：`base -> data/env/model/train/exec -> experiment override`。
- 配置拆分原则：
  - `conf/data/`：数据集路径、交易日历、Universe 映射、标准化属性、价格口径。
    - 价格口径必选：`price_mode_train`（阶段 A/B 均 `adjusted`）。
  - `conf/env/`：动作约束、reward 系数、调仓频率。
    - 成本口径必选：`cost_profile`（如 `moomoo_us_resident`）、`taf_mode`。
  - `conf/model/`：架构组件 (Backbone, Fusion, Head) 及位置编码。
  - `conf/train/`：**【RL 验证配置】。建议设定验证与早停依据：**
    - `eval_freq`: 间隔步数执行验证集回放。
    - `checkpoint_metric = "val_sharpe"` (建议避免用 Loss 触发 EarlyStop)。
  - `conf/exec/`：包含 `execution_mode` 及定级实盘参数。**当前理解建议**：
    - Env / 本地 canonical 语义以 `EOD` / `INTRADAY` 为主；
    - `EOD_MOC` / `INTRADAY_1545_MOC` / `PSEUDO_MOC_FRACTIONAL` 仍属于当前代码兼容接受的历史别名；
    - 若进入 LEAN / Phase 4 语义，则还需显式区分 `MOC_CLOSE` 与 `PSEUDO_MOC_LIMIT_FRACTIONAL`。
- **交易成本版本控制（必须配置化）**：
  - `TAF` rate/max 费率等监管要求以 `FINRA` 为准；但 `min_fee` (最低佣金) 与取整逻辑必须以 `broker` (如 Moomoo/IBKR) 对应的规则为准。两者均由 `fee_schedule_file` 配置管控，避免在代码中硬编码交易费率（如 `0` 平台费往往是短期活动）。
  - 每次运行必须包含 `fee_schedule_id` (例: `Moomoo_US_2025_08`) 并在此 `run_manifest` 中固化。
- 每次运行必须固化以下字段到 `run_manifest`：
  - `run_id, seed, git_hash, data_version, config_hash, model_signature, fee_schedule_id`
  - `train/val/test split placeholder`, `cost/slippage setting`, `benchmark`, `fee_schedule_version`
  - `price_regime, price_mode_train, price_mode_bt, price_mode_exec, lean_data_normalization_mode`
- 配置校验：
  - 建议拒绝未声明字段
  - 配置冲突（如 `k_target > N`）需在启动时检查
  - 阶段A 参考配置：`price_mode_train=adjusted` 且 `price_mode_bt=adjusted`
  - 阶段B 参考配置：`price_mode_train=adjusted` 且 `price_mode_bt=raw` 且 `price_mode_exec=raw`
  - 关键字段缺失（如 `transaction_cost_bps`）推荐终止启动

### 10.2 当前代码架构与职责边界（2026-03-23）
- **公开入口已收敛**：`src/train.py` 只负责解析配置、解析 `runner` 名称、调度到 `src/runners/*.py`；外部调用不应再绕过它去直接拼接旧入口。
- **`src/runners/` 是稳定适配层**：这里保持 `runner` 名称稳定，避免 `conf/train/*.yaml` 直接依赖深层实现路径；当前 Phase 2/3/4 真正运行的入口均已挂到该层。
- **`src/train_impl.py` 仍是兼容层，不再是唯一主干**：历史单体实现仍保留大量 helper、旧 runner 和兼容导出；新逻辑优先落到 `src/pipeline/phase*/`，只在需要兼容旧调用面时回流到 `train_impl`。
- **在线 / 离线策略层已明确分家**：
  - `src/policies/` 负责在线策略包装与 `load_policy(...)` 入口，当前承接 `sac / ppo` 等在线算法的推理接口。
  - `src/rl_agents/` 负责离线 / 生成式强化学习实现，当前承接 `diffusion_ql / idql / dtql` 等 agent 类及其状态保存协议。
- **Phase 3 已经进入“编排器 + helper/payload/types”结构**：
  - `src/pipeline/phase3/auto_iteration.py` 与 `src/pipeline/phase3/final_optuna.py` 负责主流程编排。
  - `src/pipeline/phase3/types.py`、`trial_state_helpers.py`、`final_optuna_state_helpers.py`、`final_optuna_payload_helpers.py`、`final_optuna_failure_helpers.py` 承担稳定协议与重复逻辑。
  - `promotion_helpers.py`、`runtime_payloads.py`、`report_payloads.py` 等模块负责 promotion / runtime / report 侧边界。
- **Phase 4 已经进入“多 runner + 多 payload/helper 模块”结构**：
  - 真实运行主线是 `lean_sanity_real.py`、`friction_calibration_real.py`、`four_track_final_real.py`、`paper_trading.py`、`production_report_real.py`。
  - `paper_trading.py` 现在同时承接 paper-specific 的 profile 解析、price/execution 校验与 report payload 组装，避免把同一条 paper 流程再拆成多份碎文件。
  - `facade.py` 保留共享桥接逻辑，但不应继续无限膨胀成新的单体。
  - `paths.py`、`reporting.py`、`tracking_payloads.py`、`production_payloads.py`、`four_track_payloads.py` 等模块承担路径解析、图表/报表、tracking 和产物封装。
- **控制面与 payload 面必须分层理解**：
  - canonical 控制面是 `artifacts/promoted/`、`runtime/state/phase3/`、`experiments/phase*/CURRENT.json`
  - legacy 但仍权威的大 payload 根是 `baseline_models/`、`best_models/`、`runs/...`
- **兼容层要集中，而不是散落**：历史 `src.pipeline.phase23_*` / `src.pipeline.phase4_*` 平铺导入面应由 `src/pipeline/__init__.py` 统一承接；不要继续新增一堆单文件 wrapper 去制造目录噪音。
- **顶层 `scripts/` 已按用途分组**：`scripts/pipeline/`、`scripts/maintenance/`、`scripts/experiments/` 是当前维护中的实现落点；`scripts/legacy/` 保留历史/manual wrapper。旧的顶层同名兼容脚本已基本退休，新调用不应再依赖它们。
- **同名目录必须按“职责”而不是按字面理解**：
  - `experiments/` 是 repo-tracked 的 phase index / run metadata 根，不是实验脚本目录。
  - `scripts/experiments/` 才是一性一议的实验与分析驱动脚本。
  - `src/pipeline/` 是可复用的 Python pipeline 库代码；`scripts/pipeline/` 是操作入口与调度壳。
  - `runs/` 是大型结果 payload 根，不是源代码也不是当前 canonical metadata 根。
- **不要把 `src/runtime/` 当成当前真实输出根**：这里承载的是 preflight / audit / live-state policy 等 Python 模块；当前活跃的 runtime / analysis 语义目录分别在仓库顶层 `runtime/` 与 `analysis/`，而不是 `src/` 下的输出目录。
- **目录活性要区分“活跃 / 历史兼容 / 半迁移”**：
  - `analysis/phase4/` 是新分析输出的目标根，但历史分析仍保留在 `runs/analysis/` 与 `runs/sensitivity/`。
  - `runtime/logs/active/` 与 `runtime/logs/maintenance/` 是当前推荐的小型日志根。
  - `runs/logs/`、`runs/launcher_logs/` 与根目录 `logs/` 仍然存在，但它们属于历史/兼容日志区，不是当前 canonical runtime log 根。

### 10.3 OOP 模块化与代码规范
- 目标：**保障组件稳定性与维度对齐，模型可插拔、融合可组合、训练/回测可复用**
- 核心接口要求（沿三位一体 late-fusion 的接口思想组织；**当前主线实现更接近简化 late concat**）：
  - `BaseTemporalEncoder(nn.Module)`：`def forward(self, x: Tensor[B, N_max, L, F]) -> Tensor[B, N_max, D_stock]`
    - **职能**：提取个股原生时序动量（Identity）。
  - `BaseCrossAssetMixer(nn.Module)`：`def forward(self, h_in: Tensor[B, N_max, D_stock], mask: Tensor[B, N_max]) -> Tensor[B, N_max, D_mixed]`
    - **职能**：截面横向比较（Relation）。需严格对有效 token 执行 `mask_fill`。
  - `BasePolicyHead(nn.Module)`：`def forward(self, h_final: Tensor[B, N_max, D_all], w_prev: Tensor[B, N_max+1]) -> Tensor[B, N_max+1]`
    - **维度说明（架构设想）**：`h_final` 是 `[LN(h_stock_orig), LN(b_prime), LN(h_macro_exp)]` 的拼接，总特征维度 $D_{all} = D_{stock} + D_{stock\_projected} + D_{macro}$。
    - **当前实现补充**：现代码中的主线 diffusion / SAC 特征提取器并未显式构造 `h_macro = MLP(x_macro)` 或 `h_macro_exp`。当前做法是先得到股票侧 `pooled` 表示，再直接 `concat([pooled, macro, w_prev, delta_exec])` 作为下游策略 / critic 输入。
    - **物理状态挂接**：`w_prev` **必须强制来自于 `w_hard`**（由 Ledger 组件在前一期 `env.step` 时生成的真实账本权重）。
  - **【维度处理：Cash Logit】**：Backbone 输出通常覆盖股票通道（N_max 维）。PolicyHead 需额外输出充当 cash logit 的维度，并与股票 logits 拼接成最终张量 `logits ∈ R^{B×(N_max+1)}`：
    - **状态依赖考虑**：现金分配权重建议通过输入特征（如 Macro Context）动态计算。尽量避免使用纯静态参数。
    - **输出形式示例**：PolicyHead 可输出维度为 N_max + 1，或通过额外的子网络提供 cash_logit。若使用静态偏置，建议作为全局偏置挂接。
    
    **处理边界（方案A）**：建议 PolicyHead 仅输出 N_max+1 维特征。后续的约束与映射过程，包括 Entmax / TopK 等，最好统一置于 Env-side 的 Execution Mapping 以统一口径。现金维可以结合 sigmoid 函数输出到 [0,1] 区间，而排序截断等逻辑应用于股票池维度。
  - `StockEnv(gym.Env)`：
    - `step(action_t: np.ndarray) -> tuple[dict, float, bool, bool, dict]`
    - **数据对齐提示**：计算 return_{t} 时的远期价格禁止参与本期的观测特征构造。
  - `Policy`（当前在线接口）：`src/policies/base.py` 中统一 `predict`
  - `OfflineRLAgent`（当前离线/生成式接口）：`src/rl_agents/base.py` 中统一 `fit/predict/state_dict/load_state_dict/save/load`
  - `Phase 4 编排执行面`：当前 repo 中更接近“回测/验证中枢”的职责，实际由 `src/pipeline/phase4/policy_loading.py`、`trial_runners.py`、`facade.py`、`reporting.py` 等组合承担，而不是单独假设一个巨型 `BacktestEngine` 类
- 组合方式：
  - 通过配置装配对象（依赖注入），而非在代码中硬编码 if-else 链
  - 新模型接入只需实现接口并注册，不改主训练循环
- 代码结构要求：
  - 每个类职责单一，避免“巨型万能类”
  - 避免过度碎片化的小函数；优先“少量清晰的方法”而不是大量一次性 helper
  - 函数长度可控但不机械拆分，拆分标准是语义边界而不是行数
  - 公共逻辑放入稳定模块（如 `utils/io`, `utils/seed`），禁止重复拷贝
- 可读性与专业性要求：
  - 明确类型标注（`typing`），公开方法写 docstring
  - 命名遵循统一风格（模块名短、类名语义明确、避免缩写滥用）
  - 建议关键路径保持可追踪日志（数据版本、模型签名、训练状态、回测配置）

### 10.4 当前活跃产物链与状态层（2026-03-23）
- **Phase 2 当前链路**：`runs/matrix/20260305-084346/` -> `baseline_models/baseline_report.json` -> `artifacts/promoted/phase2_baselines/current/pointer_manifest.json` -> `runtime/state/phase3/baseline_report_active.pointer.json`。
- **Phase 3 当前链路**：`archive/legacy_runs/runs/auto_iteration/20260308-120421/`（当前保留的 structural handoff） -> `runs/final_optuna/20260311-040209/` -> `best_models/best_models_report.json` -> `artifacts/promoted/phase3_winners/current/pointer_manifest.json`。
- **Phase 4 当前链路**：
  - friction calibration：`runs/friction_calibration/20260312-021636/friction_report.json`
  - locked blind-window final：`runs/reports/20260312-025222/track_report.json` + `FINAL_LOCK.json`
  - paper continuation：`runs/paper_trading/20260312-182330/phase_b_paper_trading_report.json`
  - production bundle：`runs/reports/20260312-033116/production_report.json`
  - canonical promoted metadata：`artifacts/promoted/phase4_locked/current/pointer_manifest.json`、`artifacts/promoted/phase4_paper/current/pointer_manifest.json`、`artifacts/promoted/phase4_production/current/pointer_manifest.json`
- **当前 phase index / control-plane**：
  - `experiments/phase2/CURRENT.json`
  - `experiments/phase3/CURRENT.json`
  - `experiments/phase4/CURRENT.json`
  - `runtime/state/phase3/baseline_report_active.pointer.json`
- **当前 contract 约束**：
  - promoted metadata / pointer 应优先使用 repo-relative 路径与 SHA 校验。
  - `artifacts/promoted/CURRENT_POINTERS.json` 与 `runtime/state/phase3/CURRENT_POINTERS.json` 是 pointer 汇总索引层，不是大型 payload 根。
  - 报告 bundle 仍允许保留绝对路径来源字段以兼容历史流程，但这不是长期理想状态。
  - Phase 4 的高优先级工作是保证 `best_models` -> `phase4_locked` -> `phase4_paper` -> `phase4_production` 这条链能被稳定审计，而不是继续做广泛的 Phase 3 结构洁癖式拆分。

---

## 11. 统一评估输出（建议）

输出：
- 年化收益、年化波动、Sharpe、Sortino、Calmar、Max Drawdown
- 平均换手、交易成本占比、真实持仓集中度风险敞口暴露（建议搭载 HHI_hard 与 N_eff_soft 双切面）
- 相对 `^OEX` 的超额收益、信息比率、beta、相关性（**外部 benchmark 报告口径**；不等于当前 production bundle 默认已具备）
- 分市场阶段切片（2008、2020、2022 等）

> **【当前 Phase 4 产物语义提醒】**：尽管本节从架构设计上仍保留“相对 `^OEX` 的超额收益”等标准评估口径，但当前在役 production bundle `runs/reports/20260312-033116/production_report.json` 中，`benchmark_source = "lean_ledger_strategy"`，且 `benchmark_total_return == total_return`。因此，现阶段 **不能**把 production bundle 直接当作“已完成外部 benchmark 超额收益证明”的最终材料；若要做对外结论，必须显式区分“生产汇总包”与“外部指数对照报告”。
> **【当前最具代表性的 LEAN 数字口径】**：若仅用于理解当前 repo 在 blind window 上已经跑到了什么水平，那么默认 promotion 收口轨 `track_01` 可读作 `total_return=30.8457% / CAGR=13.4735% / Sharpe=1.6873 / MaxDD=10.4359%`；若强调 tracking 达标视角，则 `track_04` 可读作 `total_return=63.0037% / CAGR=25.8243% / Sharpe=1.5312 / MaxDD=17.7061% / tracking_error=4.8240%`。这两组数字适合用来说明“当前仓库结果面已到哪里”，但不应与外部 benchmark 超额收益证明混写。

生成图表：
- 组合净值 vs `^OEX`（如当前轮次已组装外部 benchmark 对照）
- 回撤曲线
- 换手与成本时序
- 持仓集中度时序

---

## 12. 生产级工程最佳实践 (Engineering & MLOps Best Practices)

*本节专门汇总当前工程实现中最容易被忽略的防坑指南与工程建议，确保系统不仅能跑通，而且不崩、不卡、绝对可溯源。*

### 12.1 MLOps 追踪系统与版本胶囊
- **工具建议**：使用 `Weights & Biases (Wandb)` 或 `MLflow` 作为贯穿全生命周期的控制台。
- **日志记录规范**：建议不仅记录 Loss，还记录每个 epoch 的 `reward_t`、`turnover_rate`、`MaxDD` 及 `w_i` 的均值稀疏度分布（帮助观察模型持仓情况）。
- **版本胶囊**：每次训练启动时，建议记录当前 git commit hash 和超参配置，与最佳模型一并存放。

### 12.2 极限算力压榨：并行与底层加速 (Acceleration & GPU/CPU Profiling)
- **PyTorch 特性榨取**：在最终炼丹阶段（特别是 Mamba/Transformer/Diffusion 等庞大计算图），建议考虑利用 PyTorch 2.x 的 `torch.compile(mode="reduce-overhead")` 或 `CUDA Graphs` 机制极大缩减框架开销。此外，技术指标与底层张量的拼接应全量沉入 GPU 运算。
- **环境计算科学加速（当前已落地主线）**：当前 repo 的在役 Env 加速主线，**不是**依赖 `Numba` 作为正式主干，而是：
  - `src/envs/stock_env.py` 中对关键状态数组做预分配、固定 dtype、C-contiguous layout 检查与 Numpy 向量化计算；
  - `src/train_impl.py` 与 `src/pipeline/phase2/trial_tasks.py` 中使用 `ProcessPoolExecutor`、`ThreadPoolExecutor`、`spawn` 上下文与 diffusion GPU queue 做并行调度。
- **Numba 的当前定位**：`Numba` 更适合被视为**未来可选加速余量**，而不是当前 repo 已经大规模落地并依赖的正式 contract。换句话说，当前若要准确描述工程加速能力，应优先写“向量化 + 预分配 buffer + 多进程/多线程调度”，而不是把 `@numba.jit` 写成现状。
- **RL 环境提速 (Multiprocessing)**：并行环境与 trial-level 并发已经是当前真实工作流的一部分，尤其 Phase 2 matrix 与 Phase 3 diffusion scheduling 的提速收益最明显。
- **OOM 内存爆破防御**：金融特征集常被全量装入内存供环境抽取。若开启并行，建议使用共享内存或 Numpy Memmap 管理大型矩阵，避免产生过多副本导致内存耗尽。
- **PyTorch Dataloader**：若使用离线 RL（如 Diffusion-QL），建议启用 `pin_memory=True` 并调节 `num_workers`，以优化 IO 队列。

### 12.3 全局随机性控制 (Deterministic Reproducibility)
为确保 `18 组矩阵` 的实验拥有不可辩驳的公平对比性，全局种子的锁定绝不止是 `torch.manual_seed()`。
- **全系锁定**：建议锁定全局种子。
- **CUDA 封印**：在训练脚本中，建议声明 `torch.backends.cudnn.deterministic = True` 与 `torch.backends.cudnn.benchmark = False` 以对抗 GPU 底层算子调度引起的最末位小数不确定性微扰。

### 12.4 健壮的训练早停与多级模型保存 (Checkpointing)
- 强化学习的 Loss（尤其是 Critic MSE Loss 或 Actor Policy Loss）**绝对不能直接表征模型实盘好坏**。
- **最优截断标尺 (Best Model)**：必须配置自定义的模型评估回调（如 `EvalCallback`），**只在严格的确定性模式下（`deterministic=True`，关闭所有探索噪声）** 对验证集进行完整前向遍历推演。只有当 `Val_Sharpe` 或 `Cumulative_Return` 等核心指标录得新高时，才允许覆写当前 run root 下的 best checkpoint，并在后续 promotion 环节进入 `best_models/*.pth` 这类正式保留面。
- **当前路径口径澄清**：本小节中诸如 `checkpoints/periodic/`、`model_epoch_50.pth`、`model_final.pth` 的写法，应优先理解为**通用归档约定示例**，不是当前 repo promotion 链的正式路径合同。当前更贴近在役实现的落点，是 finalist trial 下的 `best_trial_deploy/checkpoints/*.pt`，以及 promotion 后沉淀到 `best_models/*.pth` 的正式保留面。
- **历史周期切片库 (Periodic Checkpoints，极高研究与复用价值)**：千万不要只存一个 Best Model！强化学习即使在 Val 验证集上阶段性得分下降，其在特定迭代末期学到的某段特征表达（如对长期震荡的抗性或过拟合边缘的特征）在以后做 Ensemble、特征提取研究或 Offline RL 重用时都有极大意义。**强制要求**：训练循环或回调设计上，建议每隔固定步数（或每个 Epoch 结束时），独立保存带有明确后缀的参数切片文件，并将其作为离线研究的“知识化石”保存下来。

### 12.5 环境端侧代码瘦身与防内存泄漏
- **防 Pandas 指数级卡顿**：RL 环境被调用的频率极高（一次训练几百万步）。建议避免在 `env.step` 中使用 pandas 等低效拼接结构。推荐预先分配 Numpy 数组或使用 deque 管理状态流转记录。
- **状态不越权**：每个 Step 返回的 Observation 除了用作前向计算外，建议确保返回的观测不会带来状态引用污染。

### 12.6 代码复用性与极高鲁棒性门控 (Robustness & Reusability)
- **强类型系统 (Typing)**：由于 Python 是动态语言，在写核心交易逻辑与计算图时，建议默认开启严格的类型控制。所有模型 `forward` 及业务类方法必须配有明确的类型签名（如 `def forward(self, x: Tensor) -> Tensor:`），以此配合 IDE 和 Mypy 静态推断，扼杀张量 Shape 对齐错位引发的“幽灵报错”。
- **防御性编程 (Defensive Programming)**：金融数据极脏极易发疯。除了前文要求的“Zero-Padding”，建议在运行时流程里密集埋设 `assert` 和 `try-except` 物理屏障。例如：每天检查 `abs(w_target.sum() - 1.0) < 1e-5` 是否严格闭合，一旦检测到内部出现 `NaN` 梯度或无来由的收益暴增，立刻熔断抛出 `ValueError` 并终止训练。坚决阻止“模型喝了烂数据变傻，却还静默吐出虚假最优解”的系统级惨案。
- **高阶跨端复用性 (Decoupling & Modularity)**：拒绝复制粘贴的面条代码。数据特征管线（当前更接近 `BaseTemporalEncoder / BaseCrossAssetMixer / BasePolicyHead` 这类可插拔模块）、环境摩擦物理引擎 (`StockEnv / Ledger/Broker`) 与算法大脑（在线 `Policy` / 离线 `OfflineRLAgent`）必须奉行绝对的面向对象 (OOP) 解耦与“依赖注入”设计。你的代码结构必须保证：如果明天要把标的由美股换成加密货币，或把前端表征由 TCN 换成其它模块，只需在 Config 改一行，外围流程框架本身做到“一行不改”。
- **标准 CI 门限**：引入 `ruff` + `black` + `mypy` 作为最小代码规范门禁。
- **TDD (测试驱动开发)**：关键模块（如时间滑动标准化、分红价格连贯性、伪碎股下单映射计算）的 Python 文件建立之日，便必须是具备 `pytest` 跑通之时。

---

## 13. 本阶段不做

- 不做分钟级/盘口微观结构
- 不做复杂冲击成交模型（先线性成本）
- 不做全市场超大 universe（先 S&P 100 候选池）
- 不做大规模手工 alpha 因子库堆叠

---

# Part V: 落地执行流与总结 (Milestones & Conclusion)

## 14. 当前阶段里程碑与收口状态 (Current Milestones & Closure Status)

> **【角色调整】**：本节不再作为“给 Agent 的逐步执行手册”来阅读，而是作为**当前 repo 的阶段状态摘要与收口判断**。也就是说，下面每个 Phase 的文字描述，应理解为“这个阶段目前在仓库中已经走到哪里、哪些规则已经收敛、接下来最值得做的是什么”。

### Phase 0: 基础设施搭建 (Scaffolding & Init)
- **已完成且不再是当前主战场**：仓库、依赖环境、数据资产与基础文档体系均已存在；后续工作不应再把重心放在“从零搭脚手架”。

### Phase 1: 环境底座搭建 (Env & Normalization)
- **已完成基础闭环**：PIT universe、标准化、Env、账本法与 reward 主口径都已经进入在役代码，不再需要把本阶段描述成待开始任务。

### Phase 2: 模型库与首轮贯通 (MVP & Baseline 3x3x2)
- **当前轮次已完成**：
  - matrix screening 已完成，当前源 run 为 `runs/matrix/20260305-084346/`
  - baseline promotion 已完成，当前 payload 为 `baseline_models/baseline_report.json`
  - canonical metadata 已写入 `artifacts/promoted/phase2_baselines/current/pointer_manifest.json`
  - Phase 3 active bridge 已写入 `runtime/state/phase3/baseline_report_active.pointer.json`
- **当前有效规则**：
  - REAL 模式的 Phase 2 不再按旧版全笛卡尔积执行，当前 contract 是 two-stage reduction（默认 `9 + 18 = 27` trials）。
  - Phase 2 / Phase 3 的 `K_train` 当前锁定为 `15`；历史更大 `topk` 只保留给 smoke / 对照。

### Phase 3: 优胜劣汰与大超参时代 (Top-N & Optuna)
- **当前轮次已完成**：
  - structural auto-iteration 已完成，当前保留的源 handoff 位于 `archive/legacy_runs/runs/auto_iteration/20260308-120421/`
  - final Optuna tuning 已完成，当前源 run 为 `runs/final_optuna/20260311-040209/`
  - promoted winners 当前 payload 为 `best_models/best_models_report.json`
  - canonical metadata 已写入 `artifacts/promoted/phase3_winners/current/pointer_manifest.json`
- **当前策略调整**：
  - 当前候选算法 roster 以 `conf/exec/rl_candidates.yaml` 为单一来源；当前 Phase 3 准入规则以 `conf/model_alignment.yaml` 与 `docs/ALIGNMENT.md` 为准。
  - `scale_probe` / pinned-scale / final Optuna 的高层 contract 已收敛，不再建议回到 dated override 文档里继续追加新运行规则。
  - 继续做 Phase 3 helper / alias 清理的收益已经明显下降。
  - 后续只接受两类 Phase 3 改动：直接降低真实行为风险的 bug fix，或者直接支撑 Phase 4 验证/审计的 contract 收敛。

### Phase 4: LEAN 部署与实盘对账 (Deployment & Live Prep)
> **阅读提示**：当前若要理解 Phase 4 的真实合同，应优先读取 `docs/LEAN_GUIDE.md`、`PIPELINE.md`、`ARTIFACTS.md` 与 `docs/CURRENT_CONTRACT.md`，而不是把本节当成孤立的操作步骤表。
- **当前轮次已完成**：
  - LEAN sanity：历史 real 报告已沉淀在 `runs/reports/` 报告体系中，当前最具代表性的收口产物是 `runs/reports/20260312-025222/track_report.json` 与 `runs/reports/20260312-033116/production_report.json`
  - friction calibration：`runs/friction_calibration/20260312-021636/friction_report.json`
  - locked blind-window final：`runs/reports/20260312-025222/track_report.json`
  - paper continuation：`runs/paper_trading/20260312-182330/phase_b_paper_trading_report.json`
  - production bundle：`runs/reports/20260312-033116/production_report.json`
  - promoted metadata：`artifacts/promoted/phase4_locked/current/pointer_manifest.json`、`artifacts/promoted/phase4_paper/current/pointer_manifest.json`、`artifacts/promoted/phase4_production/current/pointer_manifest.json`
- **当前有效规则**：
  - Phase 4 不训练 policy；当前真实工作是 LEAN sanity、friction calibration、locked final、paper、production 这条验证链。
  - friction calibration 当前实现选择的是全局 `best_candidate`，不是每模型一套参数；若要改成 per-model best，应作为明确 contract 变更处理。
  - `locked final` 与 `production bundle` 需要分层理解：`locked final` 是四轨 blind-window 验证面，`production bundle` 是当前 promotion 链的对外交付汇总层，二者不应混成一个结论。
  - 当前 four-track blind window 解析为 `2024-01-02 -> 2026-02-20`（536 个交易日）；当前默认 promoted pointer 收口到 `track_01 = diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql`，其 LEAN 指标约为 `total_return=30.8457% / CAGR=13.4735% / Sharpe=1.6873 / MaxDD=10.4359%`。
  - 若强调 **tracking 达标视角**，那么当前表现最强且满足 tracking 阈值的轨道是 `track_04 = PatchTST-Attn-EntmaxHard + SAC`，其 LEAN 指标约为 `total_return=63.0037% / CAGR=25.8243% / Sharpe=1.5312 / MaxDD=17.7061% / tracking_error=4.8240%`。因此，Phase 4 的“最佳模型”至少存在 **默认 promotion 收口视角** 与 **跟踪一致性视角** 两种阅读方式。
- **当前收口重点，不是再拆代码，而是做 contract 验真**：
  1. 审计 `best_models` -> `phase4_locked` -> `phase4_paper` -> `phase4_production` 的 promoted 链是否持续一致、文件存在、SHA 对齐、来源链不断。
  2. 校验 production report 的 benchmark 口径。当前实物产物里 `benchmark_source = "lean_ledger_strategy"`，且 `benchmark_total_return == total_return`，因此它目前更像面向 production 的汇总包，而不是外部 benchmark 超额收益报告。
  3. 校验并收敛 LEAN tracking error。当前默认 promoted pointer 收口到 `track_01`，其 `tracking_error_pct = 11.749389%` 高于 10% warning 阈值；与此同时，`track_04` 已把 tracking error 压到 `4.8240%`。这一对比本身就是当前 Phase 4 最值得深挖的结构性信息。
  4. 在完成上述 contract 化之前，停止大范围 Phase 3 结构清洁式重构。

---

## 15. 关键结论

- 当前主基准统一到 `^OEX`，`OEF` 从强制项降为可选对照。
- 选股池以 S&P 100 PIT 成分驱动，日频执行并通过 `tradeable_mask = availability_mask & data_valid_mask & min_history_mask` 处理成分进出、数据缺失与冷启动窗口约束。
- 数据标准化收敛为 `TS-only` 主线与 `CS-only` 对照，不再将 `TS+CS` 作为当前主实验路线。
- 架构主范式是 Sequential Composition（时序编码 -> 跨资产交互 -> 动作头 -> RL优化），并以 `3×3×2` 矩阵先做信息量最高的对比。
- 模板口径统一为“两阶段”：首轮只跑 `单模型 sanity + 3×3×2`；`C2` 模板仅在当前正式 family / roster 内做二阶段扩展，`Late Fusion` 不进默认主报告。
- **划时代纪律 (Scheme A)**：彻底推翻 Actor 侧的 STE/Sparse-TopK 幻觉。Policy Head 仅输出纯 Logits，所有的硬截断 (Hard TopK)、资金流约束与软稀疏化 (Entmax) 整建制下沉至 Env 物理环境层。
- 净值变化统一使用账本法（`C_t/q_t/NAV_t` 递推），成本/分红/成交失败均计入现金账。
- 价格口径采用阶段化：阶段A 训练+回测后复权先跑通；阶段B 迁移到“训练后复权、回测/模拟盘/实盘 raw”。
- 回测采用本地+LEAN 双轨，Test 阶段以 LEAN 为主；阶段B 的 LEAN/paper 结果作为实盘前主验收口径。
- 交易成本采用 moomoo 美股费率口径（含监管费时点规则）并保留滑点/费率情景压力测试。
- 当前正式 blind window 已固定到 `2024-01-02 -> 2026-02-20`；更早期的静态切分示例只应理解为 MVP 跑通阶段的说明，不再是当前对外交付口径。
- 当前公共入口已经收敛为 `src/train.py` -> `src/runners/*` -> `src/pipeline/phase{2,3,4}/*`，`src/train_impl.py` 继续保留兼容层职责。
- 当前 canonical 控制面/指针层已经收敛为 `artifacts/promoted/`、`runtime/state/phase3/`、`experiments/phase*/CURRENT.json`；`baseline_models/`、`best_models/`、`runs/...` 仍是大 payload 的在役载体。
- 当前 macro 主线实现已收敛为 **Env 侧 rolling TS normalization + `Temporal Encoder -> Mixer -> pooling` 之后的 late concat**；`MLP(x_macro)` / gated macro fusion 仍应视为扩展设想，而不是当前默认代码路径。
- 当前工程加速的真实主线，应准确描述为 **向量化 + 预分配 buffer + 多进程/多线程调度**；`Numba` 不是当前正式主线 contract。
- 当前 Phase 4 需要分层阅读：默认 promotion/production 链收口到 `track_01`（`diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql`），但在 tracking 达标视角下，`track_04`（`PatchTST-Attn-EntmaxHard + SAC`）展现出更强的 LEAN 收益与更低 tracking error。
- 当前 production bundle 的 `benchmark_source = "lean_ledger_strategy"`，因此它还不能直接充当“外部基准超额收益证明”。
- 当前工程收益最高的方向已经从“继续拆 Phase 3 helper”转向“Phase 4 真实链路验真、基准口径校准、LEAN tracking error 收敛”。

### 15.1 架构系统级验收清单 (Architecture Acceptance Checklist)
- [ ] `execution_mode`（`EOD` vs `INTRADAY`）可无缝切换且 **Env 接口/账本状态变量定义高度不变**（即 `obs / context / w_prev / reward / ledger API` 一致化）；EOD 与 INTRADAY 允许各自使用截然不同的交易时间轴与价格源（如 15:55-15:59 execution sequence），但代码架构必须提供严密单测以证明绝不泄漏 `16:00` 收盘价未来信息。
- [ ] Reward 的唯一权威定义被强制定为基于账本的 `log NAV return`（严禁重复叠加 turnover 扣费滑点）。
- [ ] Stage B 处理 Split/Reverse Split 完备，NAV 计算连续性单测必须通过。
- [ ] Dividend 入账口径被写死为 `ex-date default`，并且与 Adjusted Price 的 Total Return 计算对齐验证必定通过。
- [ ] PIT Membership schema 固化，联表生成 `availability_mask` 的机制必须单测，彻底消灭 Survivorship Bias（生存者偏差）。
- [ ] Fee schedule 实现全配置化、版本化分离，每次运行的 `run_manifest` 必定记录所用的 `fee_schedule_id`。
- [ ] 若启用 15:45 日内快照：必须包含专用的快照提纯脚本，且配备 `snapshot_close != eod_close` 防泄漏单测。
- [ ] **【槽位系统极压单测 1：Permuting Slot Order】**：若不改变 `slot_map`，仅仅打乱批量输入中 Slot 张量的对应顺序，环境及映射网络最终算得的个股分配动作也应严丝合缝地对应其打乱流转的结果 (Equivariance)。
- [ ] **【槽位系统极压单测 2：Mask 清算闭环】**：由于我们尚未接入专门的退市/清算价格管道，在 MVP 阶段必须遵循极简逻辑：对于任何时刻 `mask_t=0` 的特定 slot 槽位（不管是成分股剔除、数据缺失或停牌），模型此后的【`w_target`】均强制归 0。在账本中，直接按当期可用的最后 MTM 价格判定为成功清仓并回流 Cash Position，不额外增加复杂的真实拒单残留和 `force_liquidate` 清算枝节。
- [ ] **【槽位系统极压单测 3：新股潜伏隔离】**：新 ticker 登记分配至空槽后，其历史有效 K 线长度累积 < `L` 的冷启动孤绝期内，权重必须死锁为 0；直到历史时长达标并接通激活口令，才准许产生非零试探。



---

## 附录 A: 核心数据资产索引 (Appendix: Core Data Assets)

下表记录了本项目所有核心数据资产的位置、内容和用途，作为后续开发与研究的统一数据字典。

| 分类 (Category) | 文件名 (Filename) | 路径 (Path) | 描述 (Description) |
| :--- | :--- | :--- | :--- |
| **基础数据 (Base)** | `sp100_constituents_history.parquet` | `data/base/` | **S&P 100 历史成分股 (PIT)**。记录了每个交易日精确的指数成分列表，是消除幸存者偏差的基石。 |
| | `sp100_superset_cleaned.csv` | `data/base/` | **S&P 100 历史成分股超集**。从历史成分中提取的、唯一的、经过清洗的股票代码列表，共147支。 |
| | `adj/` & `raw/` | `data/base/ohlcv/` | **日度 OHLCV 价格**。分别存放后复权 (用于训练和验证) 和原始 (用于测试) 的价格数据。 |
| **特征数据 (Features)** | `merged_macro_features.parquet` | `data/features/macro/` | **核心宏观特征集**。包含5个维度的宏观因子（含 OEX 衍生动量），用于为模型提供市场状态。 |
| **基准与对比 (Benchmark)** | `benchmark_oex.parquet` | `data/benchmark/` | **`^OEX` 指数基准**。包含 S&P 100 指数的每日收益和累计收益，用于最终的模型表现基准评估（例如计算超额收益率）。 |
| | `OEF.csv` | `data/benchmark/` | **`OEF` 交易可达基准**。S&P 100 ETF 数据，保留作为可交易的对照基准。 |
| **LEAN 专用 (LEAN Only)** | `*.zip` | `data/lean/Data/equity/usa/daily/` | **LEAN 日线行情包**。当前 LEAN 本地运行直接读取的美股日线数据底座，用于 Raw 价格口径下的高保真回测。 |
| | `*.csv` | `data/lean/Data/equity/usa/factor_files/` | **LEAN 拆股与分红因子文件**。基于 WRDS(2011-2024) 与 Alpaca(2025+) 混合生成，用于在 Raw 模式下恢复公司行为语义。 |
| | `*.csv` | `data/lean/Data/equity/usa/map_files/` | **LEAN ticker 映射文件**。用于处理历史 ticker 变更、符号映射与长期数据连续性。 |
| | `interest-rate.csv` | `data/lean/Data/alternative/interest-rate/usa/` | **LEAN 利率替代数据**。提供利率时间序列，支撑 LEAN 侧宏观/现金利率相关语义的一致性。 |
| **日内数据 (Intraday)** | `snapshot_1545_adj.parquet` | `data/intraday/adj/` | **日内快照特征 (INTRADAY-Adj)**。截至 15:45 (NYC) 的后复权 OHLCV，**仅用于模型输入提取特征**。 |
| | `exec_sequence_adj_v2.parquet` | `data/intraday/adj/` | **日内执行价序列 (INTRADAY-Adj；【黄金5分钟】序列)**。<br>完整存储 15:55-15:59 每分钟的后复权 K 线，充当阶段A简易环境下的收盘撮合备位，保障纯理论对账。 |
| | `snapshot_1545.parquet` | `data/intraday/raw/` | **日内快照特征 (INTRADAY-Raw)**。截至 15:45 (NYC) 的裸价 OHLCV，保留用于对比分析与离线隔离防渗漏，不直接喂给深层网络。 |
| | `exec_sequence_v2.parquet` | `data/intraday/raw/` | **日内执行价序列 (INTRADAY-Raw；【黄金5分钟】序列)**。<br>为支持“盘中限价重试 (Retry)”的高保真仿真，系统不再只存单一点位，而是**完整存储 15:55-15:59 的 5 根分钟 K 线裸价**。<br>**数据用途**：<br>1. **高保真 Env**：仿真 5 次重试机会及其对应的挂单流转价位。<br>2. **LEAN 专用**：作为高频基底源数据，提供精准的抗穿透成交撮合，彻底模拟实盘碎股与滑点的物理门槛。 |
| **老旧/归档数据 (Backup)** | *任意旧文件* | `data/backups/` | **数据备份槽**。专门用于装载被废弃的旧版本历史数据和脚本文件，防止干扰最新的研究。 |

## 附录 B: 验证验收清单 (Architecture Compliance Checklist)

交付或审计系统前，至少应逐项核对以下事项：
- [ ] **“Test 阶段模型输入特征不得直接使用 raw 序列”**：进入 Backbone 的观测始终是平滑的 Adj 时序。 
- [ ] **“Transaction / Ledger 结算必须严格使用 raw 序列”**：计算股数、扣减费率、执行 Top-K 必须以当时的真实报价落盘。
- [ ] **“state 中 w_prev 必须来自 w_hard（ledger）”**：应直接从 Ledger 提取最终物理动作，以形成下一状态要素。
- [ ] **“Top-K 仅作用于 w_target，不得截断 w_hard”**：残留头寸在平仓确认前，不应在模型映射逻辑中被直接置为不存在。
- [ ] **“存在 snapshot 有但 exec 无的 case 时，系统能稳定运行并记录执行偏差”**：策略必须声明并实现明确的脱节处理方案；当前安全默认口径是未成交留现金拖累，以保证执行失败时系统仍然稳定。
