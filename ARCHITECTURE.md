# 美股/ETF 实盘自营交易｜端到端深度强化学习研究与回测架构（ARCHITECTURE.md）

> 版本目标：以 **端到端（End-to-End）** 为主线，只输入 **原始 OHLCV 时间序列**（可加最小环境上下文），让模型自动学习表征与决策；策略为 **long-only + 可持有现金** 的权重分配。

---

## 📖 架构全景导读 (Executive Summary & TOC)
本架构文档分为五个核心工程域（Domains）与两份硬核附录。此导读为后续接手的 Agent 提供系统级的心智模型：

- **Part I: 战略蓝图与边界 (Strategy & Scope)**
  涵盖项目的宏观目标、微型账户约束、防 Sim-to-Real 漂移的权重三态定义（soft/target/hard）以及双轨制价格口径。
  *(包含第 1、2、3、4 节)*
- **Part II: 数据与交易法则 (Data & Trading Physics)**
  最核心的数据清洗区。定义了时序标准化 (TS-only) 底座、动态宇宙槽位系统 (Universe Slot System) 以及基于 PIT membership 的三层联立掩码规则。
  *(包含第 5、6 节)*
- **Part III: 模型算法与执行回测 (Algorithms & Backtesting)**
  深度学习兵器库与量化特制物理回测台。包含了 18组 基线强对比矩阵、多阶扩展组合（特别包括高阶 Diffusion RL）、以及包含资金惰性与碎股摩擦的高保真 Gymnasium 映射逻辑。
  *(包含第 7、8、9 节)*
- **Part IV: 工业级架构与工程实践 (Production Engineering)**
  全面指导项目级树形目录结构、基于类型签名的 OOP 封装法、日志断点与防爆显存避坑。确保代码具备工业级扩展健壮性。
  *(包含第 10、11、12、13 节)*
- **Part V: 落地执行流与总结 (Milestones & Conclusion)**
  赋予 Agent 机器人的直接动作指令集（四阶段 Task Checklist），明确从建包起势直至 LEAN 四轨大横评盲测的死守纪律。
  *(包含第 14、15 节)*
- **附录 (Appendices)**
  提供项目内所有核心数据与基准资产的字典索引，以及交付前必须逐项清点的架构合规生死线单测。
  *(包含附录 A、B)*

> **🧩 权威模型拆解与实现外挂库 (Supplementary Deep Research)**：
> 在你真正开始写模型代码之前，必须检索同目录下的补充手册：`[MODEL_ZOO.md](MODEL_ZOO.md)`。
> 这份外挂手册包含了本项目所有时序骨干网络 (TCN/Mamba/PatchTST等)、离线RL算法 (CQL/Diffusion-QL) 的 **官方 GitHub 锚点、论文引用、 Canonical 超参默认值以及神经网络模块拆解图**，可以极大防止你出现神经网络的结构级幻觉！

---

# Part I: 战略蓝图与边界 (Strategy & Scope)

## 1. 研究目标与边界

### 1.1 交易任务
- 市场：美股（**S&P 100 / OEX 成分股集合**，高度适配微型 AUM 交易摩擦）
- 频率：日频；可选周频调仓
- 动作：输出组合权重
  - `w_t = [w_cash, w_1, ..., w_{N_max}]`
  - 约束：`w_i >= 0`，`sum(w_t)=1`
- 可选约束：`Entmax + Hard TopK` 稀疏持仓（训练软稀疏、评估及执行硬 Top-K（训练阶段推荐 Entmax-only 或 Entmax + 大K_train，如 K_train=30 可配；评估与执行阶段强制使用 Hard TopK(K_live)））、单票上限 `w_max`

### 1.2 本阶段设计原则（强约束）
- **端到端优先**：不依赖人工 alpha 因子库（不做 ATR、技术指标堆叠作为主输入）
- **只喂序列主干**：输入以 OHLCV 窗口为主，额外上下文最小化
- **先可复现，再复杂化**：先跑通稳定训练/回测链路，再扩展离线 RL 与生成式方法

---

## 2. 输入输出协议（E2E）

### 2.1 Observation（观测）
默认每个时点输入：
- `X_t ∈ R^{N_max×L×5}`：N_max 个固定槽位资产、L 天窗口、5 维 OHLCV
- `mask_t ∈ R^{N_max}`：**核心可用性掩码**。这是一个在 `t` 时点计算的、决定资产是否可用于模型交互与交易的最终布尔掩码。它由多个逻辑层与运算(&)而成：
  - `mask_t = availability_mask & data_valid_mask & min_history_mask`
    - `availability_mask`：来自 `sp100_membership_daily`，表示当天该资产是否为 S&P 100 指数成分股。
    - `data_valid_mask`：表示当天该资产是否有有效的 OHLCV 数据（用于规避停牌、数据缺失、退市等情况）。
    - `min_history_mask`：表示该资产自入池以来，是否已积累了至少 `L` 期的历史数据。
- `w_{t-1} ∈ R^{N_max+1}`：上期权重（长度为槽位数 + 1个现金位）。**【硬规则】`w_{t-1}` 必须等于上一期 Ledger 输出的 `w_hard_{t-1}`（真实持仓权重），不得使用 `w_soft` 或 `w_target` 替代。** 理由：否则在 Test/实盘中出现拒单/部分成交时，状态将与真实组合不一致，导致策略漂移。

可选上下文分支 (Context Branch，用于打破日频 OHLCV 的信息孤岛，实施 Soft Contextualization)：
- **宏观状态 (5个维度)**：为了给模型提供市场的宏观视角，我们引入以下5个关键指标（来自合并的 `merged_macro_features.parquet`）：
     1. **`oex_log_return_1d`**: S&P 100 指数 (通过 OEX) 的日度对数收益率，代表市场的核心日度动量。
     2. **`VIX`**: CBOE 波动率指数，作为市场的“恐慌指数”。
     3. **`T10Y2Y`**: 10年期与2年期美国国债的收益率差，是经济周期的强大领先指标。
     4. **`oex_mom_20d`**: OEX 的20日动量，捕捉市场的短期情绪（月度趋势）。
     5. **`oex_mom_60d`**: OEX 的60日动量，捕捉市场的中期情绪（季度趋势）。
- **微观衍生特征 (榨取日内/盘外信息)**：日内偏度 `(High-Low)/Open`、隔夜跳空收益 `Open/Close[-1]-1` (反映机构盘外抢筹意愿)、成交量冲击率 (当期Volume/20日均量)。
- **规模与流动性表征 (OHLCV-Proxy, 强制方案)**：为了在不依赖静态市值标签的前提下感知流动性层级，只能使用利用纯净 OHLCV 序列构造的滚动指标：如 `rolling_mean(close*volume, 60d)` (滚动 60 日美元成交额)、收盘价绝对分位数等。

> **【红线架构更新】静态元数据 (Meta Features) 的全面禁用声明**：
> 在当前实盘落地版本中，**默认且强制全局禁用股票层面的静态元数据特征（`use_meta = False`）**，这包括市值的绝对标尺（mktcap、shares outstanding）以及行业分类标签（GICS、SIC、Sector 等）。
> **禁用原因：** 此类特征在实盘与回测中的口径极难对齐。要在实盘中做到低延迟、防穿越、Point-in-Time 的逐股票每日准确更新维护（应对财报分红发股或板块划变），工程脆弱性极高。强行使用很容易产生严重的数据泄漏或实盘状态断层（Drift）。
> **替代路段：** 我们采取纯序列路线（OHLCV-only + 稳定宏观通道）。如遇需要风控隔离，交由环境物理约束（Top-K / rebalance_band / min_trade_notional）兜底。
> **附录：可选的 Meta 旁路 (Optional Meta Channel)**：
> 架构设计仍保留行业静态锚点 (Soft Embedding) 接口逻辑：`h_cat = nn.Embedding(GICS_Vocab, 16)(x_cat)`。但这仅仅是作为离线报告/未来扩展的一个封存槽位，只有当未来成功接入了极高可用性、可全自动校勘、极低延迟的 Meta 特征订阅端点时，才允许解冻开启 `use_meta=True`，且届时必须配齐严密的 `meta_stale/meta_missing` 监控标签矩阵。当前，该通道默认焊死。

### 2.2 Action（动作）与 Gymnasium 空间约束
- **Gymnasium Action Space 强约束**：由于标准 RL 算法（如 SAC 子模块末端的 Tanh 激活）的刚性要求，环境层的 `env.action_space` 必须严格定义为 `gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(N_max+1,), dtype=np.float32)`，否则 SB3 或 Tianshou 库会直接报错。

- **连续动作与放大机制**：Agent 吐出介于 `[-1, 1]` 之间的动作向量 $a_t$（代表未归一化的偏好）。为了提升后续执行映射时的梯度锐度与稀疏度可控性，由环境层 (Env) 接收后统一使用 `logit_scale` 放大：`logits = a_t * logit_scale` (可配常量，默认 5~10)。

- **强制第三方稀疏库约束 (Env 端计算)**：在环境端将 logits 转化为权重矩阵时，代码实现**必须**使用学界标准库 `deep-spin/entmax` (即 `pip install entmax`)。绝对禁止基于 `autograd` 自己写循环截断算子。

- **【强红线】权重流转三层铁律（防 Sim-to-Real 漂移核心）**：
  为杜绝 Sim-to-Real 漂移，必须严格遵守以下三层权重定义：
  - **`w_soft_t`**：模型原始输出的组合偏好（如 entmax 初步归一化后的 dense 权重）。
  - **`w_target_t`**：对 `w_soft_t` 施加环境物理约束后的**目标可执行权重**。**请注意，所有的主动降维行为（包括 Top-K 截断、极小权重抹除、单票上限等）只能且必须发生在这里！**
  - **`w_hard_t`**：经过 Ledger（账本）摩擦与撮合后，真实持仓的最终权重（含未成交拖累、现金盈余、整数碎股等摩擦造成的被动偏离）。
  - **【强制闭环契约】**：下一轮模型输入的观测状态 `w_{t-1}` **必须使用 `w_hard_{t-1}` (真实物理残存状态)**，禁止用 `w_soft` 或 `w_target` 代替；且一旦生成了物理结果 `w_hard`，**绝对禁止对 `w_hard_t` 再度强制发号施令做任何的 Top-K 抹杀截断**（因为手里的余量未被平仓，残余权重必须在状态中被如实感知，除非交易规则已确保必定清仓成功）。
  - **【可选增强】**：可将账本带来的执行偏差 `delta_t = w_hard_t - w_target_t` 提取出单独作为模型下一步的 Context observation，以提升代理面对摩擦和现金拖累时的反脆弱鲁棒性。

- **稀疏 Top-K 执行映射（方案A：Logits Action → Env 执行映射；无 STE 幻觉）**：  
  我们采用 **方案A**：Actor 输出的是 **logits（偏好分）**，而非最终仓位；Env 在 `step(a_t)` 内部将 logits 映射为可执行权重并执行撮合/记账。  
  > 重要说明：PPO/SAC 等标准 RL 的 actor 更新主要来自 `adv * ∇logπ(a|s)`，不依赖 env 可微；因此**不要在文档中宣称 entmax/topK 的梯度会从 env 链式回传**。本节的 entmax/topK 属于“执行映射/约束”，核心目的是保证 train/backtest/live 口径一致与实盘可执行。

  为保证可执行与不踩坑，执行映射必须遵循以下原则：

  1) **Tradeable Mask 与 Top-K 必须强分离**：先应用交易状态掩码 `tradeable_mask_t ∈ {0,1}^{N_max}`（由 availability_mask 与其他可交易条件决定）。必须先做  
     `logits_stock = logits_stock.masked_fill(~tradeable_mask_t, -1e9)`。
     *(注：此处的 `tradeable_mask` 即为 `mask_t` 的最终体现。即使 Mixer 内部已做过屏蔽，在 Action 端再次执行 `masked_fill` 可作为一层“双保险”，彻底杜绝因实现细节遗漏而导致的权重分配错误)*  
     所有空槽（Reserve slots）与不可交易标的在此步强制权重为 0（无需学习信号），下游的 Top-K **仅在 tradeable 集合上生效**，防止垃圾资产被选入。

  2) **Top-K 绝对不可包含 Cash**：`env.action_space` 为 `(N_max+1,)`。执行 Top-K 掩码时，**只约束股票腿 `w_stock` (长度 N_max)**，现金维度 `w_cash` 绝不参与排序截断。

  3) **执行映射伪代码（Batch-safe；默认在 Env 执行）**：
  ```python
  # Env.step(a_t) 内部执行（方案A）
  logits = a_t * logit_scale
  a_cash, logits_stock = logits[..., 0], logits[..., 1:]

  # cash in [0, 1]（可选：允许持现金；若不需要现金可直接置 0）
  w_cash = torch.sigmoid(a_cash * cash_scale)  # cash_scale 默认 3（可配）

  # 1) tradeable mask（空槽与不可交易强制给予 -1e9）
  # 严格对齐 2.1 和 6.2 节的三层掩码流转，防止漏加逻辑导致未来函数：
  # mask_t = availability_mask(成分股) & data_valid_mask(当天非停牌非缺失) & min_history_mask(满足L长度冷启动)
  tradeable_mask = mask_t
  logits_stock = logits_stock.masked_fill(~tradeable_mask, -1e9)

  # 2) soft pass：股票腿稀疏归一化（sum=1 over stocks）。
  # 这里产出原始 w_soft_t 层级。在训练期 (Train) 推荐直接使用 w_stock_soft 作为目标（或放大 K_train），避免硬顶截断影响。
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
为彻底杜绝开发 Agent 混用状态导致 Sim-to-Real 漂移，全局环境与模型层的权重流转交互必须强制遵守以下三态定义字典：

* **`w_soft_t`**：Policy Head 的原始输出权重（例如 `entmax15(logits_stock)` 与现金 logit 组成的分布），代表“模型意图”，不保证可执行/可成交。
* **`w_target_t`**：执行意图权重（由 `w_soft_t` 经过 `HardTopK(K_live)`、mask、归一化、min_weight、rebalance_band、min_trade_notional 等 *执行前* 约束投影得到）。
* **`w_hard_t`**：Ledger 结算后的真实持仓权重（由实际成交/拒单/部分成交/碎股/现金不足等决定），必须从 (现金 + 持仓股数×raw mtm 价) 计算得到，代表“现实状态”。

**【禁止事项】**：
1. **严禁将 `w_hard` 再度做 TopK 截断来充当 state**：真实物理残留仓位必须如实可见，除非执行规则能保证严格且完全落实清仓，否则已成交保留的额外尾部标的权重绝对不可抹除。
2. **中间变量命名限制**：诸如 `w_stock_hard` 等局部变量只允许作为“`w_target` 股票腿”的局部过渡变量；在文档对外、状态字典、环境交互接口上，必须统一使用 `w_target` 或 `w_hard` 的全局规范名称，不再增设别名。

### 2.3 Reward（奖励）与数值稳定（方案A）

`reward_t = (r_log_t - c_risk * risk_penalty_t) * reward_scale`

- `r_log_t`：必须使用 ledger 输出的 `ln(NAV_t / NAV_{t-1})`。  
  **法定声明**：`close-to-close` 收益率仅作为实验组的离线诊断指标；训练 Reward 的唯一权威口径绝对是 Ledger log NAV return（已内含成本）。**绝对禁止**在 reward 端额外凭空扣减 turnover 成本池，产生双重扣费。

- `reward_scale`：用于把日频微小收益放大到更适合学习的量级。  
  **默认建议 100~1000**（使 reward 常落在 O(0.1~2)），过大（如 10000）容易导致 value 学习不稳。  
  PPO/SAC 训练中建议同时启用 advantage 标准化/价值函数稳定化（实现侧）。

- `risk_penalty_t`：可选（rolling vol、drawdown 增量、CVaR 近似等），与 `c_risk` 一并配置。

---

## 3. 收益与净值口径（训练/回测）

### 3.1 净值变化计算规则（账本法，必须统一）
定义（`t` 为交易后时点）：
- `q_{i,t}`：资产 `i` 在 `t` 时点收盘后的持仓股数
- `C_t`：`t` 时点收盘后现金
- `p_fill_{i,t}`：`t` 时点成交价（由执行引擎决定）
- `p_mtm_{i,t}`：`t` 时点估值价（mark-to-market）
- `Δq_{i,t} = q_{i,t} - q_{i,t-1}`

净值递推：
- `fee_t = Σ_i fee_i(Δq_{i,t}, p_fill_{i,t})`
- `C_t = C_{t-1} - Σ_i(Δq_{i,t} * p_fill_{i,t}) - fee_t + dividend_cash_t`
- `NAV_t = C_t + Σ_i(q_{i,t} * p_mtm_{i,t})`
- `r_simple_t = NAV_t / NAV_{t-1} - 1`
- `r_log_t = ln(NAV_t / NAV_{t-1})`

落地规则：
1. 训练 reward 默认使用 `r_log_t`（可加性好、数值稳定）。
2. 绩效展示以 `r_simple_t` 为主，同时输出 log/normal 两套统计。
3. **强制账本计算**：绝对禁止直接使用 $w_t \cdot r_t$ 累加代替净值（无法处理 Weight Drift）。必须用账本递推持仓股数 $q_{i,t}$ 计算。

### 3.2 价格口径与分红阶段计划、执行真值双轨制

基于未来防泄漏与执行精度，所有模型数据的流转必须遵循严格的**双轨制**：

- **阶段A（跑通阶段，MVP）**：训练 + 回测 **统一使用全程后复权口径（`auto_adjust=True` 或等价）**。
  - **免接入分红**：复权已平滑历史现金流，当前阶段必须设定 `dividend_cash_t = 0`。
- **阶段B（真实实盘迁移，红线约束）**：
  - **【硬红线】特征归特征：Observation 的价格序列特征 Train/Test 永远用 Adj（平滑序列）计算；交易归交易：Ledger/撮合/下单永远用 Raw + corporate actions。**
  - **特征抽取 (Train/Val/Test/Live)**：深度学习骨干网络的输入 (Observation) **必须永远基于 `adj` (后复权) 特据流**。这是因为拆股等行为会导致价格在时序上发生断层假摔，神经网络必须观察连续平滑的绝对收益动能。
  - **执行与账本 (Test/Live Env)**：在跑回测引擎、计算订单成交金额、扣除手续费、购买微型碎股、以及计算真实净值时，统一切换使用 **`raw price`（未复权裸价）**。
  - **必做 Corporate Actions（因为使用了 Raw）**：
    1. **接入分红 (Cash Dividend)**：获取真实配息表，显式将 `dividend_cash_t` 打入现金账本 $C_t$。**默认且强制在 `ex-date` (除权日) 入账**。绝不允许在 `pay-date` (派息日) 入账，以避免长达数周的时空错位（假性缩水）导致 Agent 学会恐慌抛售；这是与 Phase A 全收益口径对齐的唯一数学解。
    2. **拆合股 (Split / Reverse Split)**：原始成分发生大比例拆合时，NAV 记账不得引起假摔。必须通过 `split_factor_t` 对 `q_{i, t}` 进行乘法强制扩缩容调整（例如股票一拆二生效日：份额 $q_{i,t} = q_{i,t} \times 2$，价格掉一半），硬性维持市值的动态跨日连续！
  - **数据异常与结构事件处理 (Fail-Fast vs Fail-Soft)**：
    - **Fail-Fast (熔断报错)**：仅用于彻底的工程错误、数据损坏或未来函数泄漏（例如时间戳倒序、价格离奇回跳、缺失关键特征字段）。此类情况必须抛出异常阻止训练。
    - **Fail-Soft (平滑降维) 【针对真实结构事件】**：针对真实市场的 退市(Delisting)、并购(Merger)、破产(Bankruptcy) 或长期停牌等，**绝对不得让长周期回测直接中断**。必须强制使用以下平滑降维策略：
      1. 该标的立刻从选股池与交易集合中剔除（强制 `membership=0`，`mask_t=0`）。
      2. 若能获取清算对价或最后交易现金返回，按最终价格强制平仓并打入现金账本。
      3. 若遇极端情况无法获得任何收盘或赔偿价格（底层回退方案）：将该持仓估值强制置 0 并清仓认亏，释放槽位继续带伤运行。同时必须明确记录 `delisting liquidation fallback` 日志与事件计数，严禁静默干预抹杀这种历史巨创。
- 阶段切换后，报告中必须显式标注 `price_mode_train` 与 `price_mode_exec`。
---

## 4. 基准与对照（按你的要求调整）

### 4.1 指数基准
- **本阶段强制基准：`^OEX`（S&P 100 指数路径）**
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
- **Agent 执行纪律**：**严禁**再编写任何 `Data Adapter` 或是调用外网 API (如 Tiingo, yfinance, WRDS)。所有环境和回测引擎必须且只能直接读取本地 `data/` 目录下的 Parquet/CSV 缓存。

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

#### C. 严禁横截面标准化（CS）作为主干输入
- 横截面标准化（Cross-Sectional, CS）定义：`z^{cs} = (x - μ^{cs}) / σ^{cs}`。
- **强制禁用原则**：CS 抹除截面均值，彻底剥夺网络对 Systemic Beta（系统性崩盘/暴涨）的感知能力。
- **决议**：默认主线架构**严禁**在 Input Tensor 输入特征层使用纯 CS。必须依赖 TS 水位绝对值输入。CS 仅限作为验证消融对比组（`CS-only` 模型）。

#### D. 通道级最小变换
- 价格通道：优先使用 log-price diff 或 close-to-close return
- 成交量通道：`log(1+V)` 后再做时序标准化
- 所有 scaler 参数必须 **train-only 拟合，val/test 冻结**

### 5.4 防未来函数与输入异常的检查清单
- 任何滚动统计都需 `shift(1)`
- 资产池筛选使用当期可见数据
- 不允许按全样本标准化
- **缺失与异常兜底**：碰到停牌或因成分池更替尚未上市的数据段，特征全面进行 **Zero-Padding**，绝对禁止 `NaN` 渗入张量，所有的逻辑断开一律依赖于 $t$ 时点同步下发的最终 `mask_t`。

---

## 6. Universe Slot System (宇宙槽位系统)

### 6.1 统一术语与核心不变量
将“成分股进出与动态扩容”的设计收敛为 **固定 N_max + 预留空槽位** 的模式。
- **定义**：
  - **`N_max`**：训练/回测/仿真/未来上线，模型输入输出的资产股票维度 **永远固定为一个充裕的上限 `N_max = 192`**。（模型 Logits 和 Action 输出的总维度则为 `N_max + 1`，包含现金占位）。
  - **`slot_id`**：`0 .. N_max-1` 的固定槽位索引。
  - **`slot_map`**：`slot_id -> ticker`（或 `None` 表示空槽）。
  - **`reserve slots`**：`slot_map` 中 `ticker=None` 的闲置槽位集合。
- **硬性约束（不变量）**：
  - **模型 Input Shape 永远是 `[B, N_max, L, F]`**。
  - 任何模块（Backbone / Cross-Asset Mixer / Policy Head / Critic）**前后都不能改变 N_max 维**。
  - **禁止槽位重写回收**：不允许在模型内部做“按当季 Universe 改变 slot 语义”的操作；`slot_id` 的语义一旦绑定具体的 `ticker`，则不再重用给其他 `ticker`（除非显式定义“退市回收重用策略”，但在 MVP 阶段绝对不回收）。

### 6.2 历史进出与掩码屏蔽 (Training / Backtest)
- **固定槽位与动态成分**：我们采用固定宽度的 `N_max` 设计。历史上的 S&P 100 成分股总数并非恒定为 100，它会在 100 上下浮动（如 101, 102）。这对本架构不是结构性问题。模型输入和输出的维度 `N_max` 保持不变，而每天实际可用的资产集合 (`active set`) 由 `mask_t` 动态决定。
- **特征填充 (Zero-padding)**：对于 `mask_t=0` 的资产（无论是空槽、停牌、退市还是数据缺失），其输入特征 `X_t` 的相应部分将全部用 `0` 填充。
- **屏蔽隔离带 (Masking Mechanism)**：`0-padding` 仅仅是占位符。真正的防泄漏和逻辑隔离依赖于在模型和环境中的多层 `mask` 应用。
  - **三层掩码构建 (Mask Construction Protocol)**：最终的 `mask_t` 由多个布尔掩码逻辑与(&)而成，确保模型只在“有效资产集合”上进行交互：
    - **A. `availability_mask` (成员合法性)**：
      - **数据来源**：纯净的每日事件表（如 `sp100_membership_daily.parquet`）。
      - **构建逻辑**：严格回答“在 `t` 时点，这只股票是不是 S&P 100 / OEX 的客观一员？”。只有当成员资格在生效日（`effective_date`）且状态为 `active` 时，当前交易日及之后的掩码才置为 `1`。如果某标的被踢出指数，其掩码必须在剔除日当即置为 `0`。
      - **核心意义**：这是实现 PIT（Point-in-Time）最核心的锚点，完美规避了幸存者偏差（Survivor Bias）。
    - **B. `data_valid_mask` (数据有效性/防异常)**：
      - **数据来源**：每日拉取的历史或实时 OHLCV 行情数据验证。
      - **构建逻辑**：在 `t` 时点判断该资产当天是否有有效的 OHLCV 数据。检测到 `NaN`、停牌 (halt)、或者完全没有数据记录（比如退市后或者还未上市），将其置为 `0`。遇到这类异常，对应的特征数据层必须强制使用 `0` 填充（Zero-padding），严禁 `NaN` 进入张量。
      - **核心意义**：应对市场真实的微观事件防线。防止模型学到错误的市场信息，保证网络前向传播时不会产生 NaN 致死。
    - **C. `min_history_mask` (最小历史窗口/冷启动壁垒)**：
      - **数据来源**：本地特征工程流水线中的滚动计数器（Rolling Count）。
      - **构建逻辑**：判断该资产自首次出现数据以来，是否已经连续积累了至少 `L` 期（Lookback 面向模型的可回溯长度）的有效历史数据。例如 `L=60`，那么即使刚纳入指数，前 59 天内该掩码也强行锁死为 `0`。
      - **核心意义**：由于新入池或刚上市的股票历史必然存在大段的 `0` 填充空白期。如果不加限制直接投喂，前面的虚假 `0` 序列必定会严重污染时序网络（如 Mamba/TCN）。有了此掩码，股票可以入池并在这几天“旁观积攒 K 线”，直到收集满 `L` 天才允许真正的激活交易。
  - **在 Cross-Asset Mixer 中的应用**：
    - **Self-Attention 架构** (如 Transformer, Asset Attention)：将 `mask_t=0` 的无效资产通过 `attention_mask` 或 `key_padding_mask` 在注意力计算中屏蔽掉，保证它们不会被其他资产“注意到”，也不会贡献任何信息。
    - **DeepSets / Global-Token 架构**：在进行全局信息聚合时（如求和、求平均），只对 `mask_t=1` 的资产进行操作 (masked sum/mean)。
  - **在 Action 端的应用**：如 `2.2` 节所述，在 `env.step` 中，`mask_t` (作为 `tradeable_mask` 的一部分) 会被用于 `logits.masked_fill(~mask_t, -1e9)`，确保无效资产的最终输出权重为零。
  - > *关于以上屏蔽机制的具体 PyTorch 实现伪代码，请参考 [`CROSS_ASSET_MIXER.md`](CROSS_ASSET_MIXER.md)。*

### 6.3 Universe Drift SOP (实盘期动态新股加入)
在实盘期，当指数成分更新导致遇到不在 `slot_map` 中的新标的时，采取以下标准流程，**不改 N_max、不换模型结构、不重置训练**：
- **A. 检测**：发现指数成分更新中有 ticker 不在当前 `slot_map` 中。
- **B. 分配槽位**：从 `reserve slots` 中取出一个闲置的 `slot_id`，写入 `slot_map`（版本化保存）。
- **C. 数据回填**：为该 ticker 拉取至少 `L` 天（Lookback 窗口）的历史 OHLCV特征。
- **D. 激活时点与最小历史窗口**：
  - **`min_history_mask` 约束**：即使股票已入池，但在其历史数据积累满 `L` 天之前，其 `min_history_mask` 始终为 `0`。这意味着它暂时不会参与到 `mixer` 的计算中，也不会被分配任何权重。
  - **`availability_mask` 生效**：只有当 `effective_date` 到达、数据质量通过校验、**且历史长度 >= `L`** 后，该 `slot_id` 对应的 `mask_t` 最终才可能为 `1`。
- **E. 交易约束**：在 Env 与 execution mapping 中继续对 `mask=0` 的 slot 施加 `logits_stock.masked_fill(~tradeable_mask, -1e9)`，确保未激活时权重强制归 0。
- **F. 可选微调 (Optional Fine-tune)**：如果希望模型更快“认识”新 ticker，可在不改结构的前提下做 Rolling Fine-tune（冻结 backbone，仅微调 head+critic，使用最近 1-3 年窗口，小学习率，少 epoch）。注意，这一步是可选增强，并非新 ticker 接通交易的必要条件！

### 6.4 文件规范 / 数据落盘规范
数据层必须落地并维护以下两大基准文件描述：
1. **`universe_slot_map.csv` (或 parquet)**
   - **Schema**: `slot_id` (int), `ticker` (str or null), `first_seen_date` (optional), `status` (active/retired), `notes` (optional)
   - **Versioning**: 例如保存为 `universe_slot_map.vYYYYMMDD.csv`（或按季度划分）。
2. **`sp100_membership.csv`** (纯净的 ticker 维度事件表)
   - 可选补充：`sp100_superset.csv` (用于一次性构造 slot_map 的初始填充)
   - **Schema**: `effective_date` (date), `ticker` (str), `action` (ADD/REMOVE)

**掩码联合生成**：在实际装载期间，必须通过 `(slot_map + membership)` 联合生成布尔量 `in_index[t, slot_id]`；同时将物理层面的数据缺失/停牌/尚未上市/退市等状态叠加上去，最终独立生成提供给 Env 管控的最终 `mask_t[t, slot_id]`。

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

### 7.2 RL 算法与样本增强 (Data Augmentation)
- 强化学习样本极度匮乏（如15年仅约3700个交易日），强烈推荐在 DataLoader 对接 RL Buffer 时，引入**时序数据增强**来翻倍泛化能力：
  1. **微随机噪声 (Gaussian Noise Injection)**：对标准化特征叠加极微小噪声 ($\sigma=1e-4$)，增强抗干扰。
  2. **特征掩码重打乱 (Random Masking)**：随机强行把个别历史时间步 `mask=0`，逼迫 Attention 从同板块其他股票推断上下文。
  3. **块自举 (Block Bootstrapping)**：打破按年遍历，随机抽取长度为 $L$ 的时间窗拼成 Batch，不断重放喂入 Off-policy 算法区。
  - **数据生成禁令**：禁止用 GAN/Diffusion 生成伪造量价数据（防止 Mode Collapse 作弊）。
- **两阶段冷启动协议 (Two-Stage Protocol)**：
  - **Stage 1 (BC 预训练)**：强烈建议先用 MSE 拟合基准专家（如 `1/N` 等权），获取初始合理表征权重。
  - **Stage 2 (RL 探索)**：解绑 MSE Loss，加载 Actor-Critic 进行 SAC/PPO 探索。
- 在线：`SAC`（主力）、`TD3`、`PPO`（对照）
- 离线（非 diffusion）：`CQL`、`IQL`、`TD3+BC`
- Diffusion-based RL（重点鼓励使用）：
  - `Diffusion-QL`（离线 diffusion 强基线）
  - `IDQL`（IQL + diffusion policy extraction，稳定性较好）
  - `EDP`（Efficient Diffusion Policies，强调训练/推理效率）
- **大后期终局武器 (Phase 3 Late-Stage)**：
  - `Decision Transformer (DT)`：彻底抛弃传统 RL 求解 Q 值的思路，将强化学习转变为类似 NLP 的序列预测任务（根据给定的高回报率 Prompt 续写持仓动作）。
  - **使用禁令**：首轮与次轮实验**绝对禁止**使用 DT！DT 是纯离线算法，其威力极度依赖于海量、高质量的“专家示范序列”。必须等主线 SAC/PPO 已经在模拟盘或完整验证集上跑出大量夏普 > 1.0 的平稳轨迹 (Replay Buffer) 后，才能将其抽出作为提取最终稳定策略的蒸馏收口网络。

### 7.3 核心开发流提示
> 具体的步骤清单已收敛至文档末尾的 **「14. Agent 核心开发与落地里程碑」**，请 Agent 开发时直接对齐第 14 节的 Master Checklist，避免分散阅读。

### 7.3.1 对比实验矩阵（18组，首轮纯净基线，末端固定接 SAC）
- **核心澄清**：首轮实验**绝对是端到端的强化学习**！为了“控制变量”公正评判底层网络的特征提取能力，所有 18 组架构在输出特征后，**统一交由 SAC (Soft Actor-Critic) 算法层进行连续动作派发与探索**，避免 RL 算法差异干扰评估。
- **矩阵冰封法则 (Matrix Freeze Law)**：在这个最小可复现实验矩阵测试期间，**首轮严格只准修改 Backbone/Mixer/Head 这三个架构骨架**！其余的一切超参设定（如 Reward 公式口径、交易成本标准、`execution_mode`、TopK 额度、`w_max` 单票天花板、标准化剥离率）必须**全部固定绝对锁死**。若发生未声名的对照常量修改导致归因崩溃，视为重大工程违规！（注：K_live（微型账户默认 15）与其对应的 min_weight/band/min_trade_notional 在首轮矩阵阶段全部锁死；若训练采用 T1/T2 松弛，仅允许 K_train 临时放宽，但 Eval Hard-Only 永远用 K_live=15）
- 矩阵定义：`Temporal Encoder(3) × Cross-Asset Mixer(3) × Execution Mapping(2) = 18`
- `Temporal Encoder (3)`：`TCN` (CNN) / `Mamba (或TSMamba)` (SSM) / `PatchTST` (Transformer)
- `Cross-Asset Mixer (3)`：`None` / `Asset Attention (全局注意力)` / `DeepSets (集合池化)`
  - > *注：关于 `Asset Attention` 和 `DeepSets` 的具体 PyTorch 实现伪代码、`mask` 传递方式以及 `masked_mean` 的详细写法，请参考配套的 [`CROSS_ASSET_MIXER.md`](CROSS_ASSET_MIXER.md) 文档。*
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
  - 若需要 Transformer 代表模型，可在二阶段把 `PatchTST` 替换为 `iTransformer`
  - 纯硬 `topK` 不进首轮矩阵，默认关闭，仅执行层兜底

### 7.4 融合架构模板（面向 Agent 执行）

#### A. 统一接口约定（先定协议，极其关键以防 Shape Mismatch 与 API 幻觉）
- **Gymnasium 现代 API (Farama 标准)**：环境必须继承 `gymnasium.Env`（而非已废弃的旧版 `gym`），确保 `env.step(action)` 严格返回 5 元组：`obs, reward, terminated, truncated, info` 避免所有第三方库崩溃。
- Gymnasium Env 吐出的 Observation 必须为严格的字典张量：
  ```python
  {
      "features": Tensor[Batch, N_max, L, 5],
      "mask": Tensor[Batch, N_max],
      "context": Tensor[Batch, C, L],
      "w_prev": Tensor[Batch, N_max + 1]
  }
  ```
- 输入解包：`x_price, x_volume, x_mask, x_context, w_prev`
- 分支编码器输出：`h_k ∈ R^{N_max×d_k}`（带有 Mask 注意力屏蔽）
- 融合层输出：`h_fused ∈ R^{N_max×d}`（维度统一后进入策略头）
- 策略头输出：纯净语义的 `logits ∈ R^{N_max+1}`
- 约束层（masking/entmax/topk/band/min_trade_notional）完全下沉至 Env/Execution Mapping 中实现 (`env.step` 时点)。PolicyHead **绝对不可**越权对不可交易股票自行叠加 `-1e9` 或擅做归一化截断。

#### B. 核心网络拓扑与梯度流纪律 (Gradient Flow & Network Rules)
*本小节为 Agent 实弹写码时的物理护栏，严禁在此产生幻觉*
- **梯度流向 (Gradient Propagation)**：Encoder（TCN/Mamba等）与 Mixer 接在 RL Agent（SAC/TD3等）前面时，**梯度绝不是从 env 的 reward 里跨越 Simulator 链式传导过来的！** 梯度由 RL 本身的损失函数（Critic Q-loss / Actor Policy-loss / Diffusion Denoise-loss）计算，并在 Actor/Critic 网络内部反向传播回 Encoder。
  * *开发推论*：Environment 是一个前向黑箱 (No-Grad)，不要试图去把 `env.step()` 变得可导。
- **Mixer 放置定式**：Cross-Asset Mixer **永久固定在** Temporal Encoder 之后、RL Actor/Critic MLP Heads 之前。
  * 形状流转必须维持 `[B, N_max, d_model]` 不变。Mixer 内部计算必须使用 Env 传递的 `mask_t`（屏蔽退市/未上市幽灵股票），但进出 Mixer 前后 **绝对不允许改变张量宽度 N_max**，否则后续矩阵相乘必崩。

- **【强护栏】模型设计的约束提示（防漂移踩雷）**：
  为了保证新标的动态填入 slot 时不会引起原有架构彻底语义错位，必须严格遵循：
  1. **Cross-Asset Mixer 严禁使用 Asset Positional Encoding**：不允许给不同槽位引入位置编码，避免网络对 slot_id 的空间位置产生过拟合（我们依赖特征本身区分股票）。
  2. **禁止依赖按 Ticker 学习的独立 Embedding**：绝对禁止直接用 Embedding 模块映射 slot_id，除非你明确把 embedding key 绑定到特定的 slot_id 且保证在此模型生存期内该 slot_id 对应的 Ticker 绝对不被回收替换。
  3. **静态软中性化锚点必须 PIT (Point-in-Time)**：若使用 GICS 行业、市值分位等静态 embedding 附加在 token 上，必须绝对遵守历史截面的 as-of 真实信息，严禁使用“未来行业划分”穿越回填。
- **谁自带网络结构？** SB3 / d3rlpy 等标准库会提供默认的 MLP Actor/Critic，当我们使用自定义的 Temporal Backbone 时，本质上是在做 **Custom Feature Extractor 替换**。

#### C. 组合方式（按优先级）
- Sequential Composition（默认主线序列组合，对应我们的首轮矩阵）
  - 适用形态：`时序表征编码 (Temp-Enc) + 跨资产交互 (Mixer) + 组合动作投射 (Execution Mapping) + RL优化 (SAC)`
  - 示例形态：`TCN + AssetAttention + EntmaxHard -> SAC`、`PatchTST + DeepSets + EntmaxOnly -> PPO`
  - 数据流：`x(B,N,L,F)` -> `TempEnc` -> `h(B,N,128)` -> `Mixer` -> `h_fused(B,N,128)` -> `PolicyHead` -> `logits` -> `Env(Entmax)` -> `Action`
  - 执行建议：这正是前 18 组矩阵的铁律。鼓励 agent 优先在该范式内完成代码接口组装。
- Early Fusion（输入级融合）
  - 融合对象：原始输入张量与基础上下文
  - 典型输入：`[x_price, x_volume, x_context, x_mask, w_prev]`
  - 形式：`h = Enc(concat_inputs)` 或 `h = Enc([x_price || x_volume || x_context])`
  - 解释：先“把数据拼起来”再统一编码，融合发生在特征抽取之前
- Mid Fusion（特征级融合，极度推荐，防止显存爆炸的核心写法）
  - **核心痛点**：如果把 Macro 或 Static 因子在最初期沿着时序维度 $L$ 直接和 Price 拼在一起，会导致时序特征提取器（如 Mamba）的输入通道爆炸且混淆概念。
  - **前向传播 (Forward Pass Tensor Flow)**：
    1. **主路 (OHLCV 特征抽取)**：`h_stock = TemporalEncoder(x_price_vol)  # 输出 [N_max, 128]` 
       *(代表这 N_max 只股票凭借自身历史 K 线形成的纯量价表征)*
    2. **旁路 1 (宏观全局广播)**：`h_macro = MLP(x_macro)  # 输出 [32]` -> 复制 N_max 份 -> `[N_max, 32]`
       *(代表全市场共享同一个流动性衰退或亢奋水位)*
    3. **旁路 2 (行业静态锚点，【默认关闭】)**： *(此路默认被 `use_meta=False` 硬限掐断，这里仅作接口说明。若开启则输出 `[N_max, 16]` 的独立宗族分类表征)*。
    4. **维度融合 (Concat)**：`h_fused = Concat([h_stock, h_macro], dim=-1)  # 默认拼接为 [N_max, 160]`
  - 数据流向：把这个混合了 `个股微观量价视角 + 市场宏观水位` 的池向量 `[N_max, 160]`，喂给下游的截面通讯网 `iTransformer` 或直接进行决策打分。这就完美实施了精简版的结构流分支并彻底砍掉了 meta 的隐患。
- Late Fusion（决策级融合）
  - 融合对象：多个策略头或多个完整模型输出的动作/权重
  - 典型输出：`logits_m` 或 `w_m`（m=1..M）
  - 形式：`w_final = Σ_m α_m * w_m`，`α_m` 可固定、按 regime 动态、按风险预算动态
  - 解释：每个模型独立做决策，最后在组合层做集成；当前项目默认不启用，仅作研究保留

#### C. 模板库（统一口径：主线必跑 + 扩展可选）
- C0（口径统一）
  - 首轮实验不做“自由拼装模板”，统一执行 `7.3.1` 的 `3×3×2` 矩阵（RL 固定 `SAC`）
  - 模板化组合只在 `Top-N` 产生后启用，用于二阶段扩展
- C1（主线起步，单模型 sanity check）
  - 测试目标：从 18 组大矩阵中挑出计算最轻量的一个“对角线跑通测试”。
  - 示例形态：`TCN-None-EntmaxOnly + SAC` 
  - 作用：先验证训练链路（Forward/Backward 无形变报错）、Gymnasium Env 的执行约束流（Entmax）以及实盘回测接口逻辑对账。打通这一根“最简单的钢管”后，再循环展开执行剩余的 17 组矩阵。
- C2（二阶段扩展模板，仅在验证集筛出 Top-N Backbone 后进行交叉组合）
  - **【克制型串联对照组 (Restricted Cascade)】**
    - F_Cascade_1（前端卷积去噪）：`TCN -> PatchTST -> SAC`
      - 逻辑：测试 CNN 前置提取局部特征压缩降维后，能否有效替 Transformer 去噪。
    - F_Cascade_2（多尺度门控）：`InceptionTime -> Mamba -> SAC`
      - 逻辑：让 Inception 作为多分辨率视野替 Mamba 做前端映射，馈入状态空间引擎。
  - **【经典传统强化学习对比组 (Standard RL Alternatives)】**
    - F_RL_1（On-policy 对照）：`[Top-N Encoder] -> PPO`
      - 逻辑：对比基于策略梯度的 PPO 在金融低信噪比下的样本效率与收敛性，对抗 SAC 高估偏差。
    - F_RL_2（离线保守防崩）：`[Top-N Encoder] -> CQL`
      - 逻辑：针对完全离线（Batch RL）场景的特调，通过强保守值函数约束控制网络对没见过的市场状态盲目外推。
  - **【高阶混合异构层组 (Mixed Ext & Advanced Topologies)】**
    - F_Mix_1（跨资产交互）：`TCN + TFT -> SAC`
      - 逻辑：前端用 TCN 抓个股时间维特征，后端用 TFT (Temporal Fusion Transformer) 筛出宏观关联度。
    - F_Mix_2（多分辨率整合）：`TCN + PatchTST + iTransformer -> PPO`
      - 逻辑：长短周期分别提取后，统一通过 iTransformer 注入跨资产注意力，极度吃算力的大模型融合。
    - F_Mix_3（双层分解验证）：`Autoformer + iTransformer -> PPO / SAC`
      - 逻辑：利用 Autoformer 强制把行情序列剥离出“大盘趋势项”与“自身季节波动项”，然后再分别喂给注意力网络。
  - **【前沿 Diffusion RL 探索组 (Diffusion-based RL)】（强烈建议实盘前主攻）**
    - F_Diff_1（生成式多峰）：`[Top-N Encoder] -> Diffusion-QL`
      - 逻辑：利用扩散模型的多步去噪，生成最稳健的多峰组合权重，抵抗市场极端尾部风险。
    - F_Diff_2（混合交互生成）：`[Top-N Encoder] + TFT -> Diffusion-QL`
      - 逻辑：前端单票表征融合 TFT 提取的跨资产注意力后，再交由 Diffusion-QL 应对极端尾部相关性破裂，是最完美的生成式混合形态。
    - F_Diff_3（保守稳定抽取）：`[Top-N Encoder] -> IDQL (Implicit Diffusion Q-Learning)`
      - 逻辑：用 IQL 的底层框架进行极度稳健的在轨策略抽取，兼顾保守外推与强大的策略表达力。
    - F_Diff_4（低延迟交互扩散）：`[Top-N Encoder] + iTransformer -> EDP (Efficient Diffusion Policies)`
      - 逻辑：为了缓解传统 Diffusion 模型推断极慢导致回测漫长的痛点，采用高计算效率生成网络并结合 iTransformer 跨变量交互。
  - **【终极集成兜底组 (Ensemble)】**
    - F_Ensemble：`[TCN-SAC, PatchTST-SAC, Mamba-SAC] -> Early/Late Ensemble`
      - 逻辑：三足鼎立。用三大流派极度不相关的底层决策投票防黑天鹅，仅在单策略方差过高时被动启用。
- C3（当前不进主线报告）
  - `Late Fusion/Ensemble` 仅在单策略明显不稳定时作为补救实验，不进入首轮主报告

#### D. Agent 最小落地步骤
> 核心执行步骤已合并至文档末尾 **「14. Agent 核心开发与落地里程碑」**。

#### E. 强制 OOP 接口封装 (Mandatory OOP Design)
为了防止代码膨胀为极其耦合的“意大利面条式脚本”，所有深度学习特征抽取器与强化学习中枢必须严格遵循面向对象 (OOP) 编程规范：
1. **模型定义 (DL Backbones)**：所有在 `src/models/` 中的时序/交互模块必须继承 `torch.nn.Module`。前向传播 (`forward`)、参数初始化 (`init_weights`)、以及 Mask 注意力屏蔽逻辑必须封装为类属方法，严禁在主训练循环脚本里直接做复杂的张量拼接。
2. **强化学习中枢 (RL Agents)**：当引入并包装 `stable-baselines3` 或 `tianshou` 层时，必须在 `src/rl_agents/` 中抽象出统一的 `BaseTradingAgent` 类，对外暴露 `train()`, `predict()`, `save()`, `load()` 等极简标准 API。
3. **环境适配 (Envs)**：Gymnasium 核心类的主循环必须严格隔离逻辑（例如单独成法 `_calculate_nav`, `_apply_corporate_actions`），极度保证单测针对具体类方法（methods）的覆盖率。

### 7.5 PatchTST / Mamba / Transformer 变种（优先级）
- `PatchTST-Supervised`：监督学习直接训练，先做主线对照
- `PatchTST-Self-Supervised`：先预训练再微调，适合小样本或跨市场迁移
- `Mamba`：通用 SSM 基线
- `TSMamba`：时间序列导向 Mamba 变体（Mamba 仅保留这 1 个扩展分支）
- `Autoformer`：序列分解 + 自相关机制，适合趋势/季节结构

### 7.6 逐模型关键提示（必须检查）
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
- 注意力类结构必须配 causal mask；缺失资产必须 availability mask
- **【强制约束】时间位置编码 (Positional Encoding)**：凡是包含注意力机制 (Attention) 或对时间序列进行 Token 化的架构（如 PatchTST、iTransformer、TFT 等），**默认强制使用可学习的绝对位置编码 (Learnable Absolute PE，即 `nn.Parameter`)** 添加在输入 Token 上。未来若发现泛化瓶颈或极长序列外推需求，再考虑更替为旋转位置编码 (RoPE) 等相对位置编码方式。
- 训练稳定性建议：`Pre-LN`（Transformer 系）、gradient clipping、动作熵监控
- **策略边界纪律 (Scheme A)**：PolicyHead 只输出 Logits；`long-only + simplex` 的物理合法性完全包给 Env 的执行端点 (Entmax -> Hard TopK) 来兜底闭环。
- 融合模型先单模型收敛，再融合；若收益提升不显著且换手上升，优先保留简单模型

---

## 8. 物理环境映射与回测架构设置 (Simulation & Ledger)

### 8.1 回测引擎双轨制 (E1 / E2)
本架构必须支持本地向量化回测与 QuantConnect LEAN 双引擎无缝切换，以确保“算法迭代极速性”与“实盘摩擦保真度”的兼顾。
- **E1：本地张量化回测 (Local Vectorized Backtester)**
  - **核心定位**：训练期 (Train) 和超参搜索期的唯一算力支柱。由于其极度纯净的矩阵相乘设计，支持单秒上万步的 Rollout。
  - **物理假设**：在此阶段，必须且只能默认订单全额成交，且绝不牵扯复杂的拆合股运算（由输入端提供后复权 Adj 序列来规避假摔）。
- **E2：QuantConnect LEAN 撮合核心 (High-Fidelity Simulator)**
  - **核心定位**：测试期 (Test) 验尸盲测与实盘仿真 (Paper Trading) 的不二之选。
  - **物理真值**：作为通往交易所的最后一公里，它吃的是极其肮脏的 Raw Price（裸价），必须经受真实券商规则下的滑点、碎股门槛、流动性枯竭以及繁杂的股息红利事件 (Corporate Actions) 洗礼。

### 8.2 工程模块与生命周期
- **统一算力桥接**：架构必须保留并维护专用的 LEAN 通信挂载舱 `src/trading_rl/backtest/quantconnect/`（包含 `algorithm.py`, `data_bridge.py`, `order_model.py` 等），从而保证同一个模型 `w_target` 输出可以被分别丢进 E1 和 E2 进行偏差对账诊断。
- **验证区间与走势融合**：
  在绝大多数早期快速验证和代码跑通期（MVP），我们采取一段固定的静态切分（例如 `Train 2011-2021 | Val 2022-2023 | Test 2024-01-01 至今`）。
  **但是，在最终给资方展示的 The Chosen One 模型报告中，必须严格按照 `第 9.5 节` 声明的 Walk-Forward 扩展窗口，将每一段 OOS (Out-of-Sample) 年份的针织曲线连缀拼合成一条浩长、连贯的跨越十年的真实 Test 走势！** 绝对禁止只在一段固定的静态测试集上宣称取得了优异的“盲测”。

### 8.3 数据断层切面与日内时序防爆 (EOD vs INTRADAY)
必须基于全局变量 `execution_mode` 实行两条断崖式隔绝的数据流水线，严防毫厘之差造成的未来函数泄漏：

**模式 A: `EOD` (日线收盘模式，训练场常规武器)**
- `t_obs_cutoff`: 16:00 (Observation 允许包含完整的当天日线特征)。
- `t_trade_submit`: 16:00+ (闭盘结束后的虚空静默期统一进行 Tensor 运算决策)。
- `t_fill` / `t_mtm`: 直接使用 `t日` 16:00 Close 静态价在账本内瞬间脑补结算。

**模式 B: `INTRADAY` (日内快照模式，路线C推荐实战形态与高保真引擎专用)**
- `t_obs_cutoff`: 15:45 (网络吞入的所有张量，必须且只能基于分钟线聚合而生，**严禁向它透露哪怕一瞥当天的 16:00 Close 线**)。
- `t_trade_submit`: 15:55 开始发起目标下单指令序列。
- `t_fill` / `t_mtm`: **黄金 5 分钟成交序列 (The Golden 5-Minute Sequence)**。
  - **核心协议**：不再依赖单点价格或模拟，而是直接从 `data/intraday/raw/exec_sequence_v2.parquet` 检索 **15:55:00 - 15:59:00** 的逐分钟成交价。
  - **成交匹配**：执行引擎将订单映射到这 5 分钟内进行撮合。15:59 为“最后尝试窗口”，通常使用较大的价格容忍度以力保成交，但允许极端情况下出现执行失败（计入“现金拖累”）。
  - **碎股支持**：该模式完美支持 **Fractional Shares (碎股)**，解决了标准 MOC 订单在小账户调仓时的物理障碍。
  - **真值对账**：回测中的成交价必须与该分钟序列中的真实价格挂钩，严禁使用 16:00 的后验价格进行“脑补”撮合。

### 8.4 针对 S&P 100 / $4k 微型账户物理极限锁（Env 层）
由于我们的实盘启动账户 AUM 仅为约 `$4,000` 美元，面对覆盖 100 只标的 S&P 100 宇宙，交易摩擦（哪怕是 $0.99 保底或者按笔结算的 SEC/TAF 费用和小数位点差）也会在频繁调仓中瞬间腰斩本金。**微型账户的第一要义是：先活下去（少订单、少 churn、少执行失败），再谈 Alpha**。必须在 `env.step` 控制流中将以下参数铁网焊死：

1. **`K_live ∈ [8, 18]` (针对 S&P 100 + $4k + 碎股窄窗口执行)**：
   * 默认建议：**`K_live = 12 ~ 15`**（容错与集中度的最佳平衡点），并允许通过验证集在 8~18 内微调。
   * **三方权衡物理学**：
     * **K 太小 (<8)**：截断过于猛烈，持仓过度集中，若单票遭遇盘后/盘前财报暴雷，账户回撤不可挽回。
     * **K 太大 (>18)**：Alpha 信号被过度稀释；直接导致每日订单数与可能挂单失败的点位激增；同时，被平摊的极小金额权重会轻易被下面的惰性装甲和面值门槛卡死，导致虚假买入信号，目标永远无法完全落地。
   * **定真 K 协议**：必须在 `K ∈ {8, 10, 12, 15, 18}` 上做纯粹的 Walk-Forward (OOS) 对比测试（严控 Stage B / LEAN 测试口径）。每一维度的测试必须同时披露：① 扣除摩擦后的真实净收益/Sharpe；② 日均订单数与换手率；③ 执行失败率与未成交金额占比（衡量实际落地的 `w_hard` 与模型算出的理想靶点 `w_target` 的撕裂度）。在表现相近的参数群中，**永远选择订单更少、失败率更低的最小 K**。

2. **名单滞回缓冲条款 (持仓粘性 Hysteresis)**：
   为进一步削减底层 Churn 换手并防范撮合问题，强烈建议开启名单滞回防抖：
   * **入池 (Entry)**：必须打入前 Top-K 才允许建立新头寸。
   * **出池 (Exit)**：只有当其预测排位跌出 **Top-(K + buffer)** 才允许全额清仓卖出。
   * **推荐参数**：`buffer = 3 ~ 5`。
   * **目的**：杜绝第15名和第16名每天因为小数点后四位的分数差异频繁来回买卖换仓所引发的订单爆炸爆炸！

3. **`min_weight = 0.01` (1%)**：杜绝 AI 基于长尾效应无脑微配。单票占比若沦落至 1%（对应本金的极微小切面 $40）则直接斩杀归零。

4. **双阈值美元化惰性装甲 `rebalance_band` (极度重要！)**：
   百分比阈值由于 $4k 本金的微缩效应往往显得过于娇贵敏感。必须采用“百分比与绝对美元”的双层门控机制：
   * **公式推演**：`rebalance_band = max(band_weight, band_notional / NAV)`
   * **初始锚定**：默认推荐 `band_weight = 1%`, **`band_notional = $50`**。
   * **物理法则**：若当日目标偏位价值绝对额 `abs(w_target_i - w_hard_i) * NAV < max(band_notional, min_trade_notional)`（即微调面值小于 50 刀或极值闸门），则**立刻掐断下单指令**，保持手中持仓股数一动不动！靠躺平死守点差和按笔收费的护城河！

5. **`min_trade_notional = $25 ~ $50` (推荐初始额度)**：
   物理发单的绝对终极闸门。如果订单计算得到的美元面额微小，它不仅会几何级放大点差和碎股剥削，极其容易触发券商按单笔收费机制的主导权（如 $0.01 per order）。通过设置此下限阈值，强力打压碎步换仓的订单数量和 Turnover。

6. **T+1 交割与现金账户合规 (GFV 防御)**：
   * 美股已进入 **T+1** 结算周期（2024-05-28 起）。真实风险在于：若微型账户为 Cash Account (现金账户)，**使用未结算资金买入后又在结算前卖出，会触发 GFV (Good Faith Violation) 现金违规**，可能导致小账户被拔除交易权限。
   * **Env/Ledger 轻量级防线要求**：
     1. 记录每笔买入动作的流水 `settlement_date = trade_date + 1`。
     2. 在 `settlement_date` 之前，强制禁止（或惩罚性拒绝接单）试图对该批刚买入股票又发起卖出回转的操作，底层掐断引发 GFV 违规的导火索。
     3. 强制实施 per-symbol 的净额合并 (netting) 层审查，避免模型对同一标的产生同日内多起买卖往反的幻象。
   * *注：当前日频策略以“每日一次收盘调仓、隔夜持有”为主阵脚，此轻量拦截锁已足够覆盖主线合规风险；若未来演化出同日内多次调仓下单体系，必须将此账本防线直接拔高升级为严谨的 settled_cash / unsettled_cash 日内并联双池模式。*

7. **资金流优先级 (Priority Sequencing) 物理时序保证**：
   - **核心约束**：由于 $4k 本金极低且涉及碎股，系统必须通过 **“先腾地方（卖）、后按需入座（买）”** 的指令序列。
   - **逻辑**：在 `rebalance` 逻辑中，必须优先执行 **权重大幅下降（Reduce/Liquidate）** 的卖单，以归还流动性现金。随后再根据释放出的现金池执行 **权重上升（Increase/Open）** 的买单行为。
   - **目的**：通过腾挪出的现金最大化释放购买力，防止因单向买单先行导致的“现金不足/保证金拒绝”虚假执行失败。该逻辑需在 LEAN Algorithm 中硬性编码。

### 8.5 温度双旋钮与执行诊断标尺
在 Scheme A 中，Policy 吐出的原始偏好必须经过双层软硬放缩（Scale）来控制它的激进程度。为了保证消融实验控制变量的绝对清白，必须在跑通 MVP (阶段1) 后使用一个极小的网格联合搜索标定这两个参数配置，并在进入宏大的对比测试 (阶段2) 时**将其作为常数永动机双双锁死**（否则绝对无法归因测试集的性能衰减是因为网络结构不好，还是因为温度不对导致截断过度）：
- **`logit_scale` (特征头锐化温度)**：控制个股之间的相互挤压烈度。`logits_stock = a_t_stock * logit_scale`。(如网格 $\in \{5, 8, 12, 15\}$)
- **`cash_scale` (现金保留温度)**：衡量大盘深渊时刻全面转投现金的怂缩敏锐度。`w_cash = torch.sigmoid(a_t_cash * cash_scale)`。(如网格 $\in \{1, 3, 5\}$，允许与 logit_scale 联合配置校准)。

与此同时，强制系统每日在 Logger 端抛出执行评测留下的无声流血瘢痕。**要求严格区分计算 Soft (模型意图) 与 Hard (真实物理) 的双向语义统计指标，杜绝同一语义不同口径下的重复打底歧义**：
- **TopK 保留质量 (mass_topK)**：`sum(topK(w_soft_stock, K_live))`。越大越好，力保原始网络思考动能 $\ge 0.90$ 生死线。
- **软分布意图分散度 (N_eff_soft)**：`1 / sum(w_soft_stock^2)`。单独基于 `w_soft`（或硬截断之前的未执行目标分布）计算。只具备一种诊断意义：衡量系统在截断之前主观构思的“向宽分散投资的潜能意愿”。
- **硬落地物理集中度 (HHI_hard)**：`sum(w_hard^2)`。只基于碾压进市场底层后历经被拒单、满额度门槛过滤等物理事实强行沉淀出来的持仓占比计算（含现金流积压）。仅具备一种诊断意义：衡量“系统真实落地满城物理防线后，实际上所暴露的最凶险的现金拖累版块聚拢度”。
  *(注：如果日志内同时配置了抛出 N_eff 与 HHI 监控面板，必须在描述上明确宣告两个切面的 Soft/Hard 倒数关联，切断模型审阅人将其看作毫无相关的重叠统计项带来的分析谬误。)*
- **【核心日志建议】同时抛出对比**：**必须同时记录 `N_eff_soft`（基于 `w_soft`）与 `HHI_hard`（基于 `w_hard`）**，用于直观区分“模型想分散”与“落地后真实集中/现金拖累”。
- **截断偏差 (Truncation_gap)**：`||w_target - w_soft||_1`。这是虚拟意图被强制斩断的无声痛楚。
- **执行滑移 (Execution_slip)**：`||w_hard - w_target||_1`。这是从理想走向券商账单后，因为滑点、拒单和面值门槛所受到的客观物理霸凌 (Sim-to-Real gap)。
- **边界抖动 (Jaccard)**：每日 TopK 集合的迁移距离。必须时刻压制，向高频死亡换手说不。

### 8.6 实证交易成本体系 (Moomoo US / 碎股)
基于我们的微缩账户所挂靠的美国规则，默认搭载 Moomoo 的摩擦齿轮建模法则：
- `commission`: $0 (美股)
- `SEC fee` (仅对卖出征收): 依法规为 `0.0000278 * 面值`, min $0.01；（**自 2025-05-14 起为 0**，但必须在配置档中保留开关机制以防未来再度倒车调整）。
- `TAF` (仅对卖出征收): `$0.000195/股`, min $0.01, 最高收 $9.79。**请严密注意，哪怕由于 `K` 过大导致只卖掉一丁点碎股，只要它发起了一笔卖单订单，这个 `min $0.01` 加上买单可能碰到的滑点，就会在数百笔小微频切换仓中化身吞金巨兽！这也是设置 `rebalance_band / min_trade_notional` 极度遏制小额订单数的核心物理背景。**
- `Slippage`: 
  - **阶段 A**：采用常量 BPS 滑点快刀斩乱麻（如设定 `c_tc = 0.0005`，即万分之五的手续费加滑点重罚）。公式为：`slippage_t = c_tc * turnover_dollar`。**【建模注意】** 纯 bps-only 成比例缩放模型对于小微订单容易高估容忍度，低估实际成本，因此在文档和架构意识层面，必须留有 “per-order floor (单笔保底滑点成本)” 的前瞻性扣罚思想余粮。
  - **阶段 B**：实盘模拟前再接入真实量能约束，尤其要重点考虑碎股所遭遇的买卖 spread 劣势会导致滑点模型存在惩罚性翻倍。
- 本地引擎 vs LEAN：年化收益差异、换手、回撤偏差需出对账报告
- 偏差阈值建议：关键指标绝对误差不超过 10%（超阈值需定位原因）
- Test 阶段以 LEAN 结果作为最终报告口径，本地回测不得替代 LEAN 主结论

---

## 9. 调参与实验协议

### 9.1 原则与定榜机制 (RL Checkpointing)
- 分层调参：先环境，再模型，再算法。
- **训练环境松弛化选配 (T1/T2)**：为了使 PPO/SAC 等标准 RL 在早期更易学习目标表征地貌，不被极度苛刻的较小 $K\_live$ 门槛连杀，允许在训练阶段开放松弛口径。如选用 **T1选项**（仅用 Entmax 软分布生成 Reward）或 **T2选项**（Warmup 期间用极大宽容的较大 $K_{train}$ （如 $2 \times K_{live}$ 或 30））。
- **soft→target→hard 漂移控制协议（Curriculum / 对齐法）**：训练期允许 $K_{train} > K_{live}$，但必须做 Curriculum 退火：$K_{train}$ 逐步退火到 $K_{live}$；在评估与 Test 环境中均必须采用 Hard-only（即 `w_target`/`w_hard` 口径）作为最终排名依据，确保训练与测试闭环一致，避免“训练看起来好但落地很差”。
- 禁止在 test 上调参，每组至少跑 3~5 个固定随机种子。
- **定榜铁律 (Checkpointing & Eval Hard-Only)**：绝对禁止依靠底层网络单纯的 RL Loss 虚降来触发回放模型保存。
  - 必须设定一个 `eval_freq` 监控点，定期执行 **确定性回测 (Deterministic Rollout = True)** 遍历验证集全貌。
  - **全硬执行严查门控 (Eval Hard-Only)**：无论你在训练期 (Train) 何等松弛（T1/T2），整个验证归因流程用于评估的 `val_sharpe` 动作，**一律只准先经过评估级的硬截断 `Hard TopK(K_live)` 形成精准的执行目标 `w_target`，然后将其全部扔进叠加了 `band / min_weight / min_notional` 物理门阀过滤的账本中强行撮合。最终真正用于计算净值并打分的，必须是经历客观摩擦残留下的真实物理口径 `w_hard`！** 所有蕴含试探成分且未过账本摩擦检验的软分布或理想目标，绝对禁止流入早停门限。
  - 仅当此纯净条件跑通录得的 **投资组合夏普比率 (Val-Sharpe) 或全区间 累计净值** 出现新高值，系统才可以安全替换记录点并储存 `Best_Model.pth`。

### 9.2 优先调参项与锁定期 (Env First!)
环境层面的调校，本质上是重塑 RL 所处的物理生存空间。**如果在一开始任由环境参数与网络参数同时游离，你将永远无法归因收益的衰减是因为网络坍塌，还是因为物理摩擦（K太大/Band太宽）把资金耗干。**

**【强制红线】：必须先独立打通 Env 层的参数锁定！**
在正式让 18 组骨干网络模型铺开盲跑（阶段1大比拼）之前，必须先选定**唯一架构（如最原始的 TF-Mixer 或简版 MLPs）**作为探路卒，在这套“固定网络模型”下，使用全量 Train + Val 交叉数据口径进行如下探寻，并锁定基准：

1. **`K_live` 与 `rebalance_band` 联合标定**：
   * 网格举例：`K_live ∈ {8, 12, 15, 18}`，`band_notional ∈ {$10, $30, $50}`。
   * 必须在严格的 Stage B (LEAN/Raw 价) 的 Walk-Forward 滚动集下观测 `净资产 / Churn / 失败率` 这“不可能三角”。
   * 选出并锁定能活下去的稳健参数对（宁可牺牲账面理论收益，也要压住订单数与滑点）。
2. **`logit_scale` 与 `cash_scale` 的温控标定**：
   * 在固定上述物理规则后，扫描 `logit_scale ∈ {5, 8, 12, 15}` 与 `cash_scale ∈ {1, 3, 5}`。
   * 查看它在长尾熊市（如 2018 / 2020）遭遇深潜时的保命效果。

完成标定后，这两个大类的物理尺度立刻写死！进入后续各大架构比拼和网络超参进化时，**Env 层规则永远定格，成为全阵列赛马的固定跑道**。

### 9.3 Backbone 架构与内源超参搜索
- 环境锚定后，各大 Backbone 开始入场。调优分为：
- 第一阶段：随机/网格小范围搜索网络超参（`L`, hidden dim, learning rate）。
- 第二阶段：Optuna/贝叶斯优化聚焦优区间。
- 每个 trial 固定落盘：配置、种子、指标、净值图、换手、成本、回撤。

### 9.4 实验筛选与迭代协议

#### A. 淘汰与评分机制（针对 18 组首轮矩阵）
1. **硬约束门槛 (Hard Gates)**：
   - `MaxDD > 预设绝对阈值 (如 20%)` -> 淘汰
   - 跨种子极大极差 `CV(Sharpe) > 0.5` -> 淘汰
   - `Turnover > 容量上限` -> 淘汰
2. **极简排名积分法 (Rank Scoring)**：
   - 按 `Sharpe`, `Calmar`, `稳定性 (1-CV)` 进行绝对排名。
   - 综合得分 = `Rank(Sharpe)*0.6 + Rank(Calmar)*0.3 + Rank(Stability)*0.1` (越小越好)。
   - **优化逻辑**：大幅提升 `Sharpe` 的权重（0.6）以追求单单位风险下的绝对超额动能；保留 0.3 的 `Calmar` 防止出现“高 Sharpe 但回撤一波崩”的情况。
3. **【核心存档】矩阵级权重全保留 (Save All Matrix Best)**：
   - 为了深度的架构 Capacity 研究和未来的异构集成 (Ensemble)，首轮 18 组矩阵中 **每一个独立架构**，都**必须**在 `runs/checkpoints/best/` 下建立以其配置命名的独立子目录（例如 `TCN-Attn-EntmaxHard/`），并在该目录下独立保留其自身的最优权重。绝对不仅限于只保存全场的 The Chosen One。

#### B. 扩展流程
1. **首轮基线**：执行 18 组矩阵（统一默认基准参数，跑 3 个固定种子）。
2. **提取 Top-N**：仅提取得分最优的 1~2 个 Backbone 组合。
3. **C2 扩展**：在这 1~2 个基础模型上测试 `7.4 C2 模板`（如串联、Diffusion-QL、PPO）。
4. **唯一级 Optuna**：选出唯一的 1 个终极模型，将其作为唯一标的进行全面的 Optuna 超参搜索。禁止在 Top-N 阶段铺开搜索。
5. **微调定格**：进行一次 `c_tc` 拉扯微调，送入 LEAN 进行 Test 盲测。

### 9.5 交叉验证与防泄漏协议 (Walk-Forward / Expanding Window)

金融序列存在严重的**概念漂移 (Concept Drift)**。如果采用静态的 Train(前10年)/Val(中2年)/Test(后3年) 切分，哪怕模型在 Val 上表现优异，在 Test 上大概率也会严重衰减。必须引入严密的时序滚动验证。

#### A. 核心骨架：扩展窗口验证模板 (Expanding Window Template)
考虑到策略金融特质的强力过拟合漂移风险，滚动检验周期采取硬锁铁律：**必须以 6年 Train / 2年 Val / 2年 Test 的结构为基本框，且 Test 集始终向后滑动延伸 1年（滚滑 1Y）**。
- **Fold 1**: Train (2010-2015) -> Val (2016-2017) -> Test (2018-2019)
- **Fold 2**: Train (2010-2016) -> Val (2017-2018) -> Test (2019-2020)
- ...以此接力直到数据尽头。
*(注意：每次 Fold 交割跃迁时，测试窗口步进一步，但所有从远古起算的训练集样本仍必须一脉相传使用**单向扩展堆叠 (Expanding) 流水**而非双向滑走！以此保住历年特大型回撤暴跌的结构性深层记忆！)*

对于每一次完整的阶段性推进或发版，至少强制执行 **$\ge$ 3 个并行随机种子组**测算极限偏离！所有结果必须在表格对齐比兑 5 维护城河：**整体收益走势 / 年化最深回撤 / 资产换手效率 / 成本吞噬占比 / 持仓高度集中度**。必须叠加附带 `2倍恶化/5倍极寒` 的双重滑点交易成本摧残验证，仍然爬过盈亏平衡线的流派始可过审！

#### B. 应对 Sim-to-Real 漂移的核心对策 (Train/Val/Test 闭环一致性)
由于我们在 Test 阶段引入了 Raw Price 和复杂的拒单摩擦池，而 Train 阶段为了速度常常使用后复权（Adj）与简化的撮合假设，这中间的缝隙正是策略“见光死”的头号杀手。为此，必须在工程上强制执行：
1. **统一权重流转拓扑**：训练期（Train）与验证期（Val）**也必须**完整走完 `w_soft → projection → w_target → ledger → w_hard` 的物理闭环流水线！哪怕训练期的执行环境（Ledger）只是一个简化的“必定全额成交”的无摩擦账本，也绝不允许让 Actor 网络直接把 `w_target` 作为下一期的观察输入。
2. **正视近似红线**：在纯理论训练期，我们可以容忍 `w_target ≈ w_hard` 作为极大降低运算开销的替代方案；但必须在文档乃至心中时刻拉响警报：**一旦进入 Test 阶段，`w_target != w_hard` 将是常态**（满仓打满必然伴随碎股余款拖累）。
3. **【可选增强】摩擦噪声注入**：为了让网络本身长出抵抗执行失败的抗体，可以在 Train 阶段的 `step()` 执行器中，人为**随机注入执行失败/部分成交/大幅滑点的噪声假象**（例如以 5% 的概率把某只股票的 Target Weight 强行只成交一半），以此训练 Actor 适应 `w_hard` 与预期严重脱轨的逆风盘面（先不考虑）。

#### B. 分阶段实景运用
- **阶段一：海选过滤期 (Validation 选秀)**
  - 用 Fold 1~4 的 `Val` 区间结果，计算各大架构矩阵的 `S_balanced` 和 `S_robust`（重点考察在 2018 缩表、2020 疫情不同 Regime 下的一致性）。
  - 用此结果选出 Top-1~2 唯一大基座。
- **阶段二：孤注一掷与终极调参 (Optuna 收敛)**
  - 将海量的 Optuna 试验倾注于这 Top-1 终极模型。
  - Optuna 的目标函数 (Objective) 是最大化模型在 **所有 Fold `Val` 区间打分均值**（或最小化方差）。
- **阶段三：最终验尸盲测 (Walk-Forward Test 拼接)**
  - 取出 Optuna 调优后的 The Chosen One 无脑跑过一遍全 Fold。
  - 截取每个 Fold 的 **`Test`** 预测曲线，顺次**真实拼接**成一条 2018~2024 的贯穿净值流。
  - **这一条纯粹的 Out-of-Sample 拼接 Test 净值，才是向投资人出具的最后报告，严禁根据此曲线做任何一次参数回退！**

### 6. 实盘换股与增量微调法则 (Retraining Protocol for Universe Drift)
对于 S&P 100 等成分股动态调整的指数，在实盘运行中会面临 **宇宙漂移 (Universe Drift)**。严禁因为成分股的进入而重置 `N_max` 或者进行全量重训。
- **日常免疫**：依赖 `Universe Slot System` 的 `availability_mask`。对于被踢出指数的股票，其掩码置为 `0`，模型最终输出权重必受 `-1e9` 压制而归零（释放资金回流现金），模型也无需感知或重训。
- **新股分配与微调 (Rolling Fine-Tune)**：请严格参照 **6.3 Universe Drift SOP** 的步骤行事。分配新空槽激活后，如非必须，不必立刻重训。
  - **可选的局部解冻**：若选择微调，**必须冻结 (Freeze)** 底层的 Backbone（时序特征抽取器，如 Mamba/TCN），仅解冻最后的 **Policy Head (动作打分头) 和 Critic 网络**。使用最近 1-3 年的最新窗口数据，以极小学习率微调 (Fine-tune) 数个 Epoch 即可。这能让决策层快速自适应新加入 slot 的个体特征偏差，同时保全长周期的量价时序直觉。

---

# Part IV: 工业级架构与工程实践 (Production Engineering)

## 10. 工程目录与配置规范 (Production Engineering)

> 此目录树为 Agent 开发的第一基石。命名已对齐生产级 Python 项目标准。
> **分布式文档协议 (Decentralized Documentation Protocol)**：为了保持本架构文档的宏观纯洁性，《ARCHITECTURE.md》仅作为战略宪法（定义数学口径、环境边界、模型矩阵）。任何过于具体的实现级伪代码、框架 API 用法（如 LEAN 的订单构建逻辑、Gymnasium 的底层重写细节），**必须**下放到对应的功能模块内作为独立指南存放（例如 `docs/LEAN_GUIDE.md` 或是 `src/envs/ENV_GUIDE.md`）。Agent 编写模块前必须寻找并阅读该模块专属的指南文件。

**Codex 无人值守运行手册（强烈建议）**：当进入 Phase 3（自驱调参）或 Phase 4（LEAN 落地）后，不要依赖 Codex 会话的“上下文百分比（xx% left）”去记住项目细节；请按 `docs/CODEX_AUTOPILOT_RUNBOOK.md` 的规范，将长期记忆与进度写入 `AGENT_STATE.md` 与 `runs/`，并用 Context Pack + Agent Loop 实现“单任务、小改动、可验收、自动提交”的无人值守迭代。

```text
project_root/
  ARCHITECTURE.md        # [强制] 战略宪法、数学模型与架构总纲
  AGENT_STATE.md         # [强制] Agent 的进度断点、任务栈与状态日志
  docs/                  # 文档与研究笔记（各模块开发指南/口径宪法）
    LEAN_GUIDE.md        # LEAN 执行/仿真/实盘口径（Phase 4 必读）
    MODEL_ZOO.md         # 模型清单与 Optuna 调参靶点（Phase 3 必读）
    CROSS_ASSET_MIXER.md # 截面 Mixer 与 mask 契约（必读）
    CODEX_AUTOPILOT_RUNBOOK.md # Codex 无人值守：Context Pack + Loop + Stop/Kill switch
  conf/                  # Hydra/OmegaConf 配置簇
    data/                # 数据集路径、标准化窗口、价格提取口径
    env/                 # 交易成本、滑点模型、环境交互
    model/               # Backbone (TCN/Mamba) 与 Head 配置
    train/               # 训练策略、RL 算法超参、Checkpoint 判定规则
    bt/                  # 本地回放引擎与输出报告
    exec/                # QuantConnect/Live 部署参数
  data/                  # [已就绪] 离线预处理完毕的所有底层资产数据
    base/                # S&P 100 基础成分股与 OHLCV (adj/raw)
    features/            # 宏观特征与衍生特征 (macro)
    benchmark/           # ^OEX 与 OEF 交易可达基准
    intraday/            # 日内快照与执行序列 (15:45/15:58)
    lean/                # LEAN 专用的拆股与分红因子
    backups/             # 归档数据
  src/
    envs/                # S&P 100 核心强化学习环境 (EOD/INTRADAY)
    models/              # 神经网络架构 (Encoders, Mixers, Heads)
    rl_agents/           # SAC, PPO, Diffusion-QL 等优化器与经验池
    backtest/            # 本地向量化回测与 QuantConnect 桥接
    utils/               # 日志、多线程、监控工具
  tools/                 # 自动化工具（Context Pack / Agent Loop）
    make_context_pack.sh # 生成最小上下文包（避免上下文爆炸）
    run_agent_loop.sh    # 无人值守迭代循环（含 STOP kill switch）
  scripts/               # 入口节点 (run_train.py, run_bt.py)
    codex_autopush.sh    # Codex 改代码→pytest→commit→push（建议走新分支）
  tests/                 # [强制] 单元测试 (TDD 基座)
  runs/
    logs/                # [强制] 运行日志追踪，阶段试跑输出
    checkpoints/         # 模型权重目录
      best/              # 仅保存全生命周期内 Val 分数最高的 Best_Model.pth
      periodic/          # [强制] 定期保存的历史/末期切片权重 (如 Epo_10, Epo_20)，为后续离线归因与重用保留研究价值
```

### 10.1 Config 设置规范（必须）
- 配置系统：统一使用 `Hydra/OmegaConf`（或等价分层配置系统）。
- 配置分层：`base -> data/env/model/train/bt/exec -> experiment override`。
- 配置拆分原则：
  - `conf/data/`：数据集路径、交易日历、Universe 映射、标准化属性、价格口径。
    - 价格口径必选：`price_mode_train`（阶段 A/B 均 `adjusted`）。
  - `conf/env/`：动作约束、reward 系数、调仓频率。
    - 成本口径必选：`cost_profile`（如 `moomoo_us_resident`）、`taf_mode`。
  - `conf/model/`：架构组件 (Backbone, Fusion, Head) 及位置编码。
  - `conf/train/`：**【RL 设置与校验铁律】**。不仅包含 SAC/PPO 参数，必须硬编码保存判定闸门：
    - `eval_freq`: 间隔步数执行验证集回放。
    - `checkpoint_metric = "val_sharpe"` (严禁用 Loss 触发 EarlyStop)。
  - `conf/exec/`：包含 `execution_mode: EOD_MOC / INTRADAY_1545_MOC` 以及定级实盘参数。
- **交易成本版本控制（必须配置化）**：
  - `TAF` rate/max 费率等监管要求以 `FINRA` 为准；但 `min_fee` (最低佣金) 与取整逻辑必须以 `broker` (如 Moomoo/IBKR) 对应的规则为准。两者均由 `fee_schedule_file` 配置管控，严禁在代码中写死交易费率（如 `0` 平台费往往是短期活动）。
  - 每次运行必须包含 `fee_schedule_id` (例: `Moomoo_US_2025_08`) 并在 `run_manifest` 中固化。
- 每次运行必须固化以下字段到 `run_manifest`：
  - `run_id, seed, git_hash, data_version, config_hash, model_signature, fee_schedule_id`
  - `train/val/test split placeholder`, `cost/slippage setting`, `benchmark`, `fee_schedule_version`
  - `price_regime, price_mode_train, price_mode_bt, price_mode_exec, lean_data_normalization_mode`
- 强制校验：
  - 禁止未声明字段静默注入
  - 配置冲突（如 `k_target > N`）在启动前直接报错
  - 阶段A 强制：`price_mode_train=adjusted` 且 `price_mode_bt=adjusted`
  - 阶段B 强制：`price_mode_train=adjusted` 且 `price_mode_bt=raw` 且 `price_mode_exec=raw`
  - 关键字段缺失（如 `transaction_cost_bps`）禁止训练启动

### 10.2 OOP 模块化与代码规范 (强制张量签名)
- 目标：**避免 Agent 瞎写逻辑导致维度崩溃，模型可插拔、融合可组合、训练/回测可复用**
- 核心接口要求（必须继承基类，且必须满足以下 Python 类型和 Tensor 形状定义）：
  - `BaseTemporalEncoder(nn.Module)`：`def forward(self, x: Tensor[B, N_max, L, F]) -> Tensor[B, N_max, D]`
  - `BaseCrossAssetMixer(nn.Module)`：`def forward(self, h_fused: Tensor[B, N_max, D_fused]) -> Tensor[B, N_max, D_out]`
  - `BasePolicyHead(nn.Module)`：`def forward(self, h_out: Tensor[B, N_max, D_out], w_prev: Tensor[B, N_max+1]) -> Tensor[B, N_max+1]`
  - **【核心维度缝合机制：Cash Logit / Cash Token】**：Backbone 输出的 `h_out` 默认只覆盖股票腿（`N_max` 维）。为了满足 Gym 的固定动作维度 `(N_max+1,)`，PolicyHead 必须负责额外产生并且**必须输出整齐的 1 维附加专属列**来充当 **cash logit**，并与股票 logits 拼接成最终张量 `logits ∈ R^{B×(N_max+1)}`：
    - **【硬红线】状态依赖 (State-Dependent)**：现金部分的逃生与避风量级配平偏好判断决斗不能只由模型层静态参数给出。必须受控于特征提取管线回传的市场状态 (Observation / Macro Context)。现金偏好决策禁止作为不受条件反转而静态的铁块定式。
    - **合法输出形式**：可指定 PolicyHead 必须显式输出维度为 **N_max + 1**（内部分离出表征市场水位的特征与个股股票组合），或单独接出一截基于全场大类特征生成的小型截面网络来实现动态对标提取（如 `cash_logit = head_cash(h_global)`）。若强行使用常量静态参数 `self.cash_bias = nn.Parameter(torch.zeros(1))`，它将被勒令**只能作为全局偏置 (Intercept)**去起效：即推断流必须是 `cash_logit = f_cash(obs) + cash_bias` 的挂接模式，而不得粗暴代替剥夺神经网络状态感知的 `f_cash(obs)` 行动权。
    
    **重要纪律（方案A）**：PolicyHead 的输出到此为止，永远只准许单纯输出 `N_max+1` 这条通道截面；而此后所有涉及到 `entmax/topK/min_weight/band/...` 范畴内所有的权杖强制都归属于 **Env-side Execution Mapping** 管控，统一在 `env.step(a_t)` 内部结算而持平各运行回测口径。禁止违纪在 PolicyHead 里逾矩操控软归一或硬断头。“现金比例的定夺大权在被 Env 强制截流后统一拉取 cash_logit 通过 sigmoid(cash_logit * cash_scale) 推送至 [0,1]，在此之后 TopK 镰刀才能去收割仅剩的纯股票腿版面。”
  - `StockEnv(gym.Env)`：
    - `step(action_t: np.ndarray) -> tuple[dict, float, bool, bool, dict]`
    - **【致命漏洞警告】：时间对齐防泄露**！在计算 `reward_t` 时，其底层数据必须只使用 $(Close_{t+1} - Close_t) / Close_t$ 等价涨幅，但 **绝对禁止** 将 $Close_{t+1}$ 泄露进下一步分配的观测 `obs_{t+1}` 的历史计算窗口中！
  - `RLAgent`：统一 `update/sample_action/save/load`
  - `BacktestEngine`：统一 `run/evaluate/report`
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
  - 关键路径必须可追踪日志（数据版本、模型签名、训练状态、回测配置）

---

## 11. 统一评估输出（必须）

必须输出：
- 年化收益、年化波动、Sharpe、Sortino、Calmar、Max Drawdown
- 平均换手、交易成本占比、真实持仓集中度风险敞口暴露（明确搭载 HHI_hard 与 N_eff_soft 双切面）
- 相对 `^OEX` 的超额收益、信息比率、beta、相关性
- 分市场阶段切片（2008、2020、2022 等）

必须生成图表：
- 组合净值 vs `^OEX`
- 回撤曲线
- 换手与成本时序
- 持仓集中度时序

---

## 12. 生产级工程最佳实践 (Engineering & MLOps Best Practices)

*本节专门为后续将要实弹编写代码的 Agent 提供底层防坑指南与工程建议，确保写出的系统不仅能跑通，而且不崩、不卡、绝对可溯源。*

### 12.1 MLOps 追踪系统与版本胶囊
- **工具建议**：使用 `Weights & Biases (Wandb)` 或 `MLflow` 作为贯穿全生命周期的控制台。
- **强制打点**：除了记录 Loss，必须记录每个 epoch 的 `reward_t`、`turnover_rate`、`MaxDD` 以及 `w_i` 的均值稀疏度分布（极其重要，用于观察 Actor 是否产生持仓死锁或塌陷为 1/N）。
- **版本胶囊**：每次训练启动时，代码需自动抓取当前 `git commit hash` 和超参 Config 树，作为一个强绑定的 Manifest 随 `Best_Model.pth` 一同存放。

### 12.2 极限算力压榨：并行与底层加速 (Acceleration & GPU/CPU Profiling)
- **PyTorch 特性榨取**：在最终炼丹阶段（特别是 Mamba/Transformer/Diffusion 等庞大计算图），要求 Agent **强制利用** PyTorch 2.x 的 `torch.compile(mode="reduce-overhead")` 或 `CUDA Graphs` 机制极大缩减框架开销。此外，技术指标与底层张量的拼接应全量沉入 GPU 运算。
- **环境计算科学加速 (Numba/Vectorization)**：因为 Env 是纯 Python 代码，涉及到复杂的成交撮合与账本递推（特别是几十只持股加上按笔收费/碎股结算）时，**绝对禁止**随手写慢速的原生 `for` 循环。对于数值热点逻辑，必须挂载 `@numba.jit(nopython=True)`，或坚决改写成 Numpy/Polars 纯矩阵向量化（Vectorization）操作。遇到耗时毒瘤，直接上科学计算外挂！
- **RL 环境提速 (Multiprocessing)**：必须利用 SB3 / Tianshou 提供的 `SubprocVecEnv` 或者 `ShmemVecEnv` 开启多核并行环境收集经验，打破金融环境单进程 CPU 执行极慢的瓶颈。对于 `N_max=192` 的庞大观测构建，建议进程数直接开满物理核心的 80%。
- **OOM 内存爆破防御**：金融特征集常被全量装入内存供环境抽取。**若开启并行，必须使用 `共享内存 (Shared Memory)` 或 `Numpy Memmap` 来管理巨大历史矩阵**，严禁在每个子进程内独立 Copy 发送完整行情字典，否则极易导致服务器 RAM 瞬间枯竭被内核 Kill。
- **PyTorch Dataloader**：若使用离线 RL（如 Diffusion-QL），必须启用 `pin_memory=True` 并在 `num_workers` 上做最优权衡，不要堵塞 GPU IO 队列。

### 12.3 全局随机性控制 (Deterministic Reproducibility)
为确保 `18 组矩阵` 的实验拥有不可辩驳的公平对比性，全局种子的锁定绝不止是 `torch.manual_seed()`。
- **全系锁定**：必须封死 `numpy.random`, `random`, 以及 `gym_env.action_space.seed()`。
- **CUDA 封印**：在主训练脚本顶部，强行声明 `torch.backends.cudnn.deterministic = True` 与 `torch.backends.cudnn.benchmark = False` 以对抗 GPU 底层算子调度引起的最末位小数不确定性微扰。

### 12.4 健壮的训练早停与多级模型保存 (Checkpointing)
- 强化学习的 Loss（尤其是 Critic MSE Loss 或 Actor Policy Loss）**绝对不能直接表征模型实盘好坏**。
- **最优截断标尺 (Best Model)**：必须配置自定义的模型评估回调（如 `EvalCallback`），**只在严格的确定性模式下（`deterministic=True`，关闭所有探索噪声）** 对验证集进行完整前向遍历推演。只有当 `Val_Sharpe` 或 `Cumulative_Return` 等核心指标录得新高时，才允许覆写 `checkpoints/best/Best_Model.pth`的唯一闸门。
- **历史周期切片库 (Periodic Checkpoints，极高研究与复用价值)**：千万不要只存一个 Best Model！强化学习即使在 Val 验证集上阶段性得分下降，其在特定迭代末期学到的某段特征表达（如对长期震荡的抗性或过拟合边缘的特征）在以后做 Ensemble、特征提取研究或 Offline RL 重用时都有极大意义。**强制要求**：Agent 在编写训练循环或回调时，每隔固定步数（或每个 Epoch 结束时），必须在 `checkpoints/periodic/` 目录下独立保存带有明确后缀的参数切片文件（如 `model_epoch_50.pth`、`model_final.pth`），将其作为离线研究的“知识化石”保存下来。

### 12.5 环境端侧代码瘦身与防内存泄漏
- **防 Pandas 指数级卡顿**：RL 环境被调用的频率极高（一次训练几百万步）。**绝对禁止在 `env.step` 里使用 `pandas.DataFrame.append` 或 `concat` 记账！** 这会导致 $O(N^2)$ 的指数级灾难卡顿。状态机的流转追踪必须预先分配好固定长的 Numpy Array，或退而求其次使用 `collections.deque`。
- **状态不越权**：每个 Step 返回给 Agent 的 Observation 除了用作前向计算外，切不可在其内部持有对环境全局 mutable state 的引用，防止被外部库意外改写污染底座账本。

### 12.6 代码复用性与极高鲁棒性门控 (Robustness & Reusability)
- **强类型系统 (Typing)**：由于 Python 是动态语言，在写核心交易逻辑与计算图时，Agent 必须默认开启最严格的类型控制。所有模型 `forward` 及业务类方法必须配有明确的类型签名（如 `def forward(self, x: Tensor) -> Tensor:`），以此配合 IDE 和 Mypy 静态推断，扼杀张量 Shape 对齐错位引发的“幽灵报错”。
- **防御性编程 (Defensive Programming)**：金融数据极脏极易发疯。除了前文要求的“Zero-Padding”，要求 Agent 在运行时流程里密集埋设 `assert` 和 `try-except` 物理屏障。例如：每天检查 `abs(w_target.sum() - 1.0) < 1e-5` 是否严格闭合，一旦检测到内部出现 `NaN` 梯度或无来由的收益暴增，立刻熔断抛出 `ValueError` 并终止训练。坚决阻止“模型喝了烂数据变傻，却还静默吐出虚假最优解”的系统级惨案。
- **高阶跨端复用性 (Decoupling & Modularity)**：拒绝复制粘贴的面条代码。数据特征管线 (`FeatureExtractor`)、环境摩擦物理引擎 (`Ledger/Broker`) 与算法大脑 (`PolicyAgent`) 必须奉行绝对的面向对象 (OOP) 解耦与“依赖注入”设计。你的代码结构必须保证：如果明天要把标的由美股换成加密货币，或把前端表征由 TCN 换成其它模块，只需在 Config 改一行，外围流程框架本身做到“一行不改”。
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

## 14. Agent 核心执行手册与里程碑 (Agent Execution Manual & Master Checklist)

> **【Agent 唯一启动指令】**：每次开启新会话，Agent 必须首先读取 `AGENT_STATE.md` 获取当前进度，然后严格按照下方的顺位执行下一个未完成的 Task。**严禁跳步，严禁一次性生成多个关联模块，写完一个 Python 文件必须配套一个单元测试并跑通！**

### Phase 0: 基础设施搭建 (Scaffolding & Init)
- [ ] **0.1 目录结构与 Git**：根据第 10 节在 `project_root` 一次性建立所有的 `src/`, `conf/`, `tests/`, `runs/` 目录树。立即执行 `git init` 并做 Initial Commit。**【Git 纪律】**：服务器已配好免密环境，Agent 若需提交代码，直接执行最极简的 `git add .`, `git commit -m "..."`，然后 `git push`（或 `git push -u origin branch`）即可，**绝对不要**试图去配置仓库地址、密码或 token。
- [ ] **0.2 依赖与环境梳理**：建立 `requirements.txt` (包含 `gymnasium`, `stable-baselines3` 或 `tianshou`, `torch`, `hydra-core`, `pandas`, `entmax` 等)，并安装验证环境。
- [ ] **0.3 状态注册**：在根目录创建第一份 `AGENT_STATE.md`，写明“当前进入 Phase 1”。

### Phase 1: 环境底座搭建 (Env & Normalization)
> **执行纪律**：底层数据（`data/`）已完全就位，本阶段核心是基于已有的 Parquet/CSV 构建环境，只碰 `src/envs/` 和 `conf/env/`，必须依靠 `tests/` 校验。
- [ ] **1.1 PIT 成分解析与掩码生成**：直接读取已有的 `data/base/sp100_constituents_history.parquet` 等表，严格构建 `availability_mask`，并配合历史行情生成实时的 `data_valid_mask` 与 `min_history_mask`。
- [ ] **1.2 特征转换器 (TS Normalizer)**：在 `src/envs/` 下实现强硬无未来的 rolling TS-only 标准化算子。**必须配套单测确保对传入的 `t-1` 窗口不造成泄漏**。
- [ ] **1.3 核心 Gymnasium Env 组装**：继承 `gymnasium.Env`。读取本地 `data/` 目录；根据传入的 `execution_mode` (EOD / INTRADAY / PSEUDO_MOC_FRACTIONAL) 卡准 `obs` 数据不越权；实现账本逻辑 `NAV_t` (精准扣除碎股摩擦与实盘手续费)；严格输出 5 元组。

### Phase 2: 模型库与首轮贯通 (MVP & Baseline 3x3x2)
> **执行纪律**：本阶段不得引入外部复杂 RL 调优，主攻模型前向传播和反向传播的张量对齐。
- [ ] **2.1 基础模型类编写**：严格遵守维度协议，在 `src/models/` 写出 `BaseTemporalEncoder`, `BaseCrossAssetMixer`, `BasePolicyHead`。记得 `N+1` Cash token 的拼接。
- [ ] **2.2 环境与大模型打通 Sanity Check (C1)**：跑一个随机体征的 Dummy Agent 或者 `TCN + SAC`，从头到尾完成一次 `env.step` 更新循环，确认无 `Shape mismatch` 并能打印 loss。
- [ ] **2.3 BC 预训练 (行为克隆)**：切入 MSE loss，用 `1/N` 等权基准拟合网络输出，让模型预热。
- [ ] **2.4 执行 18 组矩阵对比实验 (Matrix Run)**：循环执行定义好的 18 组骨干变体（3x3x2），将 checkpoint 规则设为验证集 `val_sharpe`，严禁启动 Optuna，使用固定默认参数扫出 `runs/logs/` 中的第一批基线战报。

### Phase 3: 优胜劣汰与大超参时代 (Top-N & Optuna)
- [ ] **3.1 提取冠军大基座**：结合 Val 表现筛掉严重回撤与换手异常项，从 Phase 2 跑完的 18 组大矩阵（**请牢记：这18组在前向阶段本就是统一挂载了 SAC 等基础 RL 算出收益的完整端到端管线**）中，提取各架构分类下的 Top 权重（例如最好的一组 TCN-SAC，最好的一组 Mamba-SAC 等）。
- [ ] **3.2 自驱型循环迭代 (Structural Auto-Iteration) 【重要】**：
  - Agent 绝不能认为“把前端 Backbone 连上基础 SAC 跑出了正收益”任务就结束了！针对提取出的 Top 架构，必须建立一轮**榨干模型上限的自驱迭代循环**：
    1. **前端表征与截面交互 超参进化**：主动开启 Optuna (或网格) 扫视该拔尖架构特有的拓扑参数（如 PatchTST 的 patch_size 及 DeepSets 的层数等）。**【必读】**：Agent 在设置 Optuna 此处边界时，必须强行参照 `[MODEL_ZOO.md](MODEL_ZOO.md)` 中 `🔥 自动迭代指南` 的 **第1部分(Backbones)** 与 **第2部分(Mixers)**，切忌按默认经验瞎搜导致 OOM。
    2. **RL 决策端高级融合试验 (Plug-and-play RL)**：将上一步“结构调配到最强”的前端骨干固定住，**尝试卸下基础的 SAC**。所有的 RL 算法在系统中必须被设计为标准的统一接口，从而允许前端无缝对接更强、更稳的高阶 RL 算法（如 PPO，或者引入 Diffusion-QL 等离线强化混合架构）。**【偏好警示】**：用户对 Diffusion 这类高阶生成式 RL 有强烈的好奇与偏好，必须重点尝试。观察能否在同样的前端下取得代差级的回撤幅度缩减。
  - **停止条件**：此自驱循环执行直至在验证集确立了 1 个具备明显代差优势且换手处于安全阀值内的终极架构 **The Chosen One (Tuned Front-End + Advanced RL)**。
- [ ] **3.3 终极炼丹：执行映射与双轨超参微调 (Final Optuna Tuning)**：
  - **【多轨护航测试纪律 (Top-2 vs Top-2)】**：为了在实盘回测中提供最硬核和充分的对比，Agent **必须**执行以下提取逻辑，组成最终的 4 强阵容：
    - 从历史池中提取 **Top 2** 的 `Encoder + Cross Asset Mixer + Diffusion-based RL` 架构模型。
    - 从历史池中提取 **Top 2** 的其他非 Diffusion 架构模型（例如综合表现最好的 `TCN+PPO` 或 `Mamba+SAC` 等）。
    - **这 4 个模型将同时进入最终的 Optuna 炼丹炉**。
  - 在 `conf/train/` 打开细粒度搜索空间。**【必读】**：这最后一次炼丹是真正的**全栈联合微调**，既不能漏掉前端结构，也不能漏掉后端执行。Agent 必须参照 `[MODEL_ZOO.md](MODEL_ZOO.md)` 中 `🔥 自动迭代指南` 的**全部 4 个维度 (1.Backbone, 2.Mixer, 3.Mapping, 4.RL Agent)**。对入围的 4 个模型进行包括但不限于 `patch_len`, `mixer_layers`, `logit_scale`, `entmax_alpha`, `learning_rate` 的致命微调，占用大算力跑全窗口交叉验证 (Expanding Window Validation)，产出各自终审的实盘参数。

### Phase 4: LEAN 部署与实盘对账 (Deployment & Live Prep)
> **执行纪律**：在启动本阶段代码编写前，Agent **必须事先找到并精读**关于 QuantConnect 的专属接口指引文档（如 `LEAN_GUIDE.md`），深刻理解 MOC 和 PSEUDO_MOC_FRACTIONAL 双轨制的 API 落盘细则后方可动工。
- [ ] **4.1 本地与 LEAN 深度对账及四模型实弹矩阵检测**：
  - 将上一步炼丹定稿的模型群推演结果灌入 `QuantConnect LEAN`，验证纯本地账本与 LEAN 官方账本的跟踪误差（< 10%）。
  - **【绝对纪律：执行四轨矩阵报告】**：接续 3.3 节的纪律，Agent 必须将 **同时炼好的 Top-2 Diffusion 架构模型** 与 **Top-2 其他架构模型**（共计 4 个）全部送入 LEAN 跑完整的全周期回测。必须出具 **四份完全独立的 LEAN 回测战报** 并存入 `runs/reports/`，从而直观验证 Diffusion 到底比其他 Top 级模型好在哪里，或差在哪里。
- [ ] **4.2 切入实盘模式 (Phase B)**：修改配置表 `price_mode_bt = raw`, 引入真实 Corporate Actions（分红、Split），执行模式切为 `INTRADAY / PSEUDO_MOC_FRACTIONAL` 碎股指令，在模拟盘开启挂机测试。
- [ ] **4.3 终极投产报告拔取 (Production Report Extraction)**：
  - **LEAN 自动打分**：在模型完全定格并跑完最后一遍全周期 LEAN 回测后，LEAN 引擎会在结果的 JSON (通常在 `results/` 下) 自动吐出极其严苛、带手续费和滑点的各种真值 Metrics (Sharpe, Drawdown, PSR，Win Rate)。
  - **强制动作**：Agent 必须跑一个脚本去解析 LEAN 的输出包，**将核心收益率曲线（Equity Curve）、各时期基准对比走势图、以及包含换手摩擦损失的完整 Metric 报表打印并保存出来**，归档到 `runs/reports/` 目录下交付审阅。绝不能让战报默默烂在磁盘里！

---

## 15. 关键结论

- 当前主基准统一到 `^OEX`，`OEF` 从强制项降为可选对照。
- 选股池以 S&P 100 PIT 成分驱动，日频执行并通过 `mask` 与 `entry/exit/pending_exit` 机制处理成分进出与数据缺失。
- 数据标准化收敛为 `TS-only` 主线与 `CS-only` 对照，不再将 `TS+CS` 作为当前主实验路线。
- 架构主范式是 Sequential Composition（时序编码 -> 跨资产交互 -> 动作头 -> RL优化），并以 `3×3×2` 矩阵先做信息量最高的对比。
- 模板口径统一为“两阶段”：首轮只跑 `单模型 sanity + 3×3×2`；`C2` 模板仅在 Top-N 阶段扩展，`Late Fusion` 不进默认主报告。
- **划时代纪律 (Scheme A)**：彻底推翻 Actor 侧的 STE/Sparse-TopK 幻觉。Policy Head 仅输出纯 Logits，所有的硬截断 (Hard TopK)、资金流约束与软稀疏化 (Entmax) 整建制下沉至 Env 物理环境层。
- 净值变化统一使用账本法（`C_t/q_t/NAV_t` 递推），成本/分红/成交失败均计入现金账。
- 价格口径采用阶段化：阶段A 训练+回测后复权先跑通；阶段B 迁移到“训练后复权、回测/模拟盘/实盘 raw”。
- 回测采用本地+LEAN 双轨，Test 阶段以 LEAN 为主；阶段B 的 LEAN/paper 结果作为实盘前主验收口径。
- 交易成本采用 moomoo 美股费率口径（含监管费时点规则）并保留滑点/费率情景压力测试。
- 回测期改为占位符，方便按后续计划灵活填写。
- 工程目录与命名已与顶级 Python 工程对齐，强制接入 `tests/` 与 `AGENT_STATE.md`。
- 新增配置分层机制，已将硬核定榜法则（`checkpoint_metric = val_sharpe`）注入验证层，彻底封杀依据 RL Loss 早停导致的灾难崩溃。
- 确立自动化纪律：要求 Agent 执行时配合 Git 自动提交版本胶囊（Commit Capsule），摆脱人类依赖，走向无人值守的流水线探索。

### 15.1 架构系统级验收清单 (Architecture Acceptance Checklist)
- [ ] `execution_mode` (EOD vs 15:45) 可无缝切换且 Env 账本逻辑高度不变（只改变输入观测的数据口径与截断时点）。
- [ ] Reward 的唯一权威定义被强制定为基于账本的 `log NAV return`（严禁重复叠加 turnover 扣费滑点）。
- [ ] Stage B 处理 Split/Reverse Split 完备，NAV 计算连续性单测必须通过。
- [ ] Dividend 入账口径被写死为 `ex-date default`，并且与 Adjusted Price 的 Total Return 计算对齐验证必定通过。
- [ ] PIT Membership schema 固化，联表生成 `availability_mask` 的机制必须单测，彻底消灭 Survivorship Bias（生存者偏差）。
- [ ] Fee schedule 实现全配置化、版本化分离，每次运行的 `run_manifest` 必定记录所用的 `fee_schedule_id`。
- [ ] 若启用 15:45 日内快照：必须包含专用的快照提纯脚本，且配备 `snapshot_close != eod_close` 防泄漏单测。
- [ ] **【槽位系统极压单测 1：Permuting Slot Order】**：若不改变 `slot_map`，仅仅打乱批量输入中 Slot 张量的对应顺序，环境及映射网络最终算得的个股分配动作也应严丝合缝地对应其打乱流转的结果 (Equivariance)。
- [ ] **【槽位系统极压单测 2：Mask 清算闭环】**：对于任何时刻 `mask=0` 的特定 slot 槽位（无论是出池、停牌还是缺失空槽），最终结算的持仓权重视为绝对为 0，并将这部分原有的资金池完全顺滑接驳推回给 Cash Position。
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
| **LEAN 专用 (LEAN Only)** | `*.csv` | `data/lean/Data/equity/usa/factor_files/` | **LEAN 拆股与分红因子文件**。基于 WRDS(2011-2024) 与 Alpaca(2025+) 混合生成。要求强语义分离（`priceFactor` 仅含分红，`splitFactor` 仅含拆股）。在 `Raw` 模式下为 LEAN 提供权威的 Corporate Actions 依据，防止账本出现“幽灵分红”。 |
| **日内数据 (Intraday)** | `snapshot_1545_adj.parquet` | `data/intraday/adj/` | **日内快照特征 (INTRADAY-Adj)**。截至 15:45 (NYC) 的后复权 OHLCV，**仅用于模型输入提取特征**。 |
| | `exec_sequence_adj_v2.parquet` | `data/intraday/adj/` | **日内执行价序列 (INTRADAY-Adj；【黄金5分钟】序列)**。<br>完整存储 15:55-15:59 每分钟的后复权 K 线，充当阶段A简易环境下的收盘撮合备位，保障纯理论对账。 |
| | `snapshot_1545.parquet` | `data/intraday/raw/` | **日内快照特征 (INTRADAY-Raw)**。截至 15:45 (NYC) 的裸价 OHLCV，保留用于对比分析与离线隔离防渗漏，不直接喂给深层网络。 |
| | `exec_sequence_v2.parquet` | `data/intraday/raw/` | **日内执行价序列 (INTRADAY-Raw；【黄金5分钟】序列)**。<br>为支持“盘中限价重试 (Retry)”的高保真仿真，系统不再只存单一点位，而是**完整存储 15:55-15:59 的 5 根分钟 K 线裸价**。<br>**数据用途**：<br>1. **高保真 Env**：仿真 5 次重试机会及其对应的挂单流转价位。<br>2. **LEAN 专用**：作为高频基底源数据，提供精准的抗穿透成交撮合，彻底模拟实盘碎股与滑点的物理门槛。 |
| **老旧/归档数据 (Backup)** | *任意旧文件* | `data/backups/` | **数据备份槽**。专门用于装载被废弃的旧版本历史数据和脚本文件，防止干扰最新的研究。 |

## 附录 B: 验证验收清单 (Architecture Compliance Checklist)

交付模型与回测系统前，必须对照检查以下硬核底线是否被突破：
- [ ] **“Test 阶段模型输入特征不得直接使用 raw 序列”**：进入 Backbone 的观测始终是平滑的 Adj 时序。 
- [ ] **“Transaction / Ledger 结算必须严格使用 raw 序列”**：计算股数、扣减费率、执行 Top-K 必须以当时的真实报价落盘。
- [ ] **“state 中 w_prev 必须来自 w_hard（ledger）”**：下一期的观测状态绝对禁止采用未经历拒单、摩擦检验的理想化 `w_soft` 或 `w_target`。
- [ ] **“Top-K 仅作用于 w_target，不得截断 w_hard”**：已经在手里的残留头寸，除非被明确平仓成交，否则严禁通过 `top-k` 掩码让它在模型世界里强行消失。
- [ ] **“存在 snapshot 有但 exec 无的 case 时，系统能稳定运行并记录执行偏差”**：策略必须声明并实现了明确的脱节处理方案（推荐未成交留现金拖累），防止系统遇阻静默崩盘。