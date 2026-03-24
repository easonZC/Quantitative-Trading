# Quantitative-Trading 项目技术档案（简历/面试深度版）

> 文档目的：把这个项目沉淀成一份可直接服务于简历、面试、自我复盘的中文技术底稿。  
> 目标岗位：**Quant Research / Quantitative Researcher**。  
> 角色定位：**独立设计并实现**。开发过程中可使用 AI coding assistant 提升编码效率，但**研究目标定义、系统架构、实验设计、结果验收与工程收口均由本人主导**。  
> 当前项目状态：**已完成 research/backtest/LEAN validation 主链路；尚未正式进入 live 或长期 paper trading 阶段。**  
> 时间口径：本文以当前仓库中可验证的主线状态为准，重点参考 `2026-03-05` 到 `2026-03-12` 这一轮正式实验与产物链路。

---

## 0. 如何使用本文

这份文档不是普通 README，而是一份“**超详细项目技术档案 + 简历取材库**”。它同时服务四个目的：

1. 帮我把这个项目写进简历时，不会写得太虚、太浅、太像课程作业。
2. 帮我在面试时把故事讲顺，既能讲 research，也能讲 engineering。
3. 帮我区分“**当前仓库已落地实现**”与“**架构文档中的目标态/扩展态设计**”，避免表述失真。
4. 帮我后续继续把这份项目改写成英文项目描述、面试口述稿、甚至 SOP/个人陈述素材。

阅读建议：

- 如果只想提炼简历，优先看第 18 节。
- 如果准备面试，优先看第 16、17、19 节。
- 如果想完整理解项目，按第 3 节开始顺序阅读。

---

## 1. 推荐用于简历的项目命名

### 1.1 推荐标题（最稳妥）

**端到端深度强化学习量化交易研究与验证系统（SP100 / LEAN）**

这个标题的优点：

- 既强调了 **End-to-End**，又说明不是只做模型，而是做了完整研究系统。
- “研究与验证系统”比“交易平台”更适合 Quant Research 岗位，避免给人一种你在投纯后端/平台岗的错觉。
- 带上 `SP100 / LEAN` 能快速说明市场范围和验证方式。

### 1.2 可选标题

1. **美股 SP100 组合配置的深度强化学习研究框架**
2. **面向真实执行约束的量化组合决策研究系统**
3. **基于时序模型与强化学习的端到端量化交易研究项目**
4. **SP100 日频资产配置的深度强化学习与 LEAN 验证框架**

### 1.3 不建议的标题

- “股票预测模型”
- “强化学习炒股系统”
- “量化回测平台”
- “基于 AI 的量化交易系统”

不建议原因：

- 太泛。
- 容易把组合决策问题降格成单标的预测。
- 容易让面试官误以为没有真实执行语义、没有研究规范、没有 out-of-sample 验证。

---

## 2. 一句话摘要

这是一个面向 **美股 SP100 / OEX 成分股动态宇宙** 的、在**真实交易约束下做组合权重决策**的端到端量化研究系统：它从 **PIT 成分股数据、TS-only 防泄漏标准化、交易物理环境、时序 backbone、cross-asset mixer、在线/离线 RL、Phase 2/3/4 分阶段筛选与 Optuna 调优、一直到 QuantConnect LEAN 的 blind-window 验证与产物治理**，形成了一条完整、可复现、可追踪、可面试展开的研究闭环。

---

## 3. 项目不是在做什么，项目真正解决的是什么

### 3.1 这不是一个“价格预测小项目”

这个项目**不是**在做：

- 预测明天涨跌的二分类任务。
- 对单只股票做信号回归。
- 在一堆技术指标上训练一个通用模型。
- 用一个 RL 算法在 toy env 上跑出一点收益曲线。

这个项目**真正解决**的是：

> 在美股日频场景下，面对动态成分股宇宙、现实可交易性约束、执行摩擦、现金仓位、持仓稀疏化、以及 backtest-to-live 口径漂移风险，如何构建一个可以稳定研究、比较、筛选、调优并最终用真 LEAN 验证的端到端组合决策系统。

### 3.2 我把任务定义成了“组合控制问题”，而不是“因子打分问题”

项目的核心输出不是某只股票的 alpha 分数，而是：

`w_t = [w_1, w_2, ..., w_N, w_cash]`

也就是**某一时点的整个组合权重向量**。这意味着模型需要同时回答：

- 哪些标的当前应该被配置？
- 配多少？
- 是否应该主动提高现金仓位？
- 在已有持仓和执行偏差存在时，下一步应该如何调整？

这与传统因子排序框架相比，问题难度明显更高，因为它把：

- 资产间相互竞争，
- 横截面资源分配，
- 持仓延续性，
- 执行成本，
- 摩擦后真实仓位状态，

都纳入了一个统一决策问题。

---

## 4. 项目事实快照

### 4.1 研究与工程快照

| 维度 | 当前事实 |
| --- | --- |
| 市场 | 美股，核心为 `SP100 / OEX` 动态成分股 |
| 频率 | 日频主线；Phase 4 执行校准与 LEAN 验证引入临近收盘执行语义 |
| 任务类型 | Long-only + cash 的组合权重控制 |
| 初始资金 | `$4,000` |
| 动作空间 | `N+1` 维连续 action/logits，包含股票腿与现金腿 |
| 当前阶段 | Phase 2 / 3 / 4 主链路已贯通，当前 tracked state 显示已到 `production` |
| 研究主线 | 时序 backbone + cross-asset mixer + RL policy / offline RL |
| 外部验证 | QuantConnect LEAN |
| 运行主入口 | `python -m src.train --config ...` |
| 代码组织 | `src/` + `conf/` + `scripts/` + `tests/` + `artifacts/` + `runtime/` + `runs/` |

### 4.2 工程规模快照

以当前主仓库主线代码为准：

- `src/` 下约 **133** 个 Python 源文件。
- `src/pipeline/` 下约 **60** 个 Python 文件。
- `src/runners/` 下约 **13** 个 runner。
- `scripts/` 下约 **39** 个脚本文件。
- `tests/` 下约 **70** 个测试文件。
- `src/` 代码总量约 **40,700 行**。
- `tests/` 代码总量约 **11,749 行**。
- `conf/train/` 下约 **17** 个训练配置文件。

这说明它不是一个零散 notebook 组合，而是一个已经形成**多阶段、可持续迭代的研究型代码库**。

### 4.3 当前控制面与正式产物链

当前主线小型 canonical metadata / state surfaces 包括：

- `artifacts/promoted/`
- `runtime/state/phase3/`
- `experiments/phase2/CURRENT.json`
- `experiments/phase3/CURRENT.json`
- `experiments/phase4/CURRENT.json`

当前被保护的关键 run / report 时间点：

- Phase 2 matrix：`runs/matrix/20260305-084346/`
- Phase 3 final optuna：`runs/final_optuna/20260311-040209/`
- Phase 4 friction calibration：`runs/friction_calibration/20260312-021636/`
- Phase 4 locked blind final：`runs/reports/20260312-025222/`
- Phase 4 production report：`runs/reports/20260312-033116/`

### 4.4 当前 tracked state 快照

从当前 `experiments/phase*/CURRENT.json` 可以直接读到项目控制面的最新 tracked 状态：

| Phase | 当前 stage | 关键指向 |
| --- | --- | --- |
| Phase 2 | `baseline_promotion` | `runs/matrix/20260305-084346` -> `baseline_models/baseline_report.json` |
| Phase 3 | `final_optuna_promotion` | `runs/final_optuna/20260311-040209/final_optuna_report.json` -> `best_models/best_models_report.json` |
| Phase 4 | `production` | `runs/reports/20260312-033116/production_report.json`，其来源为 `runs/reports/20260312-025222/track_report.json` |

这类 tracked state 的价值在于：

- 你可以非常清楚地知道“当前正式状态到底是什么”；
- 不需要每次重新追大体积 run 目录；
- 对长期研究项目而言，`CURRENT.json + promoted pointers` 比“人工记住哪个目录是最新的”可靠得多。

### 4.5 一条清晰的项目时间线

按当前主线可验证的正式 run 看，这个项目的推进脉络很清楚：

1. **2026-03-05**
   - 完成 Phase 2 baseline matrix 主 run：`runs/matrix/20260305-084346/`
   - 这是第一轮正式结构筛选与 baseline promotion 的起点。

2. **2026-03-08 到 2026-03-11**
   - 进入 Phase 3 structural auto-iteration 与 final Optuna 精调阶段。
   - 其中被当前控制面正式指向的 final optuna run 为：`runs/final_optuna/20260311-040209/`

3. **2026-03-12**
   - 完成 friction calibration：`runs/friction_calibration/20260312-021636/`
   - 完成 locked blind final：`runs/reports/20260312-025222/`
   - 完成 production-facing report：`runs/reports/20260312-033116/`

这条时间线体现出来的不是“断断续续试了很多实验”，而是：

- 先 baseline；
- 再结构搜索与正式调优；
- 再 blind validation 与 production report；

也就是一个比较完整的研究闭环。

---

## 5. 业务问题与研究边界

### 5.1 为什么选择 SP100 / OEX 而不是全市场

这不是一个随手选的股票池，而是一个有明确 trade-off 的研究边界：

- `SP100` 成分股相对更大、更稳定、更流动。
- 对于 `$4k` 级别的小资金账户，过于小盘或流动性弱的标的会把执行问题、碎股问题、最低成交额问题放大得过于严重。
- 动态成分股又能保留真实 index membership 变化带来的研究难度，不会像固定静态股票池那样过于理想化。

换句话说：

> 这个项目不是为了在最难市场里“赌高收益”，而是在**研究价值、工程可控性、真实执行约束**之间找了一个合理边界。

### 5.2 为什么做日频，而不是分钟级高频

原因不是做不到更高频，而是研究阶段的目标不同：

- 日频更适合先把 **数据口径、交易状态、真实持仓流转、回测一致性** 做扎实。
- 对于端到端 RL 来说，分钟级数据会显著放大样本相关性、噪声和训练成本。
- 项目后期通过 `intraday execution sequence` 和 LEAN 临近收盘执行口径，补上了“**日频决策 + 盘内执行**”这条桥。

### 5.3 为什么是 long-only + cash，而不是 long-short

因为 long-short 会显著抬高系统复杂度：

- 融券与做空约束；
- 保证金与融资利率；
- borrow availability；
- 实盘风控与 LEAN 验证复杂度；
- 小资金账户下做空的现实意义也更有限。

因此当前项目将问题聚焦为：

- 股票权重非负；
- 权重和为 1；
- 保留现金腿；
- 允许模型在坏市场下主动提高 cash allocation。

### 5.4 为什么不是“技术指标堆叠 + XGBoost”

当前项目的原则是：

- **主输入来自 OHLCV 窗口序列。**
- 允许少量必要、可解释、可复现的通道级变换与 rolling normalization。
- 不把大规模人工 alpha 库作为系统基础。

这背后的研究观点是：

> 我更想研究“模型能否直接从价格与交易量序列中学习时序结构和截面竞争关系”，而不是首先把问题人为压缩成固定因子表。

---

## 6. 项目总架构：一条完整的研究闭环

### 6.1 高层架构图

```text
原始市场数据 / PIT 成分股 / 宏观特征 / 执行数据
        ->
数据清洗与统一口径
        ->
PIT 掩码系统 (availability + data_valid + min_history)
        ->
TS-only rolling normalization
        ->
StockEnv 交易环境
        ->
时序编码器 (TCN / PatchTST / Mamba)
        ->
Cross-Asset Mixer (Identity / Attention / DeepSets)
        ->
Policy / Agent
  - Online RL: SAC / PPO
  - Offline/Generative RL: Diffusion-QL / IDQL / DTQL(实现但未进入当前主 roster)
        ->
Phase 2 baseline matrix
        ->
Phase 3 structural auto-iteration + final Optuna
        ->
Promoted best models
        ->
Phase 4 LEAN sanity / friction calibration / blind final / production report
        ->
artifacts/promoted + runtime/state + CURRENT.json + reports
```

### 6.2 这条架构链的真正价值

一个好的量化研究项目，不只是“模型训出来了”，而是需要同时回答：

1. 数据是不是泄漏了？
2. 回测是不是在偷懒地用理想权重算收益？
3. 训练、验证、最终 blind window 是否真的分开了？
4. 最终模型是否有正式产物、报告和 lineage？
5. 回测口径能否迁移到 LEAN，而不是只在本地 env 里看起来漂亮？
6. 工程上能否复现、能否恢复、能否清楚知道哪个模型当前是 promoted winner？

这个项目的价值就在于：它把这些问题放进了一条可执行的 pipeline。

---

## 7. 数据层：这是项目最重要的地基之一

### 7.1 数据不是“越多越好”，而是“口径必须正确”

量化项目最容易写得表面化的地方，是把数据写成一句：

> 使用了 OHLCV 和宏观数据。

这在本项目里远远不够。真正难的是：

- 成分股是动态变化的，不是静态股票池。
- 某些股票当天不一定有有效数据。
- 某些股票虽然在池中，但历史长度不足，不能直接喂给 lookback 窗口。
- 训练观测与执行估值不一定应该使用同一口径价格。
- 对 volume 和价格的标准化不能偷看未来。

也就是说，这个项目的数据工程不是“下载 csv”级别，而是“**构建可交易、可训练、可验证的数据合同**”级别。

### 7.2 数据源与路径语义

项目中与主线最相关的数据面包括：

- 成分股历史：`data/base/sp100_constituents_history.parquet`
- 股票池 superset：`data/base/sp100_superset_cleaned.csv`
- 复权日线 OHLCV：`data/base/ohlcv/adj/`
- 宏观特征：`data/features/macro/merged_macro_features.parquet`
- 日内执行序列：`data/intraday/...`
- LEAN 数据目录：`data/lean/Data`

### 7.3 PIT 动态宇宙：不是固定股票池

`src/envs/masks.py` 中的 `build_pit_masks(...)` 明确构建了一个 `MaskBundle`，包含：

- `availability_mask`
- `data_valid_mask`
- `min_history_mask`

最终可交易掩码为：

`tradeable_mask = availability_mask & data_valid_mask & min_history_mask`

这件事很重要，因为它明确体现了**点时信息 (Point-in-Time)** 的概念：

- 某只股票如果在 `t` 时点不是指数成分股，则不应该出现在模型的可交易集合里。
- 某只股票如果当天停牌、缺失数据、价格无效，也不能硬塞给模型。
- 某只股票即使当天在池中，但自入池以来历史长度不足 `lookback`，也不应该直接进入时序窗口。

这比很多简化回测里“全程固定股票池 + 缺失数据填补”要严谨得多。

### 7.4 防泄漏 TS-only rolling normalization

`src/envs/ts_normalizer.py` 中的 `RollingTSNormalizer` 是项目数据处理的核心之一。

其关键做法：

- 只对**过去窗口**做 rolling mean / rolling std。
- 使用 `shift(1)`，确保当天标准化不看当天之后的信息。
- 对 volume 先做 `log1p` 压缩。
- 对异常值做 clip。
- 支持按资产分组处理的 MultiIndex 数据。

这意味着模型看到的标准化特征是：

- 每只股票各自历史视角下的变化，
- 而不是把全市场横向统计混进单只资产的时间轴里，
- 更不是偷看未来再做全样本 normalization。

对于时序建模来说，这个选择非常关键，因为它直接决定了：

- 训练口径是否可迁移到验证/实盘；
- 模型学到的是动态结构，还是数据泄漏后的假结构。

### 7.5 宏观特征不是乱加的 feature

当前主线文档中明确保留了少量必要宏观特征，例如：

- OEX 日收益 / 动量
- `VIX`
- `T10Y2Y`

这些特征的作用不是替代个股序列，而是提供**全局 market regime context**。

更重要的是，当前实现没有把 macro 粗暴地塞进 cross-asset mixer 里，而是：

- 先在 Env 侧用与 OHLCV 类似的 rolling TS normalization 处理；
- 再以 `obs["macro"]` 的全局向量形式输入；
- 与 `pooled stock features + w_prev + delta_exec` 在后续进行 late concat。

这背后的原因非常专业：

> 宏观变量在同一天对所有股票往往是相同的。如果过早进入截面 mixer，反而可能稀释个股间真正的截面差异。

### 7.6 offline RL dataset schema

项目没有把 offline RL 当成一个外接 hack，而是做了独立数据层抽象：

`src/data/offline_dataset.py`

其统一 observation keys 包括：

- `x_adj`
- `tradeable_mask`
- `macro`
- `w_prev`
- `delta_exec`

支持：

- transitions -> offline dataset 的转换；
- `npz` / `parquet` 两种存储；
- observation / next_observation 的 schema 对齐；
- info 序列的 JSON 化；
- 数据 shape 和 sample size 一致性检查。

这意味着：

- offline RL 的输入结构与在线 env 结构是一致的；
- 项目没有出现“在线训练看一种 state，离线训练又是另一种 state”的接口漂移。

### 7.7 这部分在简历上为什么值钱

因为这说明我不是在“拿现成特征训模型”，而是在做：

- 可交易 universe 的点时建模；
- 数据有效性建模；
- 防泄漏 normalization；
- 研究态与执行态的数据合同统一；
- online/offline RL 共用状态协议。

这对 Quant Research 来说是非常加分的，很多面试官反而会先从这里判断你是否真正理解量化系统。

---

## 8. 环境层：不是 toy env，而是带交易物理语义的组合环境

### 8.1 `StockEnv` 的角色

`src/envs/stock_env.py` 不是一个仅供算法调用的普通 Gym env，而是这个项目的“**交易物理层**”。它负责把模型输出的偏好，变成受真实约束影响的目标权重与真实持仓状态。

环境承担的职责包括：

- 数据加载与准备；
- observation 构建；
- action -> target weight 映射；
- band / min trade / fee / cash 等执行约束；
- 账本式净值递推；
- `w_prev` 和 `delta_exec` 的状态回流；
- EOD / intraday 两种执行模式。

### 8.2 observation 设计不是简单堆字段

当前 observation space 包含：

| 字段 | 语义 | 价值 |
| --- | --- | --- |
| `x_adj` | `[N, L, F]` 的时序特征张量 | 提供每只资产的历史行为 |
| `tradeable_mask` | `[N]` 布尔/浮点掩码 | 告诉模型哪些资产当天真正可参与 |
| `macro` | `[M]` 宏观状态向量 | 提供全局 regime context |
| `w_prev` | `[N+1]` 上一时点真实权重 | 告诉模型当前已持有什么 |
| `delta_exec` | `[N+1]` 执行偏差 | 反映理想目标与真实持仓之间的偏离 |

这里最关键的不是字段多，而是**字段之间的语义互补**：

- `x_adj` 告诉模型“市场发生了什么”。
- `tradeable_mask` 告诉模型“哪些动作今天合法”。
- `w_prev` 告诉模型“我现在实际上持有什么”。
- `delta_exec` 告诉模型“上一次我想做的事和真正做成的事差了多少”。

这已经比大多数简单资产配置 env 深一个层次。

### 8.3 动作不是最终权重，而是 logits

项目采用的是 Scheme-A 风格：

- policy 输出 `[-1, 1]` 区间内的连续 action；
- action 被解释为 logits / preference score；
- environment 再统一做执行映射。

这意味着：

- 算法侧保持与 SB3 / Tianshou 等通用 RL 工具链兼容；
- 执行约束统一下沉到 env / execution side；
- train / backtest / LEAN 更容易保持同口径。

### 8.4 最重要的设计之一：`w_soft / w_target / w_hard`

这是整个项目里**最值得在面试中展开讲**的设计之一。

定义如下：

- `w_soft`：模型原始输出的“意图权重”。
- `w_target`：经过 Top-K、min_weight、band、min_notional 等约束后的目标可执行权重。
- `w_hard`：经过账本、成交、现金约束、费用后真正形成的物理持仓。

为什么这个设计重要？

因为真实世界里：

- 你想买的，不一定都买到；
- 你想卖的，不一定完全卖掉；
- 现金和费用会让目标权重与真实权重产生偏差；
- 如果下一期状态还假装自己持有的是 `w_target`，那整个系统就会越来越脱离现实。

因此项目明确要求：

> 下一时刻状态回流使用 `w_hard`，而不是 `w_soft` 或 `w_target`。

这实际上是在认真解决 **sim-to-real drift**，而不是只在文档里说一句“我们考虑了交易成本”。

### 8.5 reward 口径：用 ledger log NAV return，而不是偷懒的 `w·r`

项目默认 reward 来自：

`log(NAV_t / NAV_{t-1})`

而 NAV 通过账本法计算，而不是直接用组合权重与收益向量点乘。

这件事很重要，因为：

- 简单 `w·r` 累加无法处理 weight drift；
- 无法处理实际成交股数与现金；
- 无法处理费用与未成交；
- 也无法自然支持 `w_hard` 状态流转。

如果一个量化项目只用 `w·r` 直接更新净值，那么它更像是“理想化资产配置仿真”，而不是可迁移到真实执行的研究系统。

### 8.6 执行约束建模

当前 env 中明确实现了以下执行层约束：

- `topk`
- `min_weight`
- `band_weight`
- `band_notional`
- `min_trade_notional`
- `force_stock_exposure`（可选）
- 手续费与滑点估计
- 卖出优先于买入的现金腾挪逻辑
- 资金不足时按比例 shrink 买单

这使得环境不再是“给出一个向量就瞬间到位”的理想系统，而是更像一个简化但合理的交易仿真器。

### 8.7 execution mode：EOD 与 INTRADAY

环境支持：

- `EOD`
- `INTRADAY`

Phase 2 / 3 主线更多使用日频 EOD 口径，Phase 4 则通过 intraday baseline 与 LEAN 对齐临近收盘执行语义。

这让研究链路具备了一个很有价值的桥梁：

- 训练阶段先在日频上研究模型与组合逻辑；
- 最终验证阶段再引入更接近真实交易的执行层口径。

### 8.8 这一章在简历上怎么写

最好的写法不是“自己实现了一个交易环境”，而是：

> 设计并实现了带真实交易物理语义的组合控制环境，显式建模 `tradeable_mask`、执行约束、账本净值递推、以及 `w_soft -> w_target -> w_hard` 三态权重流转，用于降低 backtest-to-live 状态漂移。

---

## 9. 模型层：时序 backbone、截面 mixer、RL agent 的统一组合

### 9.1 总体思路

项目没有把所有东西塞进一个大网络，而是做了明确分层：

1. **Temporal Encoder**
   - 提取单资产时间结构。
2. **Cross-Asset Mixer**
   - 让资产之间进行截面交互。
3. **Pooling / Late Fusion**
   - 结合宏观、持仓状态、执行偏差。
4. **Policy / Agent**
   - 输出动作或学习 offline RL policy。

这个分层思路本身就很适合讲清楚研究设计能力。

### 9.2 时序编码器（Temporal Encoders）

当前主线实现的时序骨干包括：

- `TCN`
- `PatchTST`
- `Mamba-SSM`
- `fallback GRU`（更多是兼容/回退角色）

#### 9.2.1 TCN

路径：

- `src/models/encoders/tcn_encoder.py`

意义：

- 作为更稳、更轻的卷积时序基线。
- 适合在 Phase 2 里做 baseline ranking。
- 计算成本相对更可控。

#### 9.2.2 PatchTST

路径：

- `src/models/encoders/patchtst_encoder.py`

这个实现里值得特别指出的细节：

- 支持 `RevIN`；
- 支持 patching + stride；
- 支持 `CLS / mean / last` pooling；
- 用 TransformerEncoder 处理 patch token；
- 采用 channel-independence backbone，再聚合 channel embedding。

这意味着它不是“套个 Transformer 名字”，而是真正遵循了 PatchTST 的时序建模思路，并针对 RL state embedding 做了项目化适配。

#### 9.2.3 Mamba-SSM

路径：

- `src/models/encoders/mamba_ssm_encoder.py`

值得写进文档的点：

- 使用官方 `mamba-ssm` block；
- 根据运行时是否有 CUDA 自动决定 fast path；
- 对 CPU runtime 做了兼容补丁；
- 每层使用 residual block + LayerNorm；
- 最终输出 per-asset 的时序摘要。

这说明我不是把一个不稳定的外部库生搬硬套进项目，而是认真处理了：

- 依赖落地，
- CPU/GPU 兼容，
- 项目内部统一接口。

### 9.3 Cross-Asset Mixer：这是项目的另一个亮点

当前维护中的 mixer 包括：

- `IdentityMixer`
- `CrossAssetAttentionMixer`
- `DeepSetsMixer`

路径：

- `src/models/mixers/base_cross_asset_mixer.py`
- `src/models/mixers/attention_mixer.py`
- `src/models/mixers/deepsets_mixer.py`

#### 9.3.1 为什么要有 mixer

如果只有 temporal encoder，那么模型更像是在“独立看每只股票”，然后再把结果拼起来。  
但组合决策本质上是一个**横截面竞争问题**：

- 当资金有限时，哪些资产应该进入组合？
- 某资产的吸引力往往是相对于其他资产而言，而不是绝对独立存在。

因此项目引入了 cross-asset mixer，让模型能显式学习截面关系。

#### 9.3.2 strict mask propagation

这个点很重要。

`BaseCrossAssetMixer` 明确规定：

- 输入必须是 `[B, N, D]`
- mask 必须是 `[B, N]`
- 输出阶段再次把 invalid token 清零

这看起来像小事，实际上非常关键，因为动态宇宙下如果 mask 传递不严谨，会出现：

- 无效 token 被注意力层利用；
- 空槽位泄漏虚假信息；
- 输出 residual 把无效资产重新“激活”。

这个设计体现的是：**我不是只关心模型结构本身，也关心动态资产宇宙下的数值与语义稳定性。**

#### 9.3.3 Attention Mixer

优点：

- 能表达更强的 pairwise asset interaction。

实现特点：

- `LayerNorm -> MultiheadAttention -> residual -> FFN -> residual`
- 对 invalid key/value 使用 `key_padding_mask`
- 对全 invalid batch 做保护

#### 9.3.4 DeepSets Mixer

优点：

- 参数更轻；
- 复杂度更低；
- 在资产数较大、mask 变化较复杂时更稳定。

实现特点：

- `phi` 做 per-asset 映射；
- masked pooling 得到 global context；
- `rho` 投影 global context；
- 再与每个 asset 表征拼接并投影回来。

这在量化资产配置里是非常合理的思路，因为它保留了：

- permutation invariance，
- masked aggregation，
- 全局市场横截面摘要。

### 9.4 Late Fusion：当前实现与目标态

需要实话实说。

当前主线已落地实现更接近：

`h_stock -> mixer -> concat([h_stock, h_mixed]) -> masked pooling -> concat([pooled, macro, w_prev, delta_exec])`

也就是说：

- `macro` 当前没有进入 mixer；
- 当前不是复杂的 gated residual late-fusion；
- 当前实现是较简洁但稳定的 late concat 路线。

但文档中保留了更强的目标态设计：

- `macro` 编码支路；
- 三路 LayerNorm；
- gated residual late fusion；
- 利用宏观状态决定是否更信任原始个股动量还是横截面混合结果。

这件事在面试里非常好讲：

> 我没有一开始就把所有 fancy design 都堆进去，而是先落地了最稳定的主线，同时把更强的研究方向清楚地保留在架构文档中。

### 9.5 RL 算法层：不是只做一个 SAC baseline

当前实现或维护中的 RL / offline RL 相关算法包括：

- Online RL
  - `SAC`
  - `PPO`
- Offline / Generative RL
  - `Diffusion-QL`
  - `IDQL`
  - `DTQL`（实现存在，但未进入当前正式 Phase 3 roster）
  - `idql_mid`（smoke only）
  - `diffusion_bc_proxy`（banned）

路径：

- `src/policies/sb3_sac.py`
- `src/policies/sb3_ppo.py`
- `src/rl_agents/diffusion_ql.py`
- `src/rl_agents/idql.py`
- `src/rl_agents/dtql.py`

### 9.6 为什么这个算法组织方式很强

这个项目没有把每个算法写成互不相干的孤岛，而是通过：

- registry
- alignment tier
- official roster
- shared observation protocol
- shared pipeline runner

把它们放进一套可比较框架里。

这意味着我在做的不是“我会实现几个算法”，而是：

> 我在构建一个允许不同算法在相同数据协议、相同环境语义、相同 artifact 规范下被公平比较的研究系统。

### 9.7 alignment registry：研究系统该有的纪律

`docs/ALIGNMENT.md` 和 `conf/model_alignment.yaml` 给模型和算法建立了正式对齐制度：

- `high`
- `mid`
- `low`
- `smoke`
- `banned`

这套制度的作用是：

- 把“能跑”与“能进入正式排名”分开；
- 防止 project-adapted 的 proxy 实现混进正式结论；
- 让 report 能记录 `alignment_tier / impl_mode / impl_mode_version`。

对于研究项目来说，这是一种非常成熟的做法。

---

## 10. Phase 2：基线矩阵筛选，不是暴力穷举

### 10.1 Phase 2 的目标

Phase 2 不是最终训练最强模型，而是：

- 在固定 baseline 结构集合上做第一轮系统筛选；
- 快速比较不同时序 backbone / mixer / execution mapping 组合；
- 为后续 Phase 3 提供 baseline promotion。

对应 runner / config：

- runner：`matrix_18_sac`
- config：`conf/train/matrix_18_sac_real.yaml`

### 10.2 18 组 baseline 的意义

Phase 2 的核心是一个 `18` 组 variant matrix。  
它的意义不是追求极致收益，而是建立一个**统一、可复现的结构比较基线**。

这一步很像研究中的“先找出值得认真优化的结构组合”，而不是一开始就让所有算法、所有超参、所有执行设置一起爆炸。

### 10.3 关键配置事实

根据 `conf/train/matrix_18_sac_real.yaml`：

- `topk = 15`
- `simplex_mode = sparsemax`
- `skip_data_valid_mask = true`
- `enable_disk_cache = true`
- `initial_cash = 4000`
- `lookback = 8`
- Phase 2 使用更轻的搜索 profile：`phase2_light_sweep_v1`

模型侧明显采用了轻量化配置：

- TCN 缩窄通道；
- Mamba 较小 `d_model / d_state`；
- PatchTST 使用较小 patch / layer 配置；
- mixer 宽度较轻；
- SAC 使用较小 `net_arch`，且可采用单 critic。

这说明我在 Phase 2 很清楚地知道：

> 这一阶段追求的是 ranking throughput，不是最终部署精度。

### 10.4 两阶段 reduction：这是一个非常好的研究工程点

旧方案近似是：

- `18 variants x 3 seeds x 3 logit_scales x 1 cash_scale = 162 trials`
- 若每个 trial 再跑 4 folds + deploy train，总训练量非常大。

新方案通过两阶段 reduction 把成本压下来：

#### Stage A：pilot logit scale 选择

- 选一个轻量但稳健的参考 variant；
- 在少量 seed / logit scale 组合上先确定更合理的 mapping scale。

#### Stage B：全 18 组结构比较

- 固定选出的 scale；
- 在统一口径下比较所有 baseline。

这样做的意义：

- 先把便宜但影响很大的 scale 维度收敛；
- 再把算力留给结构比较。

这不是简单“少跑点实验”，而是**明确识别哪类超参适合前置收敛，哪类结构值得保留到后面认真优化**。

### 10.5 Phase 2 输出

核心输出包括：

- `runs/matrix/<run_id>/matrix_report.json`
- baseline promotion report
- `baseline_models/`
- `artifacts/promoted/phase2_baselines/current/pointer_manifest.json`
- `runtime/state/phase3/baseline_report_active.pointer.json`

Phase 2 的真正成果，不是“训完了 18 个模型”，而是把 **Phase 3 的起跑线** 定义清楚了。

---

## 11. Phase 3：结构搜索、正式调优、best model promotion

### 11.1 Phase 3 的目标

Phase 3 是项目 research 核心最重的一层。它负责：

- 从 promoted baselines 出发做结构级 auto-iteration；
- 引入更强的 RL / offline RL 族比较；
- 用 walk-forward folds 做正式评估；
- 再通过 final Optuna 做 finalists tuning；
- 最终产出 promoted winners。

### 11.2 Phase 3-1：structural auto-iteration

对应：

- runner：`structural_auto_iteration`
- config：`conf/train/structural_auto_iteration_real.yaml`

当前正式合同中的关键点：

- Phase 3 official roster 来自 `conf/exec/rl_candidates.yaml`
- 当前默认 active keys：
  - `diffusion_q1`（runtime alias -> `diffusion_ql`）
  - `idql`
  - `sac`
  - `ppo`
- `dtql` 实现存在，但不在当前正式 scheduling roster 中
- 默认 pinned scale：
  - `logit_scale = 2.0`
  - `cash_scale = 1.0`
- 当前 REAL `structural_auto_iteration` 默认是 **screening-only artifact policy**

除此之外，当前 Phase 3-1 的正式配置里还有一些很值得讲的点：

- `top_architectures = 3`
- `top_k_diffusion = 2`
- `top_k_non_diffusion = 2`
- `trial_parallel.sb3 = 2`
- `trial_parallel.diffusion = 1`
- `env.topk = 15`
- `env.min_weight = 0.01`
- `env.band_weight = 0.01`
- `env.band_notional = 50.0`
- `env.min_trade_notional = 25.0`

这说明 Phase 3 已经不是宽松研究态，而是开始把执行约束带入正式比较。

### 11.3 搜索空间体现了结构意识，而不是瞎调

这一阶段搜索的不是只会让人皱眉头的“再调大一点 hidden size”，而是很有结构感的参数：

- TCN：
  - kernel size
  - num layers
  - channels
  - dropout
- Mamba：
  - `d_model`
  - `d_conv`
  - `n_layers`
  - dropout
- PatchTST：
  - patch length
  - stride ratio
  - `d_model`
  - `n_heads`
  - `n_layers`
  - `d_ff_ratio`
- mixer：
  - attention heads / num layers / dropout
  - DeepSets hidden dim / pool mode / num layers

这说明 Phase 3 真正在探索的是：

- 时序感受野如何设定；
- 截面交互如何建模；
- execution mapping 与环境参数如何配合；
- 不同 RL 算法在同一结构上的表现差异。

另外，当前 Phase 3 的 validation folds 采用 expanding-window 方案，验证年度明确切在：

- `2020`
- `2021`
- `2022`
- `2023`

这意味着最终进入 blind final 的 `2024-2026` 区间，与 Phase 3 的 tuning / calibration 区间是清楚分开的。

### 11.4 Progressive schedule：给 diffusion 家族更理性的资源分配

当前 Phase 3 对 diffusion 家族采用 progressive execution policy：

- `structural_id=1` 先对所有候选跑；
- `structural_id=2` 只保留前 50%；
- `structural_id=3` 只保留 top 4。

这很重要，因为 diffusion/offline RL 的单 trial 成本更高。  
如果不做 progressive schedule，整个系统会很快被高成本 trial 拖死。

### 11.5 Phase 3-1 的 artifact 设计非常成熟

每个 trial 都有明确的结构化落盘：

- `trial_spec.json`
- `trial_state.json`
- `trial_summary.json`
- `folds/<fold_id>_summary.json`
- `trial_registry.json`
- `leaderboards/*.json`

这使得系统具备：

- resume 能力；
- per-fold 复用；
- 失败可追踪；
- screening-only 与 deploy-after-trial 两种 artifact policy 可区分。

这已经不是“跑脚本看输出”，而是一个真正能长周期迭代的研究框架。

### 11.6 Phase 3-2：Final Optuna Tuning

对应：

- runner：`final_optuna_tuning`
- config：`conf/train/final_optuna_tuning_real.yaml`

当前正式路线下：

- 使用真实 Optuna，而不是随意随机采样。
- 使用 `TPESampler(multivariate=True, group=True)`。
- 使用 pruner。
- 支持 seed aggregation。
- finalists 目录结构稳定，便于 resume 和统一报告。

当前 Final Optuna 配置里，值得提炼到面试里的细节包括：

- `max_trials_per_model = 15`
- `search.optuna.scale_range_ratio = 1.6`
- `enqueue_base_trial = true`
- `seed_aggregation.method = median`
- 当前默认 `n_seeds = 1`

搜索空间中还显式包含：

- env lookback：`[12, 16, 24, 32, 64]`
- PatchTST patch / stride / `d_model` / `n_heads` / `n_layers`
- Mamba `d_model / d_conv / n_layers`
- mixer 超参
- SAC / PPO / Diffusion-QL / IDQL 各自的算法超参

这说明项目并不是“只调模型结构，不调算法”，也不是“只调算法，不调输入尺度与 lookback”，而是把几类真正影响表现的维度系统地纳入了 finalists refinement。

### 11.7 为什么 Final Optuna 很关键

因为它把“结构筛选”和“最终局部调优”拆开了：

- Phase 3-1 更像粗筛和结构比赛。
- Phase 3-2 才是对 finalists 做更正式、更贵、更细的 tuning。

这比很多项目“一步到位超参搜索”更像真实研究工作流。

### 11.8 当前 promoted winners

截至当前主线，`best_models/best_models_report.json` 中正式晋级的 4 个模型为：

| 类别 | Variant | 算法 | Alignment | Phase 3 聚合 `val_sharpe` | Phase 3 聚合 `total_return` |
| --- | --- | --- | --- | ---: | ---: |
| diffusion | `PatchTST-Attn-EntmaxHard` | `diffusion_ql` | `mid` | 0.8086 | 9.97% |
| diffusion | `Mamba-DeepSets-EntmaxHard` | `diffusion_ql` | `mid` | 0.9881 | 9.83% |
| non-diffusion | `Mamba-DeepSets-EntmaxHard` | `sac` | `high` | 1.0695 | 18.70% |
| non-diffusion | `PatchTST-Attn-EntmaxHard` | `sac` | `high` | 0.8804 | 14.95% |

这 4 个 winner 不是随便保留的 checkpoint，而是经过：

- baseline promotion；
- structural auto-iteration；
- finalists tuning；
- best model promotion；

最终沉淀到 `best_models/*.pth` 与 sidecar/report 中。

### 11.9 Phase 3 的一句话价值

> 我把不同结构、不同算法放进了一套统一状态协议、统一验证折叠、统一 artifact 规范下进行系统性比较，而不是一堆分散实验。

---

## 12. Phase 4：不是继续搜模型，而是真实执行语义与 LEAN 验证

### 12.1 Phase 4 的定位

Phase 4 的核心任务不是再做模型搜索，而是：

- 验证 promoted winner 在更真实执行语义下的表现；
- 校准执行层参数；
- 在 blind window 上做 locked final；
- 生成 production-facing report。

对应当前主线顺序：

1. LEAN sanity
2. friction calibration
3. locked final
4. paper continuation
5. production report

### 12.2 为什么这一步很关键

很多研究项目做到这里就断了：

- 本地 env 看起来很好；
- 但换到 LEAN 或更真实执行口径就跑偏；
- 或者根本没有 blind window / locked final 的概念。

本项目 Phase 4 的价值就是把“**模型在本地看起来好**”和“**模型在更真实执行语义下仍然站得住**”分开检验。

### 12.3 LEAN 集成的意义

`docs/LEAN_GUIDE.md` 明确了项目对 LEAN 的定位：

- LEAN 不是辅助工具，而是**权威验收层**。
- 本地 env 更适合研究与归因。
- 最终 blind/test 区间结论必须以 LEAN 为准。

这是一种很成熟的研究态度。

### 12.4 执行模式：pseudo-MOC / fractional 语义

项目不是简单用“日线 close 一把成交”糊弄过去，而是认真讨论了：

- 小资金账户；
- 碎股支持；
- 临近收盘执行；
- MOC 与 pseudo-MOC 的差异；
- 实盘券商限制与 LEAN 口径的一致性。

这说明 Phase 4 不是“又跑一遍回测”，而是开始真正面对“**订单怎么下、怎么成交、怎么失败**”这些现实问题。

### 12.5 Friction Calibration

对应：

- runner：`phase4_friction_calibration_real`
- config：`conf/train/phase4_friction_calibration_real.yaml`

当前 grid 包括：

- `k_live_grid = [8, 10, 12, 15, 18]`
- `band_weight / band_notional` 三组
- `min_weight = [0.0, 0.005, 0.01]`
- `min_trade_notional = [0.0, 25.0, 50.0]`

共形成：

- `5 x 3 x 3 x 3 = 135` 个 candidate

配合 4 个 validation folds：

- `2020`
- `2021`
- `2022`
- `2023`

当前锁定的 friction params 为：

- `k_live = 8`
- `band_weight = 0.005`
- `band_notional = 25.0`
- `min_weight = 0.0`
- `min_trade_notional = 25.0`

### 12.6 关于 friction report 的诚实边界

当前 `runs/friction_calibration/20260312-021636/friction_report.json` 中，aggregate metrics 出现了大量 `0.0`。  
这意味着这部分在当前主线里更适合强调：

- 参数锁定机制；
- 执行约束搜索框架；
- Phase 4 promotion chain；

而不适合过度宣传为“校准指标本身已经非常成熟完备”。

在简历或面试中更稳妥的说法应是：

> 搭建了 execution-parameter calibration 流程，并将锁定参数串联到 blind-window LEAN final 中。

而不是：

> 完整解决了执行层校准问题。

### 12.7 Locked Blind Final

对应：

- runner：`phase4_four_track_lean_final_real`
- config：`conf/train/phase4_four_track_lean_final_real.yaml`

blind window：

- 请求区间：`2024-01-01` 到 `2026-02-20`
- 实际可用区间：`2024-01-02` 到 `2026-02-20`
- 共 `536` 个观测日

tracking error 阈值：

- warning：`10%`
- veto：`25%`

当前 locked final 使用的 execution params 来自 friction report 的锁定值：

- `k_live = 8`
- `band_weight = 0.005`
- `band_notional = 25.0`
- `min_weight = 0.0`
- `min_trade_notional = 25.0`

这组参数相当于把训练/筛选阶段较宽的执行边界，进一步压到更接近最终 blind final 的执行口径上。

### 12.8 四条 track 的 LEAN blind-window 结果

当前 `runs/reports/20260312-025222/track_report.json` 记录了 4 条 promoted model 的 blind-window LEAN 结果：

| Track | 模型 | LEAN Total Return | LEAN CAGR | LEAN Sharpe | LEAN Volatility | LEAN Max DD | LEAN Turnover | Fees | Tracking Passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Track 01 | PatchTST-Attn-EntmaxHard + Diffusion-QL | 30.85% | 13.47% | 1.687 | 7.49% | 10.44% | 1.70% | $187 | 否 |
| Track 02 | Mamba-DeepSets-EntmaxHard + Diffusion-QL | 15.88% | 7.17% | 0.989 | 7.00% | 7.17% | 1.32% | $163 | 否 |
| Track 03 | Mamba-DeepSets-EntmaxHard + SAC | 9.79% | 4.49% | 0.388 | 11.32% | 13.81% | 4.69% | $369 | 否 |
| Track 04 | PatchTST-Attn-EntmaxHard + SAC | 63.00% | 25.82% | 1.531 | 15.00% | 17.71% | 3.16% | $322 | **是** |

这里有两个很值得讲的点：

1. **不是所有本地好看的模型在 LEAN blind final 下都一样稳定。**
2. **最终表现最强与 tracking passed 最好的，并不必然是同一个训练阶段最优的模型。**

这恰恰说明这个项目做 blind final 是有意义的，而不是形式主义。

### 12.9 Production Report

当前 production-facing report：

- `runs/reports/20260312-033116/production_report.json`

其摘要指标显示：

- `initial_nav = 4000`
- `final_nav = 5233.8292`
- `total_return = 30.8457%`
- `CAGR = 13.47%`
- `Sharpe = 1.6873`
- `max_drawdown = 10.44%`
- `turnover = 1.699%`

但要注意：

- 当前 production report 的 `benchmark_source` 仍然是 `lean_ledger_strategy`
- 因此不能把它写成“相对外部 benchmark 明显跑赢”

更准确的说法是：

> 已生成 production-facing report bundle，并完成 blind-window LEAN ledger 级指标汇总。

### 12.10 Phase 4 当前最适合写进简历的点

不是“我做了一个 production 系统已经 live”，而是：

> 将 Phase 3 promoted winners 接入真实 LEAN 验证链路，完成执行参数锁定、blind-window 四轨对比与 production-facing 报告生成。

---

## 13. 并行、加速与资源优化：这是项目工程能力最强的部分之一

这一章非常重要，因为它说明我不是只会“把研究想法写出来”，而是真的在解决：

- 实验怎么跑得动；
- GPU / CPU 资源怎么用；
- 大量 trial 怎么并发；
- OOM 怎么处理；
- 数据预处理怎么缓存；
- 失败之后怎么恢复。

### 13.1 先说结论：当前主线里已可证实的优化重点

当前代码主线里，**明确可证实**的优化主要集中在：

- 线程与子进程资源控制；
- GPU runtime acceleration；
- trial 级并行调度；
- 环境 step hot-path 的向量化和 buffer 复用；
- 预处理数据缓存；
- OOM fallback 与 resume；
- cached fold / cached summary / offline dataset reuse；
- Phase 2 / Phase 3 的计算结构重构。

### 13.2 子进程线程数封顶

`src/train_impl.py` 中显式设置了：

- `OMP_NUM_THREADS=1`
- `MKL_NUM_THREADS=1`
- `OPENBLAS_NUM_THREADS=1`
- `NUMEXPR_NUM_THREADS=1`

并在需要时对 torch 的 intra-op / inter-op threads 进行限制。

这类优化的价值是：

- 防止每个 worker 再偷偷开一堆线程；
- 避免 trial 并发时 CPU oversubscription；
- 避免“看起来开了 4 个 worker，实际上系统线程爆炸”。

### 13.3 GPU runtime acceleration

项目对 CUDA runtime 做了显式优化：

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- 允许 `TF32 matmul`
- 允许 `TF32 cudnn`
- 开启 `cudnn.benchmark`
- 设置 float32 matmul precision 为 `high`

这些设置的目的不是“炫技”，而是：

- 提高 GPU 数学库实际吞吐；
- 缓解碎片化显存分配；
- 提升训练稳定性和 wall-clock throughput。

### 13.4 AMP / bfloat16

在 `Diffusion-QL`、`IDQL` 等 offline RL 路径中，当前实现使用：

- `torch.autocast(device_type="cuda", dtype=torch.bfloat16)`

这说明我对高成本离线 RL 的训练成本做过认真优化，不是直接全程 FP32 硬扛。

### 13.5 PatchTST 数值与 kernel 兼容处理

在 Phase 3 diffusion trial 路径中，还专门为 PatchTST 相关场景处理了：

- math SDPA fallback

这意味着我遇到过真实的：

- kernel 选择；
- 显存；
- attention backend 稳定性；

问题，并为此做了专项兼容，而不是只在默认路径上碰运气。

### 13.6 Phase 2 的 trial 级并行与自动 worker sizing

Phase 2 使用了：

- `ProcessPoolExecutor`
- `spawn`
- auto worker sizing
- cgroup CPU quota 检测
- GPU memory snapshot 约束

这使得 `matrix.parallel_trials` 可以根据：

- 机器 CPU 配额，
- GPU 显存占用，
- 目标利用率，

自动决定并行 worker 数，而不是只写死一个魔法数字。

这是非常好的工程能力体现，因为它说明你考虑的是**不同机器/容器环境下的资源适配**。

### 13.7 Phase 3 的多层并行调度

Phase 3 的并行不是简单 `for` 循环开进程，而是做了更细的区分：

- `trial_parallel.sb3`
- `trial_parallel.diffusion`
- diffusion GPU dispatch
- progressive schedule

在一些路径里：

- 用 `ProcessPoolExecutor` 做 trial 隔离；
- 用 `ThreadPoolExecutor` 管理多 GPU 队列；
- 支持按 GPU ID 分配 queue；
- 支持 `max_tasks_per_child=1` 的隔离模式；
- 对 OOM 失败进行自动后退和重试。

### 13.8 OOM fallback：这是非常值得写的工程点

在 diffusion / offline RL 路径中，项目并不是一旦 OOM 就整轮报废，而是：

- 记录 retry 状态；
- 对 batch size 做 fallback；
- 写入 `trial_state.json`；
- 保留失败上下文与 fallback history；
- 支持 resume 时按既有状态继续。

这说明我在处理高成本模型训练时，不是只接受“跑不过就算了”，而是主动把失败纳入系统设计。

### 13.9 Env 热路径优化

`src/envs/stock_env.py` 里已经做了大量 hot-path 优化：

- `reset()` 时复用已有数组，不重复分配；
- `step()` 中大量使用预分配 buffer；
- 使用 `np.copyto`、`np.subtract(out=...)`、`np.multiply(out=...)`、`np.divide(...)`；
- 交易 band / notional 等逻辑尽量做 in-place 计算；
- 权重、delta、notional、fees 等都尽量走固定 buffer。

这对环境 step 性能意义很大，因为 RL 训练的瓶颈之一就在 env step。

### 13.10 数据预处理缓存

`StockEnv` 支持两级 prepared-data cache：

- 内存缓存
- 磁盘缓存

磁盘缓存还具备：

- hash-keyed cache entry
- schema version
- manifest
- `mmap_mode="r"` 加载
- lock file 协调

这能避免：

- 多 worker 重复读取 csv/parquet；
- 重复构建 rolling normalization；
- 重复构建 mask；
- 重复 materialize feature cube。

对于多 trial / 多 fold 研究场景，这种优化非常关键。

### 13.11 cached fold / cached summary / dataset reuse

Phase 3 还有另一层很强的工程化能力：

- 若 `trial_summary.json` 已存在，可直接复用；
- 若部分 fold summary 已存在，只补跑剩余 folds；
- offline dataset 可复用，不重复收集 behavior data；
- final Optuna 试验具备独立 stable trial root，可 resume。

这类能力的意义是：

- 节约算力；
- 节约时间；
- 避免因中断造成大面积重复训练；
- 让研究工作流从“脚本式”变成“系统式”。

### 13.12 Phase 2 / 3 历史优化纪要里能看到什么

从归档状态文档里可以明确看到，项目对性能做过多轮优化，例如：

- Phase 2 两阶段 reduction，把训练量从更大的 full-grid 压缩到更合理的结构；
- Phase 2 轻量化 search profile；
- Phase 2 / Phase 3 的并行 worker 自动裁剪；
- SB3 `dummy24 + 2-way` 作为更合理的正式默认；
- diffusion 在单 trial 内吃满 GPU，而不是盲目做 trial 并发；
- screening-only artifact policy 降低不必要 deploy checkpoint 成本。

这一章其实能非常好地体现：

> 我不是只会设计模型，也会认真经营算力预算和实验吞吐。

---

## 14. Artifact、lineage 与研究复现：项目不是跑完就散

### 14.1 为什么要专门讲 artifact

很多研究项目在“结果文件管理”上极其薄弱：

- 不知道哪个模型是当前正式 winner；
- 不知道某个 checkpoint 是哪次实验来的；
- 改个配置就找不到 lineage；
- 报告路径和模型路径靠人工拼。

这个项目在这方面明显做得更像一套长期维护的研究系统。

### 14.2 三层 artifact 结构

项目将 artifact 分成三层：

1. **canonical metadata / state**
   - 小、稳定、可跟踪
2. **heavy payload roots**
   - 真正的模型、report、历史 run
3. **sidecars**
   - 帮助 checkpoint 回连结构上下文

### 14.3 canonical metadata / state

核心 canonical surface：

- `artifacts/promoted/`
- `runtime/state/phase3/`
- `experiments/phase2/CURRENT.json`
- `experiments/phase3/CURRENT.json`
- `experiments/phase4/CURRENT.json`

它们的价值在于：

- 小而稳定；
- 可进 git；
- 便于快速知道“当前正式状态是什么”；
- 不需要每次都进 `runs/` 深处找大文件。

### 14.4 promoted models 不是裸 `.pth`

当前 promoted checkpoints 还配有：

- `.spec.json`
- promotion report
- pointer manifest

这意味着每个 retained checkpoint 都能回答：

- 它来自哪个 trial；
- 它对应哪种结构；
- 它的关键超参是什么；
- 它为什么被 promoted。

### 14.5 Phase 3 / Phase 4 的 promoted chain

典型 promoted chain 包括：

- Phase 2 baselines
- Phase 3 winners
- Phase 4 locked
- Phase 4 paper
- Phase 4 production

这些都有对应 pointer manifest。

项目甚至为此提供了专门审计脚本：

- `scripts/maintenance/audit_phase4_promotion_chain.py`

这已经明显超出普通研究项目的管理水平。

### 14.6 绝对路径、语义根、repo 相对化

`src/canonical_layers.py` 还专门处理了：

- 绝对路径回收；
- repo relative path normalization；
- semantic root 识别；
- atomic JSON 写入；
- pointer payload 生成。

这说明我已经开始认真处理：

- 不同机器路径不一致；
- tracked live-state 的 portability；
- metadata 层的长期维护性。

---

## 15. 测试、审计与质量保障：项目不是“跑通一次就好”

### 15.1 测试规模

当前仓库下约有 **70** 个测试文件，覆盖面明显不是摆设级别。

测试主题包括：

- 环境核心逻辑
- mask
- ledger schema
- offline dataset
- TCN / Mamba encoder
- baseline promotion
- final Optuna
- friction calibration
- LEAN sanity
- Phase 4 payload builders
- production report
- registry / model zoo 对齐
- run retention

这说明项目不是“只要当前脚本跑过就算完”，而是尽量把核心协议写成可回归验证的代码。

### 15.2 maintenance / audit 工具链

`scripts/maintenance/` 下维护了较完整的日常治理脚本，例如：

- `audit_preflight.py`
- `audit_control_plane.py`
- `audit_live_state_policy.py`
- `audit_log_surface.py`
- `audit_docs_contract.py`
- `repair_preflight_surfaces.py`
- `refresh_tracked_live_state.py`
- `inspect_model_artifacts.py`
- `materialize_model_spec_sidecars.py`
- `audit_phase4_promotion_chain.py`

这类脚本的意义是：

- 项目不只是能训练；
- 还能做 inspection、repair、audit、metadata normalization。

### 15.3 preflight / repair 的价值

这说明项目在长期维护中遇到过真实问题，例如：

- live state 与 payload drift；
- docs / control-plane 不一致；
- pointer stale；
- promoted metadata 缺失或不规范。

但更重要的是：项目没有把这些问题留在口头上，而是把它们产品化成脚本与流程。

---

## 16. 这个项目最能体现我的能力的地方

如果让我自己总结，这个项目最能体现的能力不止一种，而是以下几种能力的组合：

### 16.1 Quant Research 能力

- 会定义一个合理且现实的交易问题，而不是拍脑袋选任务。
- 会认真处理数据泄漏、动态宇宙、执行约束、blind window。
- 会把模型比较放进统一评估协议，而不是拿不同口径的结果横向吹。
- 会承认不同算法在 alignment tier 上的差异。

### 16.2 时序建模能力

- 不局限于单一模型；
- 理解 TCN、PatchTST、Mamba 各自适合表达什么结构；
- 会把单资产时序建模与跨资产截面建模拆分；
- 清楚知道 macro 在系统中的正确位置应该是什么。

### 16.3 RL / Offline RL 能力

- 不是只会调 SB3；
- 能把 online RL、offline RL、diffusion-based RL 放在统一框架中；
- 理解 action semantics、state protocol、训练成本与部署口径的关系。

### 16.4 系统设计能力

- 不是写单个模型，而是写多阶段 pipeline；
- 不是写一个 run，而是写 artifact / lineage / promotion / current state；
- 不是只训练，而是思考 phase boundary、resume、audit、repair。

### 16.5 工程优化能力

- 清楚哪些地方是瓶颈；
- 会从并发、缓存、内存分配、GPU runtime、trial scheduling 多角度优化；
- 能把“实验跑得动”变成项目的一部分，而不是一个临时脚本问题。

---

## 17. 项目里最难的几个问题，以及我是怎么解决的

这一节是面试最值得讲的部分。

### 17.1 难点一：模型设计不是单点问题，而是状态协议问题

真正难的不是“选 TCN 还是 PatchTST”，而是：

- 输入到底是什么？
- 是否要包含宏观状态？
- 是否要包含上一步持仓？
- 动作应该是直接权重还是 logits？
- 真实执行偏差如何回流到下一状态？

这个项目最终选择了：

- 用 `x_adj + tradeable_mask + macro + w_prev + delta_exec` 定义 observation；
- 用 logits action + env-side execution mapping；
- 用 `w_hard` 回流真实状态；
- 用 `delta_exec` 显式记录执行偏差。

这实际上解决的是一个**状态建模问题**，不是单纯模型堆叠问题。

### 17.2 难点二：如何避免 sim-to-real drift

很多量化项目只在 report 里写一句“考虑了交易成本”。  
这个项目更进一步，把 drift 的来源拆开处理：

- universe drift：PIT membership + tradeable mask
- feature drift：TS-only normalization
- action drift：action 先输出 logits，不直接装作自己能完美成交
- position drift：`w_soft / w_target / w_hard`
- execution drift：`delta_exec`
- validation drift：Phase 4 blind window + LEAN

这套思路是我认为项目最专业的部分之一。

### 17.3 难点三：代码加速与算力预算

高成本模型、长 pipeline、多阶段 CV、LEAN 验证，一旦没有资源规划，很快就会把项目拖垮。

这个项目里我做的不是单一优化，而是一套组合拳：

- Phase 2 reduction
- 轻量 baseline profile
- subprocess thread cap
- GPU runtime acceleration
- env step hot-path buffer reuse
- prepared data cache
- trial parallel scheduling
- diffusion OOM fallback
- cached fold / cached summary / dataset reuse

这意味着我不是“等机器更强”，而是在主动经营实验吞吐。

### 17.4 难点四：研究系统的长期可维护性

当实验很多、阶段很多、赢家会变、报告会更新时，如果没有 artifact 管理，很快就会混乱。

项目通过：

- `artifacts/promoted/`
- `runtime/state/phase3/`
- `CURRENT.json`
- `.spec.json`
- pointer manifest
- audit / repair 脚本

把这件事系统化了。

这类能力对于 Quant Research 团队也很有价值，因为研究项目一旦进入多人协作，最先崩的往往不是模型，而是管理与复现。

---

## 18. 项目的真实结果、亮点与需谨慎表述的边界

### 18.1 可以放心写的亮点

1. 已完成从数据层、环境层、模型层、Phase pipeline 到 LEAN 验证层的完整闭环。
2. 已有 4 个 Phase 3 promoted winners。
3. 已完成 `2024-01-02` 至 `2026-02-20` blind-window LEAN final。
4. 最优 tracking-passed track 在 LEAN blind final 下实现：
   - Total Return `63.00%`
   - CAGR `25.82%`
   - Sharpe `1.531`
   - Volatility `15.00%`
   - Max Drawdown `17.71%`
5. 另一条 production-facing report 链路实现：
   - Total Return `30.85%`
   - Sharpe `1.687`
   - Max Drawdown `10.44%`

### 18.2 需要谨慎表述的地方

1. **不要写成已 live。**
   - 当前更准确表述是：完成了 research/backtest/LEAN validation 主链路。

2. **不要把 paper 写成正式完成。**
   - 虽然有 `phase_b_paper_trading` 相关 runner / path，但你已经明确说明尚未真正做到稳定 paper/live 阶段。

3. **不要把 production report 写成“跑赢外部 benchmark”。**
   - 当前 report 里的 benchmark source 不是一个外部基准指数。

4. **不要把 friction calibration 写成已彻底解决执行校准。**
   - 更稳妥写法是：已搭建 friction parameter search / locking 流程，并接入 blind final。

5. **不要把 gated macro late fusion 写成当前默认主线。**
   - 当前已落地主线是 masked mixer + late concat。

### 18.3 最稳妥的结果口径

我建议在简历上优先引用：

- Phase 4 LEAN blind-window 的结果；
- 明确说明是 blind final / LEAN validation；
- 对指标使用绝对数字，不做过度扩展解释。

例如：

> 在 `2024-01-02` 至 `2026-02-20` 的 blind-window LEAN 验证中，最佳 tracking-passed 策略实现 `63.0%` 总收益、`1.53` Sharpe、`17.7%` 最大回撤。

这是一个比较稳、也比较有说服力的表述。

---

## 19. 简历可直接使用的版本

### 19.1 一句话版

独立构建了一个面向美股 `SP100` 动态成分股的端到端量化交易研究系统，覆盖 PIT 数据处理、带交易物理语义的组合环境、时序 backbone + cross-asset mixer、在线/离线 RL、Phase 2/3/4 分阶段筛选与 Optuna 调优，并通过 QuantConnect LEAN 完成 blind-window 验证。

### 19.2 三条 bullet 版（偏 Quant Research）

- 独立设计并实现端到端量化交易研究框架，针对 `SP100` 动态成分股构建 `PIT membership + 三层 tradeable mask + TS-only rolling normalization` 的防泄漏数据协议，并将组合控制问题定义为 `long-only + cash` 的权重决策任务。
- 设计带交易物理语义的 `StockEnv`，显式建模 `w_soft -> w_target -> w_hard` 三态权重流转、`delta_exec` 执行偏差、band/min notional/fee 等执行约束；统一接入 `TCN / PatchTST / Mamba`、`Attention / DeepSets` mixer 以及 `SAC / PPO / Diffusion-QL / IDQL` 等算法进行分阶段比较。
- 构建 Phase 2/3/4 研究流水线、artifact promotion 与 control-plane 体系，并在 QuantConnect LEAN blind-window 验证中取得最佳 tracking-passed 策略 `63.0%` total return、`1.53` Sharpe、`17.7%` max drawdown。

### 19.3 三条 bullet 版（偏 Quant + Engineering）

- 独立搭建多阶段量化研究 pipeline：`Phase 2 baseline matrix -> Phase 3 structural auto-iteration + final Optuna -> Phase 4 LEAN validation`，统一管理 `runner/config/artifact/pointer manifest/current state`，形成可复现、可追踪的实验闭环。
- 重点优化训练与回测吞吐：实现 env prepared-data cache、trial 级 `ProcessPoolExecutor` 并行、GPU runtime acceleration、subprocess thread cap、offline dataset reuse、OOM fallback 与 resume，显著提升大规模 trial 的可运行性。
- 设计并维护 70+ 测试文件与多类 audit/repair 脚本，覆盖环境协议、模型 registry、promotion chain、runtime state 与 docs contract，提升研究代码库的长期可维护性。

### 19.4 详细项目描述版（适合简历项目段落）

独立完成一个面向美股 `SP100/OEX` 动态成分股的端到端量化交易研究与验证系统。项目以组合权重控制为核心任务，围绕真实执行约束构建了完整研究闭环：在数据层实现 `PIT membership`、`availability/data_valid/min_history` 三层掩码与 `TS-only rolling normalization`；在环境层实现带交易物理语义的 `StockEnv`，显式建模 `w_soft/w_target/w_hard` 三态权重、账本净值递推、执行偏差 `delta_exec`、band/min trade notional/fee 等约束；在模型层统一接入 `TCN / PatchTST / Mamba` 时序 backbone、`Attention / DeepSets` cross-asset mixer 以及 `SAC / PPO / Diffusion-QL / IDQL` 等算法，并通过 `Phase 2 baseline screening -> Phase 3 structural iteration + Optuna tuning -> Phase 4 LEAN blind final` 的流程筛选与验证模型。项目还实现了 artifact promotion、runtime state、pointer manifest、preflight audit 与 repair 工具链，并在 `2024-01-02` 至 `2026-02-20` 的 LEAN blind-window 验证中取得最佳 tracking-passed 策略 `63.0%` total return、`1.53` Sharpe、`17.7%` max drawdown。

### 19.5 如果简历篇幅更短，推荐保留哪些关键词

- End-to-End Quant Research System
- PIT Membership
- TS-only Normalization
- Portfolio Control
- Cross-Asset Mixer
- RL / Offline RL
- Optuna
- LEAN Validation
- Artifact Lineage
- Trial Parallelism / Runtime Optimization

---

## 20. 面试时的 60 秒口述版

这个项目我把它定义成一个真实交易约束下的组合控制问题，而不是单只股票预测。具体来说，我针对 SP100 动态成分股构建了 PIT 数据协议和三层 tradeable mask，用 TS-only rolling normalization 保证不泄漏未来；然后自己实现了一个带交易物理语义的组合环境，核心是把模型输出区分成 `w_soft / w_target / w_hard`，并把真实执行偏差 `delta_exec` 回流到下一状态，降低 sim-to-real drift。模型层我没有只试一个算法，而是统一比较了 TCN、PatchTST、Mamba 这类时序 backbone，配合 Attention / DeepSets 这类 cross-asset mixer，以及 SAC、PPO、Diffusion-QL、IDQL 等算法。整个研究流程被拆成 Phase 2 baseline screening、Phase 3 structural iteration + final Optuna、Phase 4 LEAN blind validation，并配了 artifact promotion、pointer manifest 和 audit 工具。最终在 blind-window 的 LEAN 验证里，最佳 tracking-passed 策略做到 63% total return、1.53 Sharpe。

---

## 21. 面试高频问题与回答框架

### Q1：你为什么用 RL，而不是传统 alpha 因子框架？

建议回答：

因为我这个项目要解决的是**组合控制问题**，输出直接是整个投资组合的权重，而不是单资产打分。RL 的优势在于它天然能把：

- 当前持仓状态，
- 现金仓位，
- 执行偏差，
- 连续动作约束，

统一进一个 sequential decision process。  
当然，我并不是“为了用 RL 而用 RL”，所以我也把 baseline、结构搜索、alignment 管理和 LEAN blind validation 做得很重，确保它是一个可比较、可审计的研究系统，而不是算法秀。

### Q2：这个项目里最关键的数据问题是什么？

建议回答：

最关键的问题是**点时可交易宇宙**和**防泄漏 normalization**。  
如果 universe 是静态的，或者 normalization 偷看未来，那么后面所有模型结果都不可信。  
所以我重点做了：

- PIT membership；
- availability/data_valid/min_history 三层 mask；
- TS-only rolling normalization；
- 训练观测与执行估值的价格口径分离。

### Q3：你为什么要设计 `w_soft / w_target / w_hard`？

建议回答：

因为如果模型输出了一个理想权重，而系统下一步还假装自己真的拿到了那个理想权重，那么状态会越来越不真实。  
`w_soft` 是模型意图，`w_target` 是约束后的目标，`w_hard` 才是真实持仓。下一步状态回流必须使用 `w_hard`，这样才能降低 sim-to-real drift。这是我在项目里最重视的设计之一。

### Q4：cross-asset mixer 的意义是什么？

建议回答：

因为组合问题本质上是横截面竞争问题。单资产 backbone 只能看每只股票自己的时间结构，但它不知道“为什么当前应该配 A 而不是 B”。  
所以我引入了 attention / DeepSets 这类 mixer，并且非常重视 mask 传播，确保动态宇宙下无效 token 不会污染截面交互。

### Q5：你做了哪些工程优化？

建议回答：

这个项目体量比较大，如果不优化基本跑不动。我主要做了几类优化：

- trial 级并行和 worker 自动裁剪；
- subprocess thread cap；
- CUDA runtime acceleration；
- env step 的预分配 buffer 和 in-place 运算；
- prepared-data cache；
- offline dataset reuse；
- OOM fallback 和 resume；
- screening-only artifact policy，避免无意义 deploy 训练。

### Q6：这个项目现在离真正上线还有多远？

建议回答：

我会很诚实地说，目前已经完成了 research/backtest/LEAN validation 主链路，但还没有进入成熟的 live / 长期 paper 阶段。  
现在最适合说的是：我已经把从研究、筛选、调优到 blind-window LEAN 验证的主系统做出来了，后续若进入 live，需要继续补 broker integration、实时状态管理、长期 paper 验证和生产风控。

---

## 22. 如果我要把这个项目讲得更像 Quant Research，而不是纯工程

面试或简历里应该优先强调以下表达：

- 我研究的是**组合控制问题**，不是单资产预测。
- 我重点解决的是**PIT 数据协议、状态一致性、backtest-to-live drift**。
- 我把不同模型放进统一验证框架里比较，而不是孤立试验。
- 我最终用 LEAN blind-window 做验证，而不是只停留在本地 env。

如果过度强调以下内容，容易把方向带偏：

- “我写了很多脚本”
- “我有很多配置文件”
- “我实现了很多模型”

这些当然也重要，但对于 Quant Research 岗位，更应该先强调：

> 我知道什么是正确的问题定义、什么是可信的验证、什么是现实约束下可辩护的研究结果。

---

## 23. 如果我要把这个项目讲得更像“有工程深度的 Quant Research”

推荐用这样的结构：

1. **问题定义**
   - 动态成分股、日频、long-only + cash、真实执行约束。
2. **数据协议**
   - PIT membership、三层 mask、TS-only normalization。
3. **环境设计**
   - `w_soft/w_target/w_hard`、ledger、delta_exec。
4. **模型设计**
   - 时序 backbone + cross-asset mixer + RL/offline RL。
5. **研究流程**
   - Phase 2 / 3 / 4。
6. **验证**
   - LEAN blind final。
7. **工程优化**
   - 并行、缓存、OOM fallback、artifact lineage。

这样讲出来，面试官通常会认为你：

- 研究逻辑完整；
- 工程意识强；
- 不会只停留在表面模型名称。

---

## 24. 关键词与术语表

### 24.1 核心术语

- `PIT`：Point-in-Time
- `TS-only normalization`：仅使用历史窗口的时间序列标准化
- `tradeable_mask`：最终可交易掩码
- `w_soft / w_target / w_hard`：模型意图 / 目标可执行权重 / 真实物理权重
- `delta_exec`：执行偏差
- `cross-asset mixer`：截面资产交互层
- `alignment tier`：实现与正式 Phase 3 准入等级
- `promoted artifacts`：正式晋级产物
- `blind final`：锁定参数与模型后的盲测区间验证

### 24.2 关键代码路径速查

- 训练入口：`src/train.py`
- runner dispatch：`src/runners/`
- 主实现：`src/train_impl.py`
- 环境：`src/envs/stock_env.py`
- mask：`src/envs/masks.py`
- 标准化：`src/envs/ts_normalizer.py`
- offline dataset：`src/data/offline_dataset.py`
- temporal encoders：`src/models/encoders/`
- mixers：`src/models/mixers/`
- online policies：`src/policies/`
- offline RL agents：`src/rl_agents/`
- pipeline：`src/pipeline/`
- 当前流程手册：`PIPELINE.md`
- artifact 手册：`ARTIFACTS.md`
- 当前控制面：`docs/CURRENT_CONTRACT.md`
- 模型注册表：`docs/MODEL_ZOO.md`
- 对齐规则：`docs/ALIGNMENT.md`
- LEAN 指南：`docs/LEAN_GUIDE.md`

---

## 25. 最后的总结：这个项目最应该被怎么理解

如果我要给这个项目下一个最准确的定义，我不会说：

> 这是一个炒股模型。

我会说：

> 这是一个围绕真实交易约束构建的、端到端的量化组合研究与验证系统。它不仅包含模型，还包含正确的数据协议、环境语义、分阶段研究流程、blind-window 验证以及可追踪的产物治理。

如果把它写进简历，最值得突出的并不是“用了多少模型名词”，而是下面这句话：

> 我独立搭建了一套能把量化研究真正跑通、管住、验证掉的系统。

这才是这个项目最有价值的地方。
