# 项目精修待办清单（贴合当前仓库现状）

本文档不是泛泛而谈的“以后可以做什么”，而是基于当前仓库已经完成的 Phase 2 / 3 / 4 结果面、文档面和工程面，给出一份更适合继续打磨项目质量、答辩质量、简历呈现质量的精修路线图。

当前判断原则很简单：

- 不优先做“再堆一个新模型”这种边际收益已经下降的工作。
- 优先做能明显提升项目可信度、可解释性、可展示性、可审计性的工作。
- 优先做能直接帮助简历、面试、项目介绍和后续 live/paper 过渡的工作。

---

## 0. 当前项目状态速记

从仓库当前状态看，这个项目已经不是“原型”了，而是一个完成度很高的量化研究与工程化系统：

- 主研究主线已经完成了 `Phase 2 -> Phase 3 -> Phase 4` 的闭环。
- 当前公开入口已经收敛到 `src/train.py -> src/runners/* -> src/pipeline/phase{2,3,4}/*`。
- Phase 4 真实产物已经存在：
  - `runs/reports/20260312-025222/track_report.json`
  - `runs/reports/20260312-033116/production_report.json`
  - `runs/paper_trading/20260312-182330/phase_b_paper_trading_report.json`
  - `artifacts/promoted/phase4_locked/current/pointer_manifest.json`
  - `artifacts/promoted/phase4_production/current/pointer_manifest.json`
  - `artifacts/promoted/phase4_paper/current/pointer_manifest.json`
- 文档层已经相对完整：
  - `ARCHITECTURE.md`
  - `PIPELINE.md`
  - `ARTIFACTS.md`
  - `docs/CURRENT_CONTRACT.md`
  - `docs/LEAN_GUIDE.md`
- 测试并不薄弱，`tests/` 下已经存在大量 Phase 2 / 3 / 4、env、artifact、pointer、LEAN sanity 相关测试。

所以，当前最值得精修的方向，不是“补齐最基础的东西”，而是把已有成果打磨成：

1. 更容易对外讲清楚  
2. 更容易审计和复现  
3. 更容易证明结果可信  
4. 更容易直接转化成简历、面试和项目展示材料  

---

## 1. 必须做

这部分是我认为最值得优先投入的精修项。它们的共同特点是：投入不算最低，但回报最大，而且能明显提升整个项目的完成度。

### 1.1 正式补一套外部 benchmark 对照报告

#### 为什么这是“必须做”

当前 `runs/reports/20260312-033116/production_report.json` 的 `benchmark_source` 仍然是 `lean_ledger_strategy`。这意味着：

- 当前 production bundle 更像“生产汇总包”
- 它还不能直接作为“相对 `^OEX` / `OEF` 的正式超额收益证明”
- 这会限制项目在简历、面试、项目介绍中的说服力

简单说，现在项目“已经跑出了结果”，但“结果对谁、怎么比、比赢了什么”这件事还可以再更正式。

#### 应该补什么

建议单独补一个正式的 benchmark report 层，至少包括：

- 相对 `^OEX` 的累计收益对比
- 相对 `^OEX` 的超额收益曲线
- 相对 `^OEX` 的 alpha / beta / information ratio
- 相对 `^OEX` 的 tracking error
- `OEF` 作为可交易对照基准的附加报告
- 说明 `production bundle` 与 `external benchmark report` 是两个不同层次的产物

#### 最好沉淀成哪些产物

- 新增一个明确的结果文档，例如：
  - `RESULTS.md`
  - 或 `analysis/phase4/RESULTS_SUMMARY.md`
- 新增图表产物目录，例如：
  - `analysis/phase4/figures/`
- 若要走工程化路线，可增加一个 report builder：
  - `src/pipeline/phase4/benchmark_reporting.py`
  - 或在现有 `reporting.py` / `production_payloads.py` 基础上扩展

#### 验收标准

- 项目能明确回答“相对 `^OEX` 到底好多少”
- 项目能明确回答“tracking error 是多少，是否可接受”
- production bundle 与 benchmark report 不再混淆
- 以后写简历和面试时，不再需要口头解释“这个 benchmark_source 不是外部基准”

---

### 1.2 把 Phase 4 promotion 链做成自动审计面

#### 为什么这是“必须做”

当前项目最强的一个工程点，不只是模型，而是：

- 有 canonical pointer / promoted metadata
- 有 `phase4_locked / phase4_paper / phase4_production`
- 有比较清晰的 artifact lineage

但如果这条链不能一键校验，那么它更多还是“架构设计很好”，还不完全是“工程上可审计、可落地、可复查”。

#### 当前已经有的基础

- `artifacts/promoted/phase4_locked/current/pointer_manifest.json`
- `artifacts/promoted/phase4_paper/current/pointer_manifest.json`
- `artifacts/promoted/phase4_production/current/pointer_manifest.json`
- `tests/` 中已经有 control plane / docs contract / artifact 等相关测试基础

#### 应该补什么

建议新增一个更明确的 Phase 4 审计脚本或审计入口，自动检查：

- pointer 文件存在
- canonical report 存在
- SHA 对齐
- source lineage 不断链
- `best_models -> phase4_locked -> phase4_paper -> phase4_production` 关系完整
- 当前 `CURRENT.json` / promoted pointer / runtime state 之间没有语义冲突

#### 最好沉淀成哪些产物

- 一个可重复运行的 audit 脚本，例如：
  - `scripts/maintenance/audit_phase4_chain.py`
  - 或 `scripts/pipeline/audit_phase4_chain.py`
- 一个清晰的审计输出，例如：
  - `analysis/phase4/audit_report.md`
  - 或 `analysis/phase4/audit_report.json`
- 对应测试：
  - `tests/test_phase4_chain_audit.py`

#### 验收标准

- 任何人拿到仓库后，可以一键验证当前 promoted 链是否健康
- 以后简历里写“工程化 pipeline / artifact promotion / 可审计 control plane”时更有证据
- 项目从“研究仓库”更进一步变成“研究 + 交付仓库”

---

### 1.3 补一份真正面向展示的结果总览文档

#### 为什么这是“必须做”

你现在已经有很多深度文档：

- `ARCHITECTURE.md`
- `project_resume_deep_dive_cn.md`
- `resume_project_entry_cn.md`

但仍然缺一份特别适合直接对外展示的“结果总览页”。

换句话说，你现在“解释很强”，但“结果呈现页”还不够集中。

#### 这份文档应该服务谁

- 你自己写简历时快速引用
- 面试时快速讲项目
- 写项目介绍时直接复制提炼
- 后续写 README 精简版或 portfolio 页时直接改写

#### 应该包含什么

- 1 段项目定位
- 1 段你独立完成的范围
- 1 段核心研究问题
- 1 段工程难点
- 1 张阶段路线图（Phase 2 / 3 / 4）
- 1 张结果表格
- 1 张“当前最强结果如何解读”的说明
- 1 段“当前尚未做 paper/live，但系统已经具备哪些基础”

#### 最好落在哪

- `PROJECT_RESULTS_SUMMARY_CN.md`
- 或 `analysis/phase4/RESULTS_SUMMARY_CN.md`

#### 验收标准

- 文档长度控制在可读范围内
- 可以 5 分钟讲清项目
- 可以直接抽取成简历 bullet
- 可以直接作为“项目首页摘要”

---

## 2. 高回报可做

这部分不是绝对必须马上做，但如果继续往上打磨，回报会非常高，尤其对面试、答辩和项目说服力帮助很大。

### 2.1 把 `track_01` 与 `track_04` 的差异写成正式结论

#### 为什么值得做

当前项目里有一个非常有价值、而且很适合在面试里展开的点：

- 默认 promotion 收口轨是 `track_01`
- 但 tracking 达标视角下，`track_04` 更强
- 当前 `track_report.json` 中也能直接看到四轨 tracking error 的差异，`track_01` 约 `11.749%`，`track_04` 约 `4.824%`

这不是“瑕疵”，而是非常有价值的研究结论：

- 默认收口视角和 tracking 稳定性视角并不总是同一个最优点
- 这说明项目已经进入“模型选择准则”层面的真实 trade-off，而不是停留在单一收益指标比较

#### 应该怎么做

建议单独写一个短结论页：

- 为什么 `track_01` 成为默认 promotion 收口
- 为什么 `track_04` 在 tracking 达标视角更强
- 这代表了什么模型选择哲学
- 后续是继续压 tracking error，还是继续压收益回撤比

#### 最好沉淀成什么

- `analysis/phase4/TRACK_SELECTION_NOTE_CN.md`
- 或并入结果总览文档的独立小节

#### 验收标准

- 面试时可以非常自然地讲“为什么不是简单选收益最高那个”
- 项目显得更像真实量化研究，而不是单纯堆指标

---

### 2.2 把性能优化证据从“做过”变成“可证明”

#### 为什么值得做

这是你项目非常强、但现在仍有继续拔高空间的一点。

你真正花了很多力气的地方并不只是模型设计，还有：

- 向量化
- 预分配 buffer
- 多线程 / 多进程
- pipeline 编排
- 数据层预处理和缓存化

这些能力对于工程型岗位、量化平台岗位、研究工程混合岗位都很加分。

#### 当前问题

现在这些内容更多分散在代码和文档叙述里，缺少一份明确的“性能优化证据包”。

#### 建议补什么

- 一页性能优化说明
- 若可能，补简单的 before/after 对比
- 说明瓶颈在哪里、为什么这样优化、带来什么收益

#### 最好落在哪

- `docs/ENGINEERING_PERFORMANCE_NOTE_CN.md`
- 或 `analysis/performance/README.md`

#### 验收标准

- 能讲清楚“为什么这个系统能跑得动”
- 能把工程贡献和模型贡献分开说明
- 简历上写 `vectorization / multiprocessing / preallocated buffers / pipeline orchestration` 更有底气

---

### 2.3 补图表资产，而不是只保留 JSON/MD

#### 为什么值得做

现在结果产物已经不少，但图表资产很薄。`analysis/phase4/` 目前也只有一个 `README.md`，这说明“分析输出面”还有很大空间。

对展示来说，图比字更有效。

#### 最值得先补的图

- 净值曲线：策略 vs `^OEX`
- 回撤曲线
- 换手 / 成本时序
- 四轨对比图
- tracking error 对比图
- 不同模型族对比图（TCN / Mamba / PatchTST）

#### 最好落在哪

- `analysis/phase4/figures/`
- `analysis/phase4/charts/`

#### 验收标准

- 以后做汇报时不用再从 JSON 临时抠数字
- 面试时可以直接给图，不需要只口述

---

### 2.4 把 paper/live prep 再往前推半步

#### 为什么值得做

你现在还没做 live，这完全没问题；而且文档里也没有强行冒充已经 live。

但如果能把 paper/live 过渡层再做完整一点，项目成熟度会明显上升。

#### 最值得补的不是“真上实盘”，而是这些

- daily healthcheck
- drift monitoring
- paper continuation 的异常告警
- 关键运行状态摘要
- 失败时如何 fallback

#### 最好落在哪

- `docs/PAPER_LIVE_PREP_CN.md`
- 或 `docs/OPERATOR_RUNBOOK.md` 的补充分节

#### 验收标准

- 项目能更像“随时可以往实盘推进”
- 你在面试里可以更自然地回答“为什么还没 live，但为什么我认为它具备 live prep 基础”

---

## 3. 可选锦上添花

这部分不会决定项目成败，但会进一步提升项目完成度和审美。

### 3.1 继续清理术语与历史 alias

你现在文档层已经清得很不错了，但从长期维护看，仍然可以继续减少这些混用：

- execution mode 历史 alias
- pointer / control plane 的中英混写
- 旧 runner 名称
- 旧路径语义

这个工作的价值不是“看着更整洁”，而是以后不容易误读。

---

### 3.2 把 README 做成真正对外友好的入口

如果未来想让这个项目更像一个完整作品，而不只是你自己最熟悉的研究仓库，那么 `README.md` 还可以继续增强：

- 3 行项目定位
- 1 张系统图
- 1 张阶段路线图
- 1 张最终结果表
- 文档索引
- 快速开始入口

这样外部读者第一眼就能知道这是个什么级别的项目。

---

### 3.3 增加一份“面试答辩提纲”

这个非常实用，而且成本不高。

建议单独整理一份文档，直接回答这些问题：

- 你做这个项目的目标是什么
- 为什么选 RL 而不是纯监督学习
- 为什么需要 `Phase 2 -> 3 -> 4`
- 为什么要做 LEAN 对账
- 为什么 `track_01` 和 `track_04` 会分裂
- 你最难的工程问题是什么
- 你最难的研究问题是什么

这份文档不一定对外公开，但对你自己非常有价值。

---

## 4. 当前不建议优先做

这些事情不是不能做，而是当前阶段性价比不高。

### 4.1 继续大量扩展模型 zoo

原因很简单：

- 当前主线已经有足够强的研究深度
- 新增模型的边际收益在下降
- 对外展示时，别人更关心你为什么选、怎么筛、怎么验证，而不是你列了多少模型名

### 4.2 大规模重构 Phase 3 helper

这个在当前阶段不划算。

因为现在项目更值得精修的，是：

- Phase 4 真实链路验真
- benchmark 口径补齐
- 结果资产和展示资产补齐

### 4.3 过早包装成“已经 live 的系统”

这反而危险。

你现在最好的策略是：

- 明确说还没到 live
- 但系统已经完成了研究闭环、LEAN 验证链和 paper continuation
- 强调你没有夸大项目状态

这会比“模糊说已经接近 live”更可信。

---

## 5. 推荐执行顺序

如果只按性价比排，我建议你按下面顺序推进：

1. 正式补外部 benchmark 报告  
2. 做 Phase 4 promotion 链自动审计  
3. 做结果总览文档  
4. 补图表资产  
5. 写 `track_01` vs `track_04` 的正式结论  
6. 做性能优化证据页  
7. 做 paper/live prep 补充说明  

---

## 6. 一句话总结

这个项目当前已经不缺“研究内容”和“工程内容”本身，最值得继续精修的，是把已有成果进一步提升为：

- 可对外讲清楚
- 可形式化证明
- 可稳定审计
- 可直接展示
- 可直接转化成简历、面试和项目介绍资产

如果接下来只允许再做少数几件事，那么最应该优先补的就是：

- 正式 benchmark 报告
- Phase 4 审计面
- 结果总览文档 + 图表资产
