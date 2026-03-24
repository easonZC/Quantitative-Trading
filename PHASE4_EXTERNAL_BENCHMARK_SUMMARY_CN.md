# Phase 4 外部 Benchmark 报告摘要（中文）

本文档用于把最新落地的正式外部 benchmark 报告，整理成更适合简历、面试、项目介绍直接引用的中文摘要。

对应的正式产物是：

- `runs/reports/20260323-072921/external_benchmark_report.json`
- `runs/reports/20260323-072921/external_benchmark_report.md`

这份摘要页的目标不是替代正式报告，而是帮助快速回答下面这些问题：

- 当前默认 promoted 轨道，相对外部 benchmark 到底表现如何？
- 为什么之前的 `production_report.json` 不能直接当外部 benchmark 报告？
- 当前结果应该如何在项目介绍中被诚实、专业地表述？
- `track_01` 和 `track_04` 在对外叙述时应该怎么区分？

---

## 1. 这份报告解决了什么问题

此前仓库中已经有：

- `track_report.json`：四轨 blind-window 验证结果
- `production_report.json`：生产汇总包

但这两者都不等于“正式外部 benchmark 报告”。

尤其是 `production_report.json` 中的：

- `benchmark_source = "lean_ledger_strategy"`

这意味着它的 benchmark 语义更接近内部生产对账口径，而不是严格意义上的外部 `^OEX` / `OEF` 对照。

因此，这次新增的外部 benchmark 报告，单独完成了下面这件事：

- 以 Phase 4 locked final 当前默认 promoted 轨道 `track_01`
- 对齐同一 blind window
- 正式比较外部 `^OEX` 与 `OEF`
- 输出 `benchmark_total_return / excess_return / tracking_error / information_ratio / beta / alpha_annualized / correlation`

这使得项目第一次具备了可以直接对外引用的“正式 benchmark 对照层”。

---

## 2. 当前正式报告对应的是哪条轨道

本次正式外部 benchmark 报告，绑定的是当前 locked final 的默认 promoted 轨道：

- `track_01`
- `model_id = diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql`

对应 blind window：

- `2024-01-02 -> 2026-02-20`

也就是说，这份外部 benchmark 报告回答的是：

- 当前默认 promotion / production 链收口到的那条轨，在外部 benchmark 视角下表现如何？

它回答的不是：

- 四条轨里谁对外 benchmark 最强
- tracking 达标视角下最值得推哪条

这两个问题仍然要和 `track_report.json` 一起看。

---

## 3. 当前默认 promoted 轨 `track_01` 的正式 benchmark 结果

### 3.1 策略自身结果

`track_01` 在当前 blind window 上的核心 LEAN 指标为：

- `total_return = 30.8457%`
- `CAGR = 13.4735%`
- `Sharpe = 1.6873`
- `Max Drawdown = 10.4359%`
- `tracking_error_pct = 11.7494%`

这组数字说明：

- 它本身并不是一条弱策略
- 风险收益比并不差
- 回撤控制也不错
- 但它不等于“外部 benchmark 一定被跑赢”

---

### 3.2 相对 `^OEX` 的正式结果

外部 benchmark 报告显示，在同一 blind window 上：

- `^OEX total_return = 51.9699%`
- 策略 `track_01 total_return = 30.8457%`
- `excess_return = -21.1241%`
- `tracking_error = 12.3434%`
- `information_ratio = -0.6635`
- `beta = 0.3324`
- `alpha_annualized = 0.0592`
- `correlation = 0.7459`

这组结果非常值得认真解读：

- 如果只看绝对收益，`track_01` 在这个窗口里**没有跑赢 `^OEX`**
- 但它的 `Sharpe` 实际上高于报告里的 `^OEX Sharpe`
- 它的 `Max Drawdown` 明显小于 `^OEX`
- 它的 `beta` 只有约 `0.33`，说明它并不是一条强 Beta 暴露策略
- 在这种低 Beta 前提下，`alpha_annualized` 仍为正

换句话说：

- `track_01` 没有在绝对收益上赢过 `^OEX`
- 但它呈现出的是一种**更低风险暴露、较强风险收益比、较好回撤控制**的风格
- 因此它更像一条“低 Beta、高风险调整收益倾向”的策略，而不是一条简单追求指数超额收益的高暴露策略

---

### 3.3 相对 `OEF` 的正式结果

同一份报告中，相对 `OEF` 的结果为：

- `OEF total_return = 55.3021%`
- 策略 `track_01 total_return = 30.8457%`
- `excess_return = -24.4564%`
- `tracking_error = 12.2912%`
- `information_ratio = -0.7486`
- `beta = 0.3335`
- `alpha_annualized = 0.0556`
- `correlation = 0.7455`

结论和 `^OEX` 很接近：

- 相对可交易 ETF 对照，`track_01` 也没有在绝对收益上跑赢
- 但它的收益风格仍然体现出低 Beta、低回撤、正 alpha 的特征

---

## 4. 这个结果应该怎么诚实地讲

如果站在项目介绍和面试表达角度，我认为最专业的表述不是：

- “我们已经显著跑赢 benchmark”

因为对于当前默认 promoted 轨 `track_01` 来说，这句话不成立。

更准确、更有说服力的表述应该是：

- 项目已经从内部 production-facing 汇总报告，推进到正式外部 benchmark 报告层
- 当前默认 promoted 轨 `track_01` 在 `2024-01-02 -> 2026-02-20` blind window 上没有在绝对收益上跑赢 `^OEX / OEF`
- 但它表现出较强的风险调整收益、较低回撤和较低 Beta 暴露
- 因此，这条策略更像一条“低 Beta、风险控制更强”的策略，而不是单纯追求指数超额收益最大化的高暴露策略

这种说法的好处是：

- 真实
- 不夸大
- 能体现你对策略风格和 benchmark 语义的理解
- 面试官会更容易相信你

---

## 5. `track_01` 和 `track_04` 应该怎么一起讲

这是当前项目里最有价值的研究结论之一。

当前仓库里已经非常明确地出现了两种“最好”的定义：

- 默认 promotion / production 收口视角：`track_01`
- tracking 达标视角：`track_04`

`track_04` 的 locked final 结果为：

- `total_return = 63.0037%`
- `CAGR = 25.8243%`
- `Sharpe = 1.5312`
- `Max Drawdown = 17.7061%`
- `tracking_error_pct = 4.8240%`

### 一个非常重要的推论

由于本次正式外部 benchmark 报告给出的同窗 benchmark 收益分别是：

- `^OEX total_return = 51.9699%`
- `OEF total_return = 55.3021%`

因此可以合理推断：

- 若只从同一 blind window 的绝对收益角度看，`track_04` **大概率已经跑赢** `^OEX`
- 也**大概率已经跑赢** `OEF`

按同窗总收益直接计算，可得到一个方向性推断：

- `track_04` 相对 `^OEX` 的总收益差大约为 `+11.03%`
- `track_04` 相对 `OEF` 的总收益差大约为 `+7.70%`

但这里必须强调：

- 这只是基于同一 blind window 总收益的**合理推断**
- 还不是一份为 `track_04` 单独生成的正式 external benchmark report

所以，当前最严谨的说法是：

- `track_01` 已经有正式外部 benchmark 报告
- `track_04` 在收益与 tracking 达标视角下看起来更强，而且很可能也具备更好的外部 benchmark 超额收益表现
- 但若要正式对外引用，最好继续为 `track_04` 单独生成一份同规格 benchmark 报告

---

## 6. 这对简历和面试意味着什么

这次补齐外部 benchmark 报告后，你对项目的讲法会更成熟：

### 可以明确讲的

- 我把项目从内部研究结果，推进到了正式 external benchmark report 层
- 当前系统可以独立输出 `^OEX / OEF` 对照结果，而不是只依赖内部 production bundle
- 我区分了“默认 promoted 轨”与“tracking 达标轨”的不同最优标准
- 我没有把生产汇总包误当成外部 benchmark 报告使用

### 不建议直接讲成

- “默认主策略已经稳定跑赢 `^OEX`”

因为从当前正式报告看，这样说不严谨。

### 更强的讲法

- 当前默认 production 轨在绝对收益上没有跑赢外部 benchmark，但它展现出更低 Beta、更低回撤和更高风险调整收益倾向
- 另一方面，tracking 达标轨 `track_04` 在同一 blind window 上展现出更高的绝对收益，因此后续最有价值的工作，是把 `track_04` 也推进到正式 external benchmark report 层

这会让项目显得：

- 更真实
- 更专业
- 更像严肃研究，而不是只挑最好看的数字讲故事

---

## 7. 当前最值得继续做的下一步

如果沿着这条线继续精修，我建议下一步是：

1. 为 `track_04` 单独生成一份同规格外部 benchmark 报告  
2. 把 `track_01` 与 `track_04` 的 benchmark、tracking、回撤、收益风格放在同一页对比  
3. 进一步形成一页“模型选择准则总结”，明确：
   - 为什么默认 promoted 轨是 `track_01`
   - 为什么 tracking 达标视角更偏向 `track_04`
   - 什么时候应该优先看收益
   - 什么时候应该优先看 tracking 和交付稳定性

---

## 8. 一句话结论

这次新增的正式外部 benchmark 报告，最大的价值不只是多了几组对照数字，而是让整个项目第一次具备了：

- 将 internal production bundle 与 formal external benchmark report 清晰分层
- 对默认 promoted 轨道做正式外部基准比较
- 用更专业、更诚实的方式讲清楚策略风格与 benchmark 关系

这对项目质量、对外呈现质量、以及你后续写简历和面试表达，都会有非常实在的帮助。
