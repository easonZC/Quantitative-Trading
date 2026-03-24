# Phase 4：`track_01` vs `track_04` 外部 Benchmark 对比总结（中文）

本文档基于两份已经正式落地的 external benchmark report：

- `track_01` 对应报告：
  - `runs/reports/20260323-072921/external_benchmark_report.json`
  - `runs/reports/20260323-072921/external_benchmark_report.md`
- `track_04` 对应报告：
  - `runs/reports/20260323-080715/external_benchmark_report.json`
  - `runs/reports/20260323-080715/external_benchmark_report.md`

目标很明确：

- 不再只靠 `track_report.json` 里的内部 LEAN 指标判断优劣
- 直接把两条最关键轨道放到正式外部 `^OEX / OEF` benchmark 视角下比较
- 帮助后续简历、面试、项目答辩时更准确地解释“为什么默认 promoted 轨是 `track_01`，但收益与 tracking 达标视角又很容易让人更偏向 `track_04`”

---

## 1. 先说结论

如果只看“正式 external benchmark report”这一层，当前最重要的结论其实非常清楚：

- `track_01` 没有在绝对收益上跑赢 `^OEX / OEF`
- `track_04` 已经正式跑赢 `^OEX / OEF`
- `track_04` 的外部 benchmark 结果，不再只是推断，而是已经有正式报告支撑

但与此同时：

- `track_01` 仍然有它存在的理由，它呈现的是更低 Beta、更低回撤、更高风险调整收益倾向
- `track_04` 更像一条更主动、更高暴露、收益更强的策略

所以，这不是简单的“谁绝对更好”，而是两个不同风格、不同交付哲学的最优点。

---

## 2. 两条轨道在 locked final 内部指标上的位置

### `track_01`

- `model_id = diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql`
- `total_return = 30.8457%`
- `CAGR = 13.4735%`
- `Sharpe = 1.6873`
- `Max Drawdown = 10.4359%`
- `tracking_error_pct = 11.7494%`

它的特点是：

- Sharpe 很强
- 回撤控制很好
- 风格偏稳
- 但 tracking error 没压进更舒服的区间

### `track_04`

- `model_id = non_diffusion_r2_PatchTST-Attn-EntmaxHard_sac`
- `total_return = 63.0037%`
- `CAGR = 25.8243%`
- `Sharpe = 1.5312`
- `Max Drawdown = 17.7061%`
- `tracking_error_pct = 4.8240%`

它的特点是：

- 绝对收益显著更强
- tracking 达标
- 回撤更大
- Sharpe 略低于 `track_01`

---

## 3. 相对 `^OEX` 的正式 benchmark 结论

### `track_01` vs `^OEX`

- `strategy_total_return = 30.8457%`
- `benchmark_total_return = 51.9699%`
- `excess_return = -21.1241%`
- `tracking_error = 12.3434%`
- `information_ratio = -0.6635`
- `beta = 0.3324`
- `alpha_annualized = 0.0592`
- `correlation = 0.7459`

解读：

- 没有在绝对收益上跑赢 `^OEX`
- 但 `beta` 很低，只有约 `0.33`
- 在低 Beta 下还能保持正 `alpha_annualized`
- 更像低暴露、风险调整收益优先的策略

### `track_04` vs `^OEX`

- `strategy_total_return = 63.0037%`
- `benchmark_total_return = 51.9699%`
- `excess_return = +11.0339%`
- `tracking_error = 11.1963%`
- `information_ratio = 0.2694`
- `beta = 0.6792`
- `alpha_annualized = 0.0980`
- `correlation = 0.7605`

解读：

- 已经正式跑赢 `^OEX`
- `information_ratio` 转正
- `beta` 显著高于 `track_01`
- `alpha_annualized` 也更强
- 说明它不是只靠单纯抬高 Beta 才拿到更高收益

### 小结

相对 `^OEX`，两条轨的差异可以概括为：

- `track_01`：更稳、更低 Beta，但没赢绝对收益
- `track_04`：收益更强，也正式赢了 benchmark，但风险暴露更高

---

## 4. 相对 `OEF` 的正式 benchmark 结论

### `track_01` vs `OEF`

- `strategy_total_return = 30.8457%`
- `benchmark_total_return = 55.3021%`
- `excess_return = -24.4564%`
- `tracking_error = 12.2912%`
- `information_ratio = -0.7486`
- `beta = 0.3335`
- `alpha_annualized = 0.0556`
- `correlation = 0.7455`

### `track_04` vs `OEF`

- `strategy_total_return = 63.0037%`
- `benchmark_total_return = 55.3021%`
- `excess_return = +7.7016%`
- `tracking_error = 11.1907%`
- `information_ratio = 0.1791`
- `beta = 0.6807`
- `alpha_annualized = 0.0908`
- `correlation = 0.7595`

### 小结

相对可交易 ETF 基准 `OEF`，结论和 `^OEX` 高度一致：

- `track_01` 没赢绝对收益
- `track_04` 正式赢了绝对收益
- `track_04` 仍维持正 `information_ratio`

这意味着：

- 如果你需要强调“正式外部 benchmark 超额收益”，当前更强的对外交付候选其实是 `track_04`
- 如果你需要强调“更稳的暴露与风格约束”，`track_01` 仍然有解释价值

---

## 5. 为什么默认 promoted 轨和 benchmark 最强轨会分裂

这恰恰说明项目已经进入到真正有研究价值的阶段。

如果一个项目到最后只有一种“最优”，那通常意味着：

- 指标维度太单一
- 约束不够真实
- 或者评估层不够细

而你现在这个项目已经出现了很典型的真实分裂：

- 默认 promoted / production 收口：偏 `track_01`
- tracking 达标 + 外部 benchmark 超额收益更强：偏 `track_04`

这说明当前项目并不是在回答“哪个模型分数最高”这么简单，而是在回答：

- 哪条轨更适合作为默认交付面
- 哪条轨更适合作为收益和 benchmark 视角下的主推面
- 哪条轨更适合继续往真实部署方向推进

这是一个明显更成熟的问题。

---

## 6. 如果用一句话分别概括两条轨

### `track_01`

可以概括成：

- 默认 promoted 轨
- 低 Beta、低回撤、风险调整收益强
- 但绝对收益没有跑赢外部 benchmark

### `track_04`

可以概括成：

- tracking 达标轨
- 绝对收益更强
- 已正式跑赢 `^OEX / OEF`
- 但暴露和回撤也更高

---

## 7. 对外讲项目时最推荐的说法

我认为最专业的说法不是：

- “我们的默认主策略已经全面跑赢 benchmark”

因为这会把 `track_01` 和 `track_04` 混在一起。

更准确的表述应该是：

- 项目当前已经形成了两条代表性轨道：
  - `track_01` 代表默认 promoted / production 收口风格，特点是低 Beta、低回撤、较强风险调整收益
  - `track_04` 代表 tracking 达标且外部 benchmark 超额收益更强的风格
- 在正式 external benchmark report 下，`track_04` 已经相对 `^OEX` 和 `OEF` 取得正超额收益
- 这说明项目不仅能做内部最优筛选，也已经进入了“交付风格选择”和“目标函数权衡”的真实工程阶段

这种说法的好处是：

- 不夸大
- 不偷换概念
- 能准确体现你对模型选择标准的理解
- 面试官更容易认可项目成熟度

---

## 8. 当前最自然的下一步

既然现在两条核心轨道都已经有了正式 external benchmark report，那么最自然的下一步就是：

1. 做一页更精炼的可视化对比页  
2. 把 `track_01` 与 `track_04` 的 benchmark 曲线、回撤、tracking error、beta、IR 放到同一页  
3. 再写一份“模型选择准则总结”，明确：
   - 为什么默认 promoted 轨不一定等于外部 benchmark 最强轨
   - 为什么 tracking、回撤、beta、IR 应该被一起看
   - 如果目标是 production / paper / 对外展示，应该分别优先选什么

---

## 9. 一句话总括

当前项目最值得强调的，不只是“我们跑了多少模型”，而是：

- 你已经把项目推进到了两条核心轨道都能接受正式 external benchmark 审视的阶段
- `track_01` 和 `track_04` 分别代表了两种不同但都合理的最优点
- 这使得整个项目从“研究结果展示”进一步升级成了“真实模型选择与交付权衡”的完整案例
