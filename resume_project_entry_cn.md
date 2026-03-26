# Quantitative-Trading 简历项目条目（中文精简版）

> 用途：从长版技术档案中抽取出真正适合一页简历直接使用的项目描述。  
> 岗位方向：**Quant Research**。  
> 使用建议：优先用“推荐版（三条 bullet）”；如果版面更紧，再退到“两条 bullet”或“一句话版”。

---

## 1. 推荐标题

**端到端深度强化学习量化交易研究与验证系统（SP100 / LEAN）**

可选简写：

- **SP100 端到端量化交易研究系统**
- **基于 RL 的美股组合决策研究框架**

---

## 2. 最推荐版本（三条 bullet，适合一页简历）

### 2.1 标准版

**端到端深度强化学习量化交易研究与验证系统（SP100 / LEAN）**  
独立完成

- 面向美股 `SP100/OEX` 动态成分股构建端到端组合决策系统，设计 `PIT membership + availability/data_valid/min_history` 三层 `tradeable_mask` 与 `TS-only rolling normalization`，将任务定义为 `long-only + cash` 的组合权重控制而非单资产预测。
- 自研带交易物理语义的 `StockEnv`，显式建模 `w_soft -> w_target -> w_hard` 三态权重流转、账本式 `NAV` 递推、`delta_exec` 执行偏差、`Top-K / band / min_trade_notional / fees` 等执行约束；统一接入 `TCN / PatchTST / Mamba`、`Attention / DeepSets` mixer 及 `SAC / PPO / Diffusion-QL / IDQL`，并搭建 `Phase 2 baseline screening -> Phase 3 structural iteration + Optuna -> Phase 4 LEAN blind final` 流水线。
- 完成 artifact promotion、runtime state、pointer manifest、audit/repair 工具链与并行加速优化（trial 并行、prepared-data cache、OOM fallback、resume）；在 `2024-01-02` 至 `2026-02-20` 的 LEAN blind-window 验证中，最佳 `tracking-passed` 策略取得 **`63.0%` total return、`1.53` Sharpe、`17.7%` max drawdown**。

### 2.2 更偏 Quant Research 的写法

**端到端深度强化学习量化交易研究与验证系统（SP100 / LEAN）**  
独立完成

- 将美股动态成分股资产配置问题 formalize 为真实交易约束下的 sequential portfolio control task，围绕 `PIT universe`、防泄漏标准化、持仓状态回流与 blind-window 验证构建完整研究协议。
- 设计并比较多种时序 backbone（`TCN / PatchTST / Mamba`）、cross-asset 结构（`Attention / DeepSets`）与在线/离线 RL 算法（`SAC / PPO / Diffusion-QL / IDQL`），通过 `Phase 2/3/4` 分阶段 pipeline、walk-forward folds 与 Optuna finalists tuning 完成系统性筛选。
- 将 promoted winners 接入 QuantConnect LEAN 做 blind final 与 production-facing report，最佳 `tracking-passed` 策略在 `2024-01-02` 至 `2026-02-20` 区间实现 **`63.0%` 总收益、`1.53` Sharpe、`17.7%` 最大回撤**。

---

## 3. 两条 bullet 版本（版面更紧时使用）

**端到端深度强化学习量化交易研究与验证系统（SP100 / LEAN）**  
独立完成

- 构建面向美股 `SP100` 动态成分股的端到端组合决策系统，设计 `PIT membership`、三层 `tradeable_mask`、`TS-only normalization` 与带交易物理语义的 `StockEnv`，显式建模 `w_soft / w_target / w_hard`、账本净值递推和执行约束。
- 统一比较 `TCN / PatchTST / Mamba`、`Attention / DeepSets`、`SAC / PPO / Diffusion-QL / IDQL` 等模型与算法，并搭建 `Phase 2/3/4 + Optuna + LEAN blind final` 流水线；最佳 `tracking-passed` 策略在 LEAN blind-window 上取得 **`63.0%` total return、`1.53` Sharpe、`17.7%` max drawdown**。

---

## 4. 超短版本（一句话版）

独立构建了一个面向美股 `SP100` 动态成分股的端到端量化交易研究系统，覆盖 `PIT` 数据协议、带交易物理语义的组合环境、时序 backbone + cross-asset mixer、在线/离线 RL、`Phase 2/3/4` 流水线与 LEAN blind-window 验证，最佳 `tracking-passed` 策略实现 **`63.0%` total return、`1.53` Sharpe、`17.7%` max drawdown**。

---

## 5. 如果一页简历只能写 2 到 3 个亮点，建议优先保留

### 5.1 优先级最高的三个点

1. **问题定义对**
   - 不是价格预测，而是动态成分股下的组合控制问题。

2. **研究系统完整**
   - 有数据协议、环境、模型、Phase pipeline、LEAN blind final。

3. **结果可量化**
   - 写出 blind-window LEAN 指标，而不是只说“效果较好”。

### 5.2 简历上最值得保留的关键词

- `PIT membership`
- `tradeable_mask`
- `TS-only normalization`
- `portfolio control`
- `StockEnv`
- `cross-asset mixer`
- `Diffusion-QL / IDQL / SAC`
- `Optuna`
- `LEAN blind final`

---

## 6. 指标怎么写最稳

### 6.1 最推荐的结果口径

建议写：

> 在 `2024-01-02` 至 `2026-02-20` 的 LEAN blind-window 验证中，最佳 `tracking-passed` 策略实现 `63.0%` total return、`1.53` Sharpe、`17.7%` max drawdown。

这样写的优点：

- 明确是 `LEAN`
- 明确是 `blind-window`
- 明确是 `tracking-passed`
- 数字足够有说服力

### 6.2 不建议直接这么写

- “策略收益率 63%”
- “Sharpe 1.53，稳定盈利”
- “上线 production，表现优秀”

原因：

- 缺少验证区间与口径；
- 容易被追问 benchmark / live / paper；
- 当前项目还不适合写成正式 live 生产系统。

---

## 7. 如果要放进中文简历，推荐排版

### 7.1 推荐排版模板

```text
端到端深度强化学习量化交易研究与验证系统（SP100 / LEAN）                  独立完成

- 面向美股 SP100/OEX 动态成分股构建端到端组合决策系统，设计 PIT membership、三层 tradeable_mask 与 TS-only rolling normalization，将任务定义为 long-only + cash 的组合权重控制。
- 自研带交易物理语义的 StockEnv，显式建模 w_soft/w_target/w_hard、账本式 NAV 递推、delta_exec 与 Top-K / band / fees 等执行约束；统一接入 TCN / PatchTST / Mamba、Attention / DeepSets 及 SAC / PPO / Diffusion-QL / IDQL。
- 搭建 Phase 2/3/4 + Optuna + LEAN blind final 研究流水线，并实现 artifact promotion、pointer manifest、audit/repair 与并行加速；最佳 tracking-passed 策略在 2024-01-02 至 2026-02-20 的 LEAN blind-window 上取得 63.0% total return、1.53 Sharpe、17.7% max drawdown。
```

### 7.2 如果简历更偏学术/研究

可以把第二条前半句改成：

> 设计真实交易约束下的 sequential portfolio control 环境...

### 7.3 如果简历更偏工程

可以把第三条前半句改成：

> 搭建多阶段量化研究 pipeline、artifact lineage 与 runtime control-plane...

---

## 8. 最后给自己的选择建议

如果你现在就要投递，我建议：

- **一页简历正文**：直接用第 2.1 节标准版。
- **如果版面特别紧**：用第 3 节两条 bullet 版。
- **如果后面还有项目补充说明或面试材料**：把第 2.2 节 Quant Research 版留给面试口述。

