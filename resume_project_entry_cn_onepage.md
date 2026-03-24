# 一页中文简历最终版项目条目

> 用途：直接粘贴到一页中文简历的“项目经历”部分。  
> 风格目标：信息密度高、研究导向强、可面试展开、不过度夸张。  
> 建议：正文优先使用“版本 A（推荐）”；如果简历更偏工程或版面更紧，再选其他版本。

---

## 版本 A（推荐，最适合 Quant Research）

**端到端深度强化学习量化交易研究与验证系统（SP100 / LEAN）**  
独立完成

- 面向美股 `SP100/OEX` 动态成分股构建端到端组合决策系统，设计 `PIT membership`、`availability/data_valid/min_history` 三层 `tradeable_mask` 与 `TS-only rolling normalization`，将任务定义为 `long-only + cash` 的组合权重控制而非单资产预测。
- 自研带交易物理语义的 `StockEnv`，显式建模 `w_soft -> w_target -> w_hard` 三态权重流转、账本式 `NAV` 递推、`delta_exec` 执行偏差、`Top-K / band / min_trade_notional / fees` 等执行约束；统一接入 `TCN / PatchTST / Mamba`、`Attention / DeepSets` mixer 及 `SAC / PPO / Diffusion-QL / IDQL`。
- 搭建 `Phase 2 baseline screening -> Phase 3 structural iteration + final Optuna -> Phase 4 LEAN blind final` 多阶段研究流水线，并实现 artifact promotion、pointer manifest、audit/repair 与并行加速；最佳 `tracking-passed` 策略在 `2024-01-02` 至 `2026-02-20` 的 LEAN blind-window 上取得 **`63.0%` total return、`1.53` Sharpe、`17.7%` max drawdown**。

---

## 版本 B（更强调结果，适合版面较紧）

**端到端深度强化学习量化交易研究与验证系统（SP100 / LEAN）**  
独立完成

- 针对美股 `SP100` 动态成分股设计组合控制研究框架，构建 `PIT` 数据协议、三层 `tradeable_mask` 与防泄漏 `TS-only normalization`，将问题建模为真实交易约束下的 `long-only + cash` 权重决策。
- 实现带交易物理语义的组合环境，统一比较 `TCN / PatchTST / Mamba`、`Attention / DeepSets`、`SAC / PPO / Diffusion-QL / IDQL`，并搭建 `Phase 2/3/4 + Optuna + LEAN` 验证链路。
- 最佳 `tracking-passed` 策略在 `2024-01-02` 至 `2026-02-20` 的 LEAN blind-window 验证中实现 **`63.0%` 总收益、`1.53` Sharpe、`17.7%` 最大回撤**。

---

## 版本 C（更强调工程，适合偏 Quant Dev / 平台感更强的团队）

**端到端深度强化学习量化交易研究与验证系统（SP100 / LEAN）**  
独立完成

- 设计并实现面向美股 `SP100` 动态成分股的量化研究代码库，覆盖 `src + conf + scripts + tests + artifacts + runtime` 多层结构，统一管理 `runner/config/artifact/current-state`，形成可复现、可追踪的研究闭环。
- 实现 `StockEnv`、offline dataset schema、时序 backbone（`TCN / PatchTST / Mamba`）、cross-asset mixer（`Attention / DeepSets`）与在线/离线 RL 算法（`SAC / PPO / Diffusion-QL / IDQL`），并通过 `Phase 2/3/4` 多阶段流水线完成筛选与调优。
- 优化实验吞吐与运行稳定性，落地 trial 并行、prepared-data cache、subprocess thread cap、CUDA runtime acceleration、OOM fallback、resume、audit/repair 工具链；最佳 LEAN blind-window `tracking-passed` 策略达到 **`63.0%` total return、`1.53` Sharpe**。

---

## 最短可粘贴版（两条 bullet）

**端到端深度强化学习量化交易研究与验证系统（SP100 / LEAN）**  
独立完成

- 面向美股 `SP100` 动态成分股构建端到端组合决策系统，设计 `PIT membership`、三层 `tradeable_mask`、`TS-only normalization` 与带交易物理语义的 `StockEnv`，显式建模 `w_soft / w_target / w_hard`、账本净值递推和执行约束。
- 统一比较 `TCN / PatchTST / Mamba`、`Attention / DeepSets`、`SAC / PPO / Diffusion-QL / IDQL`，搭建 `Phase 2/3/4 + Optuna + LEAN blind final` 流水线；最佳 `tracking-passed` 策略在 LEAN blind-window 上取得 **`63.0%` total return、`1.53` Sharpe、`17.7%` max drawdown**。

---

## 一句话版（极限压缩）

独立构建面向美股 `SP100` 动态成分股的端到端量化交易研究系统，覆盖 `PIT` 数据协议、带交易物理语义的组合环境、时序 backbone + cross-asset mixer、在线/离线 RL、`Phase 2/3/4` 流水线与 LEAN blind-window 验证，最佳 `tracking-passed` 策略实现 **`63.0%` total return、`1.53` Sharpe、`17.7%` max drawdown**。

---

## 直接排版模板（可原样贴进简历）

```text
端到端深度强化学习量化交易研究与验证系统（SP100 / LEAN）                          独立完成

- 面向美股 SP100/OEX 动态成分股构建端到端组合决策系统，设计 PIT membership、availability/data_valid/min_history 三层 tradeable_mask 与 TS-only rolling normalization，将任务定义为 long-only + cash 的组合权重控制。
- 自研带交易物理语义的 StockEnv，显式建模 w_soft -> w_target -> w_hard、账本式 NAV 递推、delta_exec 与 Top-K / band / min_trade_notional / fees 等执行约束；统一接入 TCN / PatchTST / Mamba、Attention / DeepSets 及 SAC / PPO / Diffusion-QL / IDQL。
- 搭建 Phase 2 baseline screening -> Phase 3 structural iteration + final Optuna -> Phase 4 LEAN blind final 多阶段研究流水线，并实现 artifact promotion、pointer manifest、audit/repair 与并行加速；最佳 tracking-passed 策略在 2024-01-02 至 2026-02-20 的 LEAN blind-window 上取得 63.0% total return、1.53 Sharpe、17.7% max drawdown。
```

---

## 取舍建议

- 如果你投的是 **纯 Quant Research**：优先用“版本 A”。
- 如果你投的是 **更看结果的买方团队**：优先用“版本 B”。
- 如果你投的是 **兼看研究和系统能力的团队**：优先用“版本 C”。
- 如果一页简历版面非常紧：用“两条 bullet 版”。

