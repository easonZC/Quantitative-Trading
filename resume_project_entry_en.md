# Resume Project Entry (English)

> Purpose: ready-to-paste English resume bullets for quant research applications.  
> Recommendation: use **Version A** by default; switch to **Version B** if space is tighter, or **Version C** if you want a stronger engineering flavor.

---

## Version A (Recommended for Quant Research)

**End-to-End Deep Reinforcement Learning Research and Validation System for SP100 Portfolio Allocation (SP100 / LEAN)**  
Independently built

- Built an end-to-end portfolio decision system for dynamic `SP100/OEX` constituents, with `PIT membership`, a three-layer `tradeable_mask` (`availability / data_valid / min_history`), and leak-safe `TS-only rolling normalization`, framing the problem as `long-only + cash` portfolio control rather than single-asset prediction.
- Designed a trading-physics-aware `StockEnv` that explicitly models `w_soft -> w_target -> w_hard`, ledger-based `NAV` recursion, `delta_exec` execution drift, and execution constraints such as `Top-K`, rebalance band, minimum trade notional, and fees; unified `TCN / PatchTST / Mamba`, `Attention / DeepSets`, and `SAC / PPO / Diffusion-QL / IDQL` under one comparable research stack.
- Built a multi-stage research pipeline from `Phase 2 baseline screening` to `Phase 3 structural iteration + final Optuna` to `Phase 4 LEAN blind final`, together with artifact promotion, pointer manifests, audit/repair tooling, and runtime acceleration; the best `tracking-passed` strategy achieved **`63.0%` total return, `1.53` Sharpe, and `17.7%` max drawdown** in a LEAN blind-window evaluation from **`2024-01-02` to `2026-02-20`**.

---

## Version B (Shorter, More Results-Oriented)

**End-to-End Deep Reinforcement Learning Research and Validation System for SP100 Portfolio Allocation (SP100 / LEAN)**  
Independently built

- Developed an end-to-end portfolio control framework for dynamic `SP100` constituents, including `PIT` universe construction, a three-layer `tradeable_mask`, and leak-safe `TS-only` normalization under realistic trading constraints.
- Implemented a trading-aware portfolio environment and systematically compared `TCN / PatchTST / Mamba`, `Attention / DeepSets`, and `SAC / PPO / Diffusion-QL / IDQL` through a `Phase 2/3/4 + Optuna + LEAN` pipeline.
- The best `tracking-passed` strategy delivered **`63.0%` total return, `1.53` Sharpe, and `17.7%` max drawdown** in a LEAN blind-window validation from **`2024-01-02` to `2026-02-20`**.

---

## Version C (More Engineering-Focused)

**End-to-End Deep Reinforcement Learning Research and Validation System for SP100 Portfolio Allocation (SP100 / LEAN)**  
Independently built

- Architected a multi-stage quant research codebase spanning `src + conf + scripts + tests + artifacts + runtime`, with unified `runner/config/artifact/current-state` management for reproducible and traceable experimentation.
- Implemented a trading-physics-aware `StockEnv`, offline dataset schema, temporal backbones (`TCN / PatchTST / Mamba`), cross-asset mixers (`Attention / DeepSets`), and online/offline RL algorithms (`SAC / PPO / Diffusion-QL / IDQL`) under a single evaluation protocol.
- Improved large-scale experiment throughput and robustness via trial-level parallelism, prepared-data caching, subprocess thread capping, CUDA runtime acceleration, OOM fallback, resume support, and audit/repair tooling; the best LEAN blind-window `tracking-passed` strategy achieved **`63.0%` total return and `1.53` Sharpe**.

---

## Two-Bullet Version

**End-to-End Deep Reinforcement Learning Research and Validation System for SP100 Portfolio Allocation (SP100 / LEAN)**  
Independently built

- Built an end-to-end portfolio decision framework for dynamic `SP100` constituents, with `PIT membership`, a three-layer `tradeable_mask`, `TS-only` normalization, and a trading-aware `StockEnv` that explicitly models `w_soft / w_target / w_hard`, ledger-based state transitions, and execution constraints.
- Unified `TCN / PatchTST / Mamba`, `Attention / DeepSets`, and `SAC / PPO / Diffusion-QL / IDQL` within a `Phase 2/3/4 + Optuna + LEAN blind final` pipeline; the best `tracking-passed` strategy achieved **`63.0%` total return, `1.53` Sharpe, and `17.7%` max drawdown**.

---

## One-Line Version

Independently built an end-to-end quant research system for dynamic `SP100` portfolio control, covering `PIT` data protocol, a trading-aware portfolio environment, temporal backbones + cross-asset mixers, online/offline RL, `Phase 2/3/4` experimentation, and LEAN blind-window validation, with the best `tracking-passed` strategy achieving **`63.0%` total return, `1.53` Sharpe, and `17.7%` max drawdown**.

---

## Paste-Ready Resume Block

```text
End-to-End Deep Reinforcement Learning Research and Validation System for SP100 Portfolio Allocation (SP100 / LEAN)      Independently built

- Built an end-to-end portfolio decision system for dynamic SP100/OEX constituents, with PIT membership, a three-layer tradeable_mask (availability / data_valid / min_history), and leak-safe TS-only rolling normalization, framing the task as long-only + cash portfolio control rather than single-asset prediction.
- Designed a trading-physics-aware StockEnv that explicitly models w_soft -> w_target -> w_hard, ledger-based NAV recursion, delta_exec execution drift, and execution constraints such as Top-K, rebalance band, minimum trade notional, and fees; unified TCN / PatchTST / Mamba, Attention / DeepSets, and SAC / PPO / Diffusion-QL / IDQL under one research stack.
- Built a multi-stage pipeline from Phase 2 baseline screening to Phase 3 structural iteration + final Optuna to Phase 4 LEAN blind final, together with artifact promotion, pointer manifests, audit/repair tooling, and runtime acceleration; the best tracking-passed strategy achieved 63.0% total return, 1.53 Sharpe, and 17.7% max drawdown in a LEAN blind-window evaluation from 2024-01-02 to 2026-02-20.
```

---

## Usage Notes

- For **quant research roles**, use **Version A**.
- For **space-constrained resumes**, use **Version B** or the **two-bullet version**.
- For teams that value both research and systems work, use **Version C**.
- If an interviewer is likely to ask about benchmark/live trading, keep the wording as **LEAN blind-window validation**, not production/live deployment.

