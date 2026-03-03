# Quantitative-Trading

基于 `ARCHITECTURE.md` 落地的美股（S&P 100）端到端量化交易工程。  
主线采用 **Scheme A**：Policy 仅输出 logits，执行层统一完成 `tradeable_mask -> entmax/sparse mapping -> hard Top-K -> 账本撮合`，目标是让训练 / 回测 / 纸盘 / LEAN 对账口径一致。

---

## 1. 项目目标

- 面向动态成分股宇宙（SP100），支持 `long-only + cash` 的组合权重决策。
- 输入主干以 OHLCV 时序为核心，严格遵循 `TS-only`（rolling + `shift(1)`）防泄漏规范。
- 环境层负责物理约束与账本递推（手续费、碎股、拒单/失败拖累），避免 Sim-to-Real 漂移。
- 以可复现实验链路为第一优先，所有阶段均沉淀可追踪产物到 `runs/`。

---

## 2. 架构铁律（与 ARCHITECTURE 对齐）

- **TS-only 标准化**：特征标准化只使用 `t-1` 及以前窗口统计量，禁止未来信息泄漏。
- **三层掩码联立**：`mask_t = availability_mask & data_valid_mask & min_history_mask`，并在 action 端再次 `masked_fill`。
- **Gymnasium 规范**：`env.step(action)` 固定返回 `obs, reward, terminated, truncated, info` 五元组。
- **N+1 动作语义**：动作维度为 `N_max + 1`（含现金位），现金不参与股票 Top-K 排序截断。
- **权重三态分离**：`w_soft -> w_target -> w_hard`，状态回传必须锚定真实持仓 `w_hard`。

---

## 3. 代码结构

```text
src/
  envs/                 # 掩码、TS 标准化、核心 Gymnasium Env
  models/               # Temporal Encoders / Mixers / Policy Heads
  backtest/quantconnect # LEAN 口径对账工具
  train.py              # 统一训练与流程编排入口（多 runner）
conf/train/             # 各阶段配置
tests/                  # 全流程单元/集成测试
runs/                   # 每次实验的报告、图表、清单与中间产物
baseline_models/        # Phase 3.1 提取的大基座
best_models/            # Phase 3.3 选拔后的四强模型
```

---

## 4. 已完成里程碑（Phase 0 ~ Phase 4.6）

### Phase 1：环境底座
- 完成 PIT 成分解析与 `tradeable_mask` 生成（`src/envs/masks.py`）。
- 完成 OHLCV + macro 的 TS-only 标准化（`src/envs/ts_normalizer.py`）。
- 完成核心交易环境（`src/envs/stock_env.py`），含执行映射与账本递推。

### Phase 2：MVP 与 18 组矩阵
- 打通 `TCN + SAC` 端到端 sanity。
- 完成 BC 预训练入口（`tcn_bc_pretrain`）。
- 完成 `3 x 3 x 2`（Backbone x Mixer x Execution Mapping）矩阵实验。
- 矩阵最优：`TCN-DeepSets-EntmaxHard`，`val_sharpe=11.862250`（run: `runs/matrix/20260303-102015`）。

### Phase 3：优胜劣汰 + 调参
- 从矩阵结果提取三路基座到 `baseline_models/`。
- 完成结构自驱迭代（含 SAC/PPO/Diffusion_QL_Proxy 可插拔）。
- 完成四强终极调优并固化到 `best_models/`。

### Phase 4：LEAN 对账与落地
- 本地与 LEAN 口径 sanity 对账：`passed=true`，`max_abs_tracking_error_pct=1.49e-09`（run: `runs/lean_sanity/20260303-110500`）。
- 摩擦参数标定最优：`K_live=8, band_weight=0.005, band_notional=25`（run: `runs/friction_calibration/20260303-111751`）。
- 四轨盲测（2024-01-02 ~ 2026-02-20）最佳：`non_diffusion_r1_Mamba-Attn-EntmaxHard_ppo`，`sharpe=0.436015`，`total_return=0.224530`（run: `runs/reports/20260303-113246`）。
- Phase B 纸盘（raw 执行口径）已打通并产出战报（run: `runs/paper_trading/20260303-114114`）。
- 投产报告自动提取（曲线图、分期对比、换手/摩擦统计）已打通（run: `runs/reports/20260303-115425`）。
- **Phase 4.6 完成**：本 README 已补全全链路脉络总结。

---

## 5. 快速开始

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

---

## 6. 常用运行命令（按阶段）

```bash
# 2.2 TCN + SAC sanity
python -m src.train --config conf/train/tcn_sac_sanity.yaml --dry-run

# 2.3 BC 预训练
python -m src.train --config conf/train/tcn_bc_pretrain.yaml --dry-run

# 2.4 18 组矩阵
python -m src.train --config conf/train/matrix_18_sac.yaml --dry-run

# 3.1 提取基座
python -m src.train --config conf/train/extract_baseline_models.yaml

# 3.2 自驱迭代
python -m src.train --config conf/train/structural_auto_iteration.yaml --dry-run

# 3.3 最终调优
python -m src.train --config conf/train/final_optuna_tuning.yaml --dry-run

# 4.1 LEAN 对账
python -m src.train --config conf/train/local_lean_sanity.yaml --dry-run

# 4.2 摩擦标定
python -m src.train --config conf/train/physical_friction_calibration.yaml --dry-run

# 4.3 四轨终极回测
python -m src.train --config conf/train/four_track_lean_final_backtest.yaml

# 4.4 Phase B 纸盘
python -m src.train --config conf/train/phase_b_paper_trading.yaml --dry-run

# 4.5 投产报告
python -m src.train --config conf/train/production_report.yaml --dry-run
```

---

## 7. 关键报告索引

- 四轨盲测总榜：`runs/reports/20260303-113246/four_track_final_backtest_report.json`
- Phase B 纸盘报告：`runs/paper_trading/20260303-114114/phase_b_paper_trading_report.json`
- 投产主报告（JSON）：`runs/reports/20260303-115425/production_report.json`
- 投产主报告（Markdown）：`runs/reports/20260303-115425/production_report.md`
- 权益曲线图：`runs/reports/20260303-115425/equity_curve.svg`
- 基准分期对比图：`runs/reports/20260303-115425/period_benchmark_comparison.svg`

---

## 8. 参考文档

- 总体架构：`ARCHITECTURE.md`
- 模型清单与调参边界：`docs/MODEL_ZOO.md`
- Mixer 接口与掩码协议：`docs/CROSS_ASSET_MIXER.md`
- LEAN 集成规范：`docs/LEAN_GUIDE.md`
- 自动化运行手册：`docs/CODEX_AUTOPILOT_RUNBOOK.md`

---

## 9. 免责声明

本仓库仅用于研究与工程验证，不构成任何投资建议。实盘前请独立完成风控、合规与经纪商能力验证。
