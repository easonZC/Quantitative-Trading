# AGENT_STATE

> 🚨 **【系统指令：防止过度工程与死循环的铁律】**
> 1. **拒绝完美主义**：若编写的某项检查、冲突验证或测试用例触发了关联报错，修补超 3 轮未果，**立刻回退或删除该边缘校验功能**，只保留主流程通过即可。
> 2. **禁止自造任务**：你只负责解决当前的具体目标。当目标达成，立刻停止。严禁为了显示工作量而自己主动发散去检查其他代码！

## 当前正在攻克的 TODO
- Phase 4 - 4.2 物理摩擦参数标定 (K_live 与 rebalance_band)

## 工作进度草稿 / Checkpoints
- 开始新的自动化流程
- 2026-03-03: 已按 ARCHITECTURE.md 第10节完成 `src/`、`conf/`、`tests/`、`runs/` 目录树脚手架，执行 `git init`，并通过 `pytest -q` (1 passed)。
- 2026-03-03: 完成 Phase 1 的 `1.1 PIT 成分解析与掩码生成`，新增 `src/envs/masks.py` 构建 `availability_mask/data_valid_mask/min_history_mask`（并产出 `tradeable_mask`），补充 `tests/test_masks.py`，执行 `pytest -q` (2 passed)。
- 2026-03-03: 完成 Phase 1 的 `1.2 特征转换器 (TS Normalizer)`，新增 `src/envs/ts_normalizer.py` 实现 rolling TS-only 标准化（OHLCV 与 macro 分路，严格 `shift(1)` 防泄漏），补充 `tests/test_ts_normalizer.py`，执行 `PYTHONPATH=. .venv/bin/pytest -q` (5 passed)。
- 2026-03-03: 完成 Phase 1 的 `1.3 核心 Gymnasium Env 组装`，新增 `src/envs/stock_env.py` 实现 EOD/INTRADAY 双执行模式的观测组装、Tradeable Mask 屏蔽、logits->稀疏权重映射、含碎股与手续费的 NAV 账本递推，并补充 `tests/test_env_core.py`；执行 `pytest -q` (5 passed, 1 skipped)。
- 2026-03-03: 完成 Phase 2 的 `2.1 基础模型类编写`，新增 `src/models/encoders/base_temporal_encoder.py`、`src/models/mixers/base_cross_asset_mixer.py`、`src/models/heads/base_policy_head.py`，并补充 `tests/test_models_base.py` 覆盖维度契约、掩码屏蔽与 `N+1` 输出；执行 `pytest -q` (12 passed, 1 skipped)。
- 2026-03-03: 完成 Phase 2 的 `2.2 环境与大模型打通 Sanity Check (C1)`，新增 `src/models/encoders/tcn_encoder.py`（按 `docs/MODEL_ZOO.md` 默认 `kernel_size=2/dropout=0.2/dilation=2^i`）、`src/train.py` 与 `conf/train/tcn_sac_sanity.yaml`，通过 `python -m src.train --config conf/train/tcn_sac_sanity.yaml --dry-run` 打通 `TCN + SAC`，输出 `SANITY_ENV_STEP` 与 `SANITY_LOSS`（actor/critic loss 均为有限值）；并执行 `pytest -q` (14 passed, 1 skipped)。
- 2026-03-03: 完成 Phase 2 的 `2.3 BC 预训练 (行为克隆)`，在 `src/train.py` 新增 `tcn_bc_pretrain` 训练入口（MSE 拟合 `1/N` 等权目标，包含 `tradeable_mask` 屏蔽与 `N+1` 现金维），新增配置 `conf/train/tcn_bc_pretrain.yaml` 与测试 `tests/test_bc_pretrain.py`；执行 `python -m src.train --config conf/train/tcn_bc_pretrain.yaml --dry-run` 输出 `BC_PRETRAIN samples=24 init_mse=0.028478 final_mse=0.001985`，并通过 `pytest -q` (16 passed, 1 skipped)。
- 2026-03-03: 完成 Phase 2 的 `2.4 执行 18 组矩阵对比实验 (Matrix Run)`，新增 `matrix_18_sac` 训练入口与配置 `conf/train/matrix_18_sac.yaml`，实现 `TCN/Mamba/PatchTST × None/Attn/DeepSets × EntmaxOnly/EntmaxHard` 的 18 组循环、`val_sharpe` 作为 checkpoint metric、`logit_scale` 粗筛；执行 `python -m src.train --config conf/train/matrix_18_sac.yaml --dry-run` 产出 54 个 trial（run: `runs/matrix/20260303-102015`，best=`TCN-DeepSets-EntmaxHard`, `val_sharpe=11.862250`），并通过 `pytest -q` (20 passed, 1 skipped)。
- 2026-03-03: 完成 Phase 3 的 `3.1 提取冠军大基座`，在 `src/train.py` 新增 `extract_baseline_models` 入口与配置 `conf/train/extract_baseline_models.yaml`，按 `group_by=temporal` 从 `runs/matrix/20260303-102015/matrix_report.json` 提取 Top 权重并归档到 `baseline_models/`（`TCN_DeepSets_EntmaxHard_SAC_base.pth`、`PatchTST_None_EntmaxHard_SAC_base.pth`、`Mamba_Attn_EntmaxHard_SAC_base.pth`，含 `baseline_report.json`）；新增 `tests/test_baseline_promotion.py`，执行 `python -m src.train --config conf/train/extract_baseline_models.yaml` 与 `pytest -q` (21 passed, 1 skipped)。
- 2026-03-03: 完成 Phase 3 的 `3.2 自驱型循环迭代 (Structural Auto-Iteration)`，在 `src/train.py` 新增 `structural_auto_iteration` 入口，基于 `baseline_models/baseline_report.json` 对 Top 架构执行 Model Zoo 边界内的结构网格采样（Backbone + Mixer + `logit_scale/topk`），并实现 `SAC/PPO/Diffusion_QL_Proxy` 统一可插拔训练接口；新增配置 `conf/train/structural_auto_iteration.yaml`、扩展 `DeepSetsMixer` 支持 `pool=sum` 与多层 mixer 叠加、补充 `tests/test_structural_auto_iteration.py`；执行 `python -m src.train --config conf/train/structural_auto_iteration.yaml --dry-run`（run: `runs/auto_iteration/20260303-104249`，best=`PatchTST-None-EntmaxHard + diffusion_ql_proxy`, `val_sharpe=8.707271`）与 `pytest -q` (23 passed, 1 skipped)。
- 2026-03-03: 完成 Phase 3 的 `3.3 终极炼丹执行 (Final Optuna Tuning)`，在 `src/train.py` 新增 `final_optuna_tuning` 入口（自动从 `auto_iteration_report` 选拔 2 扩散 + 2 基础四强，执行结构/执行映射/算法细节联合调优并将各路最优权重落库至 `best_models/`），新增配置 `conf/train/final_optuna_tuning.yaml` 与测试 `tests/test_final_optuna_tuning.py`；执行 `python -m src.train --config conf/train/final_optuna_tuning.yaml --dry-run`（run: `runs/final_optuna/20260303-105330`，best=`PatchTST-None-EntmaxHard + diffusion_ql_proxy`, `val_sharpe=8.496715`）与 `pytest -q` (25 passed, 1 skipped)。
- 2026-03-03: 完成 Phase 4 的 `4.1 本地与 LEAN 深度对账 (Sanity Check)`，新增 `src/backtest/quantconnect/sanity.py`（本地账本 rollout + LEAN 口径卖先买后 replay + tracking error 指标与 bridge 导出）、`conf/train/local_lean_sanity.yaml` 与 `tests/test_lean_sanity.py`，并在 `src/train.py` 新增 `local_lean_sanity` 入口；执行 `python -m src.train --config conf/train/local_lean_sanity.yaml --dry-run`（run: `runs/lean_sanity/20260303-110500`，`max_tracking_error_pct=0.000000`，检测到 `Lean/Launcher/config.json` 但当前环境 `dotnet/launcher_dll` 缺失，记录为 `proxy_ledger_replay`）与 `pytest -q` (26 passed, 2 skipped)。

## 接下来的任务 (Next Actions)
- 继续 TODO.md 的下一项：4.2 物理摩擦参数标定 (K_live 与 rebalance_band)
