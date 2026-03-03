# 美股量化交易 Agent 开发任务路线图 (TODO.md)

> 此文件基于 `ARCHITECTURE.md` 的 Part V 提取。供自动化 Agent (Orchestrator 或半自动脚本) 逐项认领执行，完成后将 `[ ]` 修改为 `[x]`。每次只提取第一个状态为 `[ ]` 的任务。

## Phase 0: 基础设施搭建 (Scaffolding & Init)
- [ ] **0.1 目录结构与 Git**：根据第 10 节在 `project_root` 一次性建立所有的 `src/`, `conf/`, `tests/`, `runs/` 目录树。立即执行 `git init` 并做 Initial Commit。
- [x] **0.2 依赖与环境梳理**：建立 `requirements.txt` (包含 `gymnasium`, `stable-baselines3`, `torch`, `hydra-core`, `pandas`, `entmax` 等)，并安装验证环境。
- [x] **0.3 状态注册**：在根目录创建 `AGENT_STATE.md`。

## Phase 1: 环境底座搭建 (Env & Normalization)
- [ ] **1.1 PIT 成分解析与掩码生成**：读取 `data/base/sp100_constituents_history.parquet` 构建 `availability_mask`，并配合历史行情生成实时的 `data_valid_mask` 与 `min_history_mask`。
- [ ] **1.2 特征转换器 (TS Normalizer)**：在 `src/envs/` 下实现 rolling TS-only 标准化算子，对 OHLCV 和宏观特征分别执行。配套测试验证无未来函数泄漏。
- [ ] **1.3 核心 Gymnasium Env 组装**：继承 `gymnasium.Env`。根据传入的 `execution_mode` (EOD/INTRADAY) 组织 `obs` 数据，实现账本逻辑 `NAV_t` (考虑碎股与实盘手续费)，输出标准交互元组。

## Phase 2: 模型库与首轮贯通 (MVP & Baseline 3x3x2)
- [ ] **2.1 基础模型类编写**：在 `src/models/` 编写 `BaseTemporalEncoder`, `BaseCrossAssetMixer`, `BasePolicyHead`。记得 `N+1` Cash token 的拼接。
  **[Agent 必读指南]**: 请强行参考查阅 `[docs/CROSS_ASSET_MIXER.md]` 了解具体张量形状与 Mask 传递要求，绝不可自己发明网络接口！
- [ ] **2.2 环境与大模型打通 Sanity Check (C1)**：跑 `TCN + SAC`，从头到尾完成一次 `env.step` 更新循环，确认无 Shape mismatch 并能打印 loss。
  **[Agent 必读指南]**: 注意结合 `[docs/MODEL_ZOO.md]` 里给出的默认 TCN 推荐结构。
- [ ] **2.3 BC 预训练 (行为克隆)**：使用 MSE loss 拟合 `1/N` 等权基准，让模型预热。
- [ ] **2.4 执行 18 组矩阵对比实验 (Matrix Run)**：循环执行定义好的 18 组骨干变体（3x3x2），验证集 checkpoint 为 `val_sharpe`，并粗筛 `logit_scale` 等温度参数。

## Phase 3: 优胜劣汰与大超参时代 (Top-N & Optuna)
- [ ] **3.1 提取冠军大基座**：结合 Val 表现筛去劣势项，提取各架构分类下的 Top 权重并存入 `baseline_models/`。
- [ ] **3.2 自驱型循环迭代 (Structural Auto-Iteration)**：对 Top 架构主动开启 Optuna/网格 扫掠拓扑参数，并尝试解绑 SAC 接入更高阶生成式 RL（Diffusion-QL/PPO 等）。
  **[Agent 必读指南]**: 设置参数边界时，必须强行参照 `[docs/MODEL_ZOO.md]`，切忌按默认经验盲搜。
- [ ] **3.3 终极炼丹执行 (Final Optuna Tuning)**：选拔 4 强阵容（2个扩散类 + 2个基础类），全面联调前/后端细节超参，最优模型归档至 `best_models/`。

## Phase 4: LEAN 部署与实盘对账 (Deployment & Live Prep)
- [ ] **4.1 本地与 LEAN 深度对账 (Sanity Check)**：将推演结果灌入 `QuantConnect LEAN,即/Lean下(You should determine which to use, there is a lot of scripts under /Lean, check their readme and official docs for guidance)`，验证纯本地与 LEAN 官方账本的跟踪误差。
- [ ] **4.2 物理摩擦参数标定 (K_live 与 rebalance_band)**：在 2024 年前 Val 集标定执行门限参数，权衡单日订单数与执行失败率。
- [ ] **4.3 四轨矩阵 LEAN 终极回测**：使用 4 强模型在 2024-01-01 到 2026-02-20 的大后期盲区进行高保真最终回测，产出战报。
- [ ] **4.4 切入实盘模拟模式 (Phase B)**：修改配置表 `price_mode_bt = raw`，切为 `INTRADAY / PSEUDO_MOC_FRACTIONAL` 碎股指令，跑纸盘（Paper Trading）。
  **[Agent 必读指南]**: 请务必参考 `[docs/LEAN_GUIDE.md]` 以贯彻 LEAN API 细则。
- [ ] **4.5 投产报告提取 (Production Report)**：解析 LEAN 输出，生成曲线图、换手统计和 Metric 综合战报交付审阅。
- [ ] **4.6 成果总结 (Results Conclusion)**：回顾整个做好的project，修改README.md做一个完备的脉络解析