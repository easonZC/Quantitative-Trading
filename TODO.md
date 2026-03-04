# 美股量化交易 Agent 开发任务路线图 (TODO.md)

> 此文件基于 `ARCHITECTURE.md` 的 Part V 提取。供自动化 Agent (Orchestrator 或半自动脚本) 逐项认领执行，完成后将 `[ ]` 修改为 `[x]`。每次只提取第一个状态为 `[ ]` 的任务。

## Phase 0: 基础设施搭建 (Scaffolding & Init)
- [x] **0.1 目录结构与 Git**：根据第 10 节在 `project_root` 一次性建立所有的 `src/`, `conf/`, `tests/`, `runs/` 目录树。立即执行 `git init` 并做 Initial Commit。
- [x] **0.2 依赖与环境梳理**：建立 `requirements.txt` (包含 `gymnasium`, `stable-baselines3`, `torch`, `hydra-core`, `pandas`, `entmax` 等)，并安装验证环境。
- [x] **0.3 状态注册**：在根目录创建 `AGENT_STATE.md`。

## Phase 1: 环境底座搭建 (Env & Normalization)
- [x] **1.1 PIT 成分解析与掩码生成**：读取 `data/base/sp100_constituents_history.parquet` 构建 `availability_mask`，并配合历史行情生成实时的 `data_valid_mask` 与 `min_history_mask`。
- [x] **1.2 特征转换器 (TS Normalizer)**：在 `src/envs/` 下实现 rolling TS-only 标准化算子，对 OHLCV 和宏观特征分别执行。配套测试验证无未来函数泄漏。
- [x] **1.3 核心 Gymnasium Env 组装**：继承 `gymnasium.Env`。根据传入的 `execution_mode` (EOD/INTRADAY) 组织 `obs` 数据，实现账本逻辑 `NAV_t` (考虑碎股与实盘手续费)，输出标准交互元组。

## Phase 2: 模型库与首轮贯通 (MVP & Baseline 3x3x2)
- [x] **2.1 基础模型类编写**：在 `src/models/` 编写 `BaseTemporalEncoder`, `BaseCrossAssetMixer`, `BasePolicyHead`。记得 `N+1` Cash token 的拼接。
  **[Agent 必读指南]**: 请强行参考查阅 `[docs/CROSS_ASSET_MIXER.md]` 了解具体张量形状与 Mask 传递要求，绝不可自己发明网络接口！
- [x] **2.2 环境与大模型打通 Sanity Check (C1)**：跑 `TCN + SAC`，从头到尾完成一次 `env.step` 更新循环，确认无 Shape mismatch 并能打印 loss。
  **[Agent 必读指南]**: 注意结合 `[docs/MODEL_ZOO.md]` 里给出的默认 TCN 推荐结构。
- [x] **2.3 BC 预训练 (行为克隆)**：使用 MSE loss 拟合 `1/N` 等权基准，让模型预热。
- [x] **2.4 执行 18 组矩阵对比实验 (Matrix Run)**：循环执行定义好的 18 组骨干变体（3x3x2），验证集 checkpoint 为 `val_sharpe`，并粗筛 `logit_scale` 等温度参数。

## Phase 3: 优胜劣汰与大超参时代 (Top-N & Optuna)
- [x] **3.1 提取冠军大基座**：结合 Val 表现筛去劣势项，提取各架构分类下的 Top 权重并存入 `baseline_models/`。
- [x] **3.2 自驱型循环迭代 (Structural Auto-Iteration)**：对 Top 架构主动开启 Optuna/网格 扫掠拓扑参数，并尝试解绑 SAC 接入更高阶生成式 RL（Diffusion-QL/PPO 等）。
  **[Agent 必读指南]**: 设置参数边界时，必须强行参照 `[docs/MODEL_ZOO.md]`，切忌按默认经验盲搜。
- [x] **3.3 终极炼丹执行 (Final Optuna Tuning)**：选拔 4 强阵容（2个扩散类 + 2个基础类），全面联调前/后端细节超参，最优模型归档至 `best_models/`。

## Phase 4: LEAN 部署与实盘对账 (Deployment & Live Prep)
- [x] **4.1 本地与 LEAN 深度对账 (Sanity Check)**：将推演结果灌入 `QuantConnect LEAN,即/Lean下(You should determine which to use, there is a lot of scripts under /Lean, check their readme and official docs for guidance)`，验证纯本地与 LEAN 官方账本的跟踪误差。
- [x] **4.2 物理摩擦参数标定 (K_live 与 rebalance_band)**：在 2024 年前 Val 集标定执行门限参数，权衡单日订单数与执行失败率。
- [x] **4.3 四轨矩阵 LEAN 终极回测**：使用 4 强模型在 2024-01-01 到 2026-02-20 的大后期盲区进行高保真最终回测，产出战报。
- [x] **4.4 切入实盘模拟模式 (Phase B)**：修改配置表 `price_mode_bt = raw`，切为 `INTRADAY / PSEUDO_MOC_FRACTIONAL` 碎股指令，跑纸盘（Paper Trading）。
  **[Agent 必读指南]**: 请务必参考 `[docs/LEAN_GUIDE.md]` 以贯彻 LEAN API 细则。
- [x] **4.5 投产报告提取 (Production Report)**：解析 LEAN 输出，生成曲线图、换手统计和 Metric 综合战报交付审阅。
- [x] **4.6 成果总结 (Results Conclusion)**：回顾整个做好的project，修改README.md做一个完备的脉络解析

## Phase 5: 可信链路纠错 + 真模型落地 + Walk-forward 全量重跑 (Audit → Implement → Re-run)

> **[Agent 必读 / 严格执行顺序]**  
> 你之前的实现存在“跑通但结果不可信”的严重问题：  
> - **评估/回测链路可能走 heuristic/calibration action**（而非从 best_models 加载并推理），导致 Phase4/PhaseB/Production 指标失真；  
> - 多个报告来自 **SMOKE（dry_run + tiny_data/tiny_synth）** 冒烟模式，却被当成正式晋级依据；  
> - Phase3 归档纪律不符合要求（baseline_models 未按“18 组全归档”执行），且晋级过度依赖 Sharpe；  
> - “Mamba / Diffusion RL”与 `docs/MODEL_ZOO.md` 规定不一致（出现 fallback/代理实现）。  
>
> **本 Phase 的目标：**任何进入 `baseline_models/`、`best_models/`、`runs/reports/` 的产物必须**可追溯、可复现、可验证**。  
> **重要：EOD look-ahead 暂不处理**（本 Phase 不要求修复 EOD 未来函数逻辑）。

### 5.0 概念与红线 (Definitions & Hard Red Lines)
- [ ] **5.0.1 定义 RUN_MODE=SMOKE vs REAL，并写入所有 report manifest**
  - **SMOKE（冒烟测试）**：快速验证配置/shape/训练不崩（允许 `--dry-run`、允许 `env.use_tiny_data=true`），**禁止晋级**到 `baseline_models/` 与 `best_models/`。
  - **REAL（正式训练/验证）**：严格走真实数据与 walk-forward folds（禁止 `env.use_tiny_data=true`），**允许晋级**。
  - **DoD**：所有 report JSON 必须包含：`run_mode, dry_run, data_version, start_date, end_date, lookback, trading_days_per_year, seed, git_sha`。
- [ ] **5.0.2 REAL 安全阀：REAL 运行时禁止 tiny_data**
  - 若 `run_mode==REAL` 且 `env.use_tiny_data==true` → 直接 raise（防误跑）。
  - **DoD**：新增测试 `tests/test_real_mode_forbids_tiny.py`。
- [ ] **5.0.3 “不得发明模型/算法名”规则（MODEL_ZOO 优先）**
  - 任何新增 `encoder/mixer/mapping/rl_agent` **必须先登记到 `docs/MODEL_ZOO.md`**（含来源、实现路径、状态 Implemented/Planned、关键超参范围），再注册到代码 registry。
  - **DoD**：新增测试 `tests/test_registry_matches_model_zoo.py`：registry 出现 MODEL_ZOO 未登记 key → fail。
- [ ] **5.0.4 RL 代码归档规范：Online vs Offline/Generative**
  - **Online RL（SB3：SAC/PPO 等）**：推理侧统一放在 `src/policies/`（PolicyLoader 负责加载与 predict）。
  - **Offline / Generative RL（Diffusion‑QL/DTQL/IDQL/EDP/TD3+BC/IQL 等）**：训练与推理主逻辑统一归档到 `src/rl_agents/`（该目录必须不再为空）。
  - **DoD**：`src/rl_agents/__init__.py` 必须能列出已实现 agent keys（与 MODEL_ZOO 对齐）。

### 5.1 可信推理链路：Phase4/PhaseB/Production 必须加载 best_models 推理
- [ ] **5.1.1 引入统一 PolicyLoader（唯一入口）**
  - 新增目录：`src/policies/`
  - 必须实现：
    - `src/policies/base.py`：`Policy.predict(obs)->action`
    - `src/policies/registry.py`：`load_policy(algorithm, checkpoint_path, meta)->Policy`
    - `src/policies/sb3_sac.py`, `src/policies/sb3_ppo.py`：SB3 模型加载与推理封装
  - **DoD**：任何 runner 不得直接 import SB3；必须通过 `PolicyLoader`。
- [ ] **5.1.2 禁止 heuristic/calibration action 进入正式链路**
  - Phase4/PhaseB/Production runners：
    - 禁止调用 `_build_calibration_action` / `_deterministic_policy_action` / 任何 heuristic action 生成函数
    - 若必须保留：只能放 `src/policies/calibration_policy.py`，且只允许 `run_mode==SMOKE` 或 “摩擦标定专用流程”使用
  - **DoD**：新增测试 `tests/test_phase4_requires_model_inference.py`：若未调用 `PolicyLoader.load(best_model_path)` → fail。
- [ ] **5.1.3 统一 ledger schema（便于 metrics 一致计算）**
  - 定义 `runs/**/ledger/*.parquet` schema（至少包含）：
    - `date, nav, log_return, turnover, costs_total, weights_cash, weights_assets`
  - **DoD**：Phase4/PhaseB 输出 ledger 必须可被 `src/metrics/` 读取，不允许各 runner 私自写格式。

### 5.2 真模型落地（必须在全量重跑前完成）：真 Mamba + 真 Diffusion RL
> 目的：保证后续 “REAL walk-forward 全量重跑” 只跑一次就把真模型纳入候选池。

- [ ] **5.2.1 Mamba 命名纠错 + 真 Mamba-SSM 编码器落地**
  - 将现有 `src/models/encoders/mamba_encoder.py`（GRU fallback 风格）重命名为：
    - `src/models/encoders/gated_conv_gru_encoder.py`
    - 并修所有引用（含 config 与 registry key）
  - 新增真 Mamba 编码器：
    - `src/models/encoders/mamba_ssm_encoder.py`
    - 依赖：`mamba-ssm`（pypi 包）；参考官方实现 `state-spaces/mamba` 与论文（链接见 MODEL_ZOO）。
  - 配置必须显式区分：`encoder_impl: mamba_ssm | fallback_gru`
    - **REAL 默认**：`mamba_ssm`
    - **SMOKE 允许**：`fallback_gru`
  - **DoD**：`encoder_impl=mamba_ssm` 时日志打印 `mamba-ssm` 版本号 + 关键超参（d_model/d_state/d_conv/expand）。
- [ ] **5.2.2 真 Diffusion RL：至少实现 Diffusion‑QL + DTQL（并预留 IDQL/EDP 插槽）**
  - 新增目录：`src/rl_agents/`（统一接口）
    - `src/rl_agents/base.py`: `fit(dataset)->self`, `predict(obs)->action`, `save/load`
    - `src/rl_agents/diffusion_ql.py`: 真 Diffusion‑QL（参考官方 repo 与论文，见 MODEL_ZOO）
    - `src/rl_agents/dtql.py`: DTQL（one-step policy + diffusion trust region，见 MODEL_ZOO）
    - 预留：`src/rl_agents/idql.py`, `src/rl_agents/edp.py`（先写接口与 Planned 标记）
  - 旧的 `diffusion_ql_proxy`：
    - 要么改名为 `diffusion_bc_proxy` 并限制 `run_mode==SMOKE`
    - 要么彻底从晋级链路移除（REAL 禁止）
  - **DoD**：REAL 模式的 diffusion 候选必须来自真 `diffusion_ql`/`dtql`（非 proxy）。
- [ ] **5.2.3 Offline Dataset 统一格式（Diffusion/OfflineRL 都要用）**
  - 新增 `src/data/offline_dataset.py`：把 env rollout 转成 `(s, a, r, s', done, info)`，支持序列化（parquet/npz）。
  - **DoD**：Diffusion‑QL/DTQL 的 `fit()` 必须只依赖 dataset 文件（不依赖在线 env 交互）。

### 5.3 RL 候选集合“单一真值”与 Phase3 切 RL 规则（必须写清楚）
- [ ] **5.3.1 新增 `conf/exec/rl_candidates.yaml`（唯一真值）**
  - 明确两组候选（key 必须与 MODEL_ZOO registry id 一致）：
    - `diffusion_candidates`: `[diffusion_ql, dtql, idql, edp]`（后两者可先标 Planned）
    - `non_diffusion_candidates`: `[sac, ppo, td3_bc, iql]`（后两者可先标 Planned）
  - Phase3 “Plug-and-play RL” 必须只从此文件读取（禁止 train.py 写死算法名）。
- [ ] **5.3.2 Phase3 产出 Top‑2 vs Top‑2 的规则写死**
  - `top_k_diffusion=2`、`top_k_non_diffusion=2`
  - report 必须写明：每个 finalist 属于 diffusion/non-diffusion 哪一组 + 对应 metrics_by_fold + metrics_agg + val_score。
- [ ] **5.3.3 同步更新 MODEL_ZOO：标注哪些算法是“官方 roster”**
  - 在 MODEL_ZOO 增加 “Phase 3 RL Roster (Do not improvise)” 小节，明确仅允许使用 `rl_candidates.yaml` 列出的 keys。

### 5.4 Walk-forward（REAL 必须执行）：folds、聚合、可复现
- [ ] **5.4.1 新增 folds 配置 `conf/exec/cv_folds.yaml`（Expanding Window）**
  - 至少 4 折：每折包含 `train_end, val_start, val_end`。
- [ ] **5.4.2 Env 支持 episode 起止日期（不改变 lookback 可引用更早历史）**
  - 在 `src/envs/stock_env.py` 增加 `episode_start_date/episode_end_date` 控制 episode 边界。
  - **DoD**：测试 `tests/test_env_episode_bounds.py`：收益统计只发生在 episode 边界内。
- [ ] **5.4.3 所有 REAL 训练/验证产出 metrics_by_fold**
  - Phase2 matrix（REAL）、Phase3 auto-iteration（REAL）、Phase3 final tuning（REAL）都必须：
    - 每折跑 val → `metrics_by_fold`
    - 聚合成 `metrics_agg` + `val_score`
  - **DoD**：report JSON 中必须有 `metrics_by_fold`（4 折）与 `metrics_agg`。

### 5.5 Metrics 统一实现：禁止只看 Sharpe（必须同时考虑 Return / DD / Turnover）
- [ ] **5.5.1 新建 `src/metrics/` 并给出“指标字典”**
  - `src/metrics/portfolio.py`: `total_return, cagr, sharpe, sortino, max_drawdown`
  - `src/metrics/trading.py`: `turnover, trade_count, avg_cash_weight, costs_summary`
  - `src/metrics/scoring.py`: rank-based `val_score`（Sharpe + CAGR + (-MDD) + (-Turnover)）
- [ ] **5.5.2 晋级硬门槛（Hard Filters）**
  - 在 `conf/exec/promotion_rules.yaml` 定义：
    - `min_total_return`
    - `max_drawdown_limit`
    - `max_turnover_limit`
    - 执行约束门槛（REAL 晋级必须满足）：`min_trade_notional>0`, `min_weight>0`, `band_weight>0 or band_notional>0`
- [ ] **5.5.3 晋级软评分（Soft Score）**
  - `val_score = w1*rank(sharpe) + w2*rank(cagr) + w3*rank(-mdd) + w4*rank(-turnover)`
  - **DoD**：Phase3 选择冠军/四强必须按 `val_score` 排序（禁止仅按 Sharpe）。

### 5.6 Phase2/3 归档纪律（baseline_models 18 全归档，best_models 4 强阵容）
- [ ] **5.6.1 baseline_models：18 组全量归档（不可缩水）**
  - 从 matrix_report 逐 variant 复制 best checkpoint 到 `baseline_models/`
  - 命名：`{Temporal}_{Mixer}_{Mapping}_{RL}_base.pth`（18 个必须齐全）
  - **DoD**：`baseline_models/baseline_report.json` 列出 18 项并验证文件存在。
- [ ] **5.6.2 best_models：Top‑2 diffusion + Top‑2 non-diffusion（共 4 个）**
  - 只允许从 `conf/exec/rl_candidates.yaml` 指定的算法产生 finalist
  - Promotion 写：`best_models/best_models_report.json`（含 algorithm、encoder/mixer/mapping、fold 指标、checkpoint_path、git_sha）
  - **DoD**：`best_models/` 必须恰好 4 个 `*_final.pth`，并且每个都能被 `PolicyLoader` 加载推理。

### 5.7 结构重构（防止再次“巨型 train.py”导致偏离）
- [ ] **5.7.1 拆 runner：train.py 只负责 dispatch**
  - 新增：
    - `src/runners/phase2_matrix.py`
    - `src/runners/phase3_auto_iteration.py`
    - `src/runners/phase3_final_optuna.py`
    - `src/runners/phase4_four_track.py`
    - `src/runners/phase4_paper.py`
    - `src/runners/phase4_production_report.py`
  - **DoD**：`src/train.py` 行数 < 500；不包含模型/指标/回测实现。
- [ ] **5.7.2 conf 分层恢复**
  - 落地：`conf/data/ conf/env/ conf/model/ conf/exec/ conf/train/`（不要再只有 conf/train 有用）。
- [ ] **5.7.3 CI/Tests 最低集（必须全部通过）**
  - `tests/test_real_mode_forbids_tiny.py`
  - `tests/test_phase4_requires_model_inference.py`
  - `tests/test_registry_matches_model_zoo.py`
  - `tests/test_env_episode_bounds.py`
  - `tests/test_report_manifest_fields.py`
---

### 5.8 REAL × LEAN 集成门槛（必须跑一次、结果可审计）
> 目标：在不处理 EOD look-ahead 的前提下，**确保 REAL 模式下模型权重确实被 LEAN 加载并用于推理**，并且 LEAN 账本与本地账本可对齐（误差 < 10%）。
> 注意：本节为“集成验收”，不允许 `SMOKE`，不允许 `dry_run`，不允许 `env.use_tiny_data=true`。

- [ ] **5.8.1 本地 vs LEAN 深度对账（REAL sanity gate）**
(原来的sanity check逻辑适当删除或修改成一下逻辑)
  - 新增/完善 runner：`src/runners/phase4_lean_sanity_real.py`（或等价位置），在 REAL 模式下：
    1) 从 `best_models/best_models_report.json` 读取 4 个模型（Top-2 diffusion + Top-2 non-diffusion）。
    2) 对每个模型同时跑：
       - 本地环境回放（local ledger）
       - LEAN 回放（LEAN ledger / json）
    3) 输出对账报告：`runs/reports/<run_id>/lean_sanity_real_report.json`
  - 对账指标至少包含：
    - `equity_tracking_error = mean(|nav_local - nav_lean| / nav_lean)`（目标 < 10%）
    - `turnover_diff`, `cost_diff`（相对误差）
  - **DoD**：
    - 对每个模型产出 `local_ledger.parquet`、`lean_ledger.parquet`、`sanity_report.json`
    - `sanity_report.json` 内含 `model_id, best_model_path, git_sha, run_mode=REAL`
    - 若 tracking_error >= 10%：runner 必须返回非 0（阻止后续步骤继续）

- [ ] **5.8.2 物理摩擦参数标定必须在 2024 之前的 Val 区间（REAL）**
  - 新增/完善 runner：`src/runners/phase4_friction_calibration_real.py`
  - 规则：
    - 标定区间必须来自 `conf/exec/cv_folds.yaml` 的 Val 段，且结束日期 < 2024-01-01
    - 明确网格：`K_live ∈ {8,10,12,15,18}`，`rebalance_band ∈ {...}`（写入 `conf/exec/friction_grid.yaml`）
  - 输出：
    - `runs/friction_calibration/<run_id>/friction_report.json`
    - 并在 report 中写入最终选定的 `K_live` 与 `rebalance_band`
  - **DoD**：
    - report 必须包含每个组合的 `return, sharpe, max_drawdown, turnover, exec_fail_rate`
    - 必须写入硬警告：严禁在 2024-2026 测试区间拟合（若检测到区间越界直接 raise）

- [ ] **5.8.3 四轨矩阵 LEAN 终极回测（REAL blind test，只允许跑一次）**
  - 新增/完善 runner：`src/runners/phase4_four_track_lean_final_real.py`
  - 输入：
    - 4 个 best_models（来自 best_models_report.json）
    - 5.8.2 选定的全局摩擦参数（`K_live`, `rebalance_band` 等）
  - 区间：
    - 固定为 `2024-01-01` 到 `2026-02-20`（blind test），禁止在该区间反复试参
  - “只允许跑一次”机制：
    - runner 首次成功产出后写入 `runs/reports/<run_id>/FINAL_LOCK.json`
    - 若检测到锁文件存在，则同一区间同一模型不得重复运行（除非明确更换 git_sha/版本号且写明原因）
  - **DoD**：
    - `runs/reports/<run_id>/` 下必须包含：`equity_curve.svg`、`period_benchmark_comparison.svg`、`production_equity_curve.csv`、`production_period_comparison.csv`、`track_report.json`
    - `track_report.json` 必须写入：`model_ids, git_sha, run_mode=REAL, friction_params`

- [ ] **5.8.4 Production Report Extraction（必须来自 LEAN 输出）**
  - 新增/完善 runner：`src/runners/phase4_production_report_real.py`
  - 必须从 LEAN 输出的 JSON/ledger 读取指标（禁止使用本地 heuristic 生成的 ledger）
  - 指标必须使用 `src/metrics/` 统一实现（见 5.5）
  - **DoD**：
    - `runs/reports/<run_id>/production_report.md` 与 `production_report.json`
    - 摘要表必须同时显示：`total_return, cagr, sharpe, max_drawdown, turnover, total_fees_dollar`
    - report 中必须引用源文件路径（LEAN json / ledger）并写入 `run_mode=REAL`

