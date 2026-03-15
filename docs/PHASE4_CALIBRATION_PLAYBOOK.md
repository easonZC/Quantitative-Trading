# PHASE4_CALIBRATION_PLAYBOOK

Current status note (2026-03-15):

- this remains the detailed current playbook for Phase 4 friction calibration
- the high-level phase order, official entrypoints, and promoted-artifact chain
  are summarized in `PIPELINE.md` and `ARCHITECTURE.md`

## How To Use This Doc

Use this playbook when the question is:

- how Phase 4 friction calibration is scoped
- which inputs feed calibration
- which outputs and reports calibration produces
- what score / candidate-selection logic is currently used
- what the main calibration-specific risks and TODOs are

Do not use this file as the primary source for:

- LEAN engine setup, local launcher paths, or MOC vs pseudo-MOC execution semantics
- day-to-day operator audit / promoted-model / retention workflows
- the general active phase order

For those, prefer:

- `LEAN_GUIDE.md`
- `OPERATOR_RUNBOOK.md`
- `../PIPELINE.md`
- `../ARTIFACTS.md`

Quick routing rule:

- "How do I calibrate Phase 4 friction candidates?" -> this file
- "How does LEAN behave and where does it live locally?" -> `LEAN_GUIDE.md`
- "How do I inspect the current Phase 4 promoted chain or reports?" -> `OPERATOR_RUNBOOK.md`

## 0. 目的与范围
- Phase4 的核心目标：选择执行层参数，让执行更稳定、失败率更低、订单数更合理，并把参数锁定给 final backtest。
- 当前已纳入校准的执行层参数：`k_live/topk`、`band_weight`、`band_notional`、`min_weight`、`min_trade_notional`。
- Phase4 不训练 policy（无 `learn/backward`）。
- Phase4 会大量执行 `env.step/backtest`，统计执行指标并选最优 candidate。

## 1. Phase4 输入与输出

### 1.1 输入
- 训练产物（4 个 profile）：`best_models/best_models_report.json`（来自 Phase3 `final_optuna_tuning`）。
- 网格配置：`conf/exec/friction_grid.yaml`。
- Walk-forward 折叠：`conf/exec/cv_folds.yaml`。
- Phase4 校准 runner 配置：`conf/train/phase4_friction_calibration_real.yaml`。
- Phase4 final runner 配置：`conf/train/phase4_four_track_lean_final_real.yaml`。

### 1.2 输出
- 校准报告目录：`runs/friction_calibration/<run_id>/`。
- 关键文件：
  - `friction_report.json`（主报告，含 `best_candidate`）
  - `friction_calibration_report.json`（兼容旧名）
  - `friction_aggregate.csv`
  - `friction_per_trial.csv`
  - `run_manifest.json`
- final backtest 会从 friction report 读取锁定参数，应用到四条 track。

### 1.3 关键函数/文件位置（可搜索）
- candidate 构建与 grid 读取：
  - `src/train_impl.py::_load_friction_grid_config`
  - `src/train_impl.py::build_friction_candidates`
- 单次 friction trial 执行入口：
  - `src/train_impl.py::_run_single_friction_trial`
  - `src/train_impl.py::run_phase4_friction_calibration_real`
- `best_candidate` 选择/聚合逻辑：
  - `src/train_impl.py::select_friction_best_candidate`
- final backtest 读取 locked candidate：
  - `src/train_impl.py::_resolve_friction_report_path`
  - `src/train_impl.py::extract_locked_friction_candidate`
  - `src/train_impl.py::run_phase4_four_track_lean_final_real`

Operational companion:

- if the task is to verify the promoted chain after calibration/final/paper/production,
  use `scripts/maintenance/audit_phase4_promotion_chain.py`
- if the task is broader daily review rather than calibration design, switch to
  `OPERATOR_RUNBOOK.md`

## 2. 当前实现的“已知事实”（必须先统一认知）
- Phase4 当前 grid 搜索：`k_live`、`band_weight`、`band_notional`、`min_weight`、`min_trade_notional`。
- `min_weight` / `min_trade_notional` 已作为 grid 维度纳入校准，不再是 env 固定值。
- 当前 Phase4 校准结果是“全模型聚合后一套全局 best_candidate”（global best），不是每模型一套。

### 2.1 Phase2 / Phase3 默认执行参数（按当前 real 配置）
- Phase2（`conf/train/matrix_18_sac_real.yaml`，include `conf/env/eod_real.yaml`）：
  - `topk = 15`
  - `min_weight = 0.0`
  - `band_weight = 0.0`
  - `band_notional = 0.0`
  - `min_trade_notional = 0.0`
- Phase3（`conf/train/structural_auto_iteration_real.yaml` 与 `conf/train/final_optuna_tuning_real.yaml`）：
  - `topk = 15`
  - `min_weight = 0.01`
  - `band_weight = 0.01`
  - `band_notional = 50.0`
  - `min_trade_notional = 25.0`

### 2.2 当前 Phase4 score / metric 定义
- 当前 objective 变量：`order_weight`、`failure_weight`。
- 评分公式（代码同名）：
  - `score = order_weight * avg_orders_per_day + failure_weight * execution_failure_rate`
- 排序是“分数越小越优”，并按 fail_rate、orders/day 等做次级排序。

## 3. 运行方式（操作步骤）

### 3.1 最小可运行命令
- 启动 Phase4 calibration（REAL）：
```bash
python src/train_impl.py --config conf/train/phase4_friction_calibration_real.yaml
```
- 读取锁定参数并跑 final backtest（REAL）：
```bash
python src/train_impl.py --config conf/train/phase4_four_track_lean_final_real.yaml
```

### 3.2 日志与结果落地
- Calibration 结果：`runs/friction_calibration/<run_id>/`。
- Final backtest 结果：`runs/reports/<run_id>/`。
- 快速定位某个 candidate：
  - 在 `friction_per_trial.csv` 里按 `k_live, band_weight, band_notional, min_weight, min_trade_notional` 过滤。
  - 同时看 `model_id, fold_id` 以定位具体模型/折叠表现。

### 3.3 如何快速缩小规模（小规模试跑）
- 重要：`phase4_friction_calibration_real` 禁止 `--dry-run`。
- 可行做法（小规模 REAL）：
  - 自定义一个 1-fold 的 `cv_folds` 文件，并在 config 中改 `friction_calibration_real.cv_folds_path`。
  - 自定义一个 mini friction grid（减少 `k_live/band` 组合），并改 `friction_calibration_real.friction_grid_path`。
  - 设置 `friction_calibration_real.max_steps` 为较小值（例如 40/80）。
- 仅想做机制冒烟时，可用旧 runner 做 proxy：
```bash
python src/train_impl.py --config conf/train/phase4_friction_calibration_real.yaml
```

## 4. 计算量估算（必须量化）
- 总 trial 数：
  - `trials = len(candidates) * n_folds * n_profiles`
- 当前默认示例：
  - `k_live(5) * band(3) * min_weight(3) * min_trade_notional(3) = 135 candidates`
  - `n_folds = 4`
  - `n_profiles = 4`
  - 总 trial：`135 * 4 * 4 = 2160`

## 5. 关键风险与防踩坑清单（必须包含）

### 5.1 目标函数偏置（少交易=最优）
- 风险说明：
  - 当前 score 只惩罚 `orders/day` 与 `failure_rate`。
  - 由于 `min_trade_notional/min_weight` 已加入搜索，容易出现“阈值越大 -> 交易越少 -> 分数更好”的病态最优。
  - 可能得到“几乎不交易”的参数集。

- TODO-5.1A（硬约束）
  - 要改哪里：`src/train_impl.py::select_friction_best_candidate`（或候选筛选前置函数）。
  - 改什么：加入 hard constraints，例如 `mean_total_return >= ret_floor`、`mean_val_sharpe >= sharpe_floor`。
  - 验收标准：
    - 报告中明确记录约束阈值与通过率。
    - `best_candidate` 必须满足全部约束；若无候选满足则显式报错。

- TODO-5.1B（软惩罚）
  - 要改哪里：同上（score 计算处）。
  - 改什么：在 score 中加入收益/Sharpe 不足惩罚，例如：
    - `score = w_o*orders + w_f*fail + w_r*max(0, ret_floor-ret) + w_s*max(0, sharpe_floor-sharpe)`
  - 验收标准：
    - `aggregate_results` 输出新 score 分项。
    - 高阈值“少交易但低收益”候选不再系统性占优。

### 5.2 全局 best vs 每模型 best
- 现状：
  - 当前是全模型聚合后选单一 `best_candidate`（global）。
  - 四条 final track 共用同一套 `k_live/band_*`。
- TODO-5.2A（per-model 选择）
  - 要改哪里：`select_friction_best_candidate` 聚合 key 与 `run_phase4_friction_calibration_real` 报告结构。
  - 改什么：按 `model_id` 分组选最佳，输出 `per_model_best_candidates`（4 套）。
  - 验收标准：
    - report 包含 4 套锁定参数。
    - final backtest 逐 track 加载对应参数，不再全局共用一套。

### 5.3 执行层参数与 policy 行为分布不一致
- 风险说明：
  - 目前 calibration 的 action 来源是规则/启发式 `_build_calibration_action`。
  - final 阶段 action 来源是 `policy.predict`。
  - 两者行为分布可能不一致，导致 calibration 到 final 存在迁移误差。

- TODO-5.3A（policy-action calibration）
  - 要改哪里：`_run_single_friction_trial`。
  - 改什么：新增 action_source 模式，支持 `policy`（加载模型后用 `policy.predict`）与 `rule`（现有）。
  - 验收标准：
    - 相同 candidate 下可复现两种 action_source 的指标差异对比。
    - 文档/报告明确写入 `action_source`。

- TODO-5.3B（sanity check）
  - 要改哪里：Phase4 报告生成处。
  - 改什么：输出 action 分布摘要（换手、topk 稳定性、目标权重稀疏度等）用于比对 rule vs policy。
  - 验收标准：
    - 报告中存在可追溯对比表。
    - 若差异超阈值，流程给出 warning。

## 6. 推荐实施路线（Roadmap）
- Step A：先不启动 Phase4，先验 Phase2/3 产物完整性。
  - 检查项：`best_models_report.json` 存在且 `selected_models==4`。
  - 检查项：`best_model_path` 可读，policy 可加载。
- Step B：Phase4 先做小规模 REAL（1 fold + mini grid + 小 max_steps）。
  - 目标：验证链路正确、报告字段齐全。
- Step C：正式跑当前 grid（`k_live/band_*/min_weight/min_trade_notional`）。
  - 目标：产出稳定的 global `best_candidate`。
- Step D（可选增强）：做 `min_weight/min_trade_notional` 的局部再细化 sweep（围绕当前 best）。
  - 方法：固定当前 best 的 `k_live/band_*`，在更细粒度阈值上局部扫描，观察 `orders/failure/turnover/TE proxy/return/sharpe`。
- Step E（可选增强）：若偏置明显，先改 score 再扩展更细网格。
- Step F（可选增强）：切换为 per-model best（4 套参数进 final backtest）。

---

## Checklist（执行勾选）
- [ ] 已确认 `best_models_report.json` 为 REAL 且有 4 个模型。
- [ ] 已确认 `friction_grid.yaml` 与 `cv_folds.yaml` 路径正确。
- [ ] 已完成 Phase4 小规模 REAL 试跑（1 fold + mini grid + 小 max_steps）。
- [ ] 已检查 `friction_report.json / friction_per_trial.csv / friction_aggregate.csv` 完整。
- [ ] 已确认当前 `best_candidate` 非“几乎不交易”病态解。
- [ ] （可选）已完成 `min_weight/min_trade_notional` 9 组敏感性扫描。
- [ ] （可选）已加入收益/Sharpe 约束或软惩罚，避免 score 偏置。
- [ ] （可选）已支持 per-model best，并在 final backtest 按 track 应用。
