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
python -m src.train --config conf/train/phase4_friction_calibration_real.yaml
```
- 读取锁定参数并跑 final backtest（REAL）：
```bash
python -m src.train --config conf/train/phase4_four_track_lean_final_real.yaml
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
- 机制冒烟也仍应走同一个官方入口，只是缩小输入规模：
```bash
python -m src.train --config conf/train/phase4_friction_calibration_real.yaml
```

## 4. 计算量估算（必须量化）
- 总 trial 数：
  - `trials = len(candidates) * n_folds * n_profiles`
- 当前默认示例：
  - `k_live(5) * band(3) * min_weight(3) * min_trade_notional(3) = 135 candidates`
  - `n_folds = 4`
  - `n_profiles = 4`
  - 总 trial：`135 * 4 * 4 = 2160`

## 5. 当前约束与开放问题

### 5.1 目标函数偏置风险
- 当前 score 只惩罚 `orders/day` 与 `failure_rate`。
- 由于 `min_trade_notional` / `min_weight` 已进入搜索，理论上可能出现“阈值越大 -> 交易越少 -> 分数更好”的病态最优。
- 因此 review `best_candidate` 时，不能只看 score，还要同时检查：
  - 是否几乎不交易
  - 收益 / Sharpe 是否仍然合理
  - 是否只是通过抬高交易门槛来压低 orders/day

如果未来要强化这一层，优先方向是：

- 加 hard constraints
  - 例如最低收益 / Sharpe floor
- 或加 soft penalty
  - 例如把收益 / Sharpe 不足惩罚显式写入 score 分项

### 5.2 Global best 还是 per-model best
- 当前合同是：
  - 全模型聚合后选单一 `best_candidate`
  - 四条 final track 共用同一套 `k_live / band_* / min_*` 参数
- 这不是 bug，而是当前 active contract。
- 如果未来切换到 per-model best，那会是明确的 contract change，不应被当成小修正混进去。

### 5.3 Calibration action source 与 final policy source 的分布偏差
- 当前 calibration action 来源是规则 / 启发式 `_build_calibration_action`。
- final 阶段 action 来源是 `policy.predict`。
- 因此 calibration 到 final 理论上存在迁移误差。

当前操作规则：

- 把这看成“已知风险”，不是当前 repo 中已修完的问题
- 如果要进一步收敛，应优先增加：
  - `action_source` 明确记录
  - rule vs policy 的分布对比摘要
  - 必要时再讨论是否引入 policy-action calibration

## 6. 当前推荐操作顺序

- Step A：先验 Phase 2 / 3 产物完整性
  - `best_models_report.json` 存在
  - promoted checkpoints 可读
- Step B：先做小规模 REAL
  - 1 fold + mini grid + 小 `max_steps`
  - 目标是确认链路、报告、字段都正确
- Step C：再跑当前正式 grid
  - 目标是产出稳定的 global `best_candidate`
- Step D：最后才做更细的局部分析
  - 例如围绕当前 best 再看 `min_weight` / `min_trade_notional`

如果要做 contract-level enhancement，优先级通常是：

1. 先解释或约束病态最优风险
2. 再考虑 `action_source` 分布偏差
3. 最后才考虑是否切换到 per-model best

---

## Checklist（当前操作版）
- [ ] 已确认 `best_models_report.json` 为 REAL 且有 4 个模型。
- [ ] 已确认 `friction_grid.yaml` 与 `cv_folds.yaml` 路径正确。
- [ ] 已完成 Phase 4 小规模 REAL 试跑（1 fold + mini grid + 小 `max_steps`）。
- [ ] 已检查 `friction_report.json` / `friction_per_trial.csv` / `friction_aggregate.csv` 完整。
- [ ] 已确认当前 `best_candidate` 不是“几乎不交易”的病态解。
- [ ] 已确认 locked final 能正确读取 friction report 中的锁定参数。

可选增强项，不属于当前默认合同：

- [ ] 为 score 加入收益 / Sharpe 约束或软惩罚。
- [ ] 增加 rule vs policy 的 action-source 对比。
- [ ] 设计并评审 per-model best contract。
