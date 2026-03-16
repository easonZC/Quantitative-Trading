# Phase 2 Migration Session

Date: `2026-03-13`

> Historical-only note:
> - 这是清理窗口中的一次会话记录
> - 不应把这份文件当成当前 repo contract、当前待办或当前入口说明
> - 如需看当前有效规则，优先读 `README.md`、`PIPELINE.md`、`ARTIFACTS.md`、
>   `docs/CURRENT_CONTRACT.md` 和 `docs/archive/status/README.md`

先做了 push。

- 新分支：`migration/phase2-orchestration-20260313`
- 初始快照提交：`feac40f`
- 本轮迁移提交：`660ac40`
- 已推到 GitHub：`origin/migration/phase2-orchestration-20260313`

1. 本次实际改了哪些文件
- `src/pipeline/phase2/__init__.py`
- `src/pipeline/phase2/extract_baseline_models.py`
- `src/train_impl.py`

2. `run_extract_baseline_models` 的真实实现现在在哪个文件
- canonical implementation：`src/pipeline/phase2/extract_baseline_models.py`
- 这次没有退回去迁 `run_matrix_18_sac`
- `run_extract_baseline_models` 这刀边界是可控的，适合作为 Phase 2 第一刀

3. `src/train_impl.py` 中还留下了什么
- `src/train_impl.py` 里的 `run_extract_baseline_models` 现在只剩 6 行 compatibility wrapper
- 主 orchestration 已经迁出
- 仍保留少量共享 helper 在 `src.train_impl` 中，被新模块受控复用：
  - `_load_promotion_hard_filters`
  - `_hard_filter_rule_payload`
  - `_normalize_checkpoint_path`
  - `build_matrix_variants`
- 这属于 staged migration，不是假迁移，因为主流程归属已经切到新模块

4. 这轮有没有顺手接上 phase2 的 payload / promotion builder
- 有，但不是新拆文件，而是让新 canonical phase2 模块直接使用已经存在的 canonical builder：
  - `src/pipeline/promotion_payloads.py`
    - `build_phase2_baseline_promotion_record`
    - `build_phase2_baseline_promotion_report`
  - `src/pipeline/phase3/active_state_payloads.py`
    - `_build_phase3_active_baseline_payload`
- 所以这轮没有新增 phase2 payload 模块，因为这部分本来就已经不该继续留在 `train_impl.py`

5. lineage / promoted metadata 写入这轮有没有新增或调整
- 写入语义没有改，只是确认由新 canonical module 继续写
- 仍然落到这些路径：
  - canonical lineage：
    - `experiments/phase2/CURRENT.json`
    - `artifacts/promoted/phase2_baselines/current/pointer_manifest.json`
    - `artifacts/promoted/phase2_baselines/current/metadata.json`
    - `runtime/state/phase3/baseline_report_active.json`
  - legacy / compatibility：
    - `baseline_models/`
    - `baseline_models/baseline_report.json`
    - `conf/exec/baseline_report_phase3_active.json`
- 我额外做了一个 temp-root smoke，确认新旧路径都还能写出来

6. 哪些高风险部分我故意没动
- 没动 `run_matrix_18_sac`
- 没动 Phase 2 训练/试验执行逻辑
- 没动 env / reward / execution / rollout
- 没动 report schema / metadata schema
- 没动 `src/train.py` dispatch 语义
- 没新增 Phase 2 public runner 名
- 没迁历史 `runs/` / `logs/` / `artifacts`
- 没去清 `src/pipeline/` 顶层 alias 噪音；这轮先把 Phase 2 真迁出

7. 跑了哪些验证，结果如何
- `python -m compileall src scripts`
  - 通过
- import smoke
  - `src.train_impl`
  - `src.pipeline.phase2.extract_baseline_models`
  - `src.pipeline.promotion_payloads`
  - `src.train`
  - 都通过
- pytest
  - `tests/test_promotion_payload_builders.py`
  - `tests/test_baseline_promotion.py -k relocates_migrated_absolute_checkpoint_paths`
  - 结果：`1 passed, 3 deselected`
- 额外 metadata smoke
  - 用临时 `PROJECT_ROOT` 跑了一次 `run_extract_baseline_models`
  - 确认存在：
    - `experiments/phase2/CURRENT.json`
    - `artifacts/promoted/phase2_baselines/current/pointer_manifest.json`
    - `runtime/state/phase3/baseline_report_active.json`
    - `conf/exec/baseline_report_phase3_active.json`

8. `src/train_impl.py` 行数变化
- 迁移前：`11918`
- 迁移后：`11727`
- 净减少：`191` 行
- `run_extract_baseline_models` 本身从 `197` 行降到 `6` 行 wrapper

9. 这轮是否改为迁了 `run_matrix_18_sac`
- 没有
- `run_extract_baseline_models` 适合作为第一刀，风险没有高到需要回退

补充说明：canonical / compatibility / legacy
- canonical implementation：
  - `src/pipeline/phase2/extract_baseline_models.py`
- compatibility surface：
  - `src.train_impl.run_extract_baseline_models`
  - `src.train` 仍通过现有 dispatch 体系访问它
- legacy payload / artifact paths：
  - `baseline_models/`
  - `baseline_models/baseline_report.json`
  - `conf/exec/baseline_report_phase3_active.json`

下一步最自然的切口
1. 迁 `run_matrix_18_sac` 到 `src/pipeline/phase2/matrix_18_sac.py`
2. 然后再考虑把 Phase 2 共享 helper 从 `src.train_impl.py` 继续抽到 `src/pipeline/phase2/*`

如果你要继续，我下一步就做 `run_matrix_18_sac` 的真实 orchestration 迁移。

9. 2026-03-14 继续迁移：`_run_single_matrix_trial`
- 新增 canonical 单 trial runner：
  - `src/pipeline/phase2/trial_runner.py`
- `src/pipeline/phase2/matrix_18_sac.py`
  - `_run_matrix_trial_tasks` 现在显式接 canonical `_run_single_matrix_trial`
  - 不再通过 `src.train_impl._run_single_matrix_trial` 注入
- `src/train_impl.py`
  - `_run_single_matrix_trial` 已降为 compatibility wrapper
  - wrapper 内部转调 `src.pipeline.phase2.trial_runner._run_single_matrix_trial`

10. 这一步为什么算“真切”而不是别名挪位置
- 单 trial 的真实实现主体已经不在 `src/train_impl.py`
- Phase 2 canonical orchestration 和 canonical single-trial execution 现在都归到 `src/pipeline/phase2/`
- 仍然留在 `src.train_impl.py` 的是重型共用 helper，不是 Phase 2 的顶层主流程

11. 这一步故意没继续往下拆什么
- 没拆 `_evaluate_policy_with_validation_folds`
- 没拆 `_resolve_execution_topk`
- 没拆 SB3 / env / feature extractor / torch runtime helper
- 原因：这一刀先切“主执行单元归属”，不把 helper 面扩太大

12. 为这一步补了什么保护
- `tests/test_matrix_run.py`
  - 新增 test：锁定 `phase2.matrix_18_sac` 调度走 canonical `trial_runner`
  - 新增 test：锁定 `train_impl._run_single_matrix_trial` 只是 delegation wrapper

13. 这一刀之后最自然的下一步
1. 继续把 `_resolve_execution_topk` 挪到 `src/pipeline/phase2/` 或共享 runtime helper
2. 再看 `_evaluate_policy_with_validation_folds` 是否还能进一步收敛 Phase 2 / 3 共用面
3. 然后才考虑更深的 SB3 / env training helper，避免一次切太深

14. 这一步实际验证结果
- `/.phase3-py311/bin/python -m compileall src tests`
  - 通过
- `/.phase3-py311/bin/python -m pytest -q tests/test_matrix_run.py tests/test_baseline_promotion.py tests/test_phase23_report_payloads.py tests/test_phase23_runtime_payloads.py tests/test_promotion_payload_builders.py`
  - 结果：`35 passed`

15. 2026-03-14 继续迁移：`_resolve_execution_topk`
- 新增：
  - `src/pipeline/phase2/runtime_helpers.py`
- `src/pipeline/phase2/trial_runner.py`
  - 不再从 `train_impl` alias `_resolve_execution_topk`
  - 改为直接使用 `phase2.runtime_helpers`
- `src/train_impl.py`
  - `_resolve_execution_topk` 已降为 compatibility wrapper

16. 这一步补的保护
- `tests/test_matrix_run.py`
  - 新增 canonical 行为测试：`EntmaxOnly` / `EntmaxHard` / invalid mapping
  - 新增 wrapper test：锁定 `train_impl` / `src.train` 入口继续委托 canonical helper

17. 2026-03-14 继续迁移：`_assert_real_k_train_locked_to_15`
- 共享 helper 现在落在：
  - `src/pipeline/phase3/common_helpers.py`
- canonical 调用方已改接共享 helper：
  - `src/pipeline/phase2/matrix_18_sac.py`
  - `src/pipeline/phase3/auto_iteration.py`
  - `src/pipeline/phase3/final_optuna.py`
- `src/train_impl.py`
  - `_assert_real_k_train_locked_to_15` 已降为 compatibility wrapper

18. 这一步补的保护
- `tests/test_matrix_run.py`
  - 继续保留原有 K-train 行为测试
  - 额外新增 wrapper delegation test，锁定 `train_impl` 入口继续委托共享 helper

19. 2026-03-14 继续迁移：`_evaluate_policy_with_validation_folds`
- 共享 helper 现在落在：
  - `src/pipeline/phase3/common_helpers.py`
- 迁移方式：
  - 把 fold 聚合逻辑迁到共享 helper
  - 真实评估函数通过 `evaluate_policy_fn` 注入，避免把 env/eval 本体一起搬过去
- 受影响调用方：
  - `src/pipeline/phase2/trial_runner.py`
  - `src/train_impl.py`（兼容 wrapper）

20. 这一步补的保护
- `tests/test_matrix_run.py`
  - 新增 shared helper 聚合测试
  - 新增 `train_impl` wrapper delegation test

## Current Migration Boundary

### 已迁移 canonical 实现
- `src/pipeline/phase2/trial_runner.py`
- `src/pipeline/phase2/matrix_18_sac.py`
- `src/pipeline/phase2/runtime_helpers.py`
- `src/pipeline/phase3/common_helpers.py`

### train_impl wrapper 入口
- `src/train_impl.py`
- 当前兼容入口重点包括：
  - matrix run
  - validation fold evaluation
  - runtime payload helpers
  - baseline promotion / Phase3 runner dispatch delegates
- `train_impl` currently acts as a compatibility layer.
- Canonical implementations now live in `src/pipeline/`.

### 暂不继续迁移的范围
- We intentionally stop further wrapper-level migrations
  to avoid expanding the refactor surface before verifying
  training runtime stability.

21. 2026-03-14 stabilization：kwargs builder consolidation
- 新增 structured builder：
  - `src/pipeline/phase2/runtime_helpers.py`
    - `Phase2TrialKwargsBundle`
    - `_build_phase2_trial_kwargs_bundle`
- canonical pipeline 侧现在先构建 trial kwargs：
  - `src/pipeline/phase2/matrix_18_sac.py`
- scheduler 只负责透传：
  - `src/pipeline/phase2/trial_tasks.py`
- `src/pipeline/phase2/trial_runner.py`
  - 优先消费预构建 `trial_kwargs`
  - 仅保留 compatibility fallback，避免直接承担主要 config 拼接职责

22. 2026-03-14 stabilization：smoke / retention artifacts
- 新增 smoke script：
  - `scripts/smoke_phase2_matrix_run.py`
- smoke 内容：
  - 单 variant matrix pipeline
  - 单 fold validation trial
  - k_train=15 guard check
  - execution_topk check
  - payload/report/phase index output check
- 新增 run 保留策略文档：
  - `RUNS_RETENTION_POLICY.md`
- 新增 non-destructive retention audit：
  - `src/runtime/run_retention.py`
  - `scripts/audit_runs_retention.py`
- retention audit 规则：
  - 支持 `runs/<category>/<run>` 与 legacy `runs/<run>` 两种布局
  - unreferenced empty directories / launch-only residue 默认归类为 disposable
- 新增 maintenance artifacts：
  - `runtime/logs/maintenance/runs_retention_audit_20260314.json`
  - `runtime/logs/maintenance/runs_retention_cleanup_checklist.md`
  - `runtime/logs/maintenance/runs_retention_disposable_candidates_20260314.md`
  - `runtime/logs/maintenance/runs_retention_recommended_actions_20260314.md`
  - `runtime/logs/maintenance/runs_retention_execution_draft_20260314.md`

23. 本轮最终验证
- `/.phase3-py311/bin/python -m compileall src tests`
  - 通过
- `/.phase3-py311/bin/python scripts/smoke_phase2_matrix_run.py`
  - 通过
- `/.phase3-py311/bin/python -m pytest -q`
  - 结果：`205 passed`
