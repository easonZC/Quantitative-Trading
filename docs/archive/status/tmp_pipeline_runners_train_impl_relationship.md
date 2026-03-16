# Pipeline / Runners / train_impl Relationship Note

Date: `undated cleanup note`

> Historical-only note:
> - this file is an informal cleanup-time reasoning note
> - it is preserved for rationale, not as the current architectural contract
> - for the active interpretation, start from `ARCHITECTURE.md`, `PIPELINE.md`,
>   `docs/CURRENT_CONTRACT.md`, and `docs/archive/status/README.md`

现在这三层的关系，直说就是：

**1. `src/runners/` 是薄入口层**
- 作用：给 `src/train.py` 做稳定 dispatch。
- 特点：文件很短，基本只保留对外函数名和一层转发。
- 现在多数 runner 还在转发到 `src.train_impl`。
- 只有这次迁出的这个：
  - `src/runners/phase4_four_track_lean_final_real.py`
  - 已经改成直接转发到
  - `src/pipeline/phase4_four_track_final_real.py`

所以 `runners` 不应该放业务实现，它只是入口适配层。

**2. `src/pipeline/` 现在是“实现层 + 过渡层”**
它现在其实混了两类东西：

- 纯 helper / builder / support 模块
  - `src/pipeline/lean_bridge.py`
  - `src/pipeline/phase4_reporting.py`
  - `src/pipeline/phase4_paths.py`
  - `src/pipeline/phase4_*_payloads.py`
  - `src/pipeline/promotion_payloads.py`
  - `src/pipeline/phase23_report_payloads.py`
- phase implementation / orchestration 模块
  - 目前真正算上的，只有这次新建的：
  - `src/pipeline/phase4_four_track_final_real.py`

另外还有一个明显的过渡件：
- `src/pipeline/phase4_facade.py`

它本质不是最终架构，只是上一轮为了把 Phase 4 大块 helper 从 `train_impl.py` 拉出来，先做的集线器。  
所以当前 `pipeline/` 还不是完全“只放 phase canonical implementation”，而是：

- 一部分已经是较干净的 helper 库
- 一部分还是过渡 facade
- 只有很少数开始承接完整 phase orchestration

**3. `src/train_impl.py` 现在还是三合一**
它目前还同时扮演：

- 大多数 phase 的真实实现所在地
- 大量共享 helper 的旧归属地
- 向后兼容 surface

这就是现在最大的结构问题。

更具体点，`train_impl.py` 里现在还留着这些完整 phase 主实现：
- `run_matrix_18_sac`
- `run_extract_baseline_models`
- `run_structural_auto_iteration`
- `run_final_optuna_tuning`
- `run_phase4_friction_calibration_real`
- `run_phase4_lean_sanity_real`
- `run_four_track_lean_final_backtest`
- `run_phase_b_paper_trading`
- `run_production_report`
- `run_phase4_production_report_real`

而 `run_phase4_four_track_lean_final_real` 现在已经不是主实现了，只剩兼容 wrapper。

---

**它们三者现在的正确理解**
- `runners/`：外部入口
- `pipeline/`：应该逐步成为真正实现层
- `train_impl.py`：历史单体，正在被拆，但现在还远没拆完

---

**为什么 `train_impl.py` 缩减还是这么少**
原因有三个，而且都很实在。

**第一，真正迁走的完整 phase 目前只有 1 个**
这次只完整迁走了：
- `run_phase4_four_track_lean_final_real`

它原来大约就是几百行量级，不可能一下把 2 万行打薄很多。

你现在的量级大概是：
- `src/train_impl.py`: `20382` 行
- 新迁出的 phase 模块 `src/pipeline/phase4_four_track_final_real.py`: `546` 行

所以这次是真迁了，但对 2 万行母体来说，体感不会很大。

**第二，`train_impl.py` 里最大的体积还在 Phase 2/3**
真正的大块还没迁：
- `run_extract_baseline_models`
- `run_structural_auto_iteration`
- `run_final_optuna_tuning`

这几块才是大头。  
尤其是 Phase 3 两段，体积和复杂度都明显高于这次迁出的 four-track real。

所以你现在看到的现实是：
- Phase 4 的 helper/payload 已经拆了不少
- 也迁出了一个完整 REAL phase
- 但 Phase 2/3 主 orchestration 还基本都压在 `train_impl.py` 里

**第三，这次新模块仍然大量复用 `train_impl.py` 里的旧 helper**
这次为了控制风险，我在：
- `src/pipeline/phase4_four_track_final_real.py`

里做的是：
- 把完整 orchestration 搬走
- 但仍通过 `_legacy = src.train_impl` 复用大量现有 helper

这意味着：
- phase 主流程归属地确实变了
- 但 shared helper 还没从 `train_impl.py` 里拔干净

所以 `train_impl.py` 还保留了大量 supporting code，自然还很大。

---

**一句话总结当前关系**
- `runners/` 是薄入口
- `pipeline/` 正在变成真正实现层，但目前仍混有 facade 和 helper
- `train_impl.py` 还是历史单体核心，当前只完成了“局部 helper 抽离 + 一个完整 phase 迁出”

---

**为什么我不直接说已经拆得差不多了**
因为还远没有。

现在更准确的状态是：

- Phase 4 helper 层：已经有明显进展
- Phase 4 完整 orchestration：刚迁出 1 个
- Phase 2/3 orchestration：基本还在 `train_impl.py`
- shared helper ownership：大部分仍在 `train_impl.py`

所以如果目标是让 `train_impl.py` 明显变薄，接下来最有效的不是继续抽 20 行 helper，而是继续迁完整 phase。

---

**下一步最有效的两个切口**
按收益/风险比，我建议：

1. `run_phase4_lean_sanity_real`
- 同属 Phase 4 REAL
- 边界清楚
- 风险低
- 可以延续这次的迁移模式

2. `run_phase4_production_report_real`
- 也是完整 phase
- 但依赖输入更多一点
- 风险略高于 lean sanity real

如果你要快速让 `train_impl.py` 继续明显变薄，正确路径不是再拆小 helper，而是：
- 继续迁 `run_phase4_lean_sanity_real`
- 再迁 `run_phase4_production_report_real`
- 然后才回头处理 Phase 2/3 主 orchestration

如果你愿意，我下一条就直接做：
- `run_phase4_lean_sanity_real` 的完整 phase 迁移
- runner 改直连新模块
- `train_impl.py` 只保留兼容 wrapper
