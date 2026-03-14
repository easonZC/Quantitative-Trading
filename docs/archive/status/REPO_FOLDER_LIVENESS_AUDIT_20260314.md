# Repo Folder Liveness Audit (2026-03-14)

## 结论摘要

本轮检查后，仓库里“真正空占位且当前活跃链路未使用”的目录已经不多。

最明确的一个曾经是：

- `conf/bt/`

检查证据：

- 目录内容只有 `conf/bt/.gitkeep`
- 活跃代码 / 测试 / 脚本没有读取它
- 当前仅在 `tests/test_project_scaffold.py` 和部分历史文档中被提及

因此，`conf/bt/` 是**未使用的历史配置占位目录**，不是当前 Phase 2/3/4 的活跃配置根。
同一轮整理中，该空占位已从脚手架要求中移除。

## 目录分类

### 1. 可视为未使用 / 占位

- `conf/bt/`
  - 原为空目录占位。
  - 当前活跃配置链路实际使用的是 `conf/data/`、`conf/env/`、`conf/model/`、`conf/train/`、`conf/exec/`。
  - 已确认无需保留。

### 2. 历史兼容保留，但不是当前 canonical 根

- `runs/logs/`
  - 主要是旧 Phase 3 调试日志和 `.latest_*` 指针文件。
  - 仍被少量 legacy 脚本引用，例如 `scripts/legacy/resume_phase3_scale_probe_tcn.py`。

- `runs/launcher_logs/`
  - 保存历史 launcher/watcher 日志。
  - 当前主流水线不把它当作核心产物根，但它仍保留一些历史运行线索。

- `logs/`
  - 根目录级别的进程日志、pid、logpath 混合区。
  - 与 `runs/logs/`、`runs/launcher_logs/` 在语义上重叠，结构不够清晰。
  - 当前已开始把新的小型运行日志改写到 `runtime/logs/active/`。

- `logs/0;276;0c/`
  - 异常命名的历史日志子目录。
  - 不属于当前推荐结构，建议后续单独处理。

### 3. 活跃，但仍处于“新旧并存 / 半迁移”状态

- `analysis/phase4/`
  - 不是死目录。
  - 新的 sensitivity 脚本已经在往这里写，例如 execution tuning / force exposure。
  - 但历史分析结果仍同时保留在 `runs/analysis/` 和 `runs/sensitivity/`。

- `runs/analysis/`
  - 仍保留历史诊断 bundle。
  - 对当前结果追溯仍有参考价值，但不应继续作为新分析的首选落点。

- `runs/sensitivity/`
  - 仍保留历史敏感性实验 bundle。
  - 新实验已开始转向 `analysis/phase4/sensitivity/`，但迁移尚未彻底收口。

## 代码侧对应问题

除了目录之外，还有一个很典型的“占位但无活实现”的代码文件：

- `src/pipeline/phase4/orchestration.py`
  - 当前只有 `NotImplementedError`
  - 说明 Phase 4 的总编排尚未真正迁出 `src/train_impl.py`
  - 它不是目录问题，但会制造同类认知噪音

## 当前建议

建议按风险分两步处理：

1. 低风险立即清理
   - 删除 `conf/bt/` 这类纯占位目录
   - 继续合并同一 feature 下过碎的 Phase 4 文件
   - 把新的小型运行日志收口到 `runtime/logs/active/`

2. 中风险后续收口
   - 统一 `logs/` / `runs/logs/` / `runs/launcher_logs/` 的职责
   - 明确 `analysis/phase4/` 与 `runs/analysis|sensitivity/` 的最终边界
   - 最后再处理 `src/pipeline/phase4/orchestration.py` 这类 stub
