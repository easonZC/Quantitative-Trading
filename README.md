# Quantitative-Trading

中文说明在上，English version starts after the Chinese section.

## 中文版

`Quantitative-Trading` 是一个面向美股动态 `S&P 100` 股票池的端到端量化研究与部署仓库。它不是单一训练脚本集合，而是一条完整的研究-筛选-晋级-验收-交付流水线：前半段用强化学习与结构搜索筛选模型，后半段用 LEAN 口径做执行与生产报告验证。

当前 active stack 是：

1. Phase 2 matrix screening
2. Phase 2 baseline promotion
3. Phase 3 structural auto-iteration
4. Phase 3 final Optuna tuning
5. Phase 4 LEAN sanity, friction calibration, locked final, paper, and production reporting

公共 Python 入口是 `src/train.py`。

### 这个项目主要做什么

- 用统一配置和 runner 驱动 Phase 2 / Phase 3 / Phase 4 工作流。
- 在 `baseline_models/`、`best_models/`、`runs/...` 中保留大结果与权重。
- 在 `artifacts/promoted/`、`runtime/state/phase3/`、`experiments/phase*/CURRENT.json` 中维护小而稳定的 control-plane / pointer metadata。
- 把模型晋级、报告产物、Phase handoff、LEAN 验收、归档与 repo 维护放在同一个工程里。

### 这个 repo 不是什么

- 它不是“只要跑一个 `train.py` 就结束”的单阶段训练工程。
- 它不是“所有东西都在 `runs/` 里自己找”的纯结果堆积目录。
- 它不是“`experiments/` 放实验脚本、`scripts/` 随便堆 wrapper”的松散仓库。

## Read First

首次接手这个仓库时，按下面顺序读：

1. `README.md`，总览项目、目录、常用工作流和维护方式。
2. `PIPELINE.md`，看当前 active Phase 2 / 3 / 4 流程、runner 与配置映射。
3. `ARTIFACTS.md`，看 control-plane、payload roots、promoted artifacts 和 lineage。
4. `docs/CURRENT_CONTRACT.md`，看当前有效的 repo contract。
5. `docs/REPO_GLOSSARY.md`，先统一术语，再读代码和文档。
6. `ARCHITECTURE.md`，看更长的设计背景与历史收敛逻辑。
7. `docs/CROSS_ASSET_MIXER.md`，当任务涉及 cross-asset mixer、mask 传播或 macro late-fusion 时再读。
8. `docs/LEAN_GUIDE.md`，当任务涉及 LEAN / Phase 4 / QuantConnect 时再读。

当前文档面和归档布局见 `docs/README.md`。

## 当前 Operational Surface

- code: `src/`
- configs: `conf/train/`
- canonical promoted metadata: `artifacts/promoted/`
- canonical Phase 3 runtime state: `runtime/state/phase3/`
- lightweight phase lineage: `experiments/phase2/`, `experiments/phase3/`, `experiments/phase4/`
- legacy payload roots still in active use: `baseline_models/`, `best_models/`, `runs/...`

这几层的分工非常重要：

- `artifacts/promoted/` 是 canonical promoted pointer surface。
- `runtime/state/phase3/` 是当前 Phase 2 -> Phase 3 handoff 的 runtime state。
- `experiments/phase*/CURRENT.json` 是 tracked phase pointer，不是大 payload。
- `baseline_models/`、`best_models/`、`runs/...` 仍然承载大结果、权重和历史报告。

## 项目流程总览

| 阶段 | 主配置 | 目的 | 主要输出 |
| --- | --- | --- | --- |
| Phase 2 matrix | `conf/train/matrix_18_sac_real.yaml` | 固定 18 组 baseline 结构筛选 | `runs/matrix/<run_id>/matrix_report.json` |
| Phase 2 baseline promotion | `conf/train/extract_baseline_models.yaml` | 选择并晋级 baseline 到 Phase 3 | `baseline_models/baseline_report.json` |
| Phase 3 auto-iteration | `conf/train/structural_auto_iteration_real.yaml` | 围绕 baseline 做 CV screening | `runs/auto_iteration/<run_id>/auto_iteration_report.json` |
| Phase 3 final Optuna | `conf/train/final_optuna_tuning_real.yaml` | 对 finalist 做最终调优并产出胜出模型 | `runs/final_optuna/<run_id>/final_optuna_report.json`、`best_models/best_models_report.json` |
| Phase 4 LEAN sanity | `conf/train/phase4_lean_sanity_real.yaml` | 对照本地与 LEAN 口径 | `runs/reports/<run_id>/lean_sanity_real_report.json` |
| Phase 4 friction calibration | `conf/train/phase4_friction_calibration_real.yaml` | 锁定摩擦和执行参数 | `runs/friction_calibration/<run_id>/friction_report.json` |
| Phase 4 locked final | `conf/train/phase4_four_track_lean_final_real.yaml` | 跑锁定 blind-window final | `runs/reports/<run_id>/track_report.json` + `FINAL_LOCK.json` |
| Phase 4 paper | `conf/train/phase_b_paper_trading.yaml` | 继续 paper-style replay | `runs/paper_trading/<run_id>/phase_b_paper_trading_report.json` |
| Phase 4 production report | `conf/train/phase4_production_report_real.yaml` | 生成生产导向报告 bundle | `runs/reports/<run_id>/production_report.json` |

### 当前 active contract 的几个关键点

- Phase 2 REAL 默认是 two-stage reduction，不再把旧的全笛卡尔扫描当主路径。
- Phase 3 roster 由 `conf/exec/rl_candidates.yaml` 定义。
- 当前默认启用的 Phase 3 key 是 `diffusion_q1`、`idql`、`sac`、`ppo`；`dtql` 仍实现但不在当前正式排程里。
- 当前 REAL Phase 3 默认固定 `logit_scale = 2.0`、`cash_scale = 1.0`，并默认关闭旧的 Phase 3-1 `scale_probe` 主路径。
- Phase 3 晋级到 Phase 4 的 deploy-window 跟踪文件是 `best_models/phase3_2_deploy_window.json`。

## 目录怎么理解

| 路径 | 作用 | 不要误解成 |
| --- | --- | --- |
| `src/` | importable library code 和公共入口 `src/train.py` | shell wrapper 目录 |
| `src/pipeline/` | 可复用 orchestration / payload / phase logic | 操作员脚本目录 |
| `scripts/pipeline/` | 维护中的 smoke / pipeline entry scripts | 核心训练逻辑 |
| `scripts/maintenance/` | audit、refresh、retention、repair 工具 | 训练主逻辑 |
| `scripts/experiments/` | focused experiment-driving / analysis scripts | tracked lineage |
| `scripts/legacy/` | 历史/manual wrappers，仅兼容或参考使用 | 新自动化入口 |
| `experiments/` | 小型 tracked phase lineage pointers，包括 `phase*/CURRENT.json` | 实验脚本目录 |
| `runs/` | 大型 payload roots：报告、checkpoint、paper、sensitivity、history | canonical metadata 层 |
| `analysis/` | 未来小型分析输出的语义根 | 当前主 lineage payload 根 |
| `artifacts/promoted/` | canonical promoted metadata / pointer layer | 大型 model payload 目录 |
| `runtime/state/phase3/` | canonical active Phase 3 runtime-state layer | 历史 Phase 3 payload |
| `runtime/logs/` | 当前推荐的小日志与 maintenance log 根 | `runs/logs/` |
| `conf/train/` | 当前 active workflow configs | 所有历史配置总目录 |
| `conf/release/` | 当前 special-purpose operational/release configs | 默认训练配置根 |
| `archive/conf/recovery/` | 历史 resume / recovery configs | 当前默认入口 |
| `Lean/` | 当前 canonical LEAN engine root | 普通 docs 目录 |

### 容易混淆的点

- `experiments/` 不是实验脚本目录；实验脚本在 `scripts/experiments/`。
- `runs/` 发灰通常是正常的，因为它是重 payload / ignored surface，不是 Git 重点审阅层。
- `phase23` 现在只是 legacy compatibility label，不是当前真实阶段名。
- 新自动化不应继续依赖 top-level `scripts/*.py` 或 `scripts/*.sh` 旧 wrapper；这些已经退休。

## 关键产物与 lineage

### Canonical metadata / state

- promoted pointers: `artifacts/promoted/`
- active Phase 3 runtime state: `runtime/state/phase3/`
- tracked phase lineage: `experiments/phase2/CURRENT.json`、`experiments/phase3/CURRENT.json`、`experiments/phase4/CURRENT.json`

### Legacy payload roots still in active use

- `baseline_models/`
- `best_models/`
- `runs/matrix/`
- `runs/final_optuna/`
- `runs/friction_calibration/`
- `runs/reports/`
- `runs/paper_trading/`

### Promoted checkpoint sidecars

为了避免“只有 `.pth` 没有结构/超参上下文”，promoted checkpoint 旁边会保留：

- `baseline_models/*.spec.json`
- `best_models/*.spec.json`

这意味着后续就算历史 `runs/` 被进一步审查或归档，你仍然可以从 sidecar 直接恢复模型类型、结构和关键 lineage 信息。

## 怎么使用这个 repo

### 1. 环境准备

推荐 Python 3.11。当前这台机器上的常用解释器前缀是：

```bash
./.phase3-py311/bin/python
```

在新机器上，你可以自己创建虚拟环境，再安装依赖：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` 当前覆盖的核心依赖包括：

- `numpy`, `pandas`, `pyarrow`
- `torch`
- `gymnasium`
- `stable-baselines3`, `tianshou`
- `hydra-core`, `omegaconf`
- `entmax`, `mamba-ssm`
- `optuna`
- `pytest`

如果你要跑 LEAN / Phase 4，还需要：

- repo root 下存在 `Lean/`
- `.NET` 能正确使用
- `conf/exec/lean_local.yaml` 配好 `lean.root_dir`、`lean.data_dir`、`lean.python_venv`

当前 `conf/exec/lean_local.yaml` 默认是：

- `lean.root_dir: Lean`
- `lean.data_dir: data/lean/Data`
- `lean.python_venv: /root/autodl-tmp/Quantitative-Trading/.phase3-py311`

### 2. 运行主要 Phase

所有命令都假定你的当前工作目录是 repo root。

```bash
# Phase 2 matrix screening
python -m src.train --config conf/train/matrix_18_sac_real.yaml

# Phase 2 baseline promotion
python -m src.train --config conf/train/extract_baseline_models.yaml

# Phase 3 structural auto-iteration
python -m src.train --config conf/train/structural_auto_iteration_real.yaml

# Phase 3 final Optuna tuning
python -m src.train --config conf/train/final_optuna_tuning_real.yaml

# Phase 4 LEAN sanity
python -m src.train --config conf/train/phase4_lean_sanity_real.yaml

# Phase 4 friction calibration
python -m src.train --config conf/train/phase4_friction_calibration_real.yaml

# Phase 4 locked final
python -m src.train --config conf/train/phase4_four_track_lean_final_real.yaml

# Phase 4 paper continuation
python -m src.train --config conf/train/phase_b_paper_trading.yaml

# Phase 4 production report
python -m src.train --config conf/train/phase4_production_report_real.yaml
```

### 3. 运行维护 / 审计命令

最推荐的 push 前总检查：

```bash
python scripts/maintenance/audit_preflight.py --fail-on-errors
```

常见维护命令：

```bash
# 只看 control-plane 是否一致
python scripts/maintenance/audit_control_plane.py --fail-on-errors

# 检查 live-state tracked JSON 是否混入绝对路径/临时路径
python scripts/maintenance/audit_live_state_policy.py --fail-on-errors

# 检查 log surface 是否漂回 legacy logs 根
python scripts/maintenance/audit_log_surface.py --fail-on-errors

# 检查 active docs contract 是否漂移
python scripts/maintenance/audit_docs_contract.py --fail-on-errors

# 检查 retired path / legacy alias 是否重新扩散
python scripts/maintenance/audit_legacy_surface.py --fail-on-errors

# 全仓 JSON 绝对路径审计
python scripts/maintenance/audit_json_absolute_paths.py --max-samples 30
```

如果 preflight 红灯，优先看：

- `docs/LIVE_STATE_GIT_POLICY.md`
- `docs/PREFLIGHT_REPAIR_PLAYBOOK.md`

常见受控修复入口：

```bash
python scripts/maintenance/repair_preflight_surfaces.py
```

它会修小型 metadata/control-plane surface，不会碰训练、不重跑实验，也不会批量改写 `runs/**`、`analysis/**`、`archive/**` 这种历史 payload。

### 4. 跑测试

最直接：

```bash
python -m pytest -q
```

如果你在当前机器上沿用已有环境，通常会直接写成：

```bash
./.phase3-py311/bin/python -m pytest -q
```

### 5. LEAN / Phase 4 使用方式

如果你的任务涉及 LEAN：

- 先读 `docs/LEAN_GUIDE.md`
- 当前 canonical LEAN root 是 repo root 下的 `Lean/`
- Phase 4 runtime 不会直接依赖你手改的 `Lean/Launcher/config.json` 作为最终运行配置；它通常会为每次 track/run 生成自己的 `lean_launcher_config.json`

如果你需要重新编译 LEAN：

```bash
cd Lean
dotnet build QuantConnect.Lean.sln -c Release
```

## 推荐的实际使用方式

### 场景 A：你要理解这个仓库

先读：

1. `README.md`
2. `PIPELINE.md`
3. `ARTIFACTS.md`
4. `docs/CURRENT_CONTRACT.md`
5. `docs/REPO_GLOSSARY.md`

### 场景 B：你要看当前“真实生效”的阶段链路

优先看：

- `artifacts/promoted/`
- `runtime/state/phase3/`
- `experiments/phase2/CURRENT.json`
- `experiments/phase3/CURRENT.json`
- `experiments/phase4/CURRENT.json`
- `baseline_models/baseline_report.json`
- `best_models/best_models_report.json`

### 场景 C：你要拿模型直接用

优先看：

- `baseline_models/*.pth` + `baseline_models/*.spec.json`
- `best_models/*.pth` + `best_models/*.spec.json`

### 场景 D：你要做 repo 维护而不是训练

优先跑：

```bash
python scripts/maintenance/audit_preflight.py --fail-on-errors
```

然后只在有明确必要时使用：

```bash
python scripts/maintenance/repair_preflight_surfaces.py
```

## 维护边界与约束

- `experiments/phase*/CURRENT.json` 是 tracked live state，diff 应按 pointer 变化来审。
- `runs/`、`analysis/`、`archive/` 里有大量历史 payload；不要因为看到 repo-absolute path 就默认批量改写。
- `scripts/legacy/` 只保留历史/manual wrapper，不应作为新的自动化入口。
- 如果任务是结构清理，先看 `docs/internal/REFACTOR_GUARDRAILS.md`。
- 如果任务是运行清理或归档，先看 `RUNS_RETENTION_POLICY.md`。

## 相关文档导航

- `PIPELINE.md`：active workflow
- `ARTIFACTS.md`：artifact model / lineage
- `docs/CURRENT_CONTRACT.md`：当前 repo contract
- `docs/REPO_GLOSSARY.md`：术语表
- `docs/README.md`：docs surface index
- `docs/LIVE_STATE_GIT_POLICY.md`：tracked live-state 规则
- `docs/PREFLIGHT_REPAIR_PLAYBOOK.md`：preflight repair 说明
- `docs/LEAN_GUIDE.md`：LEAN / Phase 4 细则
- `docs/archive/repo_cleanup/`：结构清理规划历史
- `docs/archive/status/`：阶段性状态与迁移快照

---

## English Version

`Quantitative-Trading` is an end-to-end US equities research and deployment repository built around a dynamic `S&P 100` universe. It is not just a training script collection. It is a staged pipeline that screens architectures, promotes baseline and winner models, validates execution behavior, and produces LEAN-facing and production-facing artifacts.

The current active stack is:

1. Phase 2 matrix screening
2. Phase 2 baseline promotion
3. Phase 3 structural auto-iteration
4. Phase 3 final Optuna tuning
5. Phase 4 LEAN sanity, friction calibration, locked final, paper, and production reporting

The public Python entrypoint is `src/train.py`.

## What This Repository Does

- Runs the active Phase 2 / Phase 3 / Phase 4 workflow through stable configs and runners.
- Keeps heavy reports, checkpoints, and historical outputs under `baseline_models/`, `best_models/`, and `runs/...`.
- Keeps small canonical control-plane metadata under `artifacts/promoted/`, `runtime/state/phase3/`, and `experiments/phase*/CURRENT.json`.
- Integrates research, promotion, LEAN validation, artifact inspection, retention review, and repository maintenance in one codebase.

## Recommended Reading Order

Read these in order:

1. `README.md`
2. `PIPELINE.md`
3. `ARTIFACTS.md`
4. `docs/CURRENT_CONTRACT.md`
5. `docs/REPO_GLOSSARY.md`
6. `ARCHITECTURE.md`
7. `docs/CROSS_ASSET_MIXER.md` for cross-asset mixer or macro late-fusion work
8. `docs/LEAN_GUIDE.md` for LEAN / Phase 4 work

For the current docs surface and archive layout, see `docs/README.md`.

## Current Operational Surface

- code: `src/`
- configs: `conf/train/`
- canonical promoted metadata: `artifacts/promoted/`
- canonical Phase 3 runtime state: `runtime/state/phase3/`
- lightweight phase lineage: `experiments/phase2/`, `experiments/phase3/`, `experiments/phase4/`
- legacy payload roots still in active use: `baseline_models/`, `best_models/`, `runs/...`

The distinction matters:

- `artifacts/promoted/` is the canonical promoted pointer surface.
- `runtime/state/phase3/` is the active runtime handoff surface from Phase 2 into Phase 3.
- `experiments/phase*/CURRENT.json` is tracked pointer state, not a heavy run-output directory.
- `baseline_models/`, `best_models/`, and `runs/...` are still the live heavy payload roots.

## Pipeline Overview

| Stage | Primary Config | Purpose | Main Output |
| --- | --- | --- | --- |
| Phase 2 matrix | `conf/train/matrix_18_sac_real.yaml` | screen the fixed baseline matrix | `runs/matrix/<run_id>/matrix_report.json` |
| Phase 2 baseline promotion | `conf/train/extract_baseline_models.yaml` | promote Phase 2 baselines into Phase 3 | `baseline_models/baseline_report.json` |
| Phase 3 auto-iteration | `conf/train/structural_auto_iteration_real.yaml` | CV-based screening around promoted baselines | `runs/auto_iteration/<run_id>/auto_iteration_report.json` |
| Phase 3 final Optuna | `conf/train/final_optuna_tuning_real.yaml` | tune finalists and promote winners | `runs/final_optuna/<run_id>/final_optuna_report.json`, `best_models/best_models_report.json` |
| Phase 4 LEAN sanity | `conf/train/phase4_lean_sanity_real.yaml` | reconcile local execution with LEAN behavior | `runs/reports/<run_id>/lean_sanity_real_report.json` |
| Phase 4 friction calibration | `conf/train/phase4_friction_calibration_real.yaml` | lock friction and execution parameters | `runs/friction_calibration/<run_id>/friction_report.json` |
| Phase 4 locked final | `conf/train/phase4_four_track_lean_final_real.yaml` | run the locked blind-window final | `runs/reports/<run_id>/track_report.json` + `FINAL_LOCK.json` |
| Phase 4 paper | `conf/train/phase_b_paper_trading.yaml` | continue the locked profile in paper-style replay | `runs/paper_trading/<run_id>/phase_b_paper_trading_report.json` |
| Phase 4 production report | `conf/train/phase4_production_report_real.yaml` | generate the final production-facing bundle | `runs/reports/<run_id>/production_report.json` |

## Directory Map

| Path | Meaning | Not The Same As |
| --- | --- | --- |
| `src/` | importable Python library code and `src/train.py` | operator wrapper scripts |
| `src/pipeline/` | reusable orchestration logic | operator-facing shell/Python launch surface |
| `scripts/pipeline/` | maintained smoke and pipeline entry scripts | core training implementation |
| `scripts/maintenance/` | audits, refresh, retention, and repair tools | the training runtime |
| `scripts/experiments/` | focused experiment and analysis drivers | tracked lineage state |
| `scripts/legacy/` | historical/manual wrappers only | new automation entrypoints |
| `experiments/` | small tracked phase lineage pointers | experiment-driving scripts |
| `runs/` | heavy payload roots: reports, checkpoints, sensitivity, history | canonical metadata layer |
| `analysis/` | preferred future home for smaller derived analysis outputs | current canonical lineage root |
| `artifacts/promoted/` | canonical promoted metadata and pointers | heavy model payload directories |
| `runtime/state/phase3/` | canonical active Phase 3 runtime state | historical Phase 3 run payloads |
| `runtime/logs/` | current small-log root | `logs/`, `runs/logs/`, `runs/launcher_logs/` |
| `conf/train/` | default active workflow configs | historical or special-purpose configs |
| `conf/release/` | non-default operational/release configs | default training configs |
| `archive/conf/recovery/` | historical resume/recovery configs | current entrypoint configs |
| `Lean/` | canonical LEAN engine root | docs or archive content |

## Artifacts and Lineage

### Canonical metadata/state

- promoted pointers: `artifacts/promoted/`
- active runtime handoff: `runtime/state/phase3/`
- tracked phase pointers: `experiments/phase2/CURRENT.json`, `experiments/phase3/CURRENT.json`, `experiments/phase4/CURRENT.json`

### Heavy payload roots still in active use

- `baseline_models/`
- `best_models/`
- `runs/matrix/`
- `runs/final_optuna/`
- `runs/friction_calibration/`
- `runs/reports/`
- `runs/paper_trading/`

### Promoted checkpoint sidecars

Promoted checkpoint roots now also carry colocated semantic sidecars:

- `baseline_models/*.spec.json`
- `best_models/*.spec.json`

These sidecars preserve architecture and lineage context so that a retained `.pth` does not depend entirely on chasing historical `runs/` content.

## Environment Setup

Python 3.11 is recommended. On the current workstation, the common command prefix is:

```bash
./.phase3-py311/bin/python
```

On a fresh machine, create your own environment and install dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Core dependencies in `requirements.txt` include:

- `numpy`, `pandas`, `pyarrow`
- `torch`
- `gymnasium`
- `stable-baselines3`, `tianshou`
- `hydra-core`, `omegaconf`
- `entmax`, `mamba-ssm`
- `optuna`
- `pytest`

If you need LEAN / Phase 4 execution, also make sure that:

- the repo-root `Lean/` tree exists
- `.NET` is available
- `conf/exec/lean_local.yaml` is configured correctly

Current defaults in `conf/exec/lean_local.yaml` are:

- `lean.root_dir: Lean`
- `lean.data_dir: data/lean/Data`
- `lean.python_venv: /root/autodl-tmp/Quantitative-Trading/.phase3-py311`

## Running the Main Pipeline

All commands assume the current working directory is the repo root.

```bash
# Phase 2 matrix screening
python -m src.train --config conf/train/matrix_18_sac_real.yaml

# Phase 2 baseline promotion
python -m src.train --config conf/train/extract_baseline_models.yaml

# Phase 3 structural auto-iteration
python -m src.train --config conf/train/structural_auto_iteration_real.yaml

# Phase 3 final Optuna tuning
python -m src.train --config conf/train/final_optuna_tuning_real.yaml

# Phase 4 LEAN sanity
python -m src.train --config conf/train/phase4_lean_sanity_real.yaml

# Phase 4 friction calibration
python -m src.train --config conf/train/phase4_friction_calibration_real.yaml

# Phase 4 locked final
python -m src.train --config conf/train/phase4_four_track_lean_final_real.yaml

# Phase 4 paper continuation
python -m src.train --config conf/train/phase_b_paper_trading.yaml

# Phase 4 production report
python -m src.train --config conf/train/phase4_production_report_real.yaml
```

## Maintenance and Verification

Recommended pre-push aggregate check:

```bash
python scripts/maintenance/audit_preflight.py --fail-on-errors
```

Useful focused audits:

```bash
python scripts/maintenance/audit_control_plane.py --fail-on-errors
python scripts/maintenance/audit_live_state_policy.py --fail-on-errors
python scripts/maintenance/audit_log_surface.py --fail-on-errors
python scripts/maintenance/audit_docs_contract.py --fail-on-errors
python scripts/maintenance/audit_legacy_surface.py --fail-on-errors
python scripts/maintenance/audit_json_absolute_paths.py --max-samples 30
```

If preflight fails, start with:

- `docs/LIVE_STATE_GIT_POLICY.md`
- `docs/PREFLIGHT_REPAIR_PLAYBOOK.md`

Controlled repair entrypoint:

```bash
python scripts/maintenance/repair_preflight_surfaces.py
```

That repair flow is intentionally limited to metadata/control-plane surfaces. It does not retrain, does not rerun LEAN, and does not bulk rewrite historical `runs/**`, `analysis/**`, or `archive/**` payloads.

## Testing

Run the full test suite with:

```bash
python -m pytest -q
```

On the current workstation, this is often executed as:

```bash
./.phase3-py311/bin/python -m pytest -q
```

## LEAN / Phase 4 Notes

If your task touches LEAN:

- read `docs/LEAN_GUIDE.md` first
- treat repo-root `Lean/` as the canonical LEAN root
- do not assume hand-editing `Lean/Launcher/config.json` is how automated Phase 4 runs are configured
- expect Phase 4 flows to generate per-run `lean_launcher_config.json` files

To rebuild LEAN after C# changes:

```bash
cd Lean
dotnet build QuantConnect.Lean.sln -c Release
```

## Practical Usage Modes

### If you want to understand the repo

Read:

1. `README.md`
2. `PIPELINE.md`
3. `ARTIFACTS.md`
4. `docs/CURRENT_CONTRACT.md`
5. `docs/REPO_GLOSSARY.md`

### If you want to inspect the currently active lineage

Start from:

- `artifacts/promoted/`
- `runtime/state/phase3/`
- `experiments/phase2/CURRENT.json`
- `experiments/phase3/CURRENT.json`
- `experiments/phase4/CURRENT.json`
- `baseline_models/baseline_report.json`
- `best_models/best_models_report.json`

### If you want to use promoted models directly

Start from:

- `baseline_models/*.pth` + `baseline_models/*.spec.json`
- `best_models/*.pth` + `best_models/*.spec.json`

### If you want to maintain repo structure rather than run training

Start from:

```bash
python scripts/maintenance/audit_preflight.py --fail-on-errors
```

Then only use:

```bash
python scripts/maintenance/repair_preflight_surfaces.py
```

when you actually need to repair tracked metadata/control-plane surfaces.

## Important Boundaries

- `experiments/phase*/CURRENT.json` is tracked live state and should be reviewed as pointer state, not generic test noise.
- `runs/`, `analysis/`, and `archive/` contain large historical payloads; do not bulk rewrite them just because absolute paths exist inside old JSON.
- `scripts/legacy/` remains available for historical/manual reference, but it is not the preferred entry surface for new automation.
- For structural cleanup work, read `docs/internal/REFACTOR_GUARDRAILS.md`.
- For run cleanup and archive policy, read `RUNS_RETENTION_POLICY.md`.

## Related Docs

- `PIPELINE.md`: active workflow
- `ARTIFACTS.md`: artifact model and lineage
- `docs/CURRENT_CONTRACT.md`: compact active contract
- `docs/REPO_GLOSSARY.md`: vocabulary and naming
- `docs/README.md`: docs surface index
- `docs/LIVE_STATE_GIT_POLICY.md`: tracked live-state rules
- `docs/PREFLIGHT_REPAIR_PLAYBOOK.md`: preflight repair guidance
- `docs/LEAN_GUIDE.md`: LEAN and Phase 4 details
- `docs/archive/repo_cleanup/`: historical cleanup planning
- `docs/archive/status/`: point-in-time status and migration snapshots
