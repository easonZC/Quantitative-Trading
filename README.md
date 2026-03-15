# Quantitative-Trading

中文说明在上，English version starts after the Chinese section.

## 中文版

`Quantitative-Trading` 是一个围绕动态 `S&P 100` 股票池构建的端到端量化研究与交付仓库。它不是“训练一个模型然后结束”的单脚本项目，而是一条完整的研究流水线：

1. 用固定结构矩阵做 Phase 2 baseline screening
2. 把 baseline 晋级为 Phase 3 候选结构
3. 用结构搜索和多算法对比做 Phase 3 ranking
4. 把胜出模型晋级为可部署 checkpoint
5. 用 LEAN 口径做 Phase 4 sanity、friction、locked final、paper、production report

公共 Python 入口是 `src/train.py`。

这个仓库真正解决的问题是：

- 在动态指数成分股 universe 上做 long-only + cash 的组合分配
- 用统一的 observation / action / execution contract 保证 train / backtest / LEAN / production report 口径尽量一致
- 把模型、配置、promoted artifacts、phase handoff、LEAN 验收、报告和 repo 维护放在同一个工程里

### 一句话理解这个项目

如果只记一件事，可以这样理解：

`OHLCV + mask + macro + w_prev + delta_exec -> temporal encoder -> cross-asset mixer -> RL policy logits -> entmax/topk execution mapping -> ledger/LEAN validation -> promoted artifacts`

### 这个 repo 不是什么

- 它不是“所有真相都在 `runs/` 里自己翻”的纯 payload 堆积目录。
- 它不是“`scripts/` 里散落很多 wrapper，哪个能用靠记忆”的老式研究仓库。
- 它不是“只关心训练 loss，不关心执行物理、晋级、交付、回放验证”的学术 demo。

## 快速开始

如果你是第一次接手这个仓库，建议先按你当前任务选择入口，而不是一上来在 `runs/` 里乱翻。

### 场景 A：只想在 10 分钟内看懂项目

先读：

1. `README.md`
2. `PIPELINE.md`
3. `ARTIFACTS.md`
4. `docs/CURRENT_CONTRACT.md`
5. `docs/REPO_GLOSSARY.md`

然后你就会知道：

- 当前 active phase 顺序是什么
- control-plane 在哪里
- 哪些目录是 canonical metadata，哪些目录只是 heavy payload
- `phase23` 为什么只是 legacy compatibility label

### 场景 B：你不打算训练，只想看当前真实生效的模型和结果

优先看：

- `artifacts/promoted/`
- `runtime/state/phase3/`
- `experiments/phase2/CURRENT.json`
- `experiments/phase3/CURRENT.json`
- `experiments/phase4/CURRENT.json`
- `baseline_models/baseline_report.json`
- `best_models/best_models_report.json`
- `baseline_models/*.spec.json`
- `best_models/*.spec.json`

推荐命令：

```bash
./.phase3-py311/bin/python scripts/maintenance/inspect_model_artifacts.py --kind all
./.phase3-py311/bin/python scripts/maintenance/inspect_model_artifacts.py --kind best
```

这条路径最适合当前这种 GPU 不可用、但历史实验结果已经跑出来的工作模式。

### 场景 C：你只做 repo 维护、审计、文档或 metadata 修复

先跑：

```bash
./.phase3-py311/bin/python scripts/maintenance/audit_preflight.py --fail-on-errors
```

如果 preflight 失败，先看：

- `docs/LIVE_STATE_GIT_POLICY.md`
- `docs/PREFLIGHT_REPAIR_PLAYBOOK.md`

受控修复入口是：

```bash
./.phase3-py311/bin/python scripts/maintenance/repair_preflight_surfaces.py
```

它只修小型 metadata / control-plane surface，不重跑训练，不重跑 LEAN，也不会批量改写 `runs/**`、`analysis/**`、`archive/**` 的历史 payload。

### 场景 D：你确实要跑 active pipeline

所有正式入口都统一走：

```bash
python -m src.train --config conf/train/<config>.yaml
```

主配置族在 `conf/train/`，特殊 release-only 配置在 `conf/release/`，历史恢复 / resume 配置在 `archive/conf/recovery/`。

## Read First

首次接手这个仓库时，按下面顺序读：

1. `README.md`，总览项目、目录、常用工作流和维护方式。
2. `PIPELINE.md`，看当前 active Phase 2 / 3 / 4 流程、runner 与配置映射。
3. `ARTIFACTS.md`，看 control-plane、payload roots、promoted artifacts 和 lineage。
4. `docs/CURRENT_CONTRACT.md`，看当前有效的 repo contract。
5. `docs/REPO_GLOSSARY.md`，先统一术语，再读代码和文档。
6. `ARCHITECTURE.md`，看长期稳定的系统原则、研究边界和设计 rationale。
7. `docs/MODEL_ZOO.md`，当任务涉及 encoder / mixer / RL agent 的模型注册、对齐和调参时再读。
8. `docs/CROSS_ASSET_MIXER.md`，当任务涉及 cross-asset mixer、mask 传播或 macro late-fusion 时再读。
9. `docs/LEAN_GUIDE.md`，当任务涉及 LEAN / Phase 4 / QuantConnect 时再读。

当前文档面和归档布局见 `docs/README.md`。

## 项目核心内容

### 研究目标

- 市场：美股动态 `S&P 100` universe
- 频率：日频
- 动作：组合权重分配
- 风格：long-only + 可持有现金
- 目标：在统一执行物理和回测合同下，从 baseline screening 一路走到 LEAN 验收和 production-facing report

### 当前 active stack

1. Phase 2 matrix screening
2. Phase 2 baseline promotion
3. Phase 3 structural auto-iteration
4. Phase 3 final Optuna tuning
5. Phase 4 LEAN sanity
6. Phase 4 friction calibration
7. Phase 4 locked final
8. Phase 4 paper continuation
9. Phase 4 production report

### 为什么它要做成 phase-based pipeline

因为这个项目的核心不是“某个算法单次训练分数”，而是可比较、可晋级、可交付：

- Phase 2 负责建立稳定 baseline 面
- Phase 3 负责在统一合同下做结构和算法层 ranking
- Phase 4 负责把本地赢家拉到 LEAN / execution physics / blind window / report 口径下验证

如果没有这些 phase 分层，训练、晋级、部署、报告会混成一团，后续就很难维护 lineage，也很难审查结果到底能不能进入下一阶段。

## 核心方法论

### 1. Observation contract

当前主线是以序列为中心的 observation 设计：

- 主体输入：`x_adj`
  - 每个资产一个 OHLCV 窗口序列
- 可交易掩码：`tradeable_mask`
  - 来自 availability、data validity、min history 三层掩码的与运算
- 全局上下文：`macro`
  - 当前主线是 late concat，不是在 mixer 内联合建模
- 账本状态：`w_prev`
  - 上期真实持仓状态
- 执行偏差：`delta_exec`
  - 真实执行相对目标执行的偏差上下文

### 2. 模型组合方式

当前主线组合不是单一模型，而是一个可组合栈：

```text
x_adj
  -> Temporal Encoder (per asset)
  -> Cross-Asset Mixer (masked)
  -> masked pool
  -> concat([pooled, macro, w_prev, delta_exec])
  -> RL policy / value components
  -> action logits
  -> execution mapping
  -> ledger / report / promotion
```

### 3. 执行映射与权重三态

这个项目把“模型输出”和“真实可执行持仓”严格区分开：

- `w_soft`
  - 模型原始偏好分布
- `w_target`
  - 经过 entmax / hard TopK / min weight / band / notional 约束后的目标执行权重
- `w_hard`
  - 经过撮合、摩擦、现金拖累、碎股等物理效果后的真实持仓权重

下一期状态要回灌 `w_hard`，而不是把 `w_soft` 或 `w_target` 假装成真实持仓。这是 repo 里防 sim-to-real drift 的核心合同之一。

### 4. 为什么要保留 control-plane 和 payload roots 分层

因为这个项目既有大量历史大产物，又需要小而稳定的 tracked state：

- `artifacts/promoted/`
  - canonical promoted pointer metadata
- `runtime/state/phase3/`
  - 当前 Phase 2 -> Phase 3 handoff 的 runtime state
- `experiments/phase*/CURRENT.json`
  - tracked phase pointer
- `baseline_models/`、`best_models/`、`runs/...`
  - heavy payload roots

如果不分层，日常审查就会被大文件和历史路径噪音淹没。

## 使用的模型与联动

### 当前模型栈由哪些部分构成

| 层级 | 当前家族 | 作用 | 主要定义位置 |
| --- | --- | --- | --- |
| Temporal encoder | `TCN`, `Mamba`, `PatchTST` | 对单资产序列做时序表征 | `src/models/encoders/` |
| Cross-asset mixer | `None`, `Attn`, `DeepSets` | 做资产间截面交互 | `src/models/mixers/` |
| Execution mapping | `EntmaxOnly`, `EntmaxHard` | 把 logits 映射成稀疏组合权重 | config + env / pipeline runtime |
| RL agents | `sac`, `ppo`, `diffusion_ql`, `idql` | 做策略学习 / 离线扩散策略学习 | `src/policies/`, `src/rl_agents/` |

更具体的规则：

- 模型注册和 status 以 `docs/MODEL_ZOO.md` 为单一真值。
- 对齐标签以 `conf/model_alignment.yaml` 和 `docs/ALIGNMENT.md` 为准。
- Phase 3 默认 roster 只从 `conf/exec/rl_candidates.yaml` 读取。

### 当前 active Phase 3 roster

默认启用的 key 是：

- `diffusion_q1`
  - 运行时归一化为 `diffusion_ql`
- `idql`
- `sac`
- `ppo`

仍然实现但不在当前正式调度里的 key：

- `dtql`

只允许 smoke / regression 的 key：

- `idql_mid`

禁止进入正式 Phase 3 的 key：

- `diffusion_bc_proxy`

### Phase 2 baseline matrix 是怎么来的

当前 baseline matrix 是固定 `18` 组结构：

- `3` 个 temporal encoder
  - `TCN`, `Mamba`, `PatchTST`
- `3` 个 mixer
  - `None`, `Attn`, `DeepSets`
- `2` 个 execution mapping
  - `EntmaxOnly`, `EntmaxHard`
- 算法固定为 `SAC`

也就是：

`3 x 3 x 2 = 18`

这些 baseline 最终晋级到 `baseline_models/`，每个 `.pth` 旁边都有 `.spec.json`，避免后续只剩 checkpoint 但看不懂结构和超参。

### 当前真实晋级出来的 promoted models

按当前 repo 快照，Phase 2 baseline promotion 会在 `baseline_models/` 下保留 18 个 baseline checkpoint。

按当前 `best_models/best_models_report.json`，Phase 3 -> Phase 4 的 protected winner set 是 4 个模型：

- `PatchTST-Attn-EntmaxHard / diffusion_ql`
- `Mamba-DeepSets-EntmaxHard / diffusion_ql`
- `Mamba-DeepSets-EntmaxHard / sac`
- `PatchTST-Attn-EntmaxHard / sac`

对应文件位于：

- `best_models/PatchTST_Attn_EntmaxHard_diffusion_ql_final.pth`
- `best_models/Mamba_DeepSets_EntmaxHard_diffusion_ql_final.pth`
- `best_models/Mamba_DeepSets_EntmaxHard_sac_final.pth`
- `best_models/PatchTST_Attn_EntmaxHard_sac_final.pth`

它们旁边的 `best_models/*.spec.json` 会记录：

- encoder family 和 encoder config
- mixer family 和 mixer config
- mapping config
- RL config
- source run / trial lineage
- alignment tier / impl mode / impl mode version

这意味着你不必为了理解一个 promoted `.pth` 再回头手工追完整个 `runs/` 目录。

### promoted checkpoint 如何被重新加载

当前 Phase 4 的 checkpoint-backed policy loading 逻辑在：

- `src/pipeline/phase4/policy_loading.py`

它会根据 checkpoint 内部 payload 和 profile / variant 信息重建：

- temporal encoder
- cross-asset mixer
- 对应的 SB3 policy 或 offline diffusion policy wrapper

从使用角度看，`best_models/*.pth` + `best_models/*.spec.json` 才是“可解释的 promoted model 单位”。

## 各 Phase 方法论

### Phase 2 matrix screening

主配置：

- `conf/train/matrix_18_sac_real.yaml`

方法论重点：

- 不直接做无限扩散式搜索，而是先建立固定结构矩阵
- 当前 REAL 默认走 two-stage reduction，而不是旧的全笛卡尔扫面主路径
- 目标不是立刻选“最终冠军”，而是建立一个稳定且覆盖不同结构族的 baseline 面

主要输出：

- `runs/matrix/<run_id>/matrix_report.json`

### Phase 2 baseline promotion

主配置：

- `conf/train/extract_baseline_models.yaml`

方法论重点：

- 从 matrix 结果中把固定 18 个 baseline 归档到 `baseline_models/`
- 保留跨 encoder / mixer / mapping 的结构多样性
- 这一步是 Phase 3 的起点，不是只保留单个冠军

主要输出：

- `baseline_models/baseline_report.json`
- `baseline_models/*.pth`
- `baseline_models/*.spec.json`

### Phase 3 structural auto-iteration

主配置：

- `conf/train/structural_auto_iteration_real.yaml`

方法论重点：

- 围绕 promoted baselines 做更细粒度的结构搜索和多算法比较
- 通过 CV folds、trial registry、leaderboard 做 ranking
- 当前 REAL 默认为 screening-only artifact policy
- 也就是说，这一步更偏筛选和排序，而不是把每个 trial 都 materialize 成 deploy checkpoint

主要输出：

- `runs/auto_iteration/<run_id>/auto_iteration_report.json`
- `trial registries`, `summaries`, `leaderboards`

### Phase 3 final Optuna tuning

主配置：

- `conf/train/final_optuna_tuning_real.yaml`

方法论重点：

- 对 finalist 做更聚焦的超参搜索
- 当前真实部署 checkpoint 的 materialization 主责任在这一步
- 这一步会把胜出模型晋级到 `best_models/`
- 当前 REAL 默认固定 `logit_scale = 2.0`、`cash_scale = 1.0` 作为 pinned center，并保留 local tuning 记录

主要输出：

- `runs/final_optuna/<run_id>/final_optuna_report.json`
- `best_models/best_models_report.json`
- `best_models/*.pth`
- `best_models/*.spec.json`

### Phase 4 LEAN sanity

主配置：

- `conf/train/phase4_lean_sanity_real.yaml`

方法论重点：

- 对照本地执行逻辑和 LEAN 口径
- 先确认数据 / 执行 / report 的口径一致性，再往后走

主要输出：

- `runs/reports/<run_id>/lean_sanity_real_report.json`

### Phase 4 friction calibration

主配置：

- `conf/train/phase4_friction_calibration_real.yaml`

方法论重点：

- 锁定摩擦和执行参数
- 这一层是 blind-window final 之前的执行物理校准

主要输出：

- `runs/friction_calibration/<run_id>/friction_report.json`

### Phase 4 locked final

主配置：

- `conf/train/phase4_four_track_lean_final_real.yaml`

方法论重点：

- 跑锁定窗口的最终 LEAN 验证
- 这是正式的 blind-window final 验收层

主要输出：

- `runs/reports/<run_id>/track_report.json`
- `FINAL_LOCK.json`

### Phase 4 paper continuation

主配置：

- `conf/train/phase_b_paper_trading.yaml`

方法论重点：

- 把锁定后的 profile 继续跑 paper-style replay

主要输出：

- `runs/paper_trading/<run_id>/phase_b_paper_trading_report.json`

### Phase 4 production report

主配置：

- `conf/train/phase4_production_report_real.yaml`

方法论重点：

- 不再做模型筛选，而是输出 production-facing report bundle

主要输出：

- `runs/reports/<run_id>/production_report.json`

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

## Repo 结构

### 高层目录图

```text
.
├── src/
│   ├── train.py
│   ├── runners/
│   ├── pipeline/
│   ├── models/
│   ├── policies/
│   ├── rl_agents/
│   └── runtime/
├── conf/
│   ├── train/
│   ├── release/
│   ├── exec/
│   ├── model/
│   └── experimental/
├── scripts/
│   ├── pipeline/
│   ├── maintenance/
│   ├── experiments/
│   └── legacy/
├── tools/
├── artifacts/promoted/
├── runtime/state/phase3/
├── runtime/logs/
├── experiments/
│   ├── phase2/
│   ├── phase3/
│   └── phase4/
├── baseline_models/
├── best_models/
├── runs/
├── analysis/
├── archive/
├── docs/
├── Lean/
└── tests/
```

### 目录语义表

| 路径 | 作用 | 不要误解成 |
| --- | --- | --- |
| `src/` | importable library code 和公共入口 `src/train.py` | shell wrapper 目录 |
| `src/runners/` | 稳定公共 runner 名称 | 训练实现主逻辑汇总层 |
| `src/pipeline/` | 可复用 orchestration / payload / phase logic | 操作员脚本目录 |
| `src/models/` | encoder / mixer 等模型组件 | pipeline wrapper 目录 |
| `src/policies/` | SB3 在线策略封装 | offline RL 算法实现目录 |
| `src/rl_agents/` | diffusion / offline RL agent 实现 | SB3 在线 policy 封装 |
| `src/runtime/` | 审计、索引、contract 检查等运行期辅助 | 训练入口层 |
| `scripts/pipeline/` | 维护中的 smoke / narrow pipeline scripts | 核心训练逻辑 |
| `scripts/maintenance/` | audit、refresh、retention、repair、inspection 工具 | 训练主逻辑 |
| `scripts/experiments/` | focused experiment-driving / analysis scripts | tracked lineage 目录 |
| `scripts/legacy/` | 历史/manual wrappers，仅兼容或参考使用 | 新自动化入口 |
| `tools/` | 小型 operator / agent helper scripts | 训练或维护主入口 |
| `experiments/` | 小型 tracked phase lineage pointers，包括 `phase*/CURRENT.json` | 实验脚本目录 |
| `runs/` | 大型 payload roots：报告、checkpoint、paper、sensitivity、history | canonical metadata 层 |
| `analysis/` | 未来小型分析输出的语义根 | 当前主 lineage payload 根 |
| `artifacts/promoted/` | canonical promoted metadata / pointer layer | 大型 model payload 目录 |
| `runtime/state/phase3/` | canonical active Phase 3 runtime-state layer | 历史 Phase 3 payload |
| `runtime/logs/` | 当前推荐的小日志与 maintenance log 根 | `logs/`、`runs/logs/` |
| `conf/train/` | 当前 active workflow configs | 所有历史配置总目录 |
| `conf/release/` | 当前 special-purpose operational/release configs | 默认训练配置根 |
| `archive/conf/recovery/` | 历史 resume / recovery configs | 当前默认入口 |
| `Lean/` | 当前 canonical LEAN engine root | 普通 docs 目录 |

### 容易混淆的点

- `experiments/` 不是实验脚本目录；实验脚本在 `scripts/experiments/`。
- `runs/` 发灰通常是正常的，因为它是 heavy payload / ignored surface，不是 Git 重点审阅层。
- `phase23` 现在只是 legacy compatibility label，不是当前真实 architectural stage。
- 新自动化不应继续依赖旧的平铺 wrapper；新文档和新自动化应直接引用 `scripts/pipeline/`、`scripts/maintenance/`、`scripts/experiments/`。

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

这些 sidecar 会保存：

- 结构签名
- encoder / mixer / mapping / RL 配置
- source run / source trial lineage
- alignment metadata

这就是为什么在当前架构里，promoted model 的最小可解释单位不是单个 `.pth`，而是：

- `.pth`
- `.spec.json`
- 对应的 promotion report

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

### 3. 查看现有 promoted model 与架构信息

如果你不重跑训练，只想看当前 repo 已经产出的模型：

```bash
# 查看所有 promoted baseline / best model 的摘要
python scripts/maintenance/inspect_model_artifacts.py --kind all

# 只看 best models
python scripts/maintenance/inspect_model_artifacts.py --kind best

# 只看一个具体 artifact
python scripts/maintenance/inspect_model_artifacts.py \
  --kind best \
  --artifact-name PatchTST_Attn_EntmaxHard_sac_final.pth
```

你会看到：

- 该 checkpoint 属于哪个 variant / algorithm
- encoder / mixer / mapping 是什么
- sidecar 在哪里
- 原始 source checkpoint 来自哪个 `runs/` 目录
- trial spec / summary / state 在哪里

### 4. 运行维护 / 审计命令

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

### 5. 跑测试

最直接：

```bash
python -m pytest -q
```

如果你在当前机器上沿用已有环境，通常会直接写成：

```bash
./.phase3-py311/bin/python -m pytest -q
```

### 6. LEAN / Phase 4 使用方式

如果你的任务涉及 LEAN：

- 先读 `docs/LEAN_GUIDE.md`
- 当前 canonical LEAN root 是 repo root 下的 `Lean/`
- Phase 4 runtime 不会直接依赖你手改的 `Lean/Launcher/config.json` 作为最终运行配置；它通常会为每次 track / run 生成自己的 `lean_launcher_config.json`

如果你需要重新编译 LEAN：

```bash
cd Lean
dotnet build QuantConnect.Lean.sln -c Release
```

## 常见工作模式

### 模式 1：研究和读代码

优先在这些路径建立心智模型：

- `src/train.py`
- `src/runners/`
- `src/pipeline/`
- `src/models/`
- `src/policies/`
- `src/rl_agents/`

### 模式 2：只消费已有模型，不做训练

优先使用：

- `baseline_models/*.pth` + `baseline_models/*.spec.json`
- `best_models/*.pth` + `best_models/*.spec.json`
- `scripts/maintenance/inspect_model_artifacts.py`

### 模式 3：只维护 repo 架构，不碰训练

优先使用：

- `scripts/maintenance/audit_preflight.py`
- `scripts/maintenance/audit_control_plane.py`
- `scripts/maintenance/audit_docs_contract.py`
- `scripts/maintenance/audit_legacy_surface.py`
- `scripts/maintenance/repair_preflight_surfaces.py`

### 模式 4：新增模型或修改模型注册

先改 contract，再改代码：

1. `docs/MODEL_ZOO.md`
2. `conf/model_alignment.yaml`
3. `conf/exec/rl_candidates.yaml` 或相关 config
4. `src/models/` / `src/policies/` / `src/rl_agents/`

不要反过来先塞代码、后补 registry。

## 维护边界与约束

- `experiments/phase*/CURRENT.json` 是 tracked live state，diff 应按 pointer 变化来审。
- `runs/`、`analysis/`、`archive/` 里有大量历史 payload；不要因为看到 repo-absolute path 就默认批量改写。
- `scripts/legacy/` 只保留历史/manual wrapper，不应作为新的自动化入口。
- `phase23` 是 legacy compatibility only。
- 训练、回测、LEAN 运行与 repo 结构维护是不同任务；如果你只是做结构清理，不要顺手重跑实验。
- 如果任务是结构清理，先看 `docs/internal/REFACTOR_GUARDRAILS.md`。
- 如果任务是运行清理或归档，先看 `RUNS_RETENTION_POLICY.md`。

## 相关文档导航

- `PIPELINE.md`：active workflow 与 config / runner mapping
- `ARTIFACTS.md`：artifact model / lineage / payload roots
- `docs/CURRENT_CONTRACT.md`：当前 repo contract
- `docs/REPO_GLOSSARY.md`：术语和目录语义
- `docs/MODEL_ZOO.md`：模型注册、状态、外部锚点和调参合同
- `docs/ALIGNMENT.md`：模型对齐分层与 Phase 3 准入规则
- `docs/CROSS_ASSET_MIXER.md`：mixer 落地边界和扩展方向
- `docs/OPERATOR_RUNBOOK.md`：日常 inspection / audit / promoted model / retention review 手册
- `docs/README.md`：docs surface index
- `docs/LIVE_STATE_GIT_POLICY.md`：tracked live-state 规则
- `docs/PREFLIGHT_REPAIR_PLAYBOOK.md`：preflight repair 说明
- `docs/LEAN_GUIDE.md`：LEAN / Phase 4 细则
- `docs/CODEX_AUTOPILOT_RUNBOOK.md`：无人值守 Codex loop 手册
- `docs/archive/repo_cleanup/README.md`：结构清理规划历史索引
- `docs/archive/status/README.md`：阶段性状态、override、迁移快照索引

---

## English Version

`Quantitative-Trading` is an end-to-end research, promotion, validation, and delivery repository for a dynamic `S&P 100` universe. It is not a single-model training repo. It is a staged system that screens structural baselines, promotes them into Phase 3, ranks finalists across multiple RL families, materializes deployable winners, and validates them under LEAN-oriented Phase 4 flows.

The public Python entrypoint is `src/train.py`.

The shortest mental model is:

`OHLCV windows + mask + macro + w_prev + delta_exec -> temporal encoder -> cross-asset mixer -> RL policy logits -> entmax/topk execution mapping -> ledger / LEAN validation -> promoted artifacts`

## Quick Start

Choose the shortest path that matches your task instead of browsing `runs/` blindly.

### A. You just want to understand the project quickly

Read:

1. `README.md`
2. `PIPELINE.md`
3. `ARTIFACTS.md`
4. `docs/CURRENT_CONTRACT.md`
5. `docs/REPO_GLOSSARY.md`

That gives you:

- the active phase order
- the current control-plane surfaces
- the meaning of canonical metadata vs heavy payload roots
- the naming rules around `phase23`, promoted artifacts, and runtime state

### B. You do not want to retrain anything and only want the active models and results

Start from:

- `artifacts/promoted/`
- `runtime/state/phase3/`
- `experiments/phase2/CURRENT.json`
- `experiments/phase3/CURRENT.json`
- `experiments/phase4/CURRENT.json`
- `baseline_models/baseline_report.json`
- `best_models/best_models_report.json`
- `baseline_models/*.spec.json`
- `best_models/*.spec.json`

Useful commands:

```bash
./.phase3-py311/bin/python scripts/maintenance/inspect_model_artifacts.py --kind all
./.phase3-py311/bin/python scripts/maintenance/inspect_model_artifacts.py --kind best
```

This is the recommended path when GPU is unavailable and you are working from already-produced experiment outputs.

### C. You are doing maintenance, audits, docs, or metadata repair only

Run:

```bash
./.phase3-py311/bin/python scripts/maintenance/audit_preflight.py --fail-on-errors
```

If preflight fails, start with:

- `docs/LIVE_STATE_GIT_POLICY.md`
- `docs/PREFLIGHT_REPAIR_PLAYBOOK.md`

Controlled repair entrypoint:

```bash
./.phase3-py311/bin/python scripts/maintenance/repair_preflight_surfaces.py
```

That repair flow is intentionally limited to metadata and control-plane surfaces. It does not retrain, rerun LEAN, or bulk rewrite historical `runs/**`, `analysis/**`, or `archive/**` payloads.

### D. You really do want to run the active pipeline

All official runtime entrypoints go through:

```bash
python -m src.train --config conf/train/<config>.yaml
```

Default active workflow configs live in `conf/train/`. Narrow release-only variants live in `conf/release/`. Historical recovery and resume configs live in `archive/conf/recovery/`.

## What This Project Is About

### Research target

- market: dynamic `S&P 100` universe
- frequency: daily
- action: portfolio weights
- style: long-only + cash allowed
- goal: move from baseline screening to LEAN validation and production-facing reporting under a stable execution contract

### Active stack

1. Phase 2 matrix screening
2. Phase 2 baseline promotion
3. Phase 3 structural auto-iteration
4. Phase 3 final Optuna tuning
5. Phase 4 LEAN sanity
6. Phase 4 friction calibration
7. Phase 4 locked final
8. Phase 4 paper continuation
9. Phase 4 production report

### Why it is phase-based

The core deliverable is not one training score. The real deliverable is a comparable, promotable, inspectable, reproducible model lineage:

- Phase 2 establishes a stable baseline surface
- Phase 3 does structured ranking under a shared contract
- Phase 4 validates real execution behavior and report semantics under LEAN-facing evaluation

Without these boundaries, training, promotion, deployment, and reporting would collapse into one opaque payload pile.

## Core Methodology

### 1. Observation contract

The active observation surface is sequence-first:

- `x_adj`
  - OHLCV window tensors per asset
- `tradeable_mask`
  - the strict conjunction of availability, data-validity, and minimum-history masks
- `macro`
  - global late-concat context, not a default mixer-internal branch
- `w_prev`
  - previous realized portfolio state
- `delta_exec`
  - execution slippage / mismatch context relative to target execution

### 2. Model composition

The active system is compositional rather than a single monolithic architecture:

```text
x_adj
  -> Temporal Encoder (per asset)
  -> Cross-Asset Mixer (masked)
  -> masked pool
  -> concat([pooled, macro, w_prev, delta_exec])
  -> RL policy / value components
  -> action logits
  -> execution mapping
  -> ledger / report / promotion
```

### 3. Execution mapping and weight semantics

The repo distinguishes model preference from executable and realized state:

- `w_soft`
  - raw model preference weights
- `w_target`
  - executable target weights after entmax / hard TopK / band / min-notional constraints
- `w_hard`
  - realized portfolio weights after fills, friction, residual cash, odd-lot behavior, and ledger effects

The next state must feed back `w_hard`, not `w_soft` or `w_target`. This is one of the repo's key anti-sim-to-real-drift contracts.

### 4. Why control-plane and payload surfaces are split

This repository needs both large historical artifacts and small stable tracked state:

- `artifacts/promoted/`
  - canonical promoted pointer metadata
- `runtime/state/phase3/`
  - active Phase 2 -> Phase 3 handoff state
- `experiments/phase*/CURRENT.json`
  - tracked phase pointers
- `baseline_models/`, `best_models/`, and `runs/...`
  - heavy payload roots

This split keeps daily review and maintenance from drowning in heavyweight historical outputs.

## Model Stack And How It Fits Together

### Current stack components

| Layer | Current families | Role | Main location |
| --- | --- | --- | --- |
| Temporal encoder | `TCN`, `Mamba`, `PatchTST` | per-asset sequence representation | `src/models/encoders/` |
| Cross-asset mixer | `None`, `Attn`, `DeepSets` | cross-sectional asset interaction | `src/models/mixers/` |
| Execution mapping | `EntmaxOnly`, `EntmaxHard` | map logits into sparse executable allocations | config + env / pipeline runtime |
| RL agents | `sac`, `ppo`, `diffusion_ql`, `idql` | policy learning and offline diffusion-style learning | `src/policies/`, `src/rl_agents/` |

Operational rules:

- model registration and status come from `docs/MODEL_ZOO.md`
- alignment tags come from `conf/model_alignment.yaml` and `docs/ALIGNMENT.md`
- the active Phase 3 roster is loaded only from `conf/exec/rl_candidates.yaml`

### Active Phase 3 roster

Current default keys:

- `diffusion_q1`
  - runtime alias of `diffusion_ql`
- `idql`
- `sac`
- `ppo`

Implemented but not in the current formal roster:

- `dtql`

Smoke-only:

- `idql_mid`

Forbidden from formal Phase 3:

- `diffusion_bc_proxy`

### How the Phase 2 matrix is built

The current baseline matrix is a fixed `18`-variant structural surface:

- `3` temporal encoders
  - `TCN`, `Mamba`, `PatchTST`
- `3` mixers
  - `None`, `Attn`, `DeepSets`
- `2` execution mappings
  - `EntmaxOnly`, `EntmaxHard`
- algorithm fixed to `SAC`

That is:

`3 x 3 x 2 = 18`

These baselines are promoted into `baseline_models/`, and every promoted checkpoint has a colocated `.spec.json` sidecar so that architecture and hyperparameter context do not depend entirely on chasing historical `runs/`.

### Current promoted winners

At the current repository snapshot, `baseline_models/` carries the 18 promoted Phase 2 baselines.

At the current `best_models/best_models_report.json` snapshot, the protected Phase 3 -> Phase 4 winner set contains four models:

- `PatchTST-Attn-EntmaxHard / diffusion_ql`
- `Mamba-DeepSets-EntmaxHard / diffusion_ql`
- `Mamba-DeepSets-EntmaxHard / sac`
- `PatchTST-Attn-EntmaxHard / sac`

Files:

- `best_models/PatchTST_Attn_EntmaxHard_diffusion_ql_final.pth`
- `best_models/Mamba_DeepSets_EntmaxHard_diffusion_ql_final.pth`
- `best_models/Mamba_DeepSets_EntmaxHard_sac_final.pth`
- `best_models/PatchTST_Attn_EntmaxHard_sac_final.pth`

Their `best_models/*.spec.json` sidecars record:

- encoder family and config
- mixer family and config
- mapping config
- RL config
- source run and trial lineage
- alignment tier / impl mode / impl mode version

### How promoted checkpoints are reloaded

Checkpoint-backed Phase 4 loading lives in:

- `src/pipeline/phase4/policy_loading.py`

That layer reconstructs:

- the temporal encoder
- the cross-asset mixer
- the SB3 policy wrapper or offline diffusion policy wrapper

In practice, the minimal explainable promoted-model unit is:

- `.pth`
- `.spec.json`
- the corresponding promotion report

## Phase Methodology

### Phase 2 matrix screening

Primary config:

- `conf/train/matrix_18_sac_real.yaml`

Method:

- build a fixed structural baseline matrix instead of jumping straight into unbounded search
- current REAL mode defaults to the two-stage reduction path, not the old full Cartesian interpretation
- the purpose is to establish a stable structural baseline surface, not to pick the final champion immediately

Primary output:

- `runs/matrix/<run_id>/matrix_report.json`

### Phase 2 baseline promotion

Primary config:

- `conf/train/extract_baseline_models.yaml`

Method:

- archive one promoted baseline per structural bucket into `baseline_models/`
- preserve diversity across encoder / mixer / mapping combinations
- this is the entry surface for Phase 3, not a winner-take-all shrink step

Primary outputs:

- `baseline_models/baseline_report.json`
- `baseline_models/*.pth`
- `baseline_models/*.spec.json`

### Phase 3 structural auto-iteration

Primary config:

- `conf/train/structural_auto_iteration_real.yaml`

Method:

- run finer-grained structural search and multi-algorithm comparison around the promoted baselines
- use CV folds, trial registries, and leaderboards as the ranking truth
- current REAL mode defaults to a screening-only artifact policy
- that means the stage is optimized for ranking, not for materializing deploy checkpoints for every trial

Primary outputs:

- `runs/auto_iteration/<run_id>/auto_iteration_report.json`
- trial registries, summaries, and leaderboards

### Phase 3 final Optuna tuning

Primary config:

- `conf/train/final_optuna_tuning_real.yaml`

Method:

- run focused hyperparameter search on finalists
- materialize deploy-grade checkpoints for the winning trials
- promote winners into `best_models/`
- keep the REAL default scales pinned at `logit_scale = 2.0` and `cash_scale = 1.0` as the center of the final tuning path

Primary outputs:

- `runs/final_optuna/<run_id>/final_optuna_report.json`
- `best_models/best_models_report.json`
- `best_models/*.pth`
- `best_models/*.spec.json`

### Phase 4 LEAN sanity

Primary config:

- `conf/train/phase4_lean_sanity_real.yaml`

Method:

- reconcile local execution semantics with LEAN behavior before further promotion

Primary output:

- `runs/reports/<run_id>/lean_sanity_real_report.json`

### Phase 4 friction calibration

Primary config:

- `conf/train/phase4_friction_calibration_real.yaml`

Method:

- lock friction and execution parameters before the blind-window final

Primary output:

- `runs/friction_calibration/<run_id>/friction_report.json`

### Phase 4 locked final

Primary config:

- `conf/train/phase4_four_track_lean_final_real.yaml`

Method:

- run the locked blind-window LEAN-facing final validation

Primary outputs:

- `runs/reports/<run_id>/track_report.json`
- `FINAL_LOCK.json`

### Phase 4 paper continuation

Primary config:

- `conf/train/phase_b_paper_trading.yaml`

Method:

- continue the locked profile in paper-style replay

Primary output:

- `runs/paper_trading/<run_id>/phase_b_paper_trading_report.json`

### Phase 4 production report

Primary config:

- `conf/train/phase4_production_report_real.yaml`

Method:

- produce the final production-facing bundle rather than continue model selection

Primary output:

- `runs/reports/<run_id>/production_report.json`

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

## Repository Structure

### Top-level map

```text
.
├── src/
│   ├── train.py
│   ├── runners/
│   ├── pipeline/
│   ├── models/
│   ├── policies/
│   ├── rl_agents/
│   └── runtime/
├── conf/
│   ├── train/
│   ├── release/
│   ├── exec/
│   ├── model/
│   └── experimental/
├── scripts/
│   ├── pipeline/
│   ├── maintenance/
│   ├── experiments/
│   └── legacy/
├── artifacts/promoted/
├── runtime/state/phase3/
├── runtime/logs/
├── experiments/
│   ├── phase2/
│   ├── phase3/
│   └── phase4/
├── baseline_models/
├── best_models/
├── runs/
├── analysis/
├── archive/
├── docs/
├── Lean/
└── tests/
```

### Directory semantics

| Path | Meaning | Not The Same As |
| --- | --- | --- |
| `src/` | importable library code and `src/train.py` | shell wrapper scripts |
| `src/runners/` | stable public runner names | the entire training implementation layer |
| `src/pipeline/` | reusable orchestration and payload logic | operator-facing script surface |
| `src/models/` | encoder and mixer building blocks | pipeline wrapper scripts |
| `src/policies/` | SB3 online policy wrappers | offline RL algorithm implementations |
| `src/rl_agents/` | diffusion and offline RL agent implementations | SB3 online wrappers |
| `src/runtime/` | runtime audits, indexes, and doc-contract helpers | training entrypoints |
| `scripts/pipeline/` | maintained smoke and narrow pipeline scripts | core training logic |
| `scripts/maintenance/` | audits, refresh, retention, repair, and inspection tools | the training runtime |
| `scripts/experiments/` | focused experiment and analysis drivers | tracked lineage state |
| `scripts/legacy/` | historical/manual wrappers only | new automation entrypoints |
| `tools/` | small operator and agent helper scripts | the active training or maintenance entry surface |
| `experiments/` | small tracked phase lineage pointers, including `phase*/CURRENT.json` | experiment-driving scripts |
| `runs/` | heavy payload roots: reports, checkpoints, paper, sensitivity, history | canonical metadata layer |
| `analysis/` | preferred future home for smaller derived analysis outputs | the current lineage payload root |
| `artifacts/promoted/` | canonical promoted metadata and pointers | heavy model payload directories |
| `runtime/state/phase3/` | canonical active Phase 3 runtime state | historical Phase 3 payloads |
| `runtime/logs/` | canonical small-log root | `logs/`, `runs/logs/`, `runs/launcher_logs/` |
| `conf/train/` | default active workflow configs | all historical configs |
| `conf/release/` | narrow operational and release configs | default training configs |
| `archive/conf/recovery/` | historical recovery and resume configs | current default entrypoints |
| `Lean/` | canonical LEAN engine root | docs or archive content |

### Easy points of confusion

- `experiments/` is not the experiment-script directory; experiment scripts live in `scripts/experiments/`.
- `runs/` being greyed out is usually normal because it is a heavy payload and ignored surface.
- `phase23` is a legacy compatibility label only, not a current architectural stage.
- new automation should point directly to `scripts/pipeline/`, `scripts/maintenance/`, and `scripts/experiments/`, not to retired flat wrappers.

## Artifacts And Lineage

### Canonical metadata and state

- promoted pointers: `artifacts/promoted/`
- active Phase 3 runtime state: `runtime/state/phase3/`
- tracked phase lineage: `experiments/phase2/CURRENT.json`, `experiments/phase3/CURRENT.json`, `experiments/phase4/CURRENT.json`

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

These sidecars preserve:

- structural signature
- encoder / mixer / mapping / RL configuration
- source run and source trial lineage
- alignment metadata

That is why the minimal explainable promoted-model unit is not just a `.pth`, but:

- `.pth`
- `.spec.json`
- the corresponding promotion report

## How To Use This Repo

### 1. Environment setup

Python 3.11 is recommended. On the current workstation, the common prefix is:

```bash
./.phase3-py311/bin/python
```

On a fresh machine:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Core dependencies include:

- `numpy`, `pandas`, `pyarrow`
- `torch`
- `gymnasium`
- `stable-baselines3`, `tianshou`
- `hydra-core`, `omegaconf`
- `entmax`, `mamba-ssm`
- `optuna`
- `pytest`

If you need LEAN / Phase 4 execution, also make sure:

- the repo-root `Lean/` tree exists
- `.NET` is available
- `conf/exec/lean_local.yaml` is configured correctly

### 2. Run the main phases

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

### 3. Inspect existing promoted models and architecture details

If you are not retraining and only want to inspect what already exists:

```bash
# inspect all promoted baseline and best-model artifacts
python scripts/maintenance/inspect_model_artifacts.py --kind all

# inspect only best models
python scripts/maintenance/inspect_model_artifacts.py --kind best

# inspect one concrete artifact
python scripts/maintenance/inspect_model_artifacts.py \
  --kind best \
  --artifact-name PatchTST_Attn_EntmaxHard_sac_final.pth
```

That tells you:

- which variant and algorithm a checkpoint belongs to
- what encoder / mixer / mapping it uses
- where the sidecar lives
- which `runs/` path the source checkpoint came from
- where the trial spec / summary / state files live

### 4. Maintenance and verification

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

### 5. Testing

Run the test suite with:

```bash
python -m pytest -q
```

On the current workstation:

```bash
./.phase3-py311/bin/python -m pytest -q
```

### 6. LEAN / Phase 4 notes

If your task touches LEAN:

- read `docs/LEAN_GUIDE.md` first
- treat repo-root `Lean/` as the canonical LEAN root
- do not assume hand-editing `Lean/Launcher/config.json` is the active automated Phase 4 configuration surface
- expect Phase 4 flows to generate per-run `lean_launcher_config.json` files

To rebuild LEAN:

```bash
cd Lean
dotnet build QuantConnect.Lean.sln -c Release
```

## Common Working Modes

### Mode 1: research and code reading

Build your mental model from:

- `src/train.py`
- `src/runners/`
- `src/pipeline/`
- `src/models/`
- `src/policies/`
- `src/rl_agents/`

### Mode 2: consume existing models without retraining

Prefer:

- `baseline_models/*.pth` + `baseline_models/*.spec.json`
- `best_models/*.pth` + `best_models/*.spec.json`
- `scripts/maintenance/inspect_model_artifacts.py`

### Mode 3: maintain repo structure without touching training

Prefer:

- `scripts/maintenance/audit_preflight.py`
- `scripts/maintenance/audit_control_plane.py`
- `scripts/maintenance/audit_docs_contract.py`
- `scripts/maintenance/audit_legacy_surface.py`
- `scripts/maintenance/repair_preflight_surfaces.py`

### Mode 4: add or change model registration

Update the contract first, then the code:

1. `docs/MODEL_ZOO.md`
2. `conf/model_alignment.yaml`
3. `conf/exec/rl_candidates.yaml` or related configs
4. `src/models/`, `src/policies/`, or `src/rl_agents/`

Do not reverse that order.

## Important Boundaries

- `experiments/phase*/CURRENT.json` is tracked live state and should be reviewed as pointer state.
- `runs/`, `analysis/`, and `archive/` contain large historical payloads; do not bulk rewrite them just because old absolute paths exist inside legacy JSON.
- `scripts/legacy/` remains available for historical/manual reference, but it is not the preferred entry surface for new automation.
- `phase23` is legacy compatibility only.
- training, LEAN execution, and repo-structure maintenance are different tasks; if you are doing structural cleanup, do not casually rerun experiments.
- for structural cleanup work, read `docs/internal/REFACTOR_GUARDRAILS.md`
- for run cleanup and archive policy, read `RUNS_RETENTION_POLICY.md`

## Related Docs

- `PIPELINE.md`: active workflow and config / runner mapping
- `ARTIFACTS.md`: artifact model, lineage, and payload roots
- `docs/CURRENT_CONTRACT.md`: compact active repo contract
- `docs/REPO_GLOSSARY.md`: vocabulary and directory semantics
- `docs/MODEL_ZOO.md`: model registry, status, external anchors, and tuning contract
- `docs/ALIGNMENT.md`: alignment tiers and Phase 3 admission rules
- `docs/CROSS_ASSET_MIXER.md`: current mixer boundary and extension directions
- `docs/OPERATOR_RUNBOOK.md`: day-to-day inspection, audit, promoted-model, and retention-review handbook
- `docs/README.md`: docs surface index
- `docs/LIVE_STATE_GIT_POLICY.md`: tracked live-state rules
- `docs/PREFLIGHT_REPAIR_PLAYBOOK.md`: preflight repair guidance
- `docs/LEAN_GUIDE.md`: LEAN and Phase 4 details
- `docs/CODEX_AUTOPILOT_RUNBOOK.md`: unattended Codex loop handbook
- `docs/archive/repo_cleanup/README.md`: index for historical cleanup planning
- `docs/archive/status/README.md`: index for point-in-time status, overrides, and migration snapshots
