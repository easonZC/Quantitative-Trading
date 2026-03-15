# 对齐分层与 Phase3 准入规则

## 0. 这份文档怎么用

这份文档只负责回答两类问题：

- 一个模型 key 是否允许进入正式 Phase 3 排名
- 报告里必须记录哪些 alignment / semantics 元数据

这份文档不负责：

- 完整模型 registry
- 具体 mixer 实现细节
- 当前 active pipeline 的运行顺序

与其他文档的分工：

- `MODEL_ZOO.md`
  - registry、实现状态、外部锚点、调参合同
- `CROSS_ASSET_MIXER.md`
  - mixer 的实现边界、mask 契约、推荐扩展
- `../PIPELINE.md`
  - 当前 active workflow、config、runner

快速判断规则：

- 想知道 "这个 key 叫什么、在哪里实现" -> 先看 `MODEL_ZOO.md`
- 想知道 "这个 key 能不能进正式 Phase 3" -> 先看本文件
- 想知道 "当前默认到底会不会调度它" -> 再看 `../PIPELINE.md` 和 `conf/exec/rl_candidates.yaml`

## 1. 目的
- 为 Encoder / Mixer / RL Agent 提供统一的可审计对齐标签。
- 将“可跑”与“可进入 Phase3 排名”分离，避免低对齐实现混入正式流水线。

## 2. 对齐注册表
- 配置文件：`conf/model_alignment.yaml`
- 分组：`encoders` / `mixers` / `rl_agents`
- 每个条目字段：
  - `alignment_tier`: `high | mid | low | smoke | banned`
  - `impl_mode`: `official-faithful | project-adapted`
  - `impl_mode_version`: 实现版本号（字符串）

## 3. 分层定义
- `high`: 核心算法语义与官方实现高度一致，可用于正式 Phase3。
- `mid`: 项目化改造版本，核心思想一致，可用于正式 Phase3（需在报告写明语义ID）。
- `low`: 可运行但偏差较大，不建议进入正式排名。
- `smoke`: 仅用于回归/烟测，不得进入 Phase3。
- `banned`: 明确禁止进入 Phase3。

## 4. Phase3 硬规则（代码层面）
- `alignment_tier == banned`：Phase3 直接拒绝运行。
- `alignment_tier == smoke`：Phase3 直接拒绝运行，仅允许 validate/dry-run 脚本。
- 当前关键约束：
  - `diffusion_bc_proxy` = `banned`
  - `idql_mid` = `smoke`
  - `idql` = `high`

## 5. 报告元数据要求
Phase2/Phase3/Phase4 关键报告条目统一写入：
- `algo_key` / `encoder_key` / `mixer_key`
- `alignment_tier` / `impl_mode` / `impl_mode_version`
- `data_mode`（默认 `rollout_dataset`）
- `eval_protocol_id`（默认 `v1`）
- `seed` / `git_sha` / `config_hash`
- `algo_semantics_id`（用于算法语义审计）

## 6. 变更原则
- 任何影响历史可比性的实现变更，必须 bump `impl_mode_version`。
- 新增算法 key 必须先登记到 `conf/model_alignment.yaml`，再接入训练流水线。
- 对齐准入与当前 roster 是两个独立概念：
  - `conf/model_alignment.yaml` 定义“能否进入正式比较”的语义边界
  - `conf/exec/rl_candidates.yaml` 定义“当前 Phase 3 默认实际会调度哪些 key”
  - 因此一个 key 可以保持已实现且对齐可接受，但仍然不在当前默认 roster 中

## 7. 最小验证脚本
- 脚本：`scripts/experiments/validate_alignment_patchtst_diffusion.py`
- 用途：
  - 打印 alignment 注册表快照
  - 运行 4 组最小 dry-run 校验（SAC/TCN、SAC/PatchTST、Diffusion-QL/PatchTST、IDQL/PatchTST）
  - 验证 `idql_mid` 与 `diffusion_bc_proxy` 在 Phase3 的硬拒绝
- 运行命令：
  - `python scripts/experiments/validate_alignment_patchtst_diffusion.py --output-dir runs/alignment_validate`
