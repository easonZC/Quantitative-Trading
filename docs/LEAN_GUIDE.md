# LEAN（QuantConnect）集成指南 v2：MOC vs Pseudo‑MOC（碎股限价）双模式口径（适配方案A + SP100）

> 目的：把 LEAN 在本项目中的职责写清楚，并解决“我们主线用盘内限价单（pseudo‑MOC）但 LEAN 文档常用 MOC”的口径冲突。  
> 适配：**方案A（Policy 输出 logits；Env/Execution Mapping 做 entmax→hard TopK→band 等）**，Universe=**SP100（OEX constituents）**，AUM≈$4k。

## How To Use This Guide

Use this guide when the question is:

- what LEAN is responsible for in this repo
- how local LEAN root/config resolution works
- how execution semantics are defined in LEAN-facing evaluation
- how pseudo-MOC / MOC / fractional execution are supposed to be interpreted
- how to rebuild or launch LEAN locally

Do not use this guide as the primary source for:

- friction-grid design and calibration score logic
- day-to-day promoted-model / audit / retention workflows
- the general active phase order

For those, prefer:

- `PHASE4_CALIBRATION_PLAYBOOK.md`
- `OPERATOR_RUNBOOK.md`
- `../PIPELINE.md`
- `../ARTIFACTS.md`

Quick routing rule:

- "How does LEAN execute and where is it configured?" -> this file
- "How do we choose the Phase 4 friction candidate?" -> `PHASE4_CALIBRATION_PLAYBOOK.md`
- "How do I inspect current Phase 4 artifacts and promotion-chain integrity?" -> `OPERATOR_RUNBOOK.md`

---

## 0. LEAN 的定位
- **LEAN 回测**：权威验收与口径复核（撮合/公司行为/数据规范优先）
- **硬门禁**：Test 区间的最终结论必须以 LEAN 为准；本地仅做对照与归因。

### 0.1 当前 repo 的 LEAN 根路径约定

- 当前 repo 的 canonical LEAN 根目录是项目根下的 `Lean/`。
- 当前 active config surface 通过 `conf/exec/lean_local.yaml` 声明：
  - `lean.root_dir: Lean`
- Phase 4 runtime 代码会把相对 `lean.root_dir` 解析为相对于 repo root 的路径，
  然后再检查：
  - `Lean/Launcher/config.json`
  - `Lean/Launcher/bin/Release/QuantConnect.Lean.Launcher.dll`
- 自动化 Phase 4 运行不会直接修改 `Lean/Launcher/config.json` 作为最终运行配置；
  它会在每个 track/run 目录下生成 `lean_launcher_config.json`，然后通过
  `--config <generated_config>` 启动 LEAN launcher。
- 旧的 duplicate mirror 已经移除；当前只应把 repo-root `Lean/`
  视为 canonical LEAN 根目录。

实操规则：

- 如果你就在本 repo 内工作，默认按 repo-root `Lean/` 理解即可。
- 如果某台机器上另有独立的 `~/Lean` 工作树，也不要把它当默认真值；
  应显式修改 `lean.root_dir` 指向你真正要用的 LEAN 根目录。

---

## 1. 为什么需要“执行双模式”？
你的实盘限制是：**小资金 + 需要碎股（fractional）+ 想靠近收盘调仓**。  
因此我们主线采用：

- **Pseudo‑MOC（Marketable Limit + Retry）**：贴近实盘可下单能力，**完美支持碎股 (Fractional Shares)**。由于大部分券商（如 IBKR, Moomoo）对碎股只支持 Market 或可执行的 Limit 单，不支持传统的 MOC（Market-On-Close）指令，因此这是我们实盘和回测的 **绝对主线**。

> 结论：完全放弃原生 MOC，**全局统一为 Pseudo‑MOC (Marketable Limit/Market)**。这保证了回测撮合机制与实盘 API 限制100%同构。

---

## 2. exec_mode（强制配置项）
在 config/manifest 中必须显式声明：

- `exec_mode = "MOC_CLOSE" | "PSEUDO_MOC_LIMIT_FRACTIONAL"`

并要求：
- **Eval/Backtest**：至少跑一次 `MOC_CLOSE`（基准），一次 `PSEUDO_MOC...`（实盘口径）
- **Live**：默认 `PSEUDO_MOC...`，除非券商明确支持碎股 MOC 且可验证一致性

---

## 3. 执行模式的严格定义（写死口径）

### 3.1 PSEUDO_MOC_LIMIT_FRACTIONAL（实盘与回测统一主线）
- 下单类型：靠近收盘的 **marketable limit**（可成交限价）+ **retry_policy**
- 原因：券商对碎股（Fractional Shares）的支持通常极为苛刻，几乎都不支持真正的 MOC 指令。
- 目标：在 **15:55:00 - 15:59:00** 黄金窗口内完成成交。
- 逻辑：直接检索 `data/intraday/raw/exec_sequence_v2.parquet` 中的逐分钟价格进行撮合。

推荐定义（也是唯一的标准定义）：
- 提交时间：`t_submit = 15:55:00`
- 撮合窗口：15:55 - 15:59 (共 5 分钟)
- retry_policy（示例）：
  1) 15:55: 尝试执行（Marketable Limit, 小 buffer）
  2) 15:56 - 15:58: 若未成交，持续重试或小幅放宽价格
  3) 15:59: **最后撮合窗口**。建议增大价格容忍度以力保成交，但若仍无法成交，则接受该标的本次执行失败（进入“现金拖累”状态）。
- **资金流优先级 (Priority Sequencing)**：在 `rebalance` 重平衡逻辑中，必须优先执行 **权重大幅下降（Reduce/Liquidate）** 的指令以归还现金流。随后再启动 **权重上升（Increase/Open）** 的买单动作。这能确保在 $4k 微型账户下，通过“腾挪”腾出的现金能立刻被之后的买单利用，最大化购买力。
- 订单有效期：DAY（符合碎股交易常见限制）

用途：
- Live 的唯一合法执行口径。
- LEAN 中唯一的验收口径。

---

## 4. 方案A 的核心：Policy 输出 logits；Execution Mapping 在 LEAN/Env-side

### 4.1 关键原则
- Policy 输出 `a_t ∈ [-1,1]^(N+1)`，语义为 logits（偏好分）
- LEAN 中的 Algorithm 负责把 logits 映射成 `w_target_t` 并转成订单
- 映射链路必须与本地 env 一致（同一个模块/同一个函数）

### 4.2 建议的映射顺序（唯一合法）
1) tradeable_mask（membership ∧ data_ok，mask 为 0 的资产强制权重 0）
2) entmax（得到 w_soft）
3) hard TopK（得到 w_hard，<=K_live）
4) min_weight（剔除过小权重后 renorm）
5) rebalance_band（|目标-当前|<band → 不交易）
6) min_trade_notional（美元变动过小 → 不下单）
7) 可选：w_max / sector_cap / turnover_cap（若启用，需固定顺序并在日志中记录触发）

---

## 5. Universe：SP100 在 LEAN 的实现（两档）

### 5.1 MVP（静态名单）
- 在代码中加载一份固定的 100 只列表（最少工程摩擦）
- 用 Manual Universe 或直接 AddEquity 循环注册

### 5.2 严谨（PIT membership）
- 读取 `sp100_membership.csv`（effective_date, ticker, action）
- 每日更新当日 constituents 列表
- 在 `OnSecuritiesChanged` 中维护 rolling window / 数据缓存

> 要求：PIT membership 的生效规则（开盘生效 or 收盘生效）必须写死，且与本地一致。

---

## 6. 数据口径：DataNormalizationMode（Stage A/B）

- Stage A（研究/先跑通）：可用 Adjusted（更平滑）
- Stage B（实盘一致）：**LEAN 回测强制统一 Raw**；训练仍可用 Adjusted（但推理与执行必须避免未来信息）

### 6.1 挂载自定义 Factor Files (Corporate Actions)
由于我们发现 Alpaca API 甚至内置的历史数据可能有拆股遗漏（如 AAPL 2014），我们构建了自定义的语义分离 Corporate Actions 数据。
1. **数据位置**：`data/lean/Data/equity/usa/factor_files/`
2. **用法要求**：Agent 在配置本地 LEAN 回测时，必须将该目录完整挂载或复制到 LEAN 的 Data 目录的对应层级。
3. **设置**：
   - 必须显式设置：`self.UniverseSettings.DataNormalizationMode = DataNormalizationMode.Raw`
   - 当模式为 Raw 且有 `factor_files` 存在时，LEAN 会自动读取 CSV 以处理拆股分红逻辑。如果缺少对应文件，账本会直接雪崩。

---

## 7. LEAN Algorithm Skeleton（Python 伪代码：双 exec_mode）

```python
class RlSp100Algorithm(QCAlgorithm):

    def initialize(self):
        self.set_cash(4000)

        # config
        self.exec_mode = "PSEUDO_MOC_LIMIT_FRACTIONAL"
        self.K_live = 15                 # ARCHITECTURE.md推荐: 12~15
        self.min_weight = 0.01           # ARCHITECTURE.md推荐: 0.01 (1%)
        self.band_weight = 0.01          # ARCHITECTURE.md推荐: 1%
        self.band_notional = 50          # ARCHITECTURE.md推荐: $50
        self.min_trade_notional = 25     # ARCHITECTURE.md推荐: $25~$50
        self.logit_scale = 8

        # universe & normalization
        # 注意：在 LEAN 完美复刻 `PSEUDO_MOC` 的分钟级撤单/重试逻辑，必须加载：
        # 1. 基础日线数据 (Resolution.Daily)
        # 2. 黄金 5 分钟序列 (data/intraday/raw/exec_sequence_v2.parquet)
        self.universe_settings.resolution = Resolution.Daily # 宏观逻辑用日线
        self.universe_settings.data_normalization_mode = DataNormalizationMode.Raw # 强绑定 Factor Files

        self.set_universe_selection(Sp100UniverseModel(...))  # static or PIT

        # near close (e.g., 3-5 min before close)
        self.schedule.on(self.date_rules.every_day(),
                         self.time_rules.before_market_close("OEF", 4),
                         self.rebalance)

    def rebalance(self):
        obs = build_observation(...)
        a_t = policy_infer(obs)  # logits action in [-1,1]^(N+1)

        # map logits -> w_target_t (must match local env)
        w_target_t = logits_to_weights_and_apply_constraints(
            a_t, tradeable_mask=..., K=self.K_live,
            min_weight=self.min_weight, band_weight=self.band_weight,
            band_notional=self.band_notional, min_trade_notional=self.min_trade_notional,
            logit_scale=self.logit_scale
        )

        place_marketable_limit_orders_with_retry(w_target_t, retry_policy=...)

    def on_end_of_day(self, symbol="OEF"):
        # mandatory: calculate and log w_hard_t (the true physical weight after friction)
        # to ensure the simulator respects the weight state flow: w_target_t -> physics -> w_hard_t
        w_hard_t = self.calculate_current_physical_weights()
        self.record_weight_drift(w_target_t, w_hard_t)

    def on_order_event(self, orderEvent):
        # implement mandatory T+1 GFV settlement tracing here if required by env
        pass

```

---

## 8. 日志与验收（必须）
- 每日记录：
  - exec_mode
  - K_live/min_weight/band_weight/band_notional/min_trade_notional
  - 实际下单数量（应 ≤K_live）
  - 未成交/部分成交数量与 retry 次数
  - 当日成本分解（slippage, SEC, TAF 严格对齐 moomoo）
  - **`w_hard_t`** (盘后结算产生的真实物理权重，必须用于记录滑移偏差和指导次期决策)
- 验收时：
  - 报告 `MOC_CLOSE` vs `PSEUDO_MOC...` 的绩效差异
  - 用差异衡量“执行摩擦成本”对策略的影响

---

## 9. 给 AI Agent 的一句实现指令（防误解）
- **Live 默认 pseudo‑MOC（碎股 marketable limit + retry）**；LEAN 必须保留 `MOC_CLOSE` 作为基准对照。
- Policy 只输出 logits；所有执行约束（entmax/topK/band/min_trade_notional）在 LEAN/Env-side 统一实现并与本地保持一致。

---

## 10. 终端与实操指南 (Linux/AutoDL)

> 本节提取自 Codex 退出留存备忘录，专为在远端服务器（如 AutoDL）上通过命令行或 Agent 操作 LEAN 引擎提供纯物理实操指南。

### 10.1 必做：加载环境变量
在执行任何 `dotnet` 指令前，必须确保终端加载了用户级 .NET 10 路径：
```bash
export DOTNET_ROOT=$HOME/.dotnet
export PATH=$HOME/.dotnet:$PATH
```

### 10.2 核心文件物理地图
| 组件 | 物理路径 | 说明 |
| --- | --- | --- |
| Launcher 模板配置 | `<project_root>/Lean/Launcher/config.json` | 当前 repo 默认检查的 LEAN launcher 模板/参考配置。 |
| 回测入口 | `<project_root>/Lean/Launcher/bin/Release/QuantConnect.Lean.Launcher.dll` | 当前 repo 默认检查的 LEAN launcher DLL。 |
| Python 算法集 | `<project_root>/Lean/Algorithm.Python/` | 当前 repo 内 LEAN Python 算法目录。 |
| 配置来源 | `conf/exec/lean_local.yaml` | 当前 repo 用来声明 `lean.root_dir`、`lean.data_dir`、`lean.python_venv` 的配置入口。 |
| 自动化运行配置 | `runs/.../lean_launcher_config.json` | 当前 Phase 4 REAL 运行时为每个 track 动态生成，并通过 `--config` 传给 launcher。 |

说明：

- `<project_root>` 在当前仓库里通常就是 `/root/autodl-tmp/Quantitative-Trading`。
- 若你显式把 `lean.root_dir` 改到别处，例如 `~/Lean`，那以上物理路径应随之整体平移。

### 10.3 场景化操作步骤
**场景 1. 修改回测参数（如日期、资金）**
编辑 `<project_root>/Lean/Launcher/config.json`：
- **起始/结束时间**：修改 `"start-date"` 和 `"end-date"`。
- **初始资金**：修改 `"cash-amount"`。

说明：

- 这是手工运行 LEAN 时的参考模板路径。
- 当前 repo 的自动化 Phase 4 流程不会直接修改这份文件，而是生成 track-local
  `lean_launcher_config.json`。

**场景 2. 挂载指定算法**
在 `config.json` 中找到并修改：
- `"algorithm-language"`: `"Python"`
- `"algorithm-path-python"`: `"../../../Algorithm.Python/你的文件名.py"`

**场景 3. 修改引擎底层代码后重新编译**
如果你修改了 C# 源代码（例如自定义了 Universe 或核心机制修改），需要重新打包编译引擎：
```bash
cd /root/autodl-tmp/Quantitative-Trading/Lean
source /etc/network_turbo  # (如果需要的话，开启加速)
dotnet build QuantConnect.Lean.sln -c Release
```

**场景 4. 终端一键启动回测**
如果只修改了 Python 算法代码，不需要重新 `dotnet build`，直接通过 DLL 拉起：
```bash
cd /root/autodl-tmp/Quantitative-Trading/Lean/Launcher/bin/Release
export DOTNET_ROOT=$HOME/.dotnet
export PATH=$HOME/.dotnet:$PATH
dotnet QuantConnect.Lean.Launcher.dll
```

当前 repo 的自动化 Phase 4 路径则等价于：

```bash
dotnet /root/autodl-tmp/Quantitative-Trading/Lean/Launcher/bin/Release/QuantConnect.Lean.Launcher.dll \
  --config /path/to/generated/lean_launcher_config.json
```

### 10.4 避坑指南
- **Python 依赖与虚拟环境**：若运行 Python 算法，**千万注意**必须确保 `config.json` 中的 `"python-bin"` 指向你的目标 Python 解释器（例如 `/root/miniconda3/bin/python`），否则 LEAN 找不到 numpy 等依赖报错抛惨死。
- **当前 repo 的默认 Python 虚拟环境**：`conf/exec/lean_local.yaml` 当前声明的是 `/root/autodl-tmp/Quantitative-Trading/.phase3-py311`。若你换环境，要同步更新配置，不要只改 shell。
- **清理编译缓存**：若进行过分支切换或者大版本 `.NET` 升级，编译报版本幻觉错误，执行 `find . -type d -name "obj" -exec rm -rf {} +` 清理残影。
- **不要沿用旧的 duplicate-mirror 路径习惯**：当前代码和运行时检查都以
  repo-root `Lean/` 为默认真值；旧 duplicate mirror 已经移除。
