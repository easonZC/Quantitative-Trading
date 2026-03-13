有，确实有明显冗余；但主要是“结构冗余 / wrapper 冗余 / 相近 payload builder 并存”，不是“同一套 Phase 4 主流程被完整复制了两遍”。

**结论**
- `src/train_impl.py` 的主要问题不是只剩很多业务逻辑，而是现在积累了大量 Phase 4 compatibility wrapper。
- `pipeline/` 里已经拆出去不少 builder，但 `train_impl.py` 还保留了近千行 wrapper block，所以视觉上和维护上都还是很重。
- 文件级“完全重复”不多，功能级“高度相似”是有的。

**我查到的主要冗余点**

1. `src/train_impl.py` 有一大块 Phase 4 passthrough wrapper，规模已经接近一个独立模块
- 位置：`src/train_impl.py:17916`
- 到：`src/train_impl.py:18900`
- 规模：约 `985` 行
- 我扫到的 passthrough / facade 候选大约 `49` 个，其中 `_build_phase4_*` wrapper 就有 `36` 个
- 这些函数大多只是把参数原样转发到：
  - `src/pipeline/phase4_tracking_payloads.py`
  - `src/pipeline/phase4_friction_payloads.py`
  - `src/pipeline/phase4_four_track_payloads.py`
  - `src/pipeline/phase4_production_payloads.py`
  - `src/pipeline/lean_bridge.py`
  - `src/pipeline/phase4_reporting.py`

这块是目前最明显的“冗余来源”。  
不是逻辑重复执行，但确实是重复接口层。

2. `src/pipeline/phase4_payloads.py` 和 `src/pipeline/phase4_production_payloads.py` 有重叠 API 面
- `src/pipeline/phase4_payloads.py` 现在基本变成：
  - paper-trading builder
  - production builder 的 re-export
- 这意味着 production builder 现在有两条可见入口：
  - `src/pipeline/phase4_payloads.py`
  - `src/pipeline/phase4_production_payloads.py`

这不是运行时 bug，但对未来维护和 agent 搜索是冗余的。  
容易出现“到底哪个模块才是 canonical production payload home”的歧义。

3. `src/pipeline/phase4_four_track_payloads.py` 里 local / real 的 track payload builder 高度相似
- 文件：`src/pipeline/phase4_four_track_payloads.py`
- 典型重叠：
  - `build_phase4_four_track_track_payload`
  - `build_phase4_four_track_real_track_payload`
  - `build_phase4_four_track_tracks_payload`
  - `build_phase4_four_track_real_tracks_payload`

这些函数并不是完全相同，但字段重叠非常高。  
REAL 版只是多了一组 LEAN metrics。  
后面完全可以收敛成“base row builder + real extension”。

4. tracking runtime payload 有近似重复
- `src/pipeline/phase4_tracking_payloads.py:6`
  - `build_phase4_proxy_lean_runtime_payload`
- `src/pipeline/phase4_payloads.py:11`
  - `build_phase4_paper_lean_runtime_payload`

两者不是完全一样：
- paper 版多了 `exec_mode`
- proxy 版更轻

但语义上都在描述同一类 “LEAN runtime payload”。  
这是典型可以做“base runtime payload + paper extension”的点。

5. `train_impl.py` 里剩余的大块 inline payload，主要已经不在 Phase 4，而在 Phase 2/3
我扫到仍然明显的大 dict 装配块主要在：
- `src/train_impl.py:6722`
- `src/train_impl.py:12998`
- `src/train_impl.py:17537`

这些不是你刚刚担心的 Phase 4 重复，而是：
- Phase 2 matrix report
- Phase 3 auto-iteration / final-optuna 一类 report payload

也就是说：
- **Phase 4 的 payload 内联块大部分已经被你这几轮拆得差不多了**
- **现在拖住 `train_impl.py` 的，一个是 wrapper block，一个是 Phase 2/3 的大 report block**

6. `train_impl.py` 里还有少量“同名 wrapper + 真实现”双入口
例子：
- `parse_lean_chart_series`
  - wrapper 在 `src/train_impl.py:18236`
  - 实现在 `src/pipeline/lean_bridge.py`
- `build_period_return_comparison`
  - wrapper 在 `src/train_impl.py:18240`
  - 实现在 `src/pipeline/phase4_reporting.py`

这类不是 bug，但会继续扩大“主实现在哪里”的认知成本。

**我没有看到的坏情况**
- 没发现 Phase 4 主流程在多个文件里各自独立实现了一套
- 没发现 report schema 有两套互相冲突的定义
- 没发现历史文件里还有另一份正在被 active pipeline 调用的“影子 Phase 4 实现”

所以问题更偏向：
- 维护冗余
- facade 冗余
- builder 粒度重复
而不是：
- 功能行为冲突

**我认为最值得优先处理的 3 个冗余**
1. `src/train_impl.py:17916` 开始的 Phase 4 wrapper block
2. `src/pipeline/phase4_payloads.py` vs `src/pipeline/phase4_production_payloads.py` 的双入口
3. `src/pipeline/phase4_four_track_payloads.py` 里 local/real track row builder 的高重叠

**最自然的下一步**
如果你要继续低风险优化，我建议顺序是：

1. 先把 `train_impl.py` 的 Phase 4 wrapper block 搬到单独 facade 模块
- 例如 `src/pipeline/phase4_facade.py`
- `train_impl.py` 只 import facade
- 不改主流程，不改 schema

2. 再收敛 `phase4_payloads.py`
- 让它明确只做 paper
- production 统一只从 `phase4_production_payloads.py` 出口
- 旧 import 路径保留兼容一段时间

3. 再把 four-track local/real row builder 做 base builder 抽象
- 只去重字段装配
- 不碰排序、winner 选择、LEAN 判定

如果你要，我下一步可以直接给你做一个“只读冗余清单”，把这些点按：
- `必须处理`
- `值得处理`
- `先别动`
三档列出来。

---

**下一步清单**

1. `必须处理`：把 `src/train_impl.py:17916` 开始的 Phase 4 wrapper block 抽到单独 facade 模块
- 目标：减少 `train_impl.py` 中近千行 passthrough wrapper 噪音
- 方式：新增 `src/pipeline/phase4_facade.py`
- 约束：`train_impl.py` 仍保留 import 使用，不改主流程调用语义

2. `必须处理`：收敛 `src/pipeline/phase4_payloads.py` 与 `src/pipeline/phase4_production_payloads.py` 的双入口
- 目标：明确 production payload 的 canonical 模块
- 方式：`phase4_payloads.py` 明确只保留 paper；production 只从 `phase4_production_payloads.py` 导出
- 约束：兼容旧 import 一段时间，但减少歧义

3. `值得处理`：收敛 `src/pipeline/phase4_four_track_payloads.py` 里的 local/real row builder 重复
- 目标：减少字段装配重复
- 方式：抽 `base track row builder`，REAL 版只做增量拼接
- 约束：不动排序、winner 选择、LEAN 相关业务判定

4. `值得处理`：统一 LEAN runtime payload 的 base builder
- 目标：减少 `paper` 和 `proxy` 两套 runtime payload 的近似重复
- 方式：先抽 shared base runtime payload helper，再由 paper/proxy 各自扩展
- 约束：不改字段 schema

5. `后续再做`：继续处理 Phase 2/3 的大 report payload inline 块
- 目标：真正开始降低 `train_impl.py` 总体体积
- 位置：`src/train_impl.py:6722`, `src/train_impl.py:12998`, `src/train_impl.py:17537`
- 约束：先把 Phase 4 facade 冗余清掉，再动 Phase 2/3，风险更低

6. `先别动`：训练/执行/Optuna/LEAN launcher 主流程
- 目标：避免把低风险结构整理升级成高风险功能重构
- 原因：这部分不是当前冗余的主要来源，且行为敏感
