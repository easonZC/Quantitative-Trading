# DRL 选股项目 Phase 2 性能审计（CPU 满载 / GPU 空闲）

> 基于你提供的仓库压缩包：`Quantitative-Trading-perf-gpu-arch-audit-20260304.zip`  
> 目标：解释“CPU 100%、GPU ~50%、显存 ~500MB”的原因，并给出 **可落地的代码级修复**（含文件与行号）。

---

## 1. 现象与“最可能的结构性原因”

你观察到：

- **CPU：100%**（满载）
- **GPU：~50%**
- **VRAM：~500MB**（非常低）

在你的代码结构中，这个现象最符合下面的组合：

1) **环境（Env.step）是纯 CPU 且开销大**：每步有 Python 循环、频繁的数组拷贝/拼接、以及 env 内部 torch→numpy 的往返。  
2) **SubprocVecEnv 造成跨进程 IPC 开销巨大**：你的 observation 和 info 都包含大数组，SubprocVecEnv 每步都要做 pickle/pipe 传输。  
3) **SAC 的训练配置非常“小”**（`batch_size=8`, `buffer_size=512`），就算 GPU 端开始训练，单次 backward 也很小，显存自然不高。

下面给出“证据 → 问题点 → 修复方案”。

---

## 2. 证据：关键配置与关键代码位置（文件 + 行号）

### 2.1 Phase2 关键配置：Subproc + 16 env + 超小 batch

文件：`conf/train/matrix_18_sac_real.yaml`

- `rl.n_envs: 16`（第 18 行）
- `rl.vec_env: subproc`（第 19 行）
- `rl.vec_env_start_method: fork`（第 20 行）
- `rl.buffer_size: 512`（第 27 行）
- `rl.batch_size: 8`（第 29 行）

> 这会导致：每个 fold 都会创建 16 个子进程 env；每步都要跨进程序列化/拷贝 obs/info；而 GPU 端每次更新 batch 极小。

---

### 2.2 每个 fold 都会重新创建 vec env（subproc 会反复 spawn/fork worker）

文件：`src/train_impl.py`

- `_train_sac_model()` 每次被调用都会创建 vec env：`_build_sb3_vec_env(...)`（第 2877–2886 行）
- fold 循环里每个 fold 都调用 `_train_sac_model(...)`（第 2911–2928 行）
- `SubprocVecEnv` 创建逻辑在 `_build_sb3_vec_env`（第 375–403 行）

> 这意味着：如果你用 `n_envs=16 + subproc`，一个 trial 的每个 fold 都会：  
> **启动 16 个 worker** → **每个 worker 都创建 StockEnv** → **每个 StockEnv 都会读取/标准化整套数据**。

---

### 2.3 Env.step 返回的 info 包含“大数组”，SubprocVecEnv 下每步都要传输

文件：`src/envs/stock_env.py`

- `step()` 中 info 字典包含：
  - `w_target`、`w_hard`、`tradeable_mask`、`fill_prices`、`shares`（第 290–303 行）

> SB3 的 SAC/VecEnv 在训练时 **不依赖这些数组 info**，但 SubprocVecEnv 会把 info 从 worker 传回主进程：  
> **这会造成典型的“CPU 爆炸 / GPU 等待”**。

---

### 2.4 单 env 也慢：Env.step 内部热点（Python 循环 + 频繁拷贝）

文件：`src/envs/stock_env.py`

1) **每步构造 lookback 窗口有额外分配**  
   - `_slice_lookback()` 每步 `np.zeros + np.concatenate + np.transpose`（第 521–530 行）

2) **撮合/调仓是 Python 循环**  
   - `_rebalance_to_target()` 里 sell loop（第 639–652 行）  
   - `_rebalance_to_target()` 里 buy loop（第 666–681 行）

3) **env 内部 sparse simplex 用 torch → numpy 往返**  
   - `_sparse_simplex()` 内 `torch.as_tensor(...)->entmax15(...)->cpu().numpy()`（第 818–824 行）

---

### 2.5 Env 初始化阶段的 I/O 与 pandas rolling 很重（subproc 更灾难）

文件：`src/envs/stock_env.py`

- Env 初始化时 `_prepare_data_cached()` 会触发 `_prepare_data()`（第 126–128 行）
- `_prepare_data()`：
  - `build_pit_masks(...)`（第 310–316 行） → 里面会逐 ticker 扫 CSV（见下）
  - `_load_eod_panel()` 每个 ticker 读 CSV 并填充 MultiIndex panel（第 379–413 行）
  - `RollingTSNormalizer.normalize_ohlcv(...)` 是 pandas rolling（第 326 行）

文件：`src/envs/masks.py`

- `_build_data_valid_mask()`：逐 ticker `pd.read_csv`（第 136–166 行）
- `_build_min_history_mask()`：双层 Python loop（第 176–181 行）

> 单进程情况下，你有 `_PREPARED_DATA_CACHE`（`stock_env.py` 第 52–55 行），同一进程内重复创建 Env 会命中 cache。  
> 但 SubprocVecEnv 的 worker 是独立进程，cache **不共享**，因此每个 worker 都会做一遍 I/O + rolling。

---

## 3. 修复优先级（从“立刻见效”到“结构优化”）

### 优先级 A（最推荐先做）：**训练时瘦身 info，避免 subproc 每步传大数组**

#### A1. 修改 `StockEnv` 增加 `rich_info` 开关（训练默认 False）

文件：`src/envs/stock_env.py`（建议改动点：`__init__` + `step()`）

```python
# 1) 在 StockEnv.__init__ 的参数里加：
#     rich_info: bool = False,
# 并在 __init__ 内保存：
#     self.rich_info = bool(rich_info)

# 2) 在 step() 里，把 info 拆成 “训练必需的标量” + “可选的大数组”
info = {
    "date": date_t,
    "execution_mode": self.execution_mode,
    "nav": float(nav_after_trade),
    "turnover_ratio": float(turnover_dollar / max(nav_before_trade, 1e-12)),
    "fees_dollar": float(fees_dollar),
}

if self.rich_info:
    info.update({
        "nav_before_trade": float(nav_before_trade),
        "turnover_dollar": float(turnover_dollar),
        "w_target": w_target.astype(np.float32),
        "w_hard": w_hard.astype(np.float32),
        "tradeable_mask": mask_t.astype(np.bool_),
        "fill_prices": prices_t.astype(np.float32),
        "shares": self._shares.astype(np.float32),
    })
```

#### A2. 在训练构建 env_kwargs 时传 `rich_info=False`

文件：`src/train_impl.py`

你在 `_train_sac_model()` 里构造 `train_env_kwargs` 时（第 2923–2928 行附近），加入：

```python
fold_train_env_kwargs["rich_info"] = False
```

> 这样 SubprocVecEnv 每步只传少量标量 info，CPU 会立刻降压。

---

### 优先级 B：**把 `_rebalance_to_target()` 向量化（解决单 env 也慢的核心）**

文件：`src/envs/stock_env.py`（原函数第 609–683 行）

下面给出一个“保持你现有费用模型与缩放逻辑”的向量化版本：  
（建议：新增 `_estimate_trade_fee_vec`，并替换 `_rebalance_to_target`）

```python
def _estimate_trade_fee_vec(self, notional: np.ndarray, shares: np.ndarray, side: str) -> np.ndarray:
    s = self._fee_schedule
    commission = notional * (s.commission_bps / 10_000.0)
    slippage   = notional * (s.slippage_bps / 10_000.0)

    if side != "sell":
        return (commission + slippage).astype(np.float64)

    if s.sec_fee_rate > 0:
        sec = np.maximum(s.sec_fee_min, notional * s.sec_fee_rate)
    else:
        sec = np.zeros_like(notional)
    taf = np.clip(shares * s.taf_per_share, s.taf_min, s.taf_max)
    return (commission + slippage + sec + taf).astype(np.float64)


def _rebalance_to_target(self, w_target: np.ndarray, prices: np.ndarray, nav_reference: float) -> tuple[float, float, float]:
    safe_prices = np.where(prices > 0.0, prices, 0.0).astype(np.float64, copy=False)

    current_values = self._shares * safe_prices
    target_values  = w_target[:-1].astype(np.float64, copy=False) * float(nav_reference)
    delta_values   = target_values - current_values

    sell_values = np.clip(-delta_values, 0.0, None)
    buy_values  = np.clip(delta_values, 0.0, None)

    sell_shares = np.divide(sell_values, safe_prices, out=np.zeros_like(sell_values), where=safe_prices > 0.0)
    buy_shares  = np.divide(buy_values,  safe_prices, out=np.zeros_like(buy_values),  where=safe_prices > 0.0)

    # SELL (vectorized)
    shares_to_sell = np.minimum(sell_shares, self._shares)
    sell_notional  = shares_to_sell * safe_prices
    sell_mask      = sell_notional >= self.min_trade_notional
    shares_to_sell = shares_to_sell * sell_mask
    sell_notional  = sell_notional  * sell_mask
    sell_fees      = self._estimate_trade_fee_vec(sell_notional, shares_to_sell, side="sell")

    self._shares -= shares_to_sell
    self._cash   += float(sell_notional.sum() - sell_fees.sum())

    # BUY (vectorized + scale)
    buy_notional_raw = buy_shares * safe_prices
    buy_mask0        = buy_notional_raw >= self.min_trade_notional
    buy_notional_raw = buy_notional_raw * buy_mask0
    buy_fees_raw     = self._estimate_trade_fee_vec(buy_notional_raw, buy_shares * buy_mask0, side="buy")

    total_required = float(buy_notional_raw.sum() + buy_fees_raw.sum())
    buy_scale = 1.0
    if total_required > self._cash > 0.0:
        buy_scale = float(self._cash / total_required)

    shares_to_buy = buy_shares * buy_scale
    buy_notional  = shares_to_buy * safe_prices
    buy_mask      = buy_notional >= self.min_trade_notional
    shares_to_buy = shares_to_buy * buy_mask
    buy_notional  = buy_notional  * buy_mask
    buy_fees      = self._estimate_trade_fee_vec(buy_notional, shares_to_buy, side="buy")

    total_cost = float(buy_notional.sum() + buy_fees.sum())
    if total_cost > self._cash and self._cash > 0:
        shrink = float(self._cash / total_cost)
        shares_to_buy *= shrink
        buy_notional  *= shrink
        buy_fees      *= shrink
        total_cost = float(buy_notional.sum() + buy_fees.sum())

    self._shares += shares_to_buy
    self._cash   -= total_cost

    nav_after = self._calculate_nav(safe_prices)
    turnover  = float(sell_notional.sum() + buy_notional.sum())
    fees      = float(sell_fees.sum() + buy_fees.sum())
    return nav_after, turnover, fees
```

> 这个改动通常会让 `step()` 的耗时显著下降（尤其是资产数上百、动作随机的初期）。

---

### 优先级 C：**减少 lookback 窗口构造的重复分配**

文件：`src/envs/stock_env.py`

目前 `_slice_lookback()`（第 521–530 行）每步可能分配 pad + concatenate + transpose。

建议在初始化完成后做一次性预处理：把 `_feature_cube` 从 `[T,N,F]` 转成 `[N,T,F]` 并做一次 padding，之后每步只切片。

```python
# 在 __init__（或 _prepare_data_cached 之后）做一次：
fc = self._feature_cube.astype(np.float32, copy=False)       # [T, N, F]
fc = np.transpose(fc, (1, 0, 2))                             # [N, T, F]
pad = np.zeros((fc.shape[0], self.lookback - 1, fc.shape[2]), dtype=np.float32)
self._feature_cube_ntf_padded = np.concatenate([pad, fc], axis=1)  # [N, T+lookback-1, F]

# 替换 _slice_lookback：
def _slice_lookback(self, index: int) -> np.ndarray:
    j = index + (self.lookback - 1)
    return self._feature_cube_ntf_padded[:, j - self.lookback + 1 : j + 1, :]
```

并且 `_build_observation`（第 510–518 行）可以避免每步 `.astype(...)` 拷贝：  
把 `_macro / _w_prev / _delta_exec / _tradeable` 都在创建时就存为 float32，然后这里直接返回引用即可。

---

### 优先级 D：Phase2 不建议用 SubprocVecEnv（先把单 env 跑快）

你的 Phase2 是“18 组矩阵粗筛”，最关键是 **吞吐与稳定性**，不是极致样本多样性。  
在你当前 Env 结构下，SubprocVecEnv 的 IPC / 重复加载 / 重复 rolling 往往得不偿失。

建议 Phase2 临时改配置（`conf/train/matrix_18_sac_real.yaml`）：

- `n_envs: 1`
- `vec_env: dummy`

> 你代码里 `_build_sb3_vec_env`（`src/train_impl.py:384–386`）会在 `n_envs<=1` 时自动用 `DummyVecEnv`，没有 subprocess 负担。

---

## 4. 结构优化方向（中长期）

### 4.1 删除重复的 CSV 扫描：`masks._build_data_valid_mask` 可能冗余

你在 `StockEnv._prepare_data()` 里（`stock_env.py:337–340`）已经用 `price_df` 派生了 `valid_price_mask` 并 AND 到 tradeable 上：  
```python
valid_price_mask = price_df.notna() & np.isfinite(price_df) & (price_df > 0.0)
tradeable_df = tradeable_df & valid_price_mask
```

而 `masks._build_data_valid_mask()`（`src/envs/masks.py:136–166`）又额外逐 ticker 读 CSV 扫一遍有效性。  
在性能敏感场景（尤其 subproc），建议把这一步改成可选跳过（Phase2/3 训练默认跳过）。

### 4.2 数据形态：把 `data/base/ohlcv/adj/*.csv` 预聚合为单个 parquet/npy

`_load_eod_panel`（`stock_env.py:384–413`）每个 ticker 读 CSV 并写 MultiIndex panel，非常慢。  
把数据预处理成：
- 单个 parquet（MultiIndex [date,ticker]）或
- 三维 numpy（T×N×F）  

Env 初始化就能从 “读 100 个 CSV + 复杂 reindex” 变成 “读 1 个文件 + reshape”。

---

## 5. 你可以如何验证“到底慢在哪里”（1 分钟就能定位）

### 5.1 在单 env 下 profile `step()` 平均耗时

最简做法：写一个小脚本反复 step 1000 次，统计均值/分位数。  
如果向量化 rebalance 后，耗时显著下降，说明瓶颈就是 Env step 的 Python loop。

### 5.2 在 subproc 下对比：info 瘦身前/后

把 `rich_info=False` 打开后，CPU 利用率应该明显下降（尤其主进程），GPU 利用率应更平稳。

---

## 6. 总结（直指你当前痛点）

你 Phase2 训练“按周算”的根因不是 GPU 不够强，而是：

- `StockEnv.step()` CPU 热点明显（Python loop + 分配 + torch/numpy 往返）。  
- `SubprocVecEnv` 在你的 obs/info 设计下造成巨大 IPC 与重复加载成本。  
- SAC 配置 `batch_size=8` 本来就让 GPU 端很难吃饱。

**建议执行顺序**：

1) 训练时瘦身 info（`stock_env.py:290–303`）  
2) 向量化 `_rebalance_to_target`（`stock_env.py:609–683`）  
3) 优化 `_slice_lookback` 与 observation 的 dtype 拷贝（`stock_env.py:510–530`）  
4) Phase2 暂时不用 subproc（或显著降低 n_envs），先跑出可接受吞吐  
5) 中长期把 CSV -> 单文件 parquet/npy，并改 masks 的重复扫描

---

（完）
