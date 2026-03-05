# Phase2 进一步提速：额外可改项 + VecEnv/IPC 概念解释

> 这份文件把你在聊天里点名的 2)~7) 条建议整理成可执行的改动清单，并补充解释：**DummyVecEnv / SubprocVecEnv / IPC** 分别在干嘛、为什么会变慢。

---

## 2) 去掉每步 `.astype(np.float32)` 拷贝（高优先级）

### 问题现象

在你的 `StockEnv._build_observation()`（`src/envs/stock_env.py:510-518`）中，每一步都对 `x_adj / tradeable_mask / macro / w_prev / delta_exec` 做 `.astype(np.float32)`。

- `.astype(np.float32)` **默认会创建新数组（copy）**  
- `step()` 很多、`n_envs` 很多 → 这会成为“隐性内存分配热点”  
- 典型表现：CPU 高、GPU 低、速度非常慢

### 修复策略

**原则：所有 observation 相关数组在准备数据阶段就固定为 float32。**  
`_build_observation()` 只返回 **view/slice**（不分配），必要时用 `astype(..., copy=False)`。

### 建议改法（示例）

#### (1) 初始化时：把可变状态数组固定 float32

```python
# src/envs/stock_env.py  (StockEnv.__init__)
self._w_prev = np.zeros(self.num_assets + 1, dtype=np.float32)
self._w_prev[-1] = 1.0
self._delta_exec = np.zeros(self.num_assets + 1, dtype=np.float32)
```

#### (2) 准备数据结束时：把核心面板固定 float32

```python
# src/envs/stock_env.py  (_prepare_data 的末尾/附近)
tradeable = tradeable_df.to_numpy(dtype=np.float32)  # 0/1 float32
prices = price_df.ffill().fillna(0.0).to_numpy(dtype=np.float32)
# macro/features 同理：尽量保证是 float32
```

#### (3) 观测构造只返回 slice/view（不拷贝）

```python
def _build_observation(self, index: int) -> dict[str, np.ndarray]:
    return {
        "x_adj": self._slice_lookback(index),        # 确保输出 float32
        "tradeable_mask": self._tradeable[index],    # float32
        "macro": self._macro[index],                 # float32
        "w_prev": self._w_prev,                      # float32
        "delta_exec": self._delta_exec,              # float32
    }
```

---

## 3) 预分配 logits buffer，减少每步临时数组分配（中高优先级）

### 问题现象

你的 `_action_to_target_weights()` 每步有：

- `np.concatenate(...)` 新建 logits（你指出的第 541 行附近）
- 一堆 `astype/clip/where` 可能触发隐性分配

在 timesteps 很大、trial 很多的情况下，“分配次数”会成为实打实的瓶颈。

### 修复策略

- 在 `__init__` 预分配：`self._logits_buf = np.empty(...)`
- 每步填充这个 buffer
- 避免 `np.concatenate`

### 建议改法（示例）

```python
# src/envs/stock_env.py (StockEnv.__init__)
self._logits_buf = np.empty(self.num_assets + 1, dtype=np.float32)

def _action_to_target_weights(self, action: np.ndarray, tradeable_mask: np.ndarray) -> np.ndarray:
    a = np.clip(action, -1.0, 1.0).astype(np.float32, copy=False)

    self._logits_buf[:-1] = a[:-1] * np.float32(self.logit_scale)
    self._logits_buf[:-1] = np.where(tradeable_mask, self._logits_buf[:-1], -1e9)
    self._logits_buf[-1]  = a[-1] * np.float32(self.cash_scale)

    w_soft = self._sparse_simplex(self._logits_buf)
    ...
```

---

## 4) masks.py 的纯 Python loop 优化（中优先级：对 subproc 启动尤其关键）

### (4.1) `_build_min_history_mask`：双层 for → rolling 一行替代

当前版本（`src/envs/masks.py:169-182`）双层 loop：

- 大数据下很慢
- 但本质是“连续 lookback 天有效” → rolling sum 完全等价

替换为：

```python
def _build_min_history_mask(data_valid_mask: pd.DataFrame, lookback: int) -> pd.DataFrame:
    return (data_valid_mask.rolling(lookback, min_periods=lookback).sum() >= lookback).astype(bool)
```

### (4.2) `_build_data_valid_mask`：逐 ticker 读 CSV 扫描可能冗余

`src/envs/masks.py:128-166` 逐 ticker `pd.read_csv`，并循环列检查。

但你在 `StockEnv._prepare_data()`（`src/envs/stock_env.py:338-340`）已经做了：

```python
valid_price_mask = price_df.notna() & np.isfinite(price_df) & (price_df > 0.0)
tradeable_df = tradeable_df & valid_price_mask
```

这意味着很多场景下，`_build_data_valid_mask` 的 CSV 扫描是重复工作。  
**至少 Phase2 训练**建议加开关跳过，避免 subproc 的每个 worker 都读一遍所有 CSV。

---

## 5) Subproc 多进程的“线程超卖”（常见：CPU 100% 但吞吐更差）

### 问题现象

如果 `n_envs=16 + subproc`：

- 你有 16 个进程同时运行
- 每个进程内部 numpy/pandas/torch 可能默认开多线程（OMP/MKL/OpenBLAS）
- 结果变成：**16×(多线程) 互相抢 CPU**  
  表面上 CPU 100%，实际有效吞吐反而下降

### 修复策略

在创建 SubprocVecEnv 之前，把线程数钳死到 1（或者很小）：

- `OMP_NUM_THREADS=1`
- `MKL_NUM_THREADS=1`
- `OPENBLAS_NUM_THREADS=1`
- `NUMEXPR_NUM_THREADS=1`
- `torch.set_num_threads(1)`（如果 torch 在进程内会用 CPU）

放置位置建议：`src/train_impl.py:_run_single_matrix_trial()`  
因为它最接近“开始创建 env”的地方。

示例：

```python
# src/train_impl.py (_run_single_matrix_trial 开头)
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

try:
    import torch
    torch.set_num_threads(1)
except Exception:
    pass
```

---


---

## 6) 想要多 env 但不想 IPC：做“单进程真向量化 Env”（大改动但上限最高）

### 你的现状

- `DummyVecEnv`：把多个 env 放在同一进程的 list，逐个 `env.step()`（没有 IPC，但也不并行/不向量化）
- `SubprocVecEnv`：多个进程并行 step（有 IPC，obs/info 大会很慢）

### 真正吞吐最高的路线（大工程）

把环境内部状态改成批量张量：

- `cash` 变成 `(n_envs,)`
- `shares` 变成 `(n_envs, n_assets)`
- `nav` 变成 `(n_envs,)`
- 所有撮合、费用、价值计算都一次 numpy 向量化算完

这样你可以做到：

- 单进程
- 无 IPC
- 一次算完 `n_envs` 的 step

代价：需要把 env 内的逻辑整体“批处理化”。