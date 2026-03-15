# Cross-Asset Mixer 补充实现指南

本文档是 `ARCHITECTURE.md` 的当前补充实现说明，主要承担三件事：

- 明确当前主线 `Cross-Asset Mixer` 的落地边界和 `mask` 契约
- 记录当前已实现 mixer 家族与其参考实现思路
- 保留若干推荐目标态设计，供后续建模扩展时使用

如果问题是“现在 repo 里真正落地了什么”，优先看本文件开头的“当前主线实现快照”；
如果问题是“未来可往哪种 Mixer / late-fusion 方向扩展”，再看后续参考方案。

## 如何使用这份文档

这份文档负责回答：

- 当前 mixer 家族到底实现了哪些
- `mask` 在 mixer 层的契约是什么
- 当前主线 feature flow 到底有没有把 `macro` 放进 mixer
- 后续如果扩展 mixer / late-fusion，推荐往哪些方向做

这份文档不负责：

- 完整模型 registry
- formal Phase 3 admission rule
- 当前 active pipeline 顺序

与其他文档的分工：

- `MODEL_ZOO.md`
  - registry、实现状态、调参靶点
- `ALIGNMENT.md`
  - mixer key 的 formal admission boundary
- `../PIPELINE.md`
  - active phase 和运行顺序
- `OPERATOR_RUNBOOK.md`
  - 日常 inspection / promoted model / audit 工作流

如果任务只是：

- 看当前 best model 是什么
- 看某个 promoted checkpoint 的结构 sidecar
- 跑 preflight / retention audit

通常不需要先从本文件开始。

## 0. 当前主线实现快照（2026-03-15）

当前 repo 中维护中的 mixer 实现只有：

- `src/models/mixers/identity_mixer.py`
- `src/models/mixers/attention_mixer.py`
- `src/models/mixers/deepsets_mixer.py`

当前共同约束：

- 统一基类是 `src/models/mixers/base_cross_asset_mixer.py`
- 输入/输出必须保持 `[B, N, D] -> [B, N, D_or_Dmixed]`
- `mask` 必须匹配 `[B, N]`
- 输出在基类层统一再次执行 invalid token 归零，避免无效槽位泄漏

当前主线含 mixer 的常见特征流转是：

- `x_adj -> Temporal Encoder -> Cross-Asset Mixer(masked) -> concat([h_stock, h_mixed]) -> masked mean pool -> concat([pooled, macro, w_prev, delta_exec])`

当前主线不包含的内容：

- `macro` 不在 `Mixer` 内参与联合建模
- `macro` 没有默认走独立 `MLP(x_macro)` 编码支路
- `GlobalTokenMixer` 目前只是参考方案，不是已维护实现
- `Gated Residual Late-Fusion` 目前是推荐目标态，不是默认主线

因此，下面出现的 `GlobalTokenMixer`、`MLP(x_macro)`、`Gate(orig, macro)` 等内容，都应读作“参考实现 / 推荐扩展”，而不是“当前仓库默认行为”。

## 核心输入假设

所有 Mixer 模块都基于以下统一的输入张量形状：

- `h: torch.Tensor[B, N, D]`: 代表每个资产的特征 embedding，已经过 per-asset temporal backbone 处理。
- `mask_t: torch.Tensor[B, N_max]`: 代表资产的有效性掩码。`1` 表示有效/可参与交互的资产，`0` 表示无效资产（不在指数中、停牌、数据缺失、历史窗口不足 `L`，或纯粹的预留空槽位）。

**强制对齐 (ARCHITECTURE.md 6.2 节)**：最终传入 Mixer 的 `mask_t` 必须是三层掩码的严格与运算(&)结果：`mask_t = availability_mask & data_valid_mask & min_history_mask`。

## 1. Full Self-Attention（参考实现）

适用于资产间需要进行密集两两交互的场景。

### 1.1 手写 Attention (逻辑最清晰)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAssetSelfAttn(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dk = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, mask):
        """
        h:    [B, N, D]
        mask: [B, N]  1=valid token, 0=invalid token
        """
        B, N, D = h.shape
        qkv = self.qkv(h)                         # [B, N, 3D]
        q, k, v = qkv.chunk(3, dim=-1)            # each [B, N, D]

        # reshape to multihead: [B, H, N, dk]
        q = q.view(B, N, self.h, self.dk).transpose(1, 2)
        k = k.view(B, N, self.h, self.dk).transpose(1, 2)
        v = v.view(B, N, self.h, self.dk).transpose(1, 2)

        # scores: [B, H, N(query), N(key)]
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.dk ** 0.5)

        # key mask: invalid keys should not be attended to
        key_invalid = ~mask.bool()                # [B, N]
        scores = scores.masked_fill(key_invalid[:, None, None, :], float("-inf"))

        attn = torch.softmax(scores, dim=-1)      # [B, H, N, N]
        attn = self.drop(attn)

        out = torch.matmul(attn, v)               # [B, H, N, dk]
        out = out.transpose(1, 2).contiguous().view(B, N, D)  # [B, N, D]
        out = self.out(out)

        # IMPORTANT: ensure invalid query tokens do not leak via residuals
        out = out * mask[:, :, None].to(out.dtype)

        return out
```

### 1.2 使用 `nn.MultiheadAttention` (代码更短，但需注意 `key_padding_mask` 格式)

PyTorch 内置的 `MHA` 模块要求 `key_padding_mask` 中 `True` 代表需要被屏蔽的位置。

```python
class CrossAssetMHA(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.GELU(),
            nn.Linear(4*d_model, d_model),
        )

    def forward(self, h, mask):
        """
        h: [B,N,D], mask: [B,N] 1=valid
        """
        key_padding_mask = ~mask.bool()  # True=pad/invalid
        out, _ = self.mha(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        out = out * mask[:, :, None].to(out.dtype)
        out = out + self.ffn(out)        # 若加 residual，记得 residual 前后都处理 invalid
        out = out * mask[:, :, None].to(out.dtype)
        return out
```

**强约束**：无论用哪种实现，至少要做到：
1.  **屏蔽 Key/Value**：无效的 `key/value` (即 `mask=0` 的资产) 不应被任何 `query`注意到 (通过在 `scores` 上应用 mask 实现)。
2.  **屏蔽 Query**：无效的 `query` (即 `mask=0` 的资产) 的最终输出必须为 0 (通过将 `out` 乘以 mask 实现)，以避免其通过残差连接 (residual connection) 意外“激活”。

## 2. DeepSets / Global Token（参考实现）

这种方法复杂度更低，在 `N_max` 较大时（本项目设定常数 `N_max = 192`，包含 S&P 100 的备用槽位）更稳定、计算效率更高。

### 2.1 DeepSets (Masked Mean Pooling)

核心思想是通过一个共享的变换 `phi` 处理每个资产，然后通过一个带掩码的池化操作（如 `masked mean`）聚合成一个全局向量，最后将这个全局信息广播回每个资产。

```python
class DeepSetsMixer(nn.Module):
    def __init__(self, d_model, d_global=None):
        super().__init__()
        d_global = d_global or d_model
        self.phi = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.rho = nn.Sequential(
            nn.Linear(d_model, d_global),
            nn.GELU(),
            nn.Linear(d_global, d_global),
        )
        self.proj = nn.Linear(d_model + d_global, d_model)

    def forward(self, h, mask):
        """
        h: [B,N,D], mask: [B,N]
        """
        B, N, D = h.shape
        m = mask[:, :, None].to(h.dtype)               # [B,N,1]

        z = self.phi(h)                                # [B,N,D]
        z = z * m                                      # mask invalid before pooling

        denom = m.sum(dim=1).clamp(min=1.0)            # [B,1]
        pooled = z.sum(dim=1) / denom                  # [B,D]  (masked mean; sum也可以)

        g = self.rho(pooled)                           # [B,Dg]
        g = g[:, None, :].expand(B, N, g.shape[-1])    # [B,N,Dg]

        out = self.proj(torch.cat([h, g], dim=-1))     # [B,N,D]
        out = out * m                                  # keep invalid tokens zero
        return out
```
**注**：`masked mean` 比 `masked sum` 更稳定，因为它不受 `active set` 大小变化的影响。如果希望成分股数量的变化能影响模型（如作为一种风险信号），可以考虑使用 `sum`，但需要配合 `LayerNorm` 等进行尺度归一化。

### 2.2 Global-Token Cross-Attention（参考方案，当前未落地为维护中的 mixer）

这是一种更强的 O(N) 交互方式。引入一个可学习的全局 `token`，分两步进行信息交互：
1.  **Read**: 全局 `token` 作为 `Query`，从所有有效的资产 `token` 中读取信息。
2.  **Write**: 每个资产 `token` 作为 `Query`，从已经聚合了全局信息的 `token` 中读取信息。

```python
class GlobalTokenMixer(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.g0 = nn.Parameter(torch.zeros(1, 1, d_model))  # learnable init token
        self.read = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.write = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.GELU(),
            nn.Linear(4*d_model, d_model),
        )

    def forward(self, h, mask):
        """
        h: [B,N,D], mask: [B,N]
        """
        B, N, D = h.shape
        key_padding_mask = ~mask.bool()

        g = self.g0.expand(B, 1, D)                      # [B,1,D]

        # (1) global reads from assets: g <- Attn(g, h, h)
        g, _ = self.read(g, h, h, key_padding_mask=key_padding_mask, need_weights=False)

        # (2) assets write from global: h' <- Attn(h, g, g)  (no key mask needed for g)
        out, _ = self.write(h, g, g, need_weights=False)

        out = out + self.ffn(out)
        out = out * mask[:, :, None].to(out.dtype)       # zero invalid
        return out, g
```

## 3. 宏观与门控残差晚期融合（推荐目标态，不是当前默认主线）
在之前的版本中，宏观数据被建议通过 Mid-Fusion（即在输入截面 Mixer 之前）拼接给每只股票。但这在工程实践中存在一个极大的风险：**宏观状态（如 VIX）在同一天对所有股票是完全一样的。将其喂入专注于“横向相对比较”的 Cross-Asset Mixer 中不仅无法提供截面差异信息，反而极易导致所有资产在注意力机制下被打分过度趋同，从而彻底稀释掉个股间微弱的 Alpha 动量差。** 

因此，必须让 Mixer 的职责回归单纯的“横向比较”，而不被共同冲击污染。我们采用 **Gated Residual Late-Fusion (门控残差晚期融合)** 策略，并结合三路 LayerNorm 来保证尺度的绝对统一。

**实现状态注记（当前主线代码）**：本节以下内容描述的是**推荐架构 / 目标态**。截至当前主线实现（含 Phase 4 winner 的 diffusion baseline），`macro` 的实际路径是：先在 Env 侧做 `Rolling TS` 标准化，然后以 `obs["macro"]` 全局向量形式输入网络；`x_adj` 先经过 `Temporal Encoder -> Cross-Asset Mixer -> pooling`，之后才与 `macro, w_prev, delta_exec` 直接 `concat`。也就是说，当前实现里：
- `macro` **没有**单独经过 `MLP(x_macro)` 编码；
- `macro` **没有**在 `Mixer` 内参与联合建模；
- 当前落地的是**简化版 late concat**，不是本节描述的 `h_macro + gate` 式 gated late-fusion。

### 3.1 状态四分块与信息流转
在传递给网络之前，物理状态 (State) 在架构设想中可被清晰地划分为 4 块：
- `x_adj: [B, N, L, F]`：各个股 L 窗口特征（已被 Rolling Z-Score 标准化）。
- `macro: [B, D_macro]`：全局宏观特征（如 VIX、利差）。
- `tradeable_mask: [B, N]`：由成分股/停牌/历史不足综合决定的掩码。
- `w_prev: [B, N+1]`：**必须来自 `w_hard`（账本真实物理残存）**，属于不可被抹杀的状态。它将在最后的 Policy Head 决斗口送入。

**当前实现补充**：现代码 observation 里实际还有 `delta_exec: [B, N+1]`，并且主线 diffusion / SAC 特征提取器的融合方式是 `concat([pooled_stock_features, macro, w_prev, delta_exec])`。因此这里的“四分块”应理解为门控融合方案的说明，不是当前代码逐字实现。

### 3.2 门控三位一体融合 (The Holy Trinity of Features)
1. **Temporal Encoder (提取纯净自身动量)**：
   `h_stock_orig = Encoder(x_adj)` -> `[B, N, D_stock]`。这是个股最原汁原味的动量摘要，不可在中间环节被覆写。
2. **Cross-Asset Mixer (提纯横向同侪比较)**：
   只用股票侧特征做交互：
   `h_mixed = Mixer(LN_stock(h_stock_orig), mask=tradeable_mask)` -> `[B, N, D_mixed]`。
3. **Context-Aware Gated Residual (宏观感知门控残差)**：
   设计一个极简的 MLP 门控 $g \in (0, 1)$。由 **(自身原生状态 + 宏观状态)** 联合判断：在当前宏观机制（Regime）下，个股是该坚持自我，还是该听从截面大盘群体的动量指引？
   - 为什么不让 g 看 Mixer? 因为 Mixer 已经包含平滑噪音了，由清白的上帝视角（Macro）和原生状态（Stock_orig）决定信任度更稳健。
   - `c_b = macro` 广播为 `[B, N, D_macro]`。
   - `u = concat([h_stock_orig, c_b], dim=-1)`
   - `g = sigmoid(MLP(u))` -> `[B, N, 1]` （隐藏层 32 足矣防干涉过拟合）。
   - 将 Mixer 输出做小维投影并作为残差挂在原动量上：`b_prime = h_stock_orig + g * Linear_b(h_mixed)`。
4. **Late-Fusion 终极拼接**：
   三路防狂暴独立截断：
   `h_final = concat([LN(h_stock_orig), LN(b_prime), LN(c_b)], dim=-1)`。

### 3.3 代码示例
```python
# 假设 h_stock_orig: [B, N, D_stock]  (已从 TCN/Mamba 出来)
# 假设 macro_feat: [B, M] 并已由小 MLP 投影为 h_macro [B, D_macro]

# 0. 预定义独立通道的 LayerNorm (控制数值尺度防狂暴)
self.ln_stock = nn.LayerNorm(D_stock)
self.ln_mixed = nn.LayerNorm(D_stock) # 假定 b_prime 已被等距投影至 D_stock
self.ln_macro = nn.LayerNorm(D_macro)

# 1. 门控网络配置 (Context-Aware Gate)
self.gate_mlp = nn.Sequential(
    nn.Linear(D_stock + D_macro, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
    nn.Sigmoid()
)
# 若维度不同则需追加一个投影层对齐
self.mix_proj = nn.Linear(D_mixed, D_stock) if D_mixed != D_stock else nn.Identity()

# === 前向传播 ===

# 2. 宏观对齐与广播
h_macro_exp = h_macro.unsqueeze(1).expand(-1, N, -1)  # -> [B, N, D_macro]

# 3. 截面交互 (职能纯化：仅做横向同侪比较)
h_in = self.ln_stock(h_stock_orig)
h_mixed = self.cross_asset_mixer(h_in, mask_t)  # -> [B, N, D_mixed]
b_proj = self.mix_proj(h_mixed)                 # -> [B, N, D_stock]

# 4. Context-Aware 门控残差计算
# 取决于"自身原生状态"与"宏观上帝视角"，决定是否信任群体比较结果
u = torch.cat([h_stock_orig, h_macro_exp], dim=-1) # -> [B, N, D_stock + D_macro]
g = self.gate_mlp(u)                               # -> [B, N, 1]

b_prime = h_stock_orig + g * b_proj                # -> [B, N, D_stock]

# 5. Late-Fusion 三路全息拼接
h_final = torch.cat([
    self.ln_stock(h_stock_orig),       # A: 原始纯净动量特征 (Identity)
    self.ln_mixed(b_prime),            # B': 门控过滤后的同侪信息增量
    self.ln_macro(h_macro_exp)         # C: 全局宏观机制状态
], dim=-1)  # -> [B, N, D_stock + D_stock + D_macro]

# 6. Policy Head 决斗口 (拼入 Ledger 物理摩擦遗留)
# action_logits = self.policy_head( torch.cat([h_final, w_prev_expanded], dim=-1) )
```

**代码状态说明**：上面这段伪代码是推荐实现，不是当前主线代码的真实 forward。当前真实实现更接近：
`h_stock = TemporalEncoder(x_adj) -> h_mixed = Mixer(h_stock, mask) -> pooled -> concat([pooled, macro, w_prev, delta_exec])`。
如果后续要实现 `h_macro = MLP(x_macro)`、`gate_mlp`、`b_prime` 这些模块，应把它视为**新增结构升级**，不要误认为项目里已经存在。

## 4. 最终 Action 层的硬屏蔽 (双保险)

无论 `Mixer` 内部的 `mask_t` 应用得多完美，**绝对强制**在最终生成权重的 Env 端 (Environment Execution Mapping) 环节，对股票腿执行硬屏蔽。

```python
# logits 必须整齐包含 cash，即形状为 [B, N_max+1]
cash_logit = logits[:, 0:1]         # 现金通道 (第0维)
logits_assets = logits[:, 1:]       # 股票通道

tradeable_mask = mask_t  # 来自基础的三层联立掩码
logits_assets = logits_assets.masked_fill(~tradeable_mask.bool(), -1e9)

# 后续执行统一挂接：entmax15 / sparsemax -> (仅对股票腿) hard TopK -> min_notional 控制
```

## 5. 架构组合建议

对于我们当前的 `N_max = 192` S&P 100 宇宙，由于 $N$ 并不大，可以直接进行全量的 `CrossAssetSelfAttn`。但如果未来扩展到更大宇宙或为了提速，建议的替代组合是：
- **主干**：使用 `DeepSets` 或 `Global-token` 作为主要的 `Mixer`，保证极高的计算效率和防崩溃稳定性。
- **可选增强**：如果需要更强的 `pairwise` 关系建模，可以考虑在 `active set` 的一个子集上（例如市值 Top-50 或特定行业的资产）选配 `Top-M Attention` 模块，而不是对所有槽位硬跑全距 Attention。

## 6. 截面层超参调优指引 (Hyperparameter Tuning Guidelines)

**【极度重要】**：在 Phase 3 的模型上限压榨阶段，Agent **绝不能只调 Temporal Backbone 的超参！** 截面交互层（Mixer）的参数对最终收益和防过拟合的贡献往往同样甚至更加巨大。

请 Agent 务必前往 `[MODEL_ZOO.md](MODEL_ZOO.md)`查阅 `🔥 自动迭代指南` 中关于 **2) Cross-asset mixer** 的专属调参雷达图。主要关注以下靶点：
- **DeepSets**: `phi_hidden`, `rho_hidden`, 聚合算子选择 (`mean` 或 `sum`)
- **Asset Attention**: `mixer_layers` (层数切忌过深), `mixer_heads`, 防过拟合 `dropout`
