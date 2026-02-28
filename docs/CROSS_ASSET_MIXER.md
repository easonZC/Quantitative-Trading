# Cross-Asset Mixer 实现指南

本文档提供了两种核心 Cross-Asset Mixer 的 PyTorch 实现伪代码，并详细说明了如何正确使用 `mask` 进行屏蔽，以确保模型的健壮性和逻辑正确性。

## 核心输入假设

所有 Mixer 模块都基于以下统一的输入张量形状：

- `h: torch.Tensor[B, N, D]`: 代表每个资产的特征 embedding，已经过 per-asset temporal backbone 处理。
- `mask_t: torch.Tensor[B, N_max]`: 代表资产的有效性掩码。`1` 表示有效/可参与交互的资产，`0` 表示无效资产（不在指数中、停牌、数据缺失、历史窗口不足 `L`，或纯粹的预留空槽位）。

**强制对齐 (ARCHITECTURE.md 6.2 节)**：最终传入 Mixer 的 `mask_t` 必须是三层掩码的严格与运算(&)结果：`mask_t = availability_mask & data_valid_mask & min_history_mask`。

## 1. Full Self-Attention (N x N 交互)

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

## 2. DeepSets / Global Token (O(N) 复杂度)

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
**注**：`masked mean` 比 `masked sum` 更稳定，因为它不受 `active set` 大小变化的影响。如果希望成分股数量的变化能影响模型（如作为一种风险信号），可以考虑使用 `sum`，但建议配合 `LayerNorm` 等进行尺度归一化。

### 2.2 Global-Token Cross-Attention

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

## 3. 最终 Action 层的硬屏蔽 (双保险)

无论 `Mixer` 内部的 `mask_t` 应用得多完美，**绝对强制**在最终生成权重的 Env 端 (Environment Execution Mapping) 环节，对股票腿执行硬屏蔽。

```python
# logits 必须整齐包含 cash，即形状为 [B, N_max+1]
cash_logit = logits[:, 0:1]         # 现金通道 (第0维)
logits_assets = logits[:, 1:]       # 股票通道

tradeable_mask = mask_t  # 来自基础的三层联立掩码
logits_assets = logits_assets.masked_fill(~tradeable_mask.bool(), -1e9)

# 后续执行统一挂接：entmax15 / sparsemax -> (仅对股票腿) hard TopK -> min_notional 控制
```

## 4. 架构组合建议

对于我们当前的 `N_max = 192` S&P 100 宇宙，由于 $N$ 并不大，可以直接进行全量的 `CrossAssetSelfAttn`。但如果未来扩展到更大宇宙或为了提速，建议的替代组合是：
- **主干**：使用 `DeepSets` 或 `Global-token` 作为主要的 `Mixer`，保证极高的计算效率和防崩溃稳定性。
- **可选增强**：如果需要更强的 `pairwise` 关系建模，可以考虑在 `active set` 的一个子集上（例如市值 Top-50 或特定行业的资产）选配 `Top-M Attention` 模块，而不是对所有槽位硬跑全距 Attention。

## 5. 截面层超参调优指引 (Hyperparameter Tuning Guidelines)

**【极度重要】**：在 Phase 3 的模型上限压榨阶段，Agent **绝不能只调 Temporal Backbone 的超参！** 截面交互层（Mixer）的参数对最终收益和防过拟合的贡献往往同样甚至更加巨大。

请 Agent 务必前往 `[MODEL_ZOO.md](MODEL_ZOO.md)`查阅 `🔥 自动迭代指南` 中关于 **2) Cross-asset mixer** 的专属调参雷达图。主要关注以下靶点：
- **DeepSets**: `phi_hidden`, `rho_hidden`, 聚合算子选择 (`mean` 或 `sum`)
- **Asset Attention**: `mixer_layers` (层数切忌过深), `mixer_heads`, 防过拟合 `dropout`
