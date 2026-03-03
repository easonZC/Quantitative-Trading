from __future__ import annotations

import torch
from torch import Tensor, nn

from .base_cross_asset_mixer import BaseCrossAssetMixer


class DeepSetsMixer(BaseCrossAssetMixer):
    """DeepSets mixer with masked mean pooling."""

    def __init__(
        self,
        d_model: int,
        *,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
        pool: str = "mean",
    ) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError("d_model must be >= 1")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if pool not in {"mean", "sum"}:
            raise ValueError("pool must be one of {'mean', 'sum'}")

        width = int(hidden_dim or d_model)
        self.pool = pool
        self.phi = nn.Sequential(
            nn.Linear(d_model, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, d_model),
        )
        self.rho = nn.Sequential(
            nn.Linear(d_model, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, d_model),
        )
        self.proj = nn.Linear(d_model * 2, d_model)

    def _forward_impl(self, h_in: Tensor, mask: Tensor) -> Tensor:
        mask_expanded = mask.unsqueeze(-1).to(dtype=h_in.dtype)

        z = self.phi(h_in) * mask_expanded
        pooled = z.sum(dim=1)
        if self.pool == "mean":
            denom = mask_expanded.sum(dim=1).clamp(min=1.0)
            pooled = pooled / denom
        global_ctx = self.rho(pooled).unsqueeze(1).expand(-1, h_in.shape[1], -1)

        out = self.proj(nn.functional.gelu(torch.cat([h_in, global_ctx], dim=-1)))
        return out * mask_expanded
