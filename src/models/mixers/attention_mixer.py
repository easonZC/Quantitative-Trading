from __future__ import annotations

from torch import Tensor, nn

from .base_cross_asset_mixer import BaseCrossAssetMixer


class CrossAssetAttentionMixer(BaseCrossAssetMixer):
    """Masked cross-asset self-attention mixer."""

    def __init__(
        self,
        d_model: int,
        *,
        n_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError("d_model must be >= 1")
        if n_heads < 1 or d_model % n_heads != 0:
            raise ValueError("n_heads must divide d_model")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

    def _forward_impl(self, h_in: Tensor, mask: Tensor) -> Tensor:
        key_padding_mask = ~mask
        all_invalid = key_padding_mask.all(dim=1)
        if all_invalid.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_invalid, 0] = False
        h_norm = self.norm1(h_in)
        attn_out, _ = self.attn(
            h_norm,
            h_norm,
            h_norm,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        h = h_in + attn_out
        h = h + self.ffn(self.norm2(h))
        return h
