from __future__ import annotations

import torch
from torch import Tensor, nn

from .base_temporal_encoder import BaseTemporalEncoder


class PatchTSTTemporalEncoder(BaseTemporalEncoder):
    """Per-asset PatchTST-style encoder with patching + transformer blocks."""

    def __init__(
        self,
        input_features: int,
        *,
        d_model: int = 64,
        patch_len: int = 4,
        stride: int = 4,
        n_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        max_patches: int = 128,
    ) -> None:
        super().__init__()
        if input_features < 1:
            raise ValueError("input_features must be >= 1")
        if d_model < 1:
            raise ValueError("d_model must be >= 1")
        if patch_len < 1:
            raise ValueError("patch_len must be >= 1")
        if stride < 1:
            raise ValueError("stride must be >= 1")
        if n_heads < 1 or d_model % n_heads != 0:
            raise ValueError("n_heads must divide d_model")
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if max_patches < 1:
            raise ValueError("max_patches must be >= 1")

        self._output_dim = int(d_model)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.max_patches = int(max_patches)

        self.patch_proj = nn.Linear(self.patch_len * input_features, self._output_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_patches, self._output_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self._output_dim,
            nhead=int(n_heads),
            dim_feedforward=self._output_dim * 4,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=int(num_layers),
        )
        self.norm = nn.LayerNorm(self._output_dim)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def _forward_impl(self, x: Tensor) -> Tensor:
        batch_size, n_assets, seq_len, n_features = x.shape
        flat = x.reshape(batch_size * n_assets, seq_len, n_features)

        if seq_len < self.patch_len:
            pad_len = self.patch_len - seq_len
            flat = nn.functional.pad(flat, (0, 0, pad_len, 0))

        patches = flat.unfold(dimension=1, size=self.patch_len, step=self.stride)
        if patches.shape[1] < 1:
            patches = flat.unfold(dimension=1, size=self.patch_len, step=1)

        patch_tokens = patches.contiguous().reshape(
            flat.shape[0],
            patches.shape[1],
            self.patch_len * n_features,
        )
        if patch_tokens.shape[1] > self.max_patches:
            patch_tokens = patch_tokens[:, -self.max_patches :, :]

        h = self.patch_proj(patch_tokens)
        pos = self.pos_embed[:, : h.shape[1], :]
        h = self.encoder(h + pos)
        h = self.norm(h)
        summary = h.mean(dim=1)
        return summary.reshape(batch_size, n_assets, self._output_dim)
