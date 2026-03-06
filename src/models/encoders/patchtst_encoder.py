from __future__ import annotations

import torch
from torch import Tensor, nn

from .base_temporal_encoder import BaseTemporalEncoder


class _RevIN(nn.Module):
    def __init__(
        self,
        n_features: int,
        *,
        affine: bool,
        eps: float,
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.affine = bool(affine)
        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, 1, int(n_features), dtype=torch.float32))
            self.bias = nn.Parameter(torch.zeros(1, 1, int(n_features), dtype=torch.float32))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B*N, L, F]
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        if self.affine and self.weight is not None and self.bias is not None:
            x_hat = x_hat * self.weight + self.bias
        return x_hat


class PatchTSTTemporalEncoder(BaseTemporalEncoder):
    """PatchTST backbone adapted to RL state embeddings."""

    def __init__(
        self,
        input_features: int,
        *,
        d_model: int = 64,
        patch_len: int = 4,
        stride: int = 4,
        n_heads: int = 4,
        n_layers: int = 2,
        num_layers: int | None = None,
        d_ff_ratio: float = 4.0,
        attn_dropout: float | None = None,
        fc_dropout: float | None = None,
        dropout: float | None = None,
        norm_type: str = "layernorm",
        norm_first: bool = True,
        pooling_strategy: str = "cls",
        revin_enabled: bool = True,
        revin_affine: bool = True,
        revin_eps: float = 1e-5,
        max_patches: int = 128,
    ) -> None:
        super().__init__()
        if num_layers is not None:
            n_layers = int(num_layers)
        if attn_dropout is None:
            attn_dropout = 0.1 if dropout is None else float(dropout)
        if fc_dropout is None:
            fc_dropout = float(attn_dropout if dropout is None else dropout)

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
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if d_ff_ratio <= 0.0:
            raise ValueError("d_ff_ratio must be > 0")
        if not (0.0 <= float(attn_dropout) < 1.0):
            raise ValueError("attn_dropout must be in [0, 1)")
        if not (0.0 <= float(fc_dropout) < 1.0):
            raise ValueError("fc_dropout must be in [0, 1)")
        if revin_eps <= 0.0:
            raise ValueError("revin_eps must be > 0")
        if max_patches < 1:
            raise ValueError("max_patches must be >= 1")

        pooling = str(pooling_strategy).strip().lower()
        if pooling not in {"cls", "mean", "last"}:
            raise ValueError("pooling_strategy must be one of: cls, mean, last")

        norm_token = str(norm_type).strip().lower()
        if norm_token not in {"layernorm", "ln", "none", "identity"}:
            raise ValueError("norm_type must be one of: layernorm, none")

        self.input_features = int(input_features)
        self._output_dim = int(d_model)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.max_patches = int(max_patches)
        self.pooling_strategy = pooling
        self.revin_enabled = bool(revin_enabled)

        self.revin = _RevIN(
            self.input_features,
            affine=bool(revin_affine),
            eps=float(revin_eps),
        )
        self.patch_proj = nn.Linear(self.patch_len, self._output_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self._output_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_patches + 1, self._output_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self._output_dim,
            nhead=int(n_heads),
            dim_feedforward=max(int(round(self._output_dim * float(d_ff_ratio))), self._output_dim),
            dropout=float(attn_dropout),
            activation="gelu",
            batch_first=True,
            norm_first=bool(norm_first),
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=int(n_layers),
        )
        if norm_token in {"layernorm", "ln"}:
            self.norm = nn.LayerNorm(self._output_dim)
        else:
            self.norm = nn.Identity()
        self.head_dropout = nn.Dropout(float(fc_dropout))

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def _forward_impl(self, x: Tensor) -> Tensor:
        batch_size, n_assets, seq_len, _ = x.shape
        flat = x.reshape(batch_size * n_assets, seq_len, self.input_features)

        if self.revin_enabled:
            flat = self.revin(flat)

        if seq_len < self.patch_len:
            pad_len = self.patch_len - seq_len
            flat = nn.functional.pad(flat, (0, 0, pad_len, 0))

        channels_first = flat.transpose(1, 2)  # [B*N, F, L]
        patches = channels_first.unfold(dimension=2, size=self.patch_len, step=self.stride)
        if patches.shape[2] < 1:
            patches = channels_first.unfold(dimension=2, size=self.patch_len, step=1)

        n_patches = int(patches.shape[2])
        if n_patches > self.max_patches:
            patches = patches[:, :, -self.max_patches :, :]
            n_patches = self.max_patches

        patch_tokens = patches.contiguous().reshape(
            channels_first.shape[0] * self.input_features,
            n_patches,
            self.patch_len,
        )
        patch_tokens = self.patch_proj(patch_tokens)

        if self.pooling_strategy == "cls":
            cls = self.cls_token.expand(patch_tokens.shape[0], -1, -1)
            cls_pos = self.pos_embed[:, :1, :]
            patch_pos = self.pos_embed[:, 1 : n_patches + 1, :]
            tokens = torch.cat([cls + cls_pos, patch_tokens + patch_pos], dim=1)
        else:
            patch_pos = self.pos_embed[:, 1 : n_patches + 1, :]
            tokens = patch_tokens + patch_pos

        h = self.encoder(tokens)
        h = self.norm(h)
        if self.pooling_strategy == "cls":
            summary = h[:, 0, :]
        elif self.pooling_strategy == "last":
            summary = h[:, -1, :]
        else:
            summary = h.mean(dim=1)
        summary = self.head_dropout(summary)

        # Channel-independence backbone with shared encoder; aggregate channel embeddings.
        summary = summary.view(batch_size * n_assets, self.input_features, self._output_dim).mean(dim=1)
        return summary.view(batch_size, n_assets, self._output_dim)
