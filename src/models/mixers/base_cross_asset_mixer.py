from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


class BaseCrossAssetMixer(nn.Module, ABC):
    """Base class for cross-asset mixers with strict mask propagation."""

    def forward(self, h_in: Tensor, mask: Tensor) -> Tensor:
        if h_in.ndim != 3:
            raise ValueError("h_in must have shape [B, N, D]")

        mask_bool = self._validate_mask(mask=mask, batch=h_in.shape[0], assets=h_in.shape[1])
        h_mixed = self._forward_impl(h_in, mask_bool)

        if h_mixed.ndim != 3:
            raise ValueError("Cross-asset mixer output must have shape [B, N, D_mixed]")
        if h_mixed.shape[0] != h_in.shape[0] or h_mixed.shape[1] != h_in.shape[1]:
            raise ValueError("Cross-asset mixer must preserve [B, N] dimensions.")

        return self._mask_invalid_tokens_validated(h_mixed, mask_bool, fill_value=0.0)

    def mask_invalid_tokens(
        self,
        h: Tensor,
        mask: Tensor,
        *,
        fill_value: float = 0.0,
    ) -> Tensor:
        if h.ndim != 3:
            raise ValueError("h must have shape [B, N, D]")

        mask_bool = self._validate_mask(mask=mask, batch=h.shape[0], assets=h.shape[1])
        return self._mask_invalid_tokens_validated(h, mask_bool, fill_value=fill_value)

    @staticmethod
    def _mask_invalid_tokens_validated(
        h: Tensor,
        mask_bool: Tensor,
        *,
        fill_value: float,
    ) -> Tensor:
        mask_expanded = mask_bool.unsqueeze(-1)
        if fill_value == 0.0:
            return h * mask_expanded.to(dtype=h.dtype)
        return h.masked_fill(~mask_expanded, float(fill_value))

    @staticmethod
    def _validate_mask(mask: Tensor, batch: int, assets: int) -> Tensor:
        if mask.ndim != 2 or mask.shape[0] != batch or mask.shape[1] != assets:
            raise ValueError("mask shape must match [B, N]")
        if mask.dtype == torch.bool:
            return mask
        return mask.to(dtype=torch.bool)

    @abstractmethod
    def _forward_impl(self, h_in: Tensor, mask: Tensor) -> Tensor:
        raise NotImplementedError
