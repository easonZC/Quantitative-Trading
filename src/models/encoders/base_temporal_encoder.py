from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor, nn


class BaseTemporalEncoder(nn.Module, ABC):
    """Base class for per-asset temporal encoders with shape contracts."""

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError("x must have shape [B, N, L, F]")

        h_stock = self._forward_impl(x)

        if h_stock.ndim != 3:
            raise ValueError("Temporal encoder output must have shape [B, N, D]")
        if h_stock.shape[0] != x.shape[0] or h_stock.shape[1] != x.shape[1]:
            raise ValueError(
                "Temporal encoder output must preserve batch and asset dimensions.",
            )
        return h_stock

    @abstractmethod
    def _forward_impl(self, x: Tensor) -> Tensor:
        raise NotImplementedError
