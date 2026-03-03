from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import torch
from torch import Tensor, nn


class BasePolicyHead(nn.Module, ABC):
    """Base class for policy heads that must emit `N+1` logits (stocks + cash)."""

    def __init__(self, cash_position: Literal["first", "last"] = "last") -> None:
        super().__init__()
        if cash_position not in {"first", "last"}:
            raise ValueError("cash_position must be 'first' or 'last'.")
        self.cash_position = cash_position

    def forward(self, h_final: Tensor, w_prev: Tensor) -> Tensor:
        if h_final.ndim != 3:
            raise ValueError("h_final must have shape [B, N, D_all]")
        if w_prev.ndim != 2:
            raise ValueError("w_prev must have shape [B, N+1]")

        batch_size, n_assets, _ = h_final.shape
        if w_prev.shape[0] != batch_size or w_prev.shape[1] != n_assets + 1:
            raise ValueError("w_prev must have shape [B, N+1] aligned with h_final.")

        logits = self._forward_impl(h_final, w_prev)
        if logits.ndim != 2:
            raise ValueError("Policy head output must have shape [B, N+1]")
        if logits.shape[0] != batch_size or logits.shape[1] != n_assets + 1:
            raise ValueError("Policy head output must have shape [B, N+1].")
        return logits

    def concat_cash_token(self, stock_logits: Tensor, cash_logits: Tensor) -> Tensor:
        if stock_logits.ndim != 2:
            raise ValueError("stock_logits must have shape [B, N]")
        if cash_logits.ndim == 1:
            cash_logits = cash_logits.unsqueeze(-1)
        if cash_logits.ndim != 2 or cash_logits.shape[0] != stock_logits.shape[0] or cash_logits.shape[1] != 1:
            raise ValueError("cash_logits must have shape [B, 1]")

        if self.cash_position == "first":
            return torch.cat([cash_logits, stock_logits], dim=1)
        return torch.cat([stock_logits, cash_logits], dim=1)

    @abstractmethod
    def _forward_impl(self, h_final: Tensor, w_prev: Tensor) -> Tensor:
        raise NotImplementedError
