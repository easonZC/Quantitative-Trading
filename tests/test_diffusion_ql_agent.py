from __future__ import annotations

import torch
from torch import nn

from src.rl_agents.diffusion_ql import _MaskedObsEncoder


class _HugeTemporal(nn.Module):
    output_dim = 4

    def forward(self, x_adj: torch.Tensor) -> torch.Tensor:
        batch_size, n_assets, _, _ = x_adj.shape
        return torch.full((batch_size, n_assets, self.output_dim), 1.0e6, dtype=x_adj.dtype, device=x_adj.device)


class _HugeMixer(nn.Module):
    def forward(self, h_stock: torch.Tensor, tradeable_mask: torch.Tensor) -> torch.Tensor:
        mask = tradeable_mask.unsqueeze(-1).to(dtype=h_stock.dtype)
        return h_stock * mask * 100.0


def test_masked_obs_encoder_clips_and_normalizes_extreme_features() -> None:
    encoder = _MaskedObsEncoder(
        temporal=_HugeTemporal(),
        mixer=_HugeMixer(),
        d_model=4,
        macro_dim=2,
        w_prev_dim=3,
    )
    observations = {
        "x_adj": torch.full((2, 3, 5, 5), 1.0e9),
        "tradeable_mask": torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]]),
        "macro": torch.tensor([[1.0e6, -1.0e6], [2.0e6, -2.0e6]], dtype=torch.float32),
        "w_prev": torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.4, 0.5]], dtype=torch.float32),
        "delta_exec": torch.tensor([[0.01, -0.01, 0.0], [0.02, -0.01, -0.01]], dtype=torch.float32),
    }

    encoded = encoder(observations)

    assert encoded.shape == (2, encoder.output_dim)
    assert torch.isfinite(encoded).all()
    assert float(encoded.abs().max().item()) < 10.0
