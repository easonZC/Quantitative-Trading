from __future__ import annotations

from torch import Tensor

from .base_cross_asset_mixer import BaseCrossAssetMixer


class IdentityCrossAssetMixer(BaseCrossAssetMixer):
    """No-op mixer used for matrix ablation."""

    def _forward_impl(self, h_in: Tensor, mask: Tensor) -> Tensor:
        return h_in
