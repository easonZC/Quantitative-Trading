from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.models.encoders import GatedConvGRUTemporalEncoder, PatchTSTTemporalEncoder
from src.models.mixers import CrossAssetAttentionMixer, DeepSetsMixer


def test_additional_temporal_encoders_output_b_n_d() -> None:
    x = torch.randn(2, 3, 8, 5)

    fallback = GatedConvGRUTemporalEncoder(
        input_features=5,
        d_model=32,
        d_conv=4,
        n_layers=2,
        dropout=0.0,
    )
    patchtst = PatchTSTTemporalEncoder(
        input_features=5,
        d_model=32,
        patch_len=4,
        stride=2,
        n_heads=4,
        num_layers=1,
        dropout=0.0,
    )

    assert fallback(x).shape == (2, 3, 32)
    assert patchtst(x).shape == (2, 3, 32)


def test_cross_asset_mixers_zero_out_invalid_tokens() -> None:
    h = torch.randn(1, 4, 16)
    mask = torch.tensor([[True, False, True, False]])

    attn_mixer = CrossAssetAttentionMixer(d_model=16, n_heads=4, dropout=0.0)
    deepsets_mixer = DeepSetsMixer(d_model=16, hidden_dim=16, dropout=0.0)

    out_attn = attn_mixer(h, mask)
    out_deepsets = deepsets_mixer(h, mask)

    assert torch.allclose(out_attn[:, 1, :], torch.zeros(1, 16), atol=1e-6)
    assert torch.allclose(out_attn[:, 3, :], torch.zeros(1, 16), atol=1e-6)
    assert torch.allclose(out_deepsets[:, 1, :], torch.zeros(1, 16), atol=1e-6)
    assert torch.allclose(out_deepsets[:, 3, :], torch.zeros(1, 16), atol=1e-6)
