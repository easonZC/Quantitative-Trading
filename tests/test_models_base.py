from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.models import BaseCrossAssetMixer, BasePolicyHead, BaseTemporalEncoder


class _MeanTemporalEncoder(BaseTemporalEncoder):
    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=2)


class _IdentityMaskedMixer(BaseCrossAssetMixer):
    def _forward_impl(self, h_in: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.mask_invalid_tokens(h_in, mask, fill_value=0.0)


class _SimplePolicyHead(BasePolicyHead):
    def _forward_impl(self, h_final: torch.Tensor, w_prev: torch.Tensor) -> torch.Tensor:
        stock_logits = h_final.mean(dim=-1)
        cash_logits = w_prev[:, -1:]
        return self.concat_cash_token(stock_logits=stock_logits, cash_logits=cash_logits)


class _BadPolicyHead(BasePolicyHead):
    def _forward_impl(self, h_final: torch.Tensor, w_prev: torch.Tensor) -> torch.Tensor:
        return h_final.mean(dim=-1)


def test_base_temporal_encoder_validates_shape_contract() -> None:
    model = _MeanTemporalEncoder()
    x = torch.randn(2, 3, 4, 5)
    h_stock = model(x)
    assert h_stock.shape == (2, 3, 5)


def test_base_temporal_encoder_rejects_non_4d_input() -> None:
    model = _MeanTemporalEncoder()
    with pytest.raises(ValueError, match=r"\[B, N, L, F\]"):
        model(torch.randn(2, 3, 5))


def test_base_cross_asset_mixer_applies_masked_token_alignment() -> None:
    model = _IdentityMaskedMixer()
    h_in = torch.ones(1, 3, 2)
    mask = torch.tensor([[True, False, True]])
    h_mixed = model(h_in, mask)
    assert h_mixed.shape == (1, 3, 2)
    assert torch.allclose(h_mixed[:, 1, :], torch.zeros(1, 2))


def test_base_cross_asset_mixer_rejects_mask_shape_mismatch() -> None:
    model = _IdentityMaskedMixer()
    with pytest.raises(ValueError, match="mask shape must match"):
        model(torch.randn(2, 3, 4), torch.ones(2, 4, dtype=torch.bool))


def test_base_policy_head_outputs_n_plus_one_logits() -> None:
    model = _SimplePolicyHead()
    h_final = torch.randn(2, 3, 8)
    w_prev = torch.randn(2, 4)
    logits = model(h_final, w_prev)
    assert logits.shape == (2, 4)


def test_base_policy_head_rejects_invalid_w_prev_width() -> None:
    model = _SimplePolicyHead()
    h_final = torch.randn(2, 3, 8)
    with pytest.raises(ValueError, match=r"N\+1"):
        model(h_final, torch.randn(2, 3))


def test_base_policy_head_rejects_bad_output_width() -> None:
    model = _BadPolicyHead()
    h_final = torch.randn(2, 3, 8)
    w_prev = torch.randn(2, 4)
    with pytest.raises(ValueError, match=r"N\+1"):
        model(h_final, w_prev)
