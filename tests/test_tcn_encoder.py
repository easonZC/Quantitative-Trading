from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.models.encoders import TCNTemporalEncoder


def test_tcn_temporal_encoder_outputs_b_n_d() -> None:
    model = TCNTemporalEncoder(
        input_features=5,
        channels=(16, 16, 16, 16),
        kernel_size=2,
        dropout=0.0,
    )
    x = torch.randn(2, 3, 12, 5)
    h = model(x)
    assert h.shape == (2, 3, 16)


def test_tcn_temporal_encoder_validates_kernel_size() -> None:
    with pytest.raises(ValueError, match="kernel_size"):
        TCNTemporalEncoder(input_features=5, channels=(16,), kernel_size=1, dropout=0.0)
