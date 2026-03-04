from __future__ import annotations

import pytest

from src.models.encoders import GatedConvGRUTemporalEncoder
from src.train import _build_temporal_encoder


def test_mamba_encoder_impl_defaults_to_fallback_gru_in_smoke_mode() -> None:
    encoder = _build_temporal_encoder(
        "Mamba",
        input_features=5,
        model_cfg={"mamba": {}},
        run_mode="SMOKE",
    )
    assert isinstance(encoder, GatedConvGRUTemporalEncoder)


def test_mamba_ssm_impl_logs_version_and_key_hyperparams(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _DummyMambaSSMTemporalEncoder:
        def __init__(self, input_features: int, **kwargs: float) -> None:
            _ = input_features, kwargs
            self.output_dim = 32
            self.mamba_ssm_version = "9.9.9"

    monkeypatch.setattr(
        "src.models.encoders.MambaSSMTemporalEncoder",
        _DummyMambaSSMTemporalEncoder,
    )

    _build_temporal_encoder(
        "Mamba",
        input_features=5,
        model_cfg={
            "mamba": {
                "mamba_ssm": {
                    "d_model": 32,
                    "d_state": 8,
                    "d_conv": 4,
                    "expand": 2,
                    "n_layers": 2,
                    "dropout": 0.1,
                },
            },
        },
        run_mode="REAL",
    )

    out = capsys.readouterr().out
    assert "MAMBA_SSM_CONFIG" in out
    assert "mamba_ssm_version=9.9.9" in out
    assert "d_model=32" in out
    assert "d_state=8" in out
    assert "d_conv=4" in out
    assert "expand=2" in out
