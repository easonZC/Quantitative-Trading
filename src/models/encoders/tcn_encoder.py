from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn
from torch.nn.utils import weight_norm

from .base_temporal_encoder import BaseTemporalEncoder


class _Chomp1d(nn.Module):
    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: Tensor) -> Tensor:
        if self.chomp_size <= 0:
            return x
        return x[..., :-self.chomp_size]


class _TemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation

        self.net = nn.Sequential(
            weight_norm(
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    dilation=dilation,
                ),
            ),
            _Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            weight_norm(
                nn.Conv1d(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    dilation=dilation,
                ),
            ),
            _Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else None
        )
        self.activation = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        out = self.net(x)
        return self.activation(out + residual)


class TCNTemporalEncoder(BaseTemporalEncoder):
    """Per-asset causal TCN encoder using the Model Zoo canonical defaults."""

    def __init__(
        self,
        input_features: int,
        channels: Sequence[int] = (32, 32, 32, 32),
        *,
        kernel_size: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if input_features < 1:
            raise ValueError("input_features must be >= 1")
        if not channels:
            raise ValueError("channels must be a non-empty sequence")
        if kernel_size < 2:
            raise ValueError("kernel_size must be >= 2")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")

        layers: list[nn.Module] = []
        in_channels = input_features
        for idx, out_channels in enumerate(channels):
            if out_channels < 1:
                raise ValueError("all channel widths must be >= 1")
            layers.append(
                _TemporalBlock(
                    in_channels=in_channels,
                    out_channels=int(out_channels),
                    kernel_size=kernel_size,
                    dilation=2**idx,
                    dropout=dropout,
                ),
            )
            in_channels = int(out_channels)

        self._output_dim = int(channels[-1])
        self.network = nn.Sequential(*layers)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def _forward_impl(self, x: Tensor) -> Tensor:
        batch_size, n_assets, seq_len, n_features = x.shape
        flat = x.reshape(batch_size * n_assets, seq_len, n_features).transpose(1, 2)
        hidden = self.network(flat)
        summary = hidden[..., -1]
        return summary.reshape(batch_size, n_assets, self._output_dim)
