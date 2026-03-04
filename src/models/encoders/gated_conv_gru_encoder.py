from __future__ import annotations

from torch import Tensor, nn

from .base_temporal_encoder import BaseTemporalEncoder


class GatedConvGRUTemporalEncoder(BaseTemporalEncoder):
    """
    Lightweight temporal encoder fallback for smoke-mode Mamba slots.

    This is intentionally named by its actual architecture (`gated_conv_gru`)
    to avoid confusing it with the true `mamba-ssm` implementation.
    """

    def __init__(
        self,
        input_features: int,
        *,
        d_model: int = 64,
        d_conv: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_features < 1:
            raise ValueError("input_features must be >= 1")
        if d_model < 1:
            raise ValueError("d_model must be >= 1")
        if d_conv < 2:
            raise ValueError("d_conv must be >= 2")
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")

        self._output_dim = int(d_model)
        self.input_proj = nn.Linear(int(input_features), self._output_dim)
        self.depthwise_conv = nn.Conv1d(
            in_channels=self._output_dim,
            out_channels=self._output_dim,
            kernel_size=int(d_conv),
            padding=int(d_conv) - 1,
            groups=self._output_dim,
        )
        self.gate_proj = nn.Linear(self._output_dim, self._output_dim)
        self.gru = nn.GRU(
            input_size=self._output_dim,
            hidden_size=self._output_dim,
            num_layers=int(n_layers),
            dropout=float(dropout) if n_layers > 1 else 0.0,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(self._output_dim)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def _forward_impl(self, x: Tensor) -> Tensor:
        batch_size, n_assets, seq_len, _ = x.shape
        flat = x.reshape(batch_size * n_assets, seq_len, -1)

        h = self.input_proj(flat)
        conv_in = h.transpose(1, 2)
        conv_out = self.depthwise_conv(conv_in)[..., :seq_len].transpose(1, 2)
        gate = self.gate_proj(h).sigmoid()
        h = h + gate * conv_out

        h_seq, _ = self.gru(h)
        summary = self.norm(h_seq[:, -1, :])
        return summary.reshape(batch_size, n_assets, self._output_dim)
