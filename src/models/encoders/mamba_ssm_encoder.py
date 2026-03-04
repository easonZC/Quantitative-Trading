from __future__ import annotations

from importlib import metadata

from torch import Tensor, nn

from .base_temporal_encoder import BaseTemporalEncoder


def _resolve_mamba_block_class() -> type[nn.Module]:
    try:
        from mamba_ssm import Mamba  # type: ignore

        return Mamba
    except Exception:
        try:
            from mamba_ssm.modules.mamba_simple import Mamba  # type: ignore

            return Mamba
        except Exception as exc:  # pragma: no cover - exercised via import error path
            raise ImportError(
                "mamba-ssm is required for encoder_impl='mamba_ssm'. "
                "Install it with `pip install mamba-ssm`.",
            ) from exc


def get_mamba_ssm_version() -> str:
    try:
        return metadata.version("mamba-ssm")
    except metadata.PackageNotFoundError:
        return "not-installed"


class _ResidualMambaBlock(nn.Module):
    def __init__(
        self,
        *,
        mamba_block_cls: type[nn.Module],
        d_model: int,
        d_state: int,
        d_conv: int,
        expand: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = mamba_block_cls(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: Tensor) -> Tensor:
        updates = self.mamba(self.norm(hidden_states))
        return hidden_states + self.dropout(updates)


class MambaSSMTemporalEncoder(BaseTemporalEncoder):
    """Per-asset temporal encoder backed by official `mamba-ssm` blocks."""

    def __init__(
        self,
        input_features: int,
        *,
        d_model: int = 64,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_features < 1:
            raise ValueError("input_features must be >= 1")
        if d_model < 1:
            raise ValueError("d_model must be >= 1")
        if d_state < 1:
            raise ValueError("d_state must be >= 1")
        if d_conv < 2:
            raise ValueError("d_conv must be >= 2")
        if expand < 1:
            raise ValueError("expand must be >= 1")
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")

        mamba_block_cls = _resolve_mamba_block_class()
        self._mamba_ssm_version = get_mamba_ssm_version()
        self._output_dim = int(d_model)

        self.input_proj = nn.Linear(int(input_features), self._output_dim)
        self.blocks = nn.ModuleList(
            [
                _ResidualMambaBlock(
                    mamba_block_cls=mamba_block_cls,
                    d_model=self._output_dim,
                    d_state=int(d_state),
                    d_conv=int(d_conv),
                    expand=int(expand),
                    dropout=float(dropout),
                )
                for _ in range(int(n_layers))
            ],
        )
        self.final_norm = nn.LayerNorm(self._output_dim)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def mamba_ssm_version(self) -> str:
        return self._mamba_ssm_version

    def _forward_impl(self, x: Tensor) -> Tensor:
        batch_size, n_assets, seq_len, _ = x.shape
        flat = x.reshape(batch_size * n_assets, seq_len, -1)

        hidden_states = self.input_proj(flat)
        for block in self.blocks:
            hidden_states = block(hidden_states)

        summary = self.final_norm(hidden_states[:, -1, :])
        return summary.reshape(batch_size, n_assets, self._output_dim)
