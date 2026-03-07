from __future__ import annotations

from importlib import metadata
import warnings

import torch
from torch import Tensor, nn

from .base_temporal_encoder import BaseTemporalEncoder

_CPU_COMPAT_PATCHED = False


def _runtime_has_cuda() -> bool:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="CUDA initialization")
        return bool(torch.cuda.is_available())


def _patch_mamba_for_cpu_runtime() -> bool:
    global _CPU_COMPAT_PATCHED
    if _CPU_COMPAT_PATCHED:
        return False
    if _runtime_has_cuda():
        _CPU_COMPAT_PATCHED = True
        return True

    import mamba_ssm.modules.mamba_simple as mamba_simple  # type: ignore
    import mamba_ssm.ops.selective_scan_interface as selective_scan_interface  # type: ignore

    mamba_simple.causal_conv1d_fn = None
    mamba_simple.causal_conv1d_update = None

    def _cpu_safe_selective_scan_fn(
        u: Tensor,
        delta: Tensor,
        A: Tensor,
        B: Tensor,
        C: Tensor,
        D: Tensor | None = None,
        z: Tensor | None = None,
        delta_bias: Tensor | None = None,
        delta_softplus: bool = False,
        return_last_state: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if isinstance(u, Tensor) and u.is_cuda:
            return selective_scan_interface.SelectiveScanFn.apply(
                u,
                delta,
                A,
                B,
                C,
                D,
                z,
                delta_bias,
                delta_softplus,
                return_last_state,
            )
        return selective_scan_interface.selective_scan_ref(
            u,
            delta,
            A,
            B,
            C,
            D=D,
            z=z,
            delta_bias=delta_bias,
            delta_softplus=delta_softplus,
            return_last_state=return_last_state,
        )

    selective_scan_interface.selective_scan_fn = _cpu_safe_selective_scan_fn
    mamba_simple.selective_scan_fn = _cpu_safe_selective_scan_fn

    _CPU_COMPAT_PATCHED = True
    return False


def _resolve_mamba_block_class() -> type[nn.Module]:
    try:
        from mamba_ssm import Mamba  # type: ignore
    except Exception:
        try:
            from mamba_ssm.modules.mamba_simple import Mamba  # type: ignore
        except Exception as exc:  # pragma: no cover - exercised via import error path
            raise ImportError(
                "mamba-ssm is required for encoder_impl='mamba_ssm'. "
                "Install it with `pip install mamba-ssm`.",
            ) from exc
    _patch_mamba_for_cpu_runtime()
    return Mamba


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
        use_fast_path: bool,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = mamba_block_cls(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            use_fast_path=use_fast_path,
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
        use_fast_path = _runtime_has_cuda()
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
                    use_fast_path=use_fast_path,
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
