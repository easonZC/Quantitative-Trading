from __future__ import annotations

"""Shared model/runtime helpers reused by Phase 4 modules outside train_impl."""

from dataclasses import dataclass
from typing import Any


MAMBA_ENCODER_IMPL_REGISTRY: set[str] = {
    "mamba_ssm",
    "fallback_gru",
}

RL_AGENT_REGISTRY: dict[str, str] = {
    "sac": "sac",
    "ppo": "ppo",
    "diffusion_q1": "diffusion_ql",
    "diffusion_ql": "diffusion_ql",
    "dtql": "dtql",
    "idql": "idql",
    "idql_mid": "idql_mid",
    "idql_project": "idql_mid",
    "diffusion_bc_proxy": "diffusion_bc_proxy",
}

DIFFUSION_ALGORITHM_KEYS: set[str] = {
    "diffusion_q1",
    "diffusion_ql",
    "dtql",
    "idql",
    "idql_mid",
    "edp",
    "diffusion_bc_proxy",
    "diffusion_ql_proxy",
}


@dataclass(frozen=True)
class MatrixVariant:
    temporal: str
    mixer: str
    execution_mapping: str

    @property
    def signature(self) -> str:
        return f"{self.temporal}-{self.mixer}-{self.execution_mapping}"


def _parse_variant_signature(signature: str) -> tuple[str, str, str]:
    parts = signature.split("-")
    if len(parts) != 3:
        raise ValueError(f"Invalid variant signature: {signature}")
    temporal, mixer, execution_mapping = parts
    return temporal, mixer, execution_mapping


def _normalize_algorithm_name(name: str) -> str:
    normalized = str(name).strip().lower().replace("-", "_")
    aliases = {
        "diffusion_q1": "diffusion_ql",
        "diffusionql": "diffusion_ql",
        "diffusion_ql_proxy": "diffusion_bc_proxy",
        "diffusionbcproxy": "diffusion_bc_proxy",
        "diffusion_bc": "diffusion_bc_proxy",
        "idql_project": "idql_mid",
    }
    canonical = aliases.get(normalized, normalized)
    return RL_AGENT_REGISTRY.get(canonical, canonical)


def _is_diffusion_algorithm(name: str) -> bool:
    normalized = _normalize_algorithm_name(name)
    return normalized in DIFFUSION_ALGORITHM_KEYS


def _resolve_torch_device(
    *,
    runtime_mode: str,
    rl_cfg: dict[str, Any] | None = None,
    stage_name: str,
) -> str:
    import torch

    cfg = rl_cfg or {}
    raw = cfg.get("device", cfg.get("torch_device", "auto"))
    token = "auto" if raw is None else str(raw).strip().lower()
    if token == "":
        token = "auto"

    cuda_available = bool(torch.cuda.is_available())
    if token in {"auto", "default"}:
        return "cuda" if cuda_available else "cpu"
    if token in {"cpu"}:
        return "cpu"
    if token in {"cuda", "gpu"} or token.startswith("cuda:"):
        if not cuda_available:
            raise RuntimeError(
                f"{stage_name} requested device={raw!r}, but CUDA is unavailable "
                f"(run_mode={runtime_mode}).",
            )
        return "cuda" if token in {"cuda", "gpu"} else str(raw)
    return str(raw)


def _preferred_torch_device() -> str:
    import torch

    return "cuda" if bool(torch.cuda.is_available()) else "cpu"


def _build_temporal_encoder(
    temporal_name: str,
    *,
    input_features: int,
    model_cfg: dict[str, Any],
    run_mode: str | None = None,
) -> Any:
    from src.models.encoders import (
        GatedConvGRUTemporalEncoder,
        MambaSSMTemporalEncoder,
        PatchTSTTemporalEncoder,
        TCNTemporalEncoder,
    )

    def _normalize_mode(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = str(value).strip().upper()
        if normalized not in {"SMOKE", "REAL"}:
            raise ValueError(f"Unsupported run mode for encoder build: {value}")
        return normalized

    def _resolve_impl() -> str:
        mamba_cfg = dict(model_cfg.get("mamba", {}))
        alias = {
            "mamba": "mamba_ssm",
            "gru": "fallback_gru",
            "gated_conv_gru": "fallback_gru",
            "gated_conv_gru_encoder": "fallback_gru",
        }
        impl_raw = mamba_cfg.get("encoder_impl")
        normalized_mode = _normalize_mode(run_mode)
        if impl_raw is None:
            if normalized_mode == "SMOKE":
                return "fallback_gru"
            return "mamba_ssm"
        impl_key = alias.get(str(impl_raw).strip().lower(), str(impl_raw).strip().lower())
        if impl_key not in MAMBA_ENCODER_IMPL_REGISTRY:
            valid = ", ".join(sorted(MAMBA_ENCODER_IMPL_REGISTRY))
            raise ValueError(
                f"Unsupported mamba.encoder_impl='{impl_raw}'. Expected one of: {valid}",
            )
        return impl_key

    def _resolve_impl_cfg(impl_key: str) -> dict[str, Any]:
        mamba_cfg = dict(model_cfg.get("mamba", {}))
        nested_raw = mamba_cfg.get(impl_key, {})
        nested = dict(nested_raw) if isinstance(nested_raw, dict) else {}
        for field in ("d_model", "d_state", "d_conv", "expand", "n_layers", "dropout"):
            if field in mamba_cfg and field not in nested:
                nested[field] = mamba_cfg[field]
        return nested

    if temporal_name == "TCN":
        tcn_cfg = dict(model_cfg.get("tcn", {}))
        return TCNTemporalEncoder(
            input_features=input_features,
            channels=tuple(int(v) for v in tcn_cfg.get("channels", [32, 32, 32, 32])),
            kernel_size=int(tcn_cfg.get("kernel_size", 2)),
            dropout=float(tcn_cfg.get("dropout", 0.2)),
        )
    if temporal_name == "Mamba":
        impl_key = _resolve_impl()
        impl_cfg = _resolve_impl_cfg(impl_key)
        if impl_key == "fallback_gru":
            return GatedConvGRUTemporalEncoder(
                input_features=input_features,
                d_model=int(impl_cfg.get("d_model", 64)),
                d_conv=int(impl_cfg.get("d_conv", 4)),
                n_layers=int(impl_cfg.get("n_layers", 2)),
                dropout=float(impl_cfg.get("dropout", 0.1)),
            )

        encoder = MambaSSMTemporalEncoder(
            input_features=input_features,
            d_model=int(impl_cfg.get("d_model", 64)),
            d_state=int(impl_cfg.get("d_state", 16)),
            d_conv=int(impl_cfg.get("d_conv", 4)),
            expand=int(impl_cfg.get("expand", 2)),
            n_layers=int(impl_cfg.get("n_layers", 2)),
            dropout=float(impl_cfg.get("dropout", 0.1)),
        )
        print(
            "MAMBA_SSM_CONFIG "
            f"mamba_ssm_version={encoder.mamba_ssm_version} "
            f"d_model={int(impl_cfg.get('d_model', 64))} "
            f"d_state={int(impl_cfg.get('d_state', 16))} "
            f"d_conv={int(impl_cfg.get('d_conv', 4))} "
            f"expand={int(impl_cfg.get('expand', 2))}",
        )
        return encoder
    if temporal_name == "PatchTST":
        patch_cfg = dict(model_cfg.get("patchtst", {}))
        n_layers = int(patch_cfg.get("n_layers", patch_cfg.get("num_layers", 2)))
        attn_dropout = float(patch_cfg.get("attn_dropout", patch_cfg.get("dropout", 0.1)))
        fc_dropout = float(
            patch_cfg.get(
                "fc_dropout",
                patch_cfg.get("head_dropout", patch_cfg.get("dropout", 0.1)),
            ),
        )
        return PatchTSTTemporalEncoder(
            input_features=input_features,
            d_model=int(patch_cfg.get("d_model", 64)),
            patch_len=int(patch_cfg.get("patch_len", 4)),
            stride=int(patch_cfg.get("stride", 4)),
            n_heads=int(patch_cfg.get("n_heads", 4)),
            n_layers=n_layers,
            d_ff_ratio=float(patch_cfg.get("d_ff_ratio", 4.0)),
            attn_dropout=attn_dropout,
            fc_dropout=fc_dropout,
            norm_type=str(patch_cfg.get("norm_type", "layernorm")),
            norm_first=bool(patch_cfg.get("norm_first", True)),
            pooling_strategy=str(patch_cfg.get("pooling_strategy", "cls")),
            revin_enabled=bool(patch_cfg.get("revin_enabled", True)),
            revin_affine=bool(patch_cfg.get("revin_affine", True)),
            revin_eps=float(patch_cfg.get("revin_eps", 1e-5)),
            max_patches=int(patch_cfg.get("max_patches", 64)),
        )
    raise ValueError(f"Unsupported temporal encoder: {temporal_name}")


def _build_cross_asset_mixer(
    mixer_name: str,
    *,
    d_model: int,
    model_cfg: dict[str, Any],
) -> Any:
    import torch
    from torch import nn

    from src.models.mixers import (
        CrossAssetAttentionMixer,
        DeepSetsMixer,
        IdentityCrossAssetMixer,
    )

    class _StackedMixer(nn.Module):
        def __init__(self, layers: list[Any]) -> None:
            super().__init__()
            self.layers = nn.ModuleList(layers)

        def forward(self, h_in: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            h = h_in
            for layer in self.layers:
                h = layer(h, mask)
            return h

    if mixer_name == "None":
        return IdentityCrossAssetMixer()
    if mixer_name == "Attn":
        mixer_cfg = dict(model_cfg.get("mixer_attn", {}))
        num_layers = int(mixer_cfg.get("num_layers", 1))
        if num_layers < 1:
            raise ValueError("mixer_attn.num_layers must be >= 1")
        layers = [
            CrossAssetAttentionMixer(
                d_model=d_model,
                n_heads=int(mixer_cfg.get("n_heads", 4)),
                dropout=float(mixer_cfg.get("dropout", 0.0)),
            )
            for _ in range(num_layers)
        ]
        return layers[0] if len(layers) == 1 else _StackedMixer(layers)
    if mixer_name == "DeepSets":
        mixer_cfg = dict(model_cfg.get("mixer_deepsets", {}))
        return DeepSetsMixer(
            d_model=d_model,
            hidden_dim=int(mixer_cfg.get("hidden_dim", 128)),
            num_layers=int(mixer_cfg.get("num_layers", 2)),
            pool=str(mixer_cfg.get("pool", "mean")),
            dropout=float(mixer_cfg.get("dropout", 0.0)),
        )
    raise ValueError(f"Unsupported mixer: {mixer_name}")
