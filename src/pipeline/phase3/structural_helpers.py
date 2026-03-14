from __future__ import annotations

"""Phase 2/3 structural-search and PatchTST legality helpers."""

import copy
import itertools
import random
from typing import Any

from src.pipeline.model_runtime_helpers import MatrixVariant
from src.pipeline.phase3.common_helpers import (
    _as_list,
    _to_optional_float,
    _to_optional_int,
)


def _infer_temporal_output_dim(
    temporal: str,
    *,
    temporal_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
) -> int:
    if temporal == "TCN":
        if "channel_width" in temporal_cfg:
            return int(temporal_cfg["channel_width"])
        tcn_cfg = dict(model_cfg.get("tcn", {}))
        channels = list(tcn_cfg.get("channels", [32]))
        return int(channels[-1])
    if temporal == "Mamba":
        if "d_model" in temporal_cfg:
            return int(temporal_cfg["d_model"])
        mamba_cfg = dict(model_cfg.get("mamba", {}))
        impl_raw = str(mamba_cfg.get("encoder_impl", "mamba_ssm")).strip().lower()
        impl_key = {
            "mamba": "mamba_ssm",
            "gru": "fallback_gru",
            "gated_conv_gru": "fallback_gru",
        }.get(impl_raw, impl_raw)
        nested = mamba_cfg.get(impl_key, {})
        if isinstance(nested, dict) and "d_model" in nested:
            return int(nested["d_model"])
        return int(mamba_cfg.get("d_model", 64))
    if temporal == "PatchTST":
        if "d_model" in temporal_cfg:
            return int(temporal_cfg["d_model"])
        return int(dict(model_cfg.get("patchtst", {})).get("d_model", 64))
    raise ValueError(f"Unsupported temporal encoder: {temporal}")


def _build_temporal_trial_space(
    temporal: str,
    *,
    search_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    if temporal == "TCN":
        tcn_cfg = dict(search_cfg.get("tcn", {}))
        kernel_sizes = [int(v) for v in tcn_cfg.get("kernel_size", [2, 3, 5])]
        num_layers = [int(v) for v in tcn_cfg.get("num_layers", [4, 5, 6, 7, 8])]
        channels = [int(v) for v in tcn_cfg.get("channels", [32, 64, 128])]
        dropouts = [float(v) for v in tcn_cfg.get("dropout", [0.05, 0.15, 0.25])]
        return [
            {
                "kernel_size": kernel_size,
                "num_layers": depth,
                "channel_width": channel,
                "dropout": dropout,
            }
            for kernel_size, depth, channel, dropout in itertools.product(
                kernel_sizes,
                num_layers,
                channels,
                dropouts,
            )
        ]
    if temporal == "Mamba":
        mamba_cfg = dict(search_cfg.get("mamba", {}))
        d_models = [int(v) for v in mamba_cfg.get("d_model", [64, 128, 256])]
        d_convs = [int(v) for v in mamba_cfg.get("d_conv", [2, 4])]
        n_layers = [int(v) for v in mamba_cfg.get("n_layers", [2, 4, 6, 8])]
        dropouts = [float(v) for v in mamba_cfg.get("dropout", [0.05, 0.15, 0.25])]
        return [
            {
                "d_model": d_model,
                "d_conv": d_conv,
                "n_layers": depth,
                "dropout": dropout,
            }
            for d_model, d_conv, depth, dropout in itertools.product(
                d_models,
                d_convs,
                n_layers,
                dropouts,
            )
        ]
    if temporal == "PatchTST":
        patch_cfg = dict(search_cfg.get("patchtst", {}))
        patch_lens = [int(v) for v in patch_cfg.get("patch_len", [8, 16, 32])]
        stride_ratios = [float(v) for v in patch_cfg.get("stride_ratio", [0.25, 0.5, 1.0])]
        d_models = [int(v) for v in patch_cfg.get("d_model", [64, 128, 256])]
        num_layers = [
            int(v)
            for v in patch_cfg.get(
                "n_layers",
                patch_cfg.get("num_layers", [2, 3, 4]),
            )
        ]
        attn_dropouts = [
            float(v)
            for v in patch_cfg.get(
                "attn_dropout",
                patch_cfg.get("dropout", [0.05, 0.15, 0.25]),
            )
        ]
        fc_dropouts = [
            float(v)
            for v in patch_cfg.get(
                "fc_dropout",
                patch_cfg.get("head_dropout", patch_cfg.get("dropout", [0.05, 0.15, 0.25])),
            )
        ]
        d_ff_ratios = [float(v) for v in _as_list(patch_cfg.get("d_ff_ratio", [4.0]))]
        norm_types = [str(v) for v in _as_list(patch_cfg.get("norm_type", ["layernorm"]))]
        norm_first_values = [bool(v) for v in _as_list(patch_cfg.get("norm_first", [True]))]
        pooling_values = [str(v) for v in _as_list(patch_cfg.get("pooling_strategy", ["cls"]))]
        revin_enabled_values = [bool(v) for v in _as_list(patch_cfg.get("revin_enabled", [True]))]
        revin_affine_values = [bool(v) for v in _as_list(patch_cfg.get("revin_affine", [True]))]
        revin_eps_values = [float(v) for v in _as_list(patch_cfg.get("revin_eps", [1e-5]))]
        default_heads_map = {64: [4, 8], 128: [8, 16], 256: [8, 16]}
        raw_heads_map = patch_cfg.get("n_heads_by_d_model", default_heads_map)
        heads_map: dict[int, list[int]] = {}
        for key, value in dict(raw_heads_map).items():
            d_model = int(key)
            if isinstance(value, (list, tuple)):
                heads_map[d_model] = [int(v) for v in value]
            else:
                heads_map[d_model] = [int(value)]

        combos: list[dict[str, Any]] = []
        for (
            patch_len,
            ratio,
            d_model,
            depth,
            attn_dropout,
            fc_dropout,
            d_ff_ratio,
            norm_type,
            norm_first,
            pooling_strategy,
            revin_enabled,
            revin_affine,
            revin_eps,
        ) in itertools.product(
            patch_lens,
            stride_ratios,
            d_models,
            num_layers,
            attn_dropouts,
            fc_dropouts,
            d_ff_ratios,
            norm_types,
            norm_first_values,
            pooling_values,
            revin_enabled_values,
            revin_affine_values,
            revin_eps_values,
        ):
            stride = max(1, int(round(patch_len * ratio)))
            head_choices = heads_map.get(d_model, [h for h in (4, 8, 16) if d_model % h == 0])
            for n_heads in head_choices:
                if n_heads < 1 or d_model % int(n_heads) != 0:
                    continue
                combos.append(
                    {
                        "patch_len": patch_len,
                        "stride": stride,
                        "d_model": d_model,
                        "n_heads": int(n_heads),
                        "num_layers": depth,
                        "n_layers": depth,
                        "dropout": float(attn_dropout),
                        "attn_dropout": float(attn_dropout),
                        "fc_dropout": float(fc_dropout),
                        "d_ff_ratio": float(d_ff_ratio),
                        "norm_type": str(norm_type),
                        "norm_first": bool(norm_first),
                        "pooling_strategy": str(pooling_strategy),
                        "revin_enabled": bool(revin_enabled),
                        "revin_affine": bool(revin_affine),
                        "revin_eps": float(revin_eps),
                    },
                )
        return combos
    raise ValueError(f"Unsupported temporal encoder: {temporal}")


def _build_mixer_trial_space(
    mixer: str,
    *,
    d_model: int,
    search_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    if mixer == "None":
        return [{}]
    if mixer == "Attn":
        mixer_cfg = dict(search_cfg.get("mixer_attn", {}))
        n_heads_cfg = mixer_cfg.get("n_heads")
        if n_heads_cfg is None:
            n_heads = [h for h in (4, 8, 16) if d_model % h == 0]
            if not n_heads:
                n_heads = [1]
        else:
            if isinstance(n_heads_cfg, (list, tuple)):
                n_heads = [int(v) for v in n_heads_cfg]
            else:
                n_heads = [int(n_heads_cfg)]
            n_heads = [h for h in n_heads if h >= 1 and d_model % h == 0]
            if not n_heads:
                n_heads = [1]

        num_layers = [int(v) for v in mixer_cfg.get("num_layers", [1, 2, 3])]
        dropouts = [float(v) for v in mixer_cfg.get("dropout", [0.0, 0.1, 0.2])]
        return [
            {"n_heads": head, "num_layers": depth, "dropout": dropout}
            for head, depth, dropout in itertools.product(n_heads, num_layers, dropouts)
        ]
    if mixer == "DeepSets":
        mixer_cfg = dict(search_cfg.get("mixer_deepsets", {}))
        hidden_dims = [int(v) for v in mixer_cfg.get("hidden_dim", [64, 128, 256])]
        num_layers = [int(v) for v in mixer_cfg.get("num_layers", [1, 2, 3])]
        dropouts = [float(v) for v in mixer_cfg.get("dropout", [0.0, 0.1, 0.2])]
        pools = [str(v) for v in mixer_cfg.get("pool", ["mean", "sum"])]
        return [
            {
                "hidden_dim": hidden_dim,
                "num_layers": depth,
                "dropout": dropout,
                "pool": pool,
            }
            for hidden_dim, depth, dropout, pool in itertools.product(
                hidden_dims,
                num_layers,
                dropouts,
                pools,
            )
        ]
    raise ValueError(f"Unsupported mixer: {mixer}")


def _build_mapping_trial_space(
    variant: MatrixVariant,
    *,
    search_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    logit_scales = [float(v) for v in search_cfg.get("logit_scales", [1.0, 5.0, 15.0])]
    cash_scales = [float(v) for v in search_cfg.get("cash_scales", [1.0])]

    if variant.execution_mapping == "EntmaxHard":
        topk_values = [int(v) for v in search_cfg.get("topk", [20, 30, 50])]
    else:
        topk_values = [None]

    return [
        {"logit_scale": logit_scale, "cash_scale": cash_scale, "topk": topk}
        for logit_scale, cash_scale, topk in itertools.product(
            logit_scales,
            cash_scales,
            topk_values,
        )
    ]


def build_structural_trial_specs(
    variant: MatrixVariant,
    *,
    model_cfg: dict[str, Any],
    search_cfg: dict[str, Any],
    dry_run: bool,
    seed: int,
) -> list[dict[str, Any]]:
    temporal_space = _build_temporal_trial_space(
        variant.temporal,
        search_cfg=search_cfg,
    )
    mapping_space = _build_mapping_trial_space(
        variant,
        search_cfg=search_cfg,
    )
    combined: list[dict[str, Any]] = []
    for temporal_trial in temporal_space:
        d_model = _infer_temporal_output_dim(
            variant.temporal,
            temporal_cfg=temporal_trial,
            model_cfg=model_cfg,
        )
        mixer_space = _build_mixer_trial_space(
            variant.mixer,
            d_model=d_model,
            search_cfg=search_cfg,
        )
        for mixer_trial, mapping_trial in itertools.product(mixer_space, mapping_space):
            combined.append(
                {
                    "temporal": temporal_trial,
                    "mixer": mixer_trial,
                    "mapping": mapping_trial,
                },
            )

    if not combined:
        raise RuntimeError(f"No structural candidates generated for {variant.signature}")

    rng = random.Random(seed)
    rng.shuffle(combined)
    max_key = "dry_run_max_structural_trials_per_arch" if dry_run else "max_structural_trials_per_arch"
    max_trials = int(search_cfg.get(max_key, 2 if dry_run else 12))
    if max_trials > 0:
        combined = combined[:max_trials]
    return combined


def _phase3_patchtst_stride(
    *,
    patch_len: int,
    stride_ratio: float | None = None,
    stride: int | None = None,
) -> int:
    if stride is not None:
        return max(1, int(stride))
    resolved_ratio = 0.5 if stride_ratio is None else float(stride_ratio)
    return max(1, int(round(int(patch_len) * resolved_ratio)))


def _phase3_patchtst_patch_token_count(
    *,
    lookback: int,
    patch_len: int,
    stride: int,
) -> int:
    resolved_lookback = max(1, int(lookback))
    resolved_patch_len = max(1, int(patch_len))
    resolved_stride = max(1, int(stride))
    if resolved_patch_len > resolved_lookback:
        return 0
    return 1 + max(0, (resolved_lookback - resolved_patch_len) // resolved_stride)


def _phase3_validate_patchtst_trial_config(
    *,
    lookback: int,
    temporal_cfg: dict[str, Any],
) -> tuple[bool, str | None, dict[str, Any]]:
    resolved_lookback = int(lookback)
    patch_len = int(temporal_cfg.get("patch_len", 0))
    stride_ratio = _to_optional_float(temporal_cfg.get("stride_ratio"))
    stride = _phase3_patchtst_stride(
        patch_len=patch_len,
        stride_ratio=stride_ratio,
        stride=_to_optional_int(temporal_cfg.get("stride")),
    )
    details: dict[str, Any] = {
        "lookback": int(resolved_lookback),
        "patch_len": int(patch_len),
        "stride": int(stride),
        "stride_ratio": None if stride_ratio is None else float(stride_ratio),
        "preferred_min_patch_tokens": 3,
    }
    if patch_len < 1:
        details["patch_tokens"] = 0
        details["preferred"] = False
        return False, "patch_len_lt_1", details
    if patch_len > resolved_lookback:
        details["patch_tokens"] = 0
        details["preferred"] = False
        return False, "patch_len_gt_lookback", details
    patch_tokens = _phase3_patchtst_patch_token_count(
        lookback=resolved_lookback,
        patch_len=patch_len,
        stride=stride,
    )
    details["patch_tokens"] = int(patch_tokens)
    details["preferred"] = bool(patch_tokens >= 3)
    if patch_tokens < 2:
        return False, "patch_tokens_lt_2", details
    return True, None, details


def _phase3_format_patchtst_validation_message(
    *,
    reason: str,
    details: dict[str, Any],
) -> str:
    fields: list[str] = []
    for key in (
        "lookback",
        "patch_len",
        "stride",
        "stride_ratio",
        "patch_tokens",
        "preferred",
        "d_model",
        "n_heads",
        "allowed_n_heads",
    ):
        value = details.get(key)
        if value is None:
            continue
        if isinstance(value, float):
            fields.append(f"{key}={value:.6f}")
        else:
            fields.append(f"{key}={value}")
    if fields:
        return f"{reason} " + " ".join(fields)
    return str(reason)


def _phase3_repair_patchtst_trial_config(
    *,
    lookback: int,
    temporal_cfg: dict[str, Any],
    search_cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    repaired_cfg = copy.deepcopy(dict(temporal_cfg))
    valid, reason, details = _phase3_validate_patchtst_trial_config(
        lookback=lookback,
        temporal_cfg=repaired_cfg,
    )
    if valid:
        return repaired_cfg, {
            **details,
            "repair_applied": False,
            "repair_reason": None,
        }

    resolved_lookback = max(1, int(lookback))
    original_patch_len = max(1, int(repaired_cfg.get("patch_len", 1)))
    original_stride = _phase3_patchtst_stride(
        patch_len=original_patch_len,
        stride_ratio=_to_optional_float(repaired_cfg.get("stride_ratio")),
        stride=_to_optional_int(repaired_cfg.get("stride")),
    )
    search_patch_cfg = dict((search_cfg or {}).get("patchtst", {}) or {})
    configured_patch_lens = sorted(
        {
            int(value)
            for value in _as_list(search_patch_cfg.get("patch_len", []))
            if _to_optional_int(value) is not None and int(value) >= 1 and int(value) < resolved_lookback
        },
    )
    if configured_patch_lens:
        target_patch_len = min(
            configured_patch_lens,
            key=lambda value: (
                abs(int(value) - min(original_patch_len, max(1, resolved_lookback - 1))),
                -int(value),
            ),
        )
    else:
        target_patch_len = max(1, resolved_lookback // 2)
        if resolved_lookback > 1:
            target_patch_len = min(int(target_patch_len), int(resolved_lookback - 1))
        target_patch_len = max(1, int(target_patch_len))

    original_stride_ratio = float(original_stride) / max(1.0, float(original_patch_len))
    max_stride_for_min_two_tokens = max(1, int(resolved_lookback - target_patch_len))
    target_stride = max(1, int(round(float(target_patch_len) * original_stride_ratio)))
    target_stride = min(int(target_stride), int(max_stride_for_min_two_tokens))
    if _phase3_patchtst_patch_token_count(
        lookback=resolved_lookback,
        patch_len=int(target_patch_len),
        stride=int(target_stride),
    ) < 2:
        target_stride = 1

    repaired_cfg["patch_len"] = int(target_patch_len)
    repaired_cfg["stride"] = int(target_stride)
    repaired_cfg.pop("stride_ratio", None)

    _, repaired_reason, repaired_details = _phase3_validate_patchtst_trial_config(
        lookback=resolved_lookback,
        temporal_cfg=repaired_cfg,
    )
    if repaired_reason is not None:
        raise RuntimeError(
            "PatchTST structural spec repair failed to produce a legal configuration "
            f"lookback={resolved_lookback} original_patch_len={original_patch_len} "
            f"repaired_patch_len={target_patch_len} repaired_stride={target_stride} "
            f"reason={repaired_reason}",
        )
    return repaired_cfg, {
        **repaired_details,
        "repair_applied": True,
        "repair_reason": str(reason or "patchtst_structural_legality_repair"),
        "original_patch_len": int(original_patch_len),
        "original_stride": int(original_stride),
    }
