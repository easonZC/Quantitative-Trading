#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rl_agents import get_rl_agent_class
from src.train import (
    _build_alignment_metadata,
    _build_cross_asset_mixer,
    _build_report_runtime_metadata,
    _build_temporal_encoder,
    _enforce_phase3_alignment_gate,
    _load_model_alignment_registry,
)


def _default_model_cfg() -> dict[str, Any]:
    return {
        "tcn": {
            "channels": [16, 16, 16],
            "kernel_size": 2,
            "dropout": 0.1,
        },
        "patchtst": {
            "d_model": 32,
            "patch_len": 4,
            "stride": 2,
            "n_heads": 4,
            "n_layers": 2,
            "d_ff_ratio": 4.0,
            "attn_dropout": 0.1,
            "fc_dropout": 0.1,
            "norm_type": "layernorm",
            "norm_first": True,
            "pooling_strategy": "cls",
            "revin_enabled": True,
            "revin_affine": True,
            "revin_eps": 1e-5,
            "max_patches": 32,
        },
        "mixer_attn": {"n_heads": 4, "num_layers": 1, "dropout": 0.1},
        "mixer_deepsets": {"hidden_dim": 32, "num_layers": 1, "dropout": 0.1, "pool": "mean"},
    }


def _dummy_observation(*, n_assets: int, lookback: int, n_features: int) -> dict[str, np.ndarray]:
    action_dim = n_assets + 1
    return {
        "x_adj": np.random.randn(n_assets, lookback, n_features).astype(np.float32),
        "tradeable_mask": np.ones(n_assets, dtype=np.float32),
        "macro": np.random.randn(2).astype(np.float32),
        "w_prev": np.full(action_dim, 1.0 / action_dim, dtype=np.float32),
        "delta_exec": np.zeros(action_dim, dtype=np.float32),
    }


def _run_encoder_probe(*, encoder_name: str, model_cfg: dict[str, Any]) -> dict[str, Any]:
    encoder = _build_temporal_encoder(
        temporal_name=encoder_name,
        input_features=5,
        model_cfg=model_cfg,
        run_mode="SMOKE",
    )
    x = torch.randn(2, 4, 8, 5, dtype=torch.float32)
    out = encoder(x)
    return {
        "encoder_name": encoder_name,
        "output_shape": list(out.shape),
        "output_dim": int(out.shape[-1]),
        "finite": bool(torch.isfinite(out).all().item()),
    }


def _run_diffusion_probe(*, agent_key: str, model_cfg: dict[str, Any]) -> dict[str, Any]:
    n_assets = 4
    action_dim = n_assets + 1
    temporal = _build_temporal_encoder(
        temporal_name="PatchTST",
        input_features=5,
        model_cfg=model_cfg,
        run_mode="SMOKE",
    )
    mixer = _build_cross_asset_mixer(
        mixer_name="None",
        d_model=int(temporal.output_dim),
        model_cfg=model_cfg,
    )

    agent_cls = get_rl_agent_class(agent_key, allow_planned=False)
    kwargs: dict[str, Any] = {
        "temporal": temporal,
        "mixer": mixer,
        "macro_dim": 2,
        "w_prev_dim": action_dim,
        "action_dim": action_dim,
        "hidden_dim": 16,
        "diffusion_steps": 2,
        "reward_weight": 1.0,
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "device": "cpu",
    }
    if agent_key in {"diffusion_ql", "dtql"}:
        kwargs.update({"gamma": 0.99, "tau": 0.01, "q_weight": 1.0, "bc_weight": 1.0})
    if agent_key == "idql":
        kwargs.update(
            {
                "gamma": 0.99,
                "tau": 0.01,
                "expectile": 0.7,
                "temperature": 1.0,
                "weight_clip_enabled": True,
                "weight_clip_max": 20.0,
                "utd_ratio": 1,
            },
        )

    agent = agent_cls(**kwargs)
    obs = _dummy_observation(n_assets=n_assets, lookback=8, n_features=5)
    action, _ = agent.predict(obs, deterministic=True)
    return {
        "agent_key": agent_key,
        "action_shape": list(np.asarray(action).shape),
        "action_finite": bool(np.isfinite(action).all()),
    }


def _rule_probe(registry: dict[str, Any], algo: str) -> dict[str, Any]:
    try:
        _enforce_phase3_alignment_gate(
            algorithm=algo,
            stage_name="validate_alignment_patchtst_diffusion",
            alignment_registry=registry,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "algorithm": algo,
            "rejected": True,
            "reason": str(exc),
        }
    return {
        "algorithm": algo,
        "rejected": False,
        "reason": "unexpectedly allowed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate alignment metadata and hard gates.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis/validation/alignment_validate",
        help="Output directory root for report artifacts.",
    )
    args = parser.parse_args()

    registry = _load_model_alignment_registry(force_reload=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    print("ALIGNMENT_REGISTRY")
    for section in ("encoders", "mixers", "rl_agents"):
        section_payload = dict(registry.get(section, {}))
        for key, item in sorted(section_payload.items()):
            print(
                f"  {section}.{key}: tier={item.get('alignment_tier')} "
                f"mode={item.get('impl_mode')} ver={item.get('impl_mode_version')}",
            )

    model_cfg = _default_model_cfg()
    manifest_like = {
        "seed": 20260305,
        "git_sha": "validation_script",
        "config_hash": "validation_script",
    }

    checks: list[dict[str, Any]] = []

    sac_tcn = _run_encoder_probe(encoder_name="TCN", model_cfg=model_cfg)
    checks.append(
        {
            "case": "sac_tcn",
            **sac_tcn,
            **_build_alignment_metadata(
                algorithm="sac",
                temporal="TCN",
                mixer="None",
                alignment_registry=registry,
            ),
            **_build_report_runtime_metadata(manifest=manifest_like),
        },
    )

    sac_patchtst = _run_encoder_probe(encoder_name="PatchTST", model_cfg=model_cfg)
    checks.append(
        {
            "case": "sac_patchtst_cls",
            **sac_patchtst,
            "pooling_strategy": str(model_cfg["patchtst"]["pooling_strategy"]),
            **_build_alignment_metadata(
                algorithm="sac",
                temporal="PatchTST",
                mixer="None",
                alignment_registry=registry,
            ),
            **_build_report_runtime_metadata(manifest=manifest_like),
        },
    )

    diffusion_patch = _run_diffusion_probe(agent_key="diffusion_ql", model_cfg=model_cfg)
    checks.append(
        {
            "case": "diffusion_ql_patchtst",
            **diffusion_patch,
            **_build_alignment_metadata(
                algorithm="diffusion_ql",
                temporal="PatchTST",
                mixer="None",
                alignment_registry=registry,
            ),
            **_build_report_runtime_metadata(manifest=manifest_like),
            "algo_semantics_id": "diffusion_ql_v1",
        },
    )

    idql_patch = _run_diffusion_probe(agent_key="idql", model_cfg=model_cfg)
    checks.append(
        {
            "case": "idql_patchtst",
            **idql_patch,
            **_build_alignment_metadata(
                algorithm="idql",
                temporal="PatchTST",
                mixer="None",
                alignment_registry=registry,
            ),
            **_build_report_runtime_metadata(manifest=manifest_like),
            "algo_semantics_id": "idql_official_v1",
        },
    )

    rule_checks = [
        _rule_probe(registry, "idql_mid"),
        _rule_probe(registry, "diffusion_bc_proxy"),
    ]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "alignment_registry_path": str(registry.get("_path")),
        "checks": checks,
        "phase3_hard_rule_checks": rule_checks,
    }

    report_path = run_dir / "alignment_validation_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=True, indent=2)

    print(f"VALIDATION_REPORT {report_path}")


if __name__ == "__main__":
    main()
