from __future__ import annotations

"""Shared Phase 4 policy loading helpers for checkpoint-backed evaluation."""

from pathlib import Path
from typing import Any

from src.pipeline.model_runtime_helpers import (
    _build_cross_asset_mixer,
    _build_temporal_encoder,
    _is_diffusion_algorithm,
    _normalize_algorithm_name,
    _parse_variant_signature,
    _preferred_torch_device,
    _resolve_torch_device,
)
from src.pipeline.phase4.profile_loading import _resolve_profile_best_model_path
from src.pipeline.phase4.runtime_helpers import _append_local_deps


def _build_structural_sb3_policy_from_checkpoint(
    *,
    algorithm: str,
    checkpoint_path: Path,
    profile: dict[str, Any],
    env: Any,
) -> Any:
    _append_local_deps()
    import torch
    from gymnasium import spaces
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    from src.policies import load_policy

    payload = torch.load(checkpoint_path, map_location=_preferred_torch_device())
    if not isinstance(payload, dict):
        raise RuntimeError(f"Invalid checkpoint payload at {checkpoint_path}: expected dict.")

    state_dict = payload.get("policy_state_dict")
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Checkpoint does not contain policy_state_dict: {checkpoint_path}")

    variant_signature = str(payload.get("variant", profile.get("variant", ""))).strip()
    temporal_name, mixer_name, _ = _parse_variant_signature(variant_signature)
    model_cfg = payload.get("model_cfg", {})
    if not isinstance(model_cfg, dict):
        model_cfg = {}

    input_features = int(env.observation_space.spaces["x_adj"].shape[-1])

    class _CheckpointFeatureExtractor(BaseFeaturesExtractor):
        def __init__(
            self,
            observation_space: spaces.Dict,
            *,
            temporal_name_local: str,
            mixer_name_local: str,
            model_cfg_local: dict[str, Any],
        ) -> None:
            macro_dim = int(observation_space.spaces["macro"].shape[0])
            w_prev_dim = int(observation_space.spaces["w_prev"].shape[0])
            temporal = _build_temporal_encoder(
                temporal_name=temporal_name_local,
                input_features=input_features,
                model_cfg=model_cfg_local,
            )
            d_model = int(temporal.output_dim)
            features_dim = int((2 * d_model) + macro_dim + w_prev_dim + w_prev_dim)
            super().__init__(observation_space, features_dim=features_dim)
            self.temporal = temporal
            self.mixer = _build_cross_asset_mixer(
                mixer_name=mixer_name_local,
                d_model=d_model,
                model_cfg=model_cfg_local,
            )

        def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
            x_adj = observations["x_adj"]
            tradeable_mask = observations["tradeable_mask"] > 0.5
            macro = observations["macro"]
            w_prev = observations["w_prev"]
            delta_exec = observations["delta_exec"]

            h_stock = self.temporal(x_adj)
            h_mixed = self.mixer(h_stock, tradeable_mask)
            h_final = torch.cat([h_stock, h_mixed], dim=-1)
            mask_expanded = tradeable_mask.unsqueeze(-1).to(dtype=h_final.dtype)
            pooled = (h_final * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1.0)
            return torch.cat([pooled, macro, w_prev, delta_exec], dim=-1)

    policy_kwargs = {
        "features_extractor_class": _CheckpointFeatureExtractor,
        "features_extractor_kwargs": {
            "temporal_name_local": temporal_name,
            "mixer_name_local": mixer_name,
            "model_cfg_local": model_cfg,
        },
        "net_arch": [128, 128],
    }

    seed = int(payload.get("seed", profile.get("seed", 0)))
    runtime_mode = str(payload.get("run_mode", profile.get("run_mode", "REAL"))).strip().upper()
    sb3_device = _resolve_torch_device(
        runtime_mode=runtime_mode,
        rl_cfg={},
        stage_name="checkpoint_policy_restore",
    )
    if algorithm == "sac":
        model = SAC(
            policy="MultiInputPolicy",
            env=env,
            learning_rate=3e-4,
            buffer_size=32,
            learning_starts=0,
            batch_size=1,
            tau=0.005,
            gamma=0.99,
            train_freq=(1, "step"),
            gradient_steps=1,
            policy_kwargs=policy_kwargs,
            seed=seed,
            device=sb3_device,
            verbose=0,
        )
    elif algorithm == "ppo":
        model = PPO(
            policy="MultiInputPolicy",
            env=env,
            learning_rate=3e-4,
            n_steps=8,
            batch_size=8,
            n_epochs=1,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.0,
            clip_range=0.2,
            policy_kwargs=policy_kwargs,
            seed=seed,
            device=sb3_device,
            verbose=0,
        )
    else:
        raise ValueError(f"Unsupported SB3 algorithm for checkpoint restore: {algorithm}")

    model.policy.load_state_dict(state_dict, strict=True)
    return load_policy(algorithm, checkpoint_path=None, meta={"model": model})


def _build_offline_diffusion_policy_from_checkpoint(
    *,
    algorithm: str,
    checkpoint_path: Path,
    profile: dict[str, Any],
    env: Any,
) -> Any:
    import torch

    from src.rl_agents import get_rl_agent_class

    payload = torch.load(checkpoint_path, map_location=_preferred_torch_device())
    if not isinstance(payload, dict):
        raise RuntimeError(f"Invalid checkpoint payload at {checkpoint_path}: expected dict.")

    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Checkpoint does not contain model_state_dict: {checkpoint_path}")

    variant_signature = str(payload.get("variant", profile.get("variant", ""))).strip()
    temporal_name, mixer_name, _ = _parse_variant_signature(variant_signature)
    model_cfg = payload.get("model_cfg", {})
    if not isinstance(model_cfg, dict):
        model_cfg = {}

    input_features = int(env.observation_space.spaces["x_adj"].shape[-1])
    macro_dim = int(env.observation_space.spaces["macro"].shape[0])
    w_prev_dim = int(env.observation_space.spaces["w_prev"].shape[0])
    action_dim = int(env.action_space.shape[0])

    config = payload.get("config", {})
    if not isinstance(config, dict):
        config = {}

    state_for_shape = state_dict
    nested_policy = state_dict.get("policy_network")
    if isinstance(nested_policy, dict):
        state_for_shape = nested_policy

    hidden_shape = state_for_shape.get("obs_proj.0.weight")
    if hidden_shape is None or hidden_shape.ndim != 2:
        hidden_dim = int(config.get("hidden_dim", 128))
    else:
        hidden_dim = int(hidden_shape.shape[0])

    timestep_embed = state_for_shape.get("timestep_embed.weight")
    if timestep_embed is None or timestep_embed.ndim != 2:
        diffusion_steps = int(config.get("diffusion_steps", 6))
    else:
        diffusion_steps = int(timestep_embed.shape[0] - 1)

    temporal = _build_temporal_encoder(
        temporal_name=temporal_name,
        input_features=input_features,
        model_cfg=model_cfg,
    )
    mixer = _build_cross_asset_mixer(
        mixer_name=mixer_name,
        d_model=int(temporal.output_dim),
        model_cfg=model_cfg,
    )
    normalized_algorithm = _normalize_algorithm_name(algorithm)
    agent_cls = get_rl_agent_class(normalized_algorithm, allow_planned=False)
    init_kwargs: dict[str, Any] = {
        "temporal": temporal,
        "mixer": mixer,
        "macro_dim": macro_dim,
        "w_prev_dim": w_prev_dim,
        "action_dim": action_dim,
        "hidden_dim": hidden_dim,
        "diffusion_steps": diffusion_steps,
        "reward_weight": float(config.get("reward_weight", 1.0)),
        "learning_rate": float(config.get("learning_rate", 1e-3)),
        "weight_decay": float(config.get("weight_decay", 0.0)),
        "device": _preferred_torch_device(),
    }
    if normalized_algorithm in {"diffusion_ql", "dtql"}:
        init_kwargs["gamma"] = float(config.get("gamma", 0.99))
        init_kwargs["tau"] = float(config.get("tau", 0.01))
        init_kwargs["q_weight"] = float(config.get("q_weight", 1.0))
        init_kwargs["bc_weight"] = float(config.get("bc_weight", 1.0))
    if normalized_algorithm == "idql":
        init_kwargs["gamma"] = float(config.get("gamma", 0.99))
        init_kwargs["tau"] = float(config.get("tau", 0.01))
        init_kwargs["expectile"] = float(config.get("expectile", 0.7))
        init_kwargs["temperature"] = float(config.get("temperature", 1.0))
        if config.get("beta") is not None:
            init_kwargs["beta"] = float(config["beta"])
        init_kwargs["weight_clip_enabled"] = bool(config.get("weight_clip_enabled", True))
        init_kwargs["weight_clip_max"] = float(config.get("weight_clip_max", 20.0))
        init_kwargs["utd_ratio"] = int(config.get("utd_ratio", 1))
        if config.get("policy_lr") is not None:
            init_kwargs["policy_lr"] = float(config["policy_lr"])
        if config.get("critic_lr") is not None:
            init_kwargs["critic_lr"] = float(config["critic_lr"])
        if config.get("value_lr") is not None:
            init_kwargs["value_lr"] = float(config["value_lr"])
        if config.get("awr_temperature") is not None:
            init_kwargs["awr_temperature"] = float(config["awr_temperature"])
        if config.get("max_adv_weight") is not None:
            init_kwargs["max_adv_weight"] = float(config["max_adv_weight"])
    if normalized_algorithm == "idql_mid":
        init_kwargs["gamma"] = float(config.get("gamma", 0.99))
        init_kwargs["expectile"] = float(config.get("expectile", 0.7))
        init_kwargs["awr_temperature"] = float(config.get("awr_temperature", 3.0))
        init_kwargs["max_adv_weight"] = float(config.get("max_adv_weight", 100.0))
    if normalized_algorithm == "dtql":
        init_kwargs["trust_region_weight"] = float(config.get("trust_region_weight", 0.5))
        init_kwargs["trust_noise_std"] = float(config.get("trust_noise_std", 0.05))

    agent = agent_cls(**init_kwargs)
    agent.load_state_dict(state_dict)
    return agent


def _load_phase4_track_policy(
    profile: dict[str, Any],
    *,
    env: Any,
) -> tuple[Any, Path]:
    from src.policies import load_policy

    checkpoint_path = _resolve_profile_best_model_path(profile)
    algorithm = _normalize_algorithm_name(str(profile.get("algorithm", "")))
    meta = {
        "env": env,
        "device": "auto",
    }
    try:
        return load_policy(algorithm, checkpoint_path=checkpoint_path, meta=meta), checkpoint_path
    except Exception as exc:
        if algorithm in {"sac", "ppo"}:
            policy = _build_structural_sb3_policy_from_checkpoint(
                algorithm=algorithm,
                checkpoint_path=checkpoint_path,
                profile=profile,
                env=env,
            )
            return policy, checkpoint_path
        if _is_diffusion_algorithm(algorithm):
            policy = _build_offline_diffusion_policy_from_checkpoint(
                algorithm=algorithm,
                checkpoint_path=checkpoint_path,
                profile=profile,
                env=env,
            )
            return policy, checkpoint_path
        raise RuntimeError(
            f"Failed to load policy for algorithm={algorithm!r} checkpoint={checkpoint_path}",
        ) from exc
