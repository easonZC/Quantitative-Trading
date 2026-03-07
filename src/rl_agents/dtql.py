from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .diffusion_ql import DiffusionQLAgent, _resolve_runtime_device


class DTQLAgent(DiffusionQLAgent):
    key = "dtql"

    def __init__(
        self,
        *,
        trust_region_weight: float = 0.5,
        trust_noise_std: float = 0.05,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.trust_region_weight = float(trust_region_weight)
        self.trust_noise_std = float(trust_noise_std)
        self._config["trust_region_weight"] = self.trust_region_weight
        self._config["trust_noise_std"] = self.trust_noise_std

    def _sample_training_timesteps(self, batch_n: int) -> torch.Tensor:
        return torch.ones((batch_n,), dtype=torch.long, device=self.device)

    def _actor_objective(
        self,
        *,
        observations: Mapping[str, torch.Tensor],
        clean_action: torch.Tensor,
        pred_action: torch.Tensor,
    ) -> torch.Tensor:
        obs_feat = self.policy_network.encode_obs(observations)
        q_pi = self.critic.min_q(obs_feat, pred_action)
        bc_loss = F.mse_loss(pred_action, clean_action)
        noisy_reference = (clean_action + self.trust_noise_std * torch.randn_like(clean_action)).clamp(-1.0, 1.0)
        trust_loss = F.mse_loss(pred_action, noisy_reference)
        return (
            self.bc_weight * bc_loss
            + self.trust_region_weight * trust_loss
            - self.q_weight * q_pi.mean()
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        **kwargs: Any,
    ) -> "DTQLAgent":
        requested_device = kwargs.get("device")
        payload = torch.load(Path(path), map_location=_resolve_runtime_device(requested_device))
        if not isinstance(payload, dict):
            raise RuntimeError(f"Invalid checkpoint payload at {path}: expected dict.")
        state = payload.get("model_state_dict", payload)
        if not isinstance(state, Mapping):
            raise RuntimeError(f"Invalid model_state_dict in checkpoint: {path}")
        config = dict(payload.get("config", {}))
        config.update(kwargs.pop("config_overrides", {}))
        required = {"temporal", "mixer", "macro_dim", "w_prev_dim", "action_dim"}
        missing = sorted(required - set(kwargs))
        if missing:
            raise ValueError(
                "DTQLAgent.load requires runtime kwargs: " + ", ".join(missing),
            )
        agent = cls(
            temporal=kwargs["temporal"],
            mixer=kwargs["mixer"],
            macro_dim=int(kwargs["macro_dim"]),
            w_prev_dim=int(kwargs["w_prev_dim"]),
            action_dim=int(kwargs["action_dim"]),
            hidden_dim=int(config.get("hidden_dim", 128)),
            diffusion_steps=int(config.get("diffusion_steps", 6)),
            reward_weight=float(config.get("reward_weight", 1.0)),
            learning_rate=float(config.get("learning_rate", 1e-3)),
            weight_decay=float(config.get("weight_decay", 0.0)),
            gamma=float(config.get("gamma", 0.99)),
            tau=float(config.get("tau", 0.01)),
            q_weight=float(config.get("q_weight", 1.0)),
            bc_weight=float(config.get("bc_weight", 1.0)),
            trust_region_weight=float(config.get("trust_region_weight", 0.5)),
            trust_noise_std=float(config.get("trust_noise_std", 0.05)),
            device=requested_device,
        )
        agent.load_state_dict(state)
        return agent
