from __future__ import annotations

from contextlib import nullcontext
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.data import read_offline_dataset

from .base import OfflineRLAgent, OfflineRLDataset, Observation, ObservationBatch
from .diffusion_ql import _DiffusionPolicyNetwork, _TwinCriticNetwork, _resolve_runtime_device


class _ValueNetwork(nn.Module):
    def __init__(
        self,
        *,
        obs_dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(int(obs_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, obs_feat: torch.Tensor) -> torch.Tensor:
        return self.network(obs_feat)


class IDQLMidAgent(OfflineRLAgent):
    key = "idql_mid"

    def __init__(
        self,
        *,
        temporal: nn.Module,
        mixer: nn.Module,
        macro_dim: int,
        w_prev_dim: int,
        action_dim: int,
        hidden_dim: int,
        diffusion_steps: int,
        reward_weight: float,
        learning_rate: float,
        weight_decay: float,
        gamma: float = 0.99,
        expectile: float = 0.7,
        awr_temperature: float = 3.0,
        max_adv_weight: float = 100.0,
        device: str | torch.device | None = None,
    ) -> None:
        if not hasattr(temporal, "output_dim"):
            raise ValueError("Temporal encoder must expose output_dim for IDQL.")

        self.device = _resolve_runtime_device(device)
        self._use_amp = self.device.type == "cuda"
        self.action_dim = int(action_dim)
        self.diffusion_steps = int(diffusion_steps)
        self.reward_weight = float(reward_weight)
        self.gamma = float(gamma)
        self.expectile = float(expectile)
        self.awr_temperature = float(awr_temperature)
        self.max_adv_weight = float(max_adv_weight)

        if not (0.0 < self.expectile < 1.0):
            raise ValueError(f"IDQL expectile must be in (0, 1), got {self.expectile}.")

        d_model = int(getattr(temporal, "output_dim"))
        self.policy_network = _DiffusionPolicyNetwork(
            temporal=temporal,
            mixer=mixer,
            d_model=d_model,
            macro_dim=int(macro_dim),
            w_prev_dim=int(w_prev_dim),
            action_dim=self.action_dim,
            hidden_dim=int(hidden_dim),
            diffusion_steps=self.diffusion_steps,
        ).to(self.device)
        obs_dim = int(self.policy_network.encoder.output_dim)
        self.critic = _TwinCriticNetwork(
            obs_dim=obs_dim,
            action_dim=self.action_dim,
            hidden_dim=int(hidden_dim),
        ).to(self.device)
        self.value_network = _ValueNetwork(
            obs_dim=obs_dim,
            hidden_dim=int(hidden_dim),
        ).to(self.device)

        self.policy_optimizer = torch.optim.Adam(
            self.policy_network.parameters(),
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )
        self.value_optimizer = torch.optim.Adam(
            self.value_network.parameters(),
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )

        self._config: dict[str, Any] = {
            "hidden_dim": int(hidden_dim),
            "diffusion_steps": int(diffusion_steps),
            "reward_weight": float(reward_weight),
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "gamma": float(gamma),
            "expectile": float(expectile),
            "awr_temperature": float(awr_temperature),
            "max_adv_weight": float(max_adv_weight),
        }

    def _autocast_context(self):
        if self._use_amp:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _to_tensor_obs(
        self,
        observations: ObservationBatch,
        *,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        target_device = self.device if device is None else torch.device(device)
        return {
            key: torch.as_tensor(np.asarray(value, dtype=np.float32), dtype=torch.float32, device=target_device)
            for key, value in observations.items()
        }

    def _index_obs_batch(
        self,
        observations: Mapping[str, torch.Tensor],
        idx: torch.Tensor,
        *,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        target_device = self.device if device is None else torch.device(device)
        return {
            key: value.index_select(0, idx).to(target_device, non_blocking=True)
            for key, value in observations.items()
        }

    def _sample_training_timesteps(self, batch_n: int) -> torch.Tensor:
        return torch.randint(
            low=1,
            high=self.diffusion_steps + 1,
            size=(batch_n,),
            device=self.device,
        )

    def _sample_actions(
        self,
        observations: Mapping[str, torch.Tensor],
        *,
        deterministic: bool,
    ) -> torch.Tensor:
        if deterministic:
            action = torch.zeros(
                (next(iter(observations.values())).shape[0], self.action_dim),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            action = torch.randn(
                (next(iter(observations.values())).shape[0], self.action_dim),
                dtype=torch.float32,
                device=self.device,
            )
        for step in range(self.diffusion_steps, 0, -1):
            t = torch.full((action.shape[0],), step, dtype=torch.long, device=self.device)
            action = self.policy_network(observations, action, t)
        return action.clamp(-1.0, 1.0)

    def fit(
        self,
        dataset_path: str | Path,
        *,
        epochs: int,
        batch_size: int,
    ) -> float:
        dataset: OfflineRLDataset = read_offline_dataset(dataset_path)
        obs_tensor = self._to_tensor_obs(dataset["observations"], device="cpu")
        next_obs_tensor = self._to_tensor_obs(dataset["next_observations"], device="cpu")
        action_tensor = torch.as_tensor(
            np.asarray(dataset["actions"], dtype=np.float32),
            dtype=torch.float32,
            device="cpu",
        )
        reward_tensor = torch.as_tensor(
            np.asarray(dataset["rewards"], dtype=np.float32),
            dtype=torch.float32,
            device="cpu",
        ).unsqueeze(-1)
        done_tensor = torch.as_tensor(
            np.asarray(dataset["dones"], dtype=np.float32),
            dtype=torch.float32,
            device="cpu",
        ).unsqueeze(-1)

        num_samples = int(action_tensor.shape[0])
        if num_samples <= 0:
            raise RuntimeError("IDQL-mid fit() received zero samples.")

        local_batch_size = max(1, int(batch_size))
        local_epochs = max(1, int(epochs))

        self.policy_network.train()
        self.critic.train()
        self.value_network.train()

        for _ in range(local_epochs):
            permutation = torch.randperm(num_samples, device="cpu")
            for start in range(0, num_samples, local_batch_size):
                idx = permutation[start : start + local_batch_size]
                batch_obs = self._index_obs_batch(obs_tensor, idx)
                batch_next_obs = self._index_obs_batch(next_obs_tensor, idx)
                clean_action = action_tensor.index_select(0, idx).to(self.device, non_blocking=True)
                reward_local = reward_tensor.index_select(0, idx).to(self.device, non_blocking=True)
                done_local = done_tensor.index_select(0, idx).to(self.device, non_blocking=True)
                batch_n = int(clean_action.shape[0])

                with self._autocast_context():
                    obs_feat = self.policy_network.encode_obs(batch_obs)
                    obs_feat_detached = obs_feat.detach()
                with torch.no_grad():
                    with self._autocast_context():
                        next_feat_detached = self.policy_network.encode_obs(batch_next_obs).detach()
                        next_v = self.value_network(next_feat_detached)
                        td_target = reward_local + (1.0 - done_local) * self.gamma * next_v

                with self._autocast_context():
                    q1_pred, q2_pred = self.critic(obs_feat_detached, clean_action)
                    critic_loss = F.mse_loss(q1_pred.float(), td_target.float()) + F.mse_loss(
                        q2_pred.float(),
                        td_target.float(),
                    )
                self.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                self.critic_optimizer.step()

                with torch.no_grad():
                    with self._autocast_context():
                        q_min_detached = self.critic.min_q(obs_feat_detached, clean_action)
                with self._autocast_context():
                    v_pred = self.value_network(obs_feat_detached)
                    diff = q_min_detached - v_pred
                    weight = torch.where(
                        diff > 0.0,
                        torch.full_like(diff, self.expectile),
                        torch.full_like(diff, 1.0 - self.expectile),
                    )
                    value_loss = (weight * diff.pow(2)).mean()
                self.value_optimizer.zero_grad(set_to_none=True)
                value_loss.backward()
                self.value_optimizer.step()

                with self._autocast_context():
                    steps = self._sample_training_timesteps(batch_n)
                    alpha = steps.to(dtype=torch.float32).unsqueeze(-1) / float(self.diffusion_steps)
                    noise = torch.randn_like(clean_action)
                    noisy_action = torch.sqrt(1.0 - alpha) * clean_action + torch.sqrt(alpha) * noise
                    pred_action = self.policy_network(batch_obs, noisy_action, steps)

                with torch.no_grad():
                    with self._autocast_context():
                        q_adv = self.critic.min_q(obs_feat, clean_action)
                        v_adv = self.value_network(obs_feat)
                        adv = q_adv - v_adv
                        awr_weight = torch.exp(self.awr_temperature * adv).clamp(max=self.max_adv_weight)
                        reward_weight = 1.0 + self.reward_weight * torch.relu(reward_local)
                        sample_weight = awr_weight * reward_weight

                with self._autocast_context():
                    bc_error = ((pred_action - clean_action) ** 2).mean(dim=-1, keepdim=True)
                    actor_loss = (sample_weight * bc_error).mean()
                self.policy_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.policy_optimizer.step()

        self.policy_network.eval()
        self.critic.eval()
        self.value_network.eval()

        recon_sq_error = 0.0
        recon_elems = 0
        with torch.no_grad():
            for start in range(0, num_samples, local_batch_size):
                idx = torch.arange(start, min(start + local_batch_size, num_samples), device="cpu")
                batch_obs = self._index_obs_batch(obs_tensor, idx)
                batch_action = action_tensor.index_select(0, idx).to(self.device, non_blocking=True)
                zero_steps = torch.zeros(int(batch_action.shape[0]), dtype=torch.long, device=self.device)
                with self._autocast_context():
                    recon = self.policy_network(batch_obs, batch_action, zero_steps)
                recon_sq_error += float(F.mse_loss(recon.float(), batch_action.float(), reduction="sum").item())
                recon_elems += int(batch_action.numel())
        recon_loss = recon_sq_error / max(1, recon_elems)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        if not np.isfinite(recon_loss):
            raise RuntimeError("IDQL-mid produced non-finite reconstruction loss.")
        return recon_loss

    @torch.no_grad()
    def predict(
        self,
        observation: Observation,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        self.policy_network.eval()
        obs_batch = {
            key: torch.as_tensor(
                np.asarray(value, dtype=np.float32),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)
            for key, value in observation.items()
        }
        action = self._sample_actions(obs_batch, deterministic=deterministic)
        return action.cpu().numpy().astype(np.float32).reshape(-1), None

    def state_dict(self) -> dict[str, Any]:
        return {
            "policy_network": self.policy_network.state_dict(),
            "critic": self.critic.state_dict(),
            "value_network": self.value_network.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "policy_network" in state:
            self.policy_network.load_state_dict(dict(state["policy_network"]), strict=True)
            self.critic.load_state_dict(dict(state["critic"]), strict=True)
            self.value_network.load_state_dict(dict(state["value_network"]), strict=True)
            return
        self.policy_network.load_state_dict(dict(state), strict=True)

    def save(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm": self.key,
                "config": dict(self._config),
                "model_state_dict": self.state_dict(),
            },
            output_path,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        **kwargs: Any,
    ) -> "IDQLMidAgent":
        requested_device = kwargs.get("device")
        payload = torch.load(Path(path), map_location=_resolve_runtime_device(requested_device))
        if not isinstance(payload, dict):
            raise RuntimeError(f"Invalid checkpoint payload at {path}: expected dict.")
        state = payload.get("model_state_dict", payload)
        config = dict(payload.get("config", {}))
        config.update(kwargs.pop("config_overrides", {}))
        required = {"temporal", "mixer", "macro_dim", "w_prev_dim", "action_dim"}
        missing = sorted(required - set(kwargs))
        if missing:
            raise ValueError(
                "IDQLMidAgent.load requires runtime kwargs: " + ", ".join(missing),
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
            expectile=float(config.get("expectile", 0.7)),
            awr_temperature=float(config.get("awr_temperature", 3.0)),
            max_adv_weight=float(config.get("max_adv_weight", 100.0)),
            device=requested_device,
        )
        agent.load_state_dict(state if isinstance(state, Mapping) else {})
        return agent
