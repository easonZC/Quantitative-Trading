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

_OBS_FEATURE_CLIP_VALUE = 20.0


def _resolve_runtime_device(device: str | torch.device | None) -> torch.device:
    if isinstance(device, torch.device):
        return device

    token = "auto" if device is None else str(device).strip().lower()
    if token in {"", "auto", "default"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if token == "gpu":
        token = "cuda"
    if token == "cuda" or token.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")
        return torch.device(token)
    return torch.device(str(device))


class _MaskedObsEncoder(nn.Module):
    def __init__(
        self,
        *,
        temporal: nn.Module,
        mixer: nn.Module,
        d_model: int,
        macro_dim: int,
        w_prev_dim: int,
    ) -> None:
        super().__init__()
        self.temporal = temporal
        self.mixer = mixer
        self.output_dim = int((2 * d_model) + macro_dim + w_prev_dim + w_prev_dim)
        self.output_norm = nn.LayerNorm(self.output_dim)

    def forward(self, observations: Mapping[str, torch.Tensor]) -> torch.Tensor:
        x_adj = torch.nan_to_num(
            observations["x_adj"],
            nan=0.0,
            posinf=_OBS_FEATURE_CLIP_VALUE,
            neginf=-_OBS_FEATURE_CLIP_VALUE,
        ).clamp(-_OBS_FEATURE_CLIP_VALUE, _OBS_FEATURE_CLIP_VALUE)
        tradeable_mask = observations["tradeable_mask"] > 0.5
        macro = torch.nan_to_num(
            observations["macro"],
            nan=0.0,
            posinf=_OBS_FEATURE_CLIP_VALUE,
            neginf=-_OBS_FEATURE_CLIP_VALUE,
        ).clamp(-_OBS_FEATURE_CLIP_VALUE, _OBS_FEATURE_CLIP_VALUE)
        w_prev = observations["w_prev"]
        delta_exec = observations["delta_exec"]

        h_stock = self.temporal(x_adj)
        h_mixed = self.mixer(h_stock, tradeable_mask)
        h_final = torch.cat([h_stock, h_mixed], dim=-1)
        mask_expanded = tradeable_mask.unsqueeze(-1).to(dtype=h_final.dtype)
        pooled = (h_final * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1.0)
        return self.output_norm(torch.cat([pooled, macro, w_prev, delta_exec], dim=-1))


class _DiffusionPolicyNetwork(nn.Module):
    def __init__(
        self,
        *,
        temporal: nn.Module,
        mixer: nn.Module,
        d_model: int,
        macro_dim: int,
        w_prev_dim: int,
        action_dim: int,
        hidden_dim: int,
        diffusion_steps: int,
    ) -> None:
        super().__init__()
        self.diffusion_steps = int(diffusion_steps)
        self.encoder = _MaskedObsEncoder(
            temporal=temporal,
            mixer=mixer,
            d_model=d_model,
            macro_dim=macro_dim,
            w_prev_dim=w_prev_dim,
        )
        obs_dim = int(self.encoder.output_dim)

        self.timestep_embed = nn.Embedding(self.diffusion_steps + 1, hidden_dim)
        self.obs_proj = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.action_proj = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def encode_obs(self, observations: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.encoder(observations)

    def forward(
        self,
        observations: Mapping[str, torch.Tensor],
        noisy_action: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        obs_feat = self.encode_obs(observations)
        t_idx = timesteps.to(dtype=torch.long).clamp(min=0, max=self.diffusion_steps)
        t_embed = self.timestep_embed(t_idx)
        h_obs = self.obs_proj(obs_feat)
        h_action = self.action_proj(noisy_action)
        logits = self.head(torch.cat([h_obs, h_action, t_embed], dim=-1))
        return torch.tanh(logits)


class _TwinCriticNetwork(nn.Module):
    def __init__(
        self,
        *,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        input_dim = int(obs_dim + action_dim)
        self.q1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs_feat: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        qa = torch.cat([obs_feat, actions], dim=-1)
        return self.q1(qa), self.q2(qa)

    def min_q(self, obs_feat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(obs_feat, actions)
        return torch.minimum(q1, q2)


class DiffusionQLAgent(OfflineRLAgent):
    key = "diffusion_ql"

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
        tau: float = 0.01,
        q_weight: float = 1.0,
        bc_weight: float = 1.0,
        device: str | torch.device | None = None,
    ) -> None:
        if not hasattr(temporal, "output_dim"):
            raise ValueError("Temporal encoder must expose output_dim for diffusion agents.")

        self.device = _resolve_runtime_device(device)
        self._use_amp = self.device.type == "cuda"
        self.action_dim = int(action_dim)
        self.diffusion_steps = int(diffusion_steps)
        self.reward_weight = float(reward_weight)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.q_weight = float(q_weight)
        self.bc_weight = float(bc_weight)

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
        self.target_critic = _TwinCriticNetwork(
            obs_dim=obs_dim,
            action_dim=self.action_dim,
            hidden_dim=int(hidden_dim),
        ).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_critic.eval()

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

        self._config: dict[str, Any] = {
            "hidden_dim": int(hidden_dim),
            "diffusion_steps": int(diffusion_steps),
            "reward_weight": float(reward_weight),
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "gamma": float(gamma),
            "tau": float(tau),
            "q_weight": float(q_weight),
            "bc_weight": float(bc_weight),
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
        return (self.bc_weight * bc_loss) - (self.q_weight * q_pi.mean())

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

    def _soft_update_target_critic(self) -> None:
        with torch.no_grad():
            for target_param, param in zip(
                self.target_critic.parameters(),
                self.critic.parameters(),
                strict=True,
            ):
                target_param.data.mul_(1.0 - self.tau).add_(param.data, alpha=self.tau)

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
            raise RuntimeError("Diffusion-QL fit() received zero samples.")

        local_batch_size = max(1, int(batch_size))
        local_epochs = max(1, int(epochs))

        self.policy_network.train()
        self.critic.train()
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

                with torch.no_grad():
                    with self._autocast_context():
                        next_action = self._sample_actions(batch_next_obs, deterministic=True)
                        next_feat = self.policy_network.encode_obs(batch_next_obs)
                        target_q = self.target_critic.min_q(next_feat, next_action)
                        td_target = reward_local + (1.0 - done_local) * self.gamma * target_q

                with self._autocast_context():
                    obs_feat = self.policy_network.encode_obs(batch_obs)
                    q1_pred, q2_pred = self.critic(obs_feat, clean_action)
                    critic_loss = F.mse_loss(q1_pred.float(), td_target.float()) + F.mse_loss(
                        q2_pred.float(),
                        td_target.float(),
                    )

                self.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                self.critic_optimizer.step()

                steps = self._sample_training_timesteps(batch_n)
                with self._autocast_context():
                    alpha = steps.to(dtype=torch.float32).unsqueeze(-1) / float(self.diffusion_steps)
                    noise = torch.randn_like(clean_action)
                    noisy_action = torch.sqrt(1.0 - alpha) * clean_action + torch.sqrt(alpha) * noise
                    pred_action = self.policy_network(batch_obs, noisy_action, steps)

                    sample_weight = 1.0 + self.reward_weight * torch.relu(reward_local)
                    actor_loss = self._actor_objective(
                        observations=batch_obs,
                        clean_action=clean_action,
                        pred_action=pred_action,
                    )
                    weighted_actor_loss = actor_loss * sample_weight.mean()

                self.policy_optimizer.zero_grad(set_to_none=True)
                weighted_actor_loss.backward()
                self.policy_optimizer.step()
                self._soft_update_target_critic()

        self.policy_network.eval()
        self.critic.eval()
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
            raise RuntimeError("Diffusion-QL produced non-finite reconstruction loss.")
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
            "target_critic": self.target_critic.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "policy_network" in state:
            self.policy_network.load_state_dict(dict(state["policy_network"]), strict=True)
            self.critic.load_state_dict(dict(state["critic"]), strict=True)
            self.target_critic.load_state_dict(dict(state["target_critic"]), strict=True)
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
    ) -> "DiffusionQLAgent":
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
                "DiffusionQLAgent.load requires runtime kwargs: " + ", ".join(missing),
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
            device=requested_device,
        )
        agent.load_state_dict(state if isinstance(state, Mapping) else {})
        return agent
