from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.data import read_offline_dataset

from .base import OfflineRLAgent, OfflineRLDataset, Observation, ObservationBatch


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


class _DiffusionBCProxyNetwork(nn.Module):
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
        self.temporal = temporal
        self.mixer = mixer
        self.diffusion_steps = int(diffusion_steps)
        obs_dim = int((2 * d_model) + macro_dim + w_prev_dim + w_prev_dim)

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

    def _encode_obs(self, observations: Mapping[str, torch.Tensor]) -> torch.Tensor:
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

    def forward(
        self,
        observations: Mapping[str, torch.Tensor],
        noisy_action: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        obs_feat = self._encode_obs(observations)
        t_idx = timesteps.to(dtype=torch.long).clamp(min=0, max=self.diffusion_steps)
        t_embed = self.timestep_embed(t_idx)
        h_obs = self.obs_proj(obs_feat)
        h_action = self.action_proj(noisy_action)
        logits = self.head(torch.cat([h_obs, h_action, t_embed], dim=-1))
        return torch.tanh(logits)


class DiffusionBCProxyAgent(OfflineRLAgent):
    key = "diffusion_bc_proxy"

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
        device: str | torch.device | None = None,
    ) -> None:
        if not hasattr(temporal, "output_dim"):
            raise ValueError("Temporal encoder must expose output_dim for diffusion proxy agent.")

        self.device = _resolve_runtime_device(device)
        self.action_dim = int(action_dim)
        self.diffusion_steps = int(diffusion_steps)
        self.reward_weight = float(reward_weight)

        d_model = int(getattr(temporal, "output_dim"))
        self.network = _DiffusionBCProxyNetwork(
            temporal=temporal,
            mixer=mixer,
            d_model=d_model,
            macro_dim=int(macro_dim),
            w_prev_dim=int(w_prev_dim),
            action_dim=self.action_dim,
            hidden_dim=int(hidden_dim),
            diffusion_steps=self.diffusion_steps,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )
        self._config: dict[str, Any] = {
            "hidden_dim": int(hidden_dim),
            "diffusion_steps": int(diffusion_steps),
            "reward_weight": float(reward_weight),
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
        }

    def _to_tensor_obs(self, observations: ObservationBatch) -> dict[str, torch.Tensor]:
        return {
            key: torch.as_tensor(np.asarray(value, dtype=np.float32), dtype=torch.float32, device=self.device)
            for key, value in observations.items()
        }

    def fit(
        self,
        dataset_path: str | Path,
        *,
        epochs: int,
        batch_size: int,
    ) -> float:
        dataset: OfflineRLDataset = read_offline_dataset(dataset_path)
        obs_tensor = self._to_tensor_obs(dataset["observations"])
        action_tensor = torch.as_tensor(
            np.asarray(dataset["actions"], dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        reward_tensor = torch.as_tensor(
            np.asarray(dataset["rewards"], dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )

        num_samples = int(action_tensor.shape[0])
        if num_samples <= 0:
            raise RuntimeError("Diffusion BC proxy fit() received zero samples.")

        local_batch_size = max(1, int(batch_size))
        local_epochs = max(1, int(epochs))

        self.network.train()
        for _ in range(local_epochs):
            permutation = torch.randperm(num_samples, device=self.device)
            for start in range(0, num_samples, local_batch_size):
                idx = permutation[start : start + local_batch_size]
                batch_obs = {key: value[idx] for key, value in obs_tensor.items()}
                clean_action = action_tensor[idx]
                reward_local = reward_tensor[idx]
                batch_n = int(clean_action.shape[0])

                steps = torch.randint(
                    low=1,
                    high=self.diffusion_steps + 1,
                    size=(batch_n,),
                    device=self.device,
                )
                alpha = steps.to(dtype=torch.float32).unsqueeze(-1) / float(self.diffusion_steps)
                noise = torch.randn_like(clean_action)
                noisy_action = torch.sqrt(1.0 - alpha) * clean_action + torch.sqrt(alpha) * noise
                pred_action = self.network(batch_obs, noisy_action, steps)

                sample_weight = 1.0 + self.reward_weight * torch.relu(reward_local).unsqueeze(-1)
                loss = ((pred_action - clean_action) ** 2 * sample_weight).mean()

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()

        self.network.eval()
        with torch.no_grad():
            zero_steps = torch.zeros(num_samples, dtype=torch.long, device=self.device)
            recon = self.network(obs_tensor, action_tensor, zero_steps)
            recon_loss = float(F.mse_loss(recon, action_tensor).item())
        if not np.isfinite(recon_loss):
            raise RuntimeError("Diffusion BC proxy produced non-finite reconstruction loss.")
        return recon_loss

    @torch.no_grad()
    def predict(
        self,
        observation: Observation,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        self.network.eval()
        obs_batch = {
            key: torch.as_tensor(
                np.asarray(value, dtype=np.float32),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)
            for key, value in observation.items()
        }
        if deterministic:
            action = torch.zeros((1, self.action_dim), dtype=torch.float32, device=self.device)
        else:
            action = torch.randn((1, self.action_dim), dtype=torch.float32, device=self.device)

        for step in range(self.diffusion_steps, 0, -1):
            t = torch.full((1,), step, dtype=torch.long, device=self.device)
            action = self.network(obs_batch, action, t)

        action = action.clamp(-1.0, 1.0)
        return action.cpu().numpy().astype(np.float32).reshape(-1), None

    def state_dict(self) -> dict[str, Any]:
        return self.network.state_dict()

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.network.load_state_dict(dict(state), strict=True)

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
    ) -> "DiffusionBCProxyAgent":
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
                "DiffusionBCProxyAgent.load requires runtime kwargs: " + ", ".join(missing),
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
            device=requested_device,
        )
        agent.load_state_dict(state)
        return agent
