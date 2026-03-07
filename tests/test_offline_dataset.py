from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.data import read_offline_dataset, transitions_to_offline_dataset, write_offline_dataset
from src.rl_agents.diffusion_bc_proxy import DiffusionBCProxyAgent


def _build_transitions(
    *,
    num_samples: int = 5,
    n_assets: int = 3,
    lookback: int = 4,
    feature_dim: int = 5,
    macro_dim: int = 2,
) -> list[tuple[dict[str, np.ndarray], np.ndarray, float, dict[str, np.ndarray], bool, dict[str, Any]]]:
    transitions: list[tuple[dict[str, np.ndarray], np.ndarray, float, dict[str, np.ndarray], bool, dict[str, Any]]] = []
    for idx in range(num_samples):
        obs = {
            "x_adj": np.full((n_assets, lookback, feature_dim), fill_value=idx + 1.0, dtype=np.float32),
            "tradeable_mask": np.asarray([1.0, 1.0, float(idx % 2 == 0)], dtype=np.float32),
            "macro": np.asarray([0.1 * idx, 0.2 * idx], dtype=np.float32),
            "w_prev": np.asarray([0.2, 0.3, 0.4, 0.1], dtype=np.float32),
            "delta_exec": np.asarray([0.0, 0.01, -0.02, 0.01], dtype=np.float32),
        }
        next_obs = {
            "x_adj": obs["x_adj"] + 0.1,
            "tradeable_mask": obs["tradeable_mask"].copy(),
            "macro": obs["macro"] + 0.01,
            "w_prev": obs["w_prev"] * 0.99,
            "delta_exec": np.asarray([0.01, 0.0, 0.0, -0.01], dtype=np.float32),
        }
        action = np.asarray([0.15, -0.1, 0.2, -0.05], dtype=np.float32)
        reward = float(0.01 * (idx + 1))
        done = idx == (num_samples - 1)
        info = {"step": idx, "tag": "offline-dataset"}
        transitions.append((obs, action, reward, next_obs, done, info))
    return transitions


class _TinyTemporal(nn.Module):
    output_dim = 8

    def __init__(self, *, input_features: int) -> None:
        super().__init__()
        self.proj = nn.Linear(input_features, self.output_dim)

    def forward(self, x_adj: torch.Tensor) -> torch.Tensor:
        pooled = x_adj.mean(dim=2)
        return self.proj(pooled)


class _MaskedIdentityMixer(nn.Module):
    def forward(self, h_stock: torch.Tensor, tradeable_mask: torch.Tensor) -> torch.Tensor:
        mask = tradeable_mask.unsqueeze(-1).to(dtype=h_stock.dtype)
        return h_stock * mask


def test_offline_dataset_roundtrip_for_npz_and_parquet(tmp_path: Path) -> None:
    transitions = _build_transitions()
    dataset = transitions_to_offline_dataset(transitions)

    npz_path = tmp_path / "offline_rollout.npz"
    parquet_path = tmp_path / "offline_rollout.parquet"
    write_offline_dataset(dataset, npz_path)
    write_offline_dataset(dataset, parquet_path)

    loaded_npz = read_offline_dataset(npz_path)
    loaded_parquet = read_offline_dataset(parquet_path)

    for loaded in (loaded_npz, loaded_parquet):
        assert loaded["actions"].shape == dataset["actions"].shape
        assert loaded["rewards"].shape == dataset["rewards"].shape
        assert loaded["dones"].shape == dataset["dones"].shape
        assert len(loaded["infos"]) == len(dataset["infos"])
        assert np.allclose(loaded["actions"], dataset["actions"])
        assert np.allclose(loaded["observations"]["x_adj"], dataset["observations"]["x_adj"])
        assert np.allclose(loaded["next_observations"]["w_prev"], dataset["next_observations"]["w_prev"])


def test_diffusion_bc_proxy_fit_reads_dataset_file(tmp_path: Path) -> None:
    transitions = _build_transitions()
    dataset = transitions_to_offline_dataset(transitions)
    dataset_path = tmp_path / "train_dataset.npz"
    write_offline_dataset(dataset, dataset_path)

    temporal = _TinyTemporal(input_features=5)
    mixer = _MaskedIdentityMixer()
    agent = DiffusionBCProxyAgent(
        temporal=temporal,
        mixer=mixer,
        macro_dim=2,
        w_prev_dim=4,
        action_dim=4,
        hidden_dim=16,
        diffusion_steps=2,
        reward_weight=1.0,
        learning_rate=1e-3,
        weight_decay=0.0,
    )
    loss = agent.fit(dataset_path, epochs=1, batch_size=2)
    assert np.isfinite(loss)
