from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.data import transitions_to_offline_dataset, write_offline_dataset
from src.rl_agents.idql import IDQLAgent


def _build_transitions(
    *,
    num_samples: int = 8,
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
        info = {"step": idx, "tag": "idql-test"}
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


def test_idql_fit_predict_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    dataset = transitions_to_offline_dataset(_build_transitions())
    dataset_path = tmp_path / "idql_dataset.npz"
    write_offline_dataset(dataset, dataset_path)

    temporal = _TinyTemporal(input_features=5)
    mixer = _MaskedIdentityMixer()
    agent = IDQLAgent(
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
        gamma=0.99,
        expectile=0.7,
        awr_temperature=3.0,
        max_adv_weight=100.0,
    )
    loss = agent.fit(dataset_path, epochs=1, batch_size=2)
    assert np.isfinite(loss)

    one_obs = {key: value[0] for key, value in dataset["observations"].items()}
    action, _ = agent.predict(one_obs, deterministic=True)
    assert action.shape == (4,)
    assert np.all(np.isfinite(action))

    ckpt_path = tmp_path / "idql.pt"
    agent.save(ckpt_path)
    reloaded = IDQLAgent.load(
        ckpt_path,
        temporal=_TinyTemporal(input_features=5),
        mixer=_MaskedIdentityMixer(),
        macro_dim=2,
        w_prev_dim=4,
        action_dim=4,
    )
    reloaded_action, _ = reloaded.predict(one_obs, deterministic=True)
    assert reloaded_action.shape == (4,)
    assert np.all(np.isfinite(reloaded_action))
