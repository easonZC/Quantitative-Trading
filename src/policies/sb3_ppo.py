from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .base import Observation, Policy


class SB3PPOPolicy(Policy):
    algorithm = "ppo"

    def __init__(self, model: Any) -> None:
        self._model = model

    @classmethod
    def load(
        cls,
        checkpoint_path: Path | None,
        meta: Mapping[str, Any] | None = None,
    ) -> "SB3PPOPolicy":
        metadata = dict(meta or {})
        model = metadata.get("model")
        if model is not None:
            return cls(model)
        if checkpoint_path is None:
            raise ValueError("checkpoint_path is required when meta.model is not provided.")

        from stable_baselines3 import PPO

        model = PPO.load(
            str(checkpoint_path),
            env=metadata.get("env"),
            device=str(metadata.get("device", "auto")),
            custom_objects=metadata.get("custom_objects"),
            print_system_info=bool(metadata.get("print_system_info", False)),
        )
        return cls(model)

    def predict(
        self,
        observation: Observation,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        action, _ = self._model.predict(observation, deterministic=deterministic)
        return np.asarray(action, dtype=np.float32).reshape(-1), None
