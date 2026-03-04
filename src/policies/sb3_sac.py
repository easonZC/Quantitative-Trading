from __future__ import annotations

from typing import Any

import numpy as np

from .base import Observation, Policy


class SB3SACPolicy(Policy):
    algorithm = "sac"

    def __init__(self, model: Any) -> None:
        self._model = model

    def predict(
        self,
        observation: Observation,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        action, _ = self._model.predict(observation, deterministic=deterministic)
        return np.asarray(action, dtype=np.float32).reshape(-1), None
