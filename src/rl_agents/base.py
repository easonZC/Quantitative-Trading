from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np

Observation = Mapping[str, np.ndarray]
ObservationBatch = Mapping[str, np.ndarray]


class OfflineRLAgent(ABC):
    key: str

    @abstractmethod
    def fit(
        self,
        observations: ObservationBatch,
        actions: np.ndarray,
        rewards: np.ndarray,
        *,
        epochs: int,
        batch_size: int,
    ) -> float:
        raise NotImplementedError

    @abstractmethod
    def predict(
        self,
        observation: Observation,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        raise NotImplementedError

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        raise NotImplementedError
