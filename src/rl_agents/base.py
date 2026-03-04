from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from src.data import OfflineRLDataset

Observation = Mapping[str, np.ndarray]
ObservationBatch = Mapping[str, np.ndarray]


class OfflineRLAgent(ABC):
    key: str

    @abstractmethod
    def fit(
        self,
        dataset_path: str | Path,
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

    @abstractmethod
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str | Path) -> None:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(
        cls,
        path: str | Path,
        **kwargs: Any,
    ) -> "OfflineRLAgent":
        raise NotImplementedError
