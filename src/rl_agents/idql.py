from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .base import OfflineRLAgent, OfflineRLDataset, Observation


class IDQLAgent(OfflineRLAgent):
    key = "idql"

    def fit(
        self,
        dataset: OfflineRLDataset,
        *,
        epochs: int,
        batch_size: int,
    ) -> float:
        _ = dataset, epochs, batch_size
        raise NotImplementedError("IDQLAgent is planned but not implemented yet.")

    def predict(
        self,
        observation: Observation,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        _ = observation, deterministic
        raise NotImplementedError("IDQLAgent is planned but not implemented yet.")

    def state_dict(self) -> dict[str, Any]:
        raise NotImplementedError("IDQLAgent is planned but not implemented yet.")

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        _ = state
        raise NotImplementedError("IDQLAgent is planned but not implemented yet.")

    def save(self, path: str | Path) -> None:
        _ = path
        raise NotImplementedError("IDQLAgent is planned but not implemented yet.")

    @classmethod
    def load(
        cls,
        path: str | Path,
        **kwargs: Any,
    ) -> "IDQLAgent":
        _ = path, kwargs
        raise NotImplementedError("IDQLAgent is planned but not implemented yet.")
