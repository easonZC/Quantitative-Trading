from __future__ import annotations

import numpy as np
import pytest

from src.envs.stock_env import _sparse_simplex


@pytest.mark.parametrize("mode", ["softmax", "sparsemax", "entmax15"])
def test_sparse_simplex_modes_return_valid_distribution(mode: str) -> None:
    logits = np.array([0.3, -0.2, 1.4, -1.5], dtype=np.float64)
    weights = _sparse_simplex(logits, mode=mode)
    assert weights.shape == logits.shape
    assert np.all(np.isfinite(weights))
    assert np.all(weights >= -1e-12)
    assert float(weights.sum()) == pytest.approx(1.0, abs=1e-8)


def test_sparsemax_mode_returns_sparse_distribution_for_peaked_logits() -> None:
    logits = np.array([10.0, 1.0, -5.0, -8.0], dtype=np.float64)
    weights = _sparse_simplex(logits, mode="sparsemax")
    assert float(weights.sum()) == pytest.approx(1.0, abs=1e-8)
    assert np.count_nonzero(weights > 1e-12) <= 2
    assert weights[0] > 0.99


def test_sparse_simplex_handles_non_finite_logits() -> None:
    logits = np.array([np.nan, np.inf, -np.inf, 0.5], dtype=np.float64)
    weights = _sparse_simplex(logits, mode="softmax")
    assert np.all(np.isfinite(weights))
    assert float(weights.sum()) == pytest.approx(1.0, abs=1e-8)


def test_sparse_simplex_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported simplex_mode"):
        _sparse_simplex(np.array([0.0, 1.0]), mode="unknown")
