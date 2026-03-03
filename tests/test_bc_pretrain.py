from __future__ import annotations

import numpy as np

from src.train import build_equal_weight_target


def test_build_equal_weight_target_assigns_one_over_n_to_tradeable_assets() -> None:
    tradeable_mask = np.array([1.0, 0.0, 1.0], dtype=np.float32)
    target = build_equal_weight_target(tradeable_mask)

    expected = np.array([0.5, 0.0, 0.5, 0.0], dtype=np.float32)
    np.testing.assert_allclose(target, expected, atol=1e-7)


def test_build_equal_weight_target_falls_back_to_cash_when_no_tradeable_assets() -> None:
    tradeable_mask = np.zeros(3, dtype=np.float32)
    target = build_equal_weight_target(tradeable_mask)

    expected = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    np.testing.assert_allclose(target, expected, atol=1e-7)
