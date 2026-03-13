from __future__ import annotations

import numpy as np

from src.pipeline.phase4_calibration_action import _build_calibration_action


def test_build_calibration_action_smoke() -> None:
    observation = {
        "x_adj": np.ones((2, 4, 5), dtype=np.float32),
        "tradeable_mask": np.asarray([1.0, 0.0], dtype=np.float32),
        "macro": np.asarray([0.2, -0.1], dtype=np.float32),
        "w_prev": np.asarray([0.4, 0.3, 0.3], dtype=np.float32),
    }

    action = _build_calibration_action(
        observation,
        step=3,
        profile_key="model_a|fold_1",
        cash_bias=0.05,
    )

    assert action.shape == (3,)
    assert action.dtype == np.float32
    assert float(action[1]) == -1.0
    assert np.all(action <= 1.0)
    assert np.all(action >= -1.0)
