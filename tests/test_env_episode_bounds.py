from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gymnasium")

from src.envs import FeeSchedule, StockEnv
from src.train import _create_tiny_dataset


def _build_env_kwargs(paths: dict[str, Path]) -> dict[str, object]:
    return {
        "execution_mode": "EOD",
        "lookback": 3,
        "initial_cash": 1_000.0,
        "ohlcv_dir": paths["ohlcv_dir"],
        "macro_path": paths["macro_path"],
        "constituents_path": paths["constituents_path"],
        "universe_path": paths["universe_path"],
        "intraday_snapshot_path": paths["snapshot_path"],
        "intraday_exec_path": paths["exec_path"],
        "topk": 2,
        "min_weight": 0.0,
        "band_weight": 0.0,
        "band_notional": 0.0,
        "min_trade_notional": 0.0,
        "fee_schedule": FeeSchedule(
            commission_bps=0.0,
            slippage_bps=0.0,
            sec_fee_rate=0.0,
            sec_fee_min=0.0,
            taf_per_share=0.0,
            taf_min=0.0,
            taf_max=0.0,
        ),
    }


def test_episode_bounds_limit_rewards_to_episode_window(tmp_path: Path) -> None:
    paths = _create_tiny_dataset(tmp_path, num_days=8, start_date="2024-01-02")
    base_env_kwargs = _build_env_kwargs(paths)

    full_env = StockEnv(**base_env_kwargs)
    calendar = full_env.calendar
    episode_start_date = str(calendar[3].date())
    episode_end_date = str(calendar[5].date())

    full_obs, _ = full_env.reset(options={"start_index": 3})

    bounded_env = StockEnv(
        **base_env_kwargs,
        episode_start_date=episode_start_date,
        episode_end_date=episode_end_date,
    )
    obs, info = bounded_env.reset()

    assert bounded_env.num_steps == 3
    assert pd.Timestamp(info["date"]) == calendar[3]
    np.testing.assert_allclose(obs["x_adj"], full_obs["x_adj"], rtol=0.0, atol=1e-6)

    action = np.array([0.8, 0.4, -0.2, -0.8], dtype=np.float32)
    step_dates: list[pd.Timestamp] = []
    rewards: list[float] = []
    terminated = False

    while not terminated:
        _, reward, terminated, truncated, step_info = bounded_env.step(action)
        assert not truncated
        step_dates.append(pd.Timestamp(step_info["date"]))
        rewards.append(reward)

    assert step_dates == [calendar[3], calendar[4], calendar[5]]
    assert np.all(np.isfinite(np.asarray(rewards, dtype=np.float64)))

    with pytest.raises(RuntimeError, match="Episode already finished"):
        bounded_env.step(action)
