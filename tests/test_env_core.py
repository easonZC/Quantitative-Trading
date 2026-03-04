from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gymnasium")

from src.envs import FeeSchedule, StockEnv


def _build_tiny_dataset(tmp_path: Path) -> dict[str, Path]:
    dates = pd.date_range("2024-01-02", periods=3, freq="D")

    constituents = pd.DataFrame(
        {
            "date": [dates[0], dates[1], dates[2], dates[0], dates[1], dates[2], dates[1], dates[2]],
            "ticker": ["AAA", "AAA", "AAA", "BBB", "BBB", "BBB", "CCC", "CCC"],
        },
    )
    constituents_path = tmp_path / "constituents.csv"
    constituents.to_csv(constituents_path, index=False)

    universe_path = tmp_path / "universe.csv"
    pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"]}).to_csv(universe_path, index=False)

    ohlcv_dir = tmp_path / "ohlcv"
    ohlcv_dir.mkdir()

    aaa = pd.DataFrame(
        {
            "date": dates,
            "adjOpen": [10.0, 12.0, 13.0],
            "adjHigh": [10.5, 12.5, 13.5],
            "adjLow": [9.5, 11.5, 12.5],
            "adjClose": [10.0, 12.0, 13.0],
            "adjVolume": [1000.0, 1200.0, 1300.0],
        },
    )
    aaa.to_csv(ohlcv_dir / "AAA.csv", index=False)

    bbb = pd.DataFrame(
        {
            "date": dates,
            "adjOpen": [20.0, 19.0, 18.0],
            "adjHigh": [20.5, 19.5, 18.5],
            "adjLow": [19.5, 18.5, 17.5],
            "adjClose": [20.0, 19.0, 18.0],
            "adjVolume": [1500.0, 1400.0, 1300.0],
        },
    )
    bbb.to_csv(ohlcv_dir / "BBB.csv", index=False)

    ccc = pd.DataFrame(
        {
            "date": dates,
            "adjOpen": [30.0, 30.5, 31.0],
            "adjHigh": [30.5, 31.0, 31.5],
            "adjLow": [29.5, 30.0, 30.5],
            "adjClose": [30.0, 30.5, 31.0],
            "adjVolume": [500.0, 600.0, 700.0],
        },
    )
    ccc.to_csv(ohlcv_dir / "CCC.csv", index=False)

    macro_path = tmp_path / "macro.csv"
    pd.DataFrame(
        {
            "date": dates,
            "VIX": [12.0, 13.0, 14.0],
            "T10Y2Y": [1.0, 1.1, 1.2],
        },
    ).to_csv(macro_path, index=False)

    snapshot_path = tmp_path / "snapshot_1545.csv"
    pd.DataFrame(
        {
            "date": [*dates, *dates, *dates],
            "symbol": ["AAA", "AAA", "AAA", "BBB", "BBB", "BBB", "CCC", "CCC", "CCC"],
            "open_sofar": [9.0, 9.5, 10.0, 19.0, 18.5, 18.0, 29.0, 29.5, 30.0],
            "high_sofar": [9.5, 10.0, 10.5, 19.5, 19.0, 18.5, 29.5, 30.0, 30.5],
            "low_sofar": [8.5, 9.0, 9.5, 18.5, 18.0, 17.5, 28.5, 29.0, 29.5],
            "close_1545": [11.0, 11.5, 12.0, 17.0, 16.5, 16.0, 31.0, 31.5, 32.0],
            "volume_sofar": [900.0, 950.0, 1000.0, 700.0, 750.0, 800.0, 300.0, 350.0, 400.0],
            "bars_count_sofar": [377] * 9,
        },
    ).to_csv(snapshot_path, index=False)

    exec_path = tmp_path / "exec_sequence.csv"
    pd.DataFrame(
        {
            "date": [dates[0], dates[1], dates[2], dates[0], dates[1], dates[2], dates[0], dates[1], dates[2]],
            "symbol": ["AAA", "AAA", "AAA", "BBB", "BBB", "BBB", "CCC", "CCC", "CCC"],
            "timestamp": [
                "2024-01-02 20:59:00+00:00",
                "2024-01-03 20:59:00+00:00",
                "2024-01-04 20:59:00+00:00",
                "2024-01-02 20:59:00+00:00",
                "2024-01-03 20:59:00+00:00",
                "2024-01-04 20:59:00+00:00",
                "2024-01-02 20:59:00+00:00",
                "2024-01-03 20:59:00+00:00",
                "2024-01-04 20:59:00+00:00",
            ],
            "close": [20.0, 21.0, 22.0, 40.0, 39.0, 38.0, 30.0, 30.5, 31.0],
        },
    ).to_csv(exec_path, index=False)

    return {
        "constituents_path": constituents_path,
        "universe_path": universe_path,
        "ohlcv_dir": ohlcv_dir,
        "macro_path": macro_path,
        "snapshot_path": snapshot_path,
        "exec_path": exec_path,
    }


def test_eod_env_step_returns_gymnasium_tuple_and_updates_nav(tmp_path: Path) -> None:
    paths = _build_tiny_dataset(tmp_path)
    env = StockEnv(
        execution_mode="EOD",
        lookback=2,
        initial_cash=1_000.0,
        ohlcv_dir=paths["ohlcv_dir"],
        macro_path=paths["macro_path"],
        constituents_path=paths["constituents_path"],
        universe_path=paths["universe_path"],
        intraday_snapshot_path=paths["snapshot_path"],
        intraday_exec_path=paths["exec_path"],
        topk=2,
        band_weight=0.0,
        band_notional=0.0,
        min_trade_notional=0.0,
        fee_schedule=FeeSchedule(slippage_bps=100.0, taf_per_share=0.0, taf_min=0.0, taf_max=0.0),
    )

    obs, info = env.reset()
    assert obs["x_adj"].shape == (3, 2, 5)
    assert obs["tradeable_mask"].shape == (3,)
    assert obs["macro"].shape == (2,)
    assert info["execution_mode"] == "EOD"

    action = np.array([1.0, -1.0, -1.0, -1.0], dtype=np.float32)
    next_obs, reward, terminated, truncated, step_info = env.step(action)

    assert isinstance(reward, float)
    assert np.isfinite(reward)
    assert not terminated
    assert not truncated
    assert next_obs["w_prev"].shape == (4,)
    assert np.allclose(next_obs["w_prev"], step_info["w_hard"], atol=1e-6)
    assert step_info["nav"] <= step_info["nav_before_trade"]
    if step_info["turnover_dollar"] > 0.0:
        assert step_info["nav"] < step_info["nav_before_trade"]


def test_intraday_mode_uses_exec_sequence_fill_prices_and_masking(tmp_path: Path) -> None:
    paths = _build_tiny_dataset(tmp_path)
    env = StockEnv(
        execution_mode="INTRADAY",
        lookback=1,
        initial_cash=1_000.0,
        ohlcv_dir=paths["ohlcv_dir"],
        macro_path=paths["macro_path"],
        constituents_path=paths["constituents_path"],
        universe_path=paths["universe_path"],
        intraday_snapshot_path=paths["snapshot_path"],
        intraday_exec_path=paths["exec_path"],
        topk=None,
        min_weight=0.0,
        band_weight=0.0,
        band_notional=0.0,
        min_trade_notional=0.0,
        fee_schedule=FeeSchedule(
            commission_bps=0.0,
            slippage_bps=0.0,
            sec_fee_rate=0.0,
            sec_fee_min=0.0,
            taf_per_share=0.0,
            taf_min=0.0,
            taf_max=0.0,
        ),
    )

    env.reset()
    action = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.float32)
    _, _, _, _, step_info = env.step(action)

    aaa_idx = env.tickers.index("AAA")
    ccc_idx = env.tickers.index("CCC")

    assert step_info["fill_prices"][aaa_idx] == pytest.approx(20.0)
    assert step_info["w_target"][ccc_idx] == pytest.approx(0.0)
    assert not bool(step_info["tradeable_mask"][ccc_idx])


def test_step_omits_large_info_arrays_when_rich_info_disabled(tmp_path: Path) -> None:
    paths = _build_tiny_dataset(tmp_path)
    env = StockEnv(
        execution_mode="EOD",
        lookback=2,
        initial_cash=1_000.0,
        ohlcv_dir=paths["ohlcv_dir"],
        macro_path=paths["macro_path"],
        constituents_path=paths["constituents_path"],
        universe_path=paths["universe_path"],
        intraday_snapshot_path=paths["snapshot_path"],
        intraday_exec_path=paths["exec_path"],
        topk=2,
        band_weight=0.0,
        band_notional=0.0,
        min_trade_notional=0.0,
        rich_info=False,
    )

    env.reset()
    action = np.array([1.0, -1.0, -1.0, -1.0], dtype=np.float32)
    _, _, _, _, step_info = env.step(action)

    assert "nav" in step_info
    assert "turnover_ratio" in step_info
    assert "w_target" not in step_info
    assert "w_hard" not in step_info
    assert "fill_prices" not in step_info
    assert "tradeable_mask" not in step_info
    assert "shares" not in step_info


def test_skip_data_valid_mask_matches_default_tradeable_mask(tmp_path: Path) -> None:
    paths = _build_tiny_dataset(tmp_path)

    bbb_path = paths["ohlcv_dir"] / "BBB.csv"
    bbb = pd.read_csv(bbb_path)
    bbb.loc[1, "adjClose"] = 0.0
    bbb.to_csv(bbb_path, index=False)

    common_kwargs = {
        "execution_mode": "EOD",
        "lookback": 2,
        "initial_cash": 1_000.0,
        "ohlcv_dir": paths["ohlcv_dir"],
        "macro_path": paths["macro_path"],
        "constituents_path": paths["constituents_path"],
        "universe_path": paths["universe_path"],
        "intraday_snapshot_path": paths["snapshot_path"],
        "intraday_exec_path": paths["exec_path"],
        "topk": 2,
        "band_weight": 0.0,
        "band_notional": 0.0,
        "min_trade_notional": 0.0,
    }

    env_default = StockEnv(**common_kwargs, skip_data_valid_mask=False)
    env_fast = StockEnv(**common_kwargs, skip_data_valid_mask=True)

    try:
        np.testing.assert_array_equal(env_default._tradeable, env_fast._tradeable)

        aaa_idx = env_fast.tickers.index("AAA")
        bbb_idx = env_fast.tickers.index("BBB")
        assert not bool(env_fast._tradeable[0, aaa_idx])
        assert bool(env_fast._tradeable[1, aaa_idx])
        assert bool(env_fast._tradeable[2, aaa_idx])
        assert not bool(env_fast._tradeable[0, bbb_idx])
        assert not bool(env_fast._tradeable[1, bbb_idx])
        assert not bool(env_fast._tradeable[2, bbb_idx])
    finally:
        env_default.close()
        env_fast.close()


def test_random_reset_start_respects_min_episode_steps(tmp_path: Path) -> None:
    paths = _build_tiny_dataset(tmp_path)
    env = StockEnv(
        execution_mode="EOD",
        lookback=2,
        initial_cash=1_000.0,
        ohlcv_dir=paths["ohlcv_dir"],
        macro_path=paths["macro_path"],
        constituents_path=paths["constituents_path"],
        universe_path=paths["universe_path"],
        intraday_snapshot_path=paths["snapshot_path"],
        intraday_exec_path=paths["exec_path"],
        topk=2,
        random_reset_start=True,
        min_episode_steps=2,
    )

    _, info_seeded = env.reset(seed=7)
    assert info_seeded["date"] in {env.calendar[0], env.calendar[1]}

    seen_dates = set()
    for _ in range(20):
        _, info = env.reset()
        seen_dates.add(info["date"])
        assert info["date"] in {env.calendar[0], env.calendar[1]}
    assert seen_dates


def test_random_reset_start_rejects_non_positive_min_episode_steps(tmp_path: Path) -> None:
    paths = _build_tiny_dataset(tmp_path)
    with pytest.raises(ValueError, match="min_episode_steps"):
        StockEnv(
            execution_mode="EOD",
            lookback=2,
            initial_cash=1_000.0,
            ohlcv_dir=paths["ohlcv_dir"],
            macro_path=paths["macro_path"],
            constituents_path=paths["constituents_path"],
            universe_path=paths["universe_path"],
            intraday_snapshot_path=paths["snapshot_path"],
            intraday_exec_path=paths["exec_path"],
            topk=2,
            random_reset_start=True,
            min_episode_steps=0,
        )
