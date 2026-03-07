from pathlib import Path

import numpy as np
import pandas as pd

from src.envs import build_pit_masks


def test_build_pit_masks_generates_three_layer_masks(tmp_path: Path) -> None:
    dates = pd.date_range("2024-01-02", periods=5, freq="D")

    constituents = pd.DataFrame(
        {
            "date": [*dates, *dates[1:4]],
            "ticker": ["AAA", "AAA", "AAA", "AAA", "AAA", "BBB", "BBB", "BBB"],
        },
    )
    constituents_path = tmp_path / "sp100_constituents_history.csv"
    constituents.to_csv(constituents_path, index=False)

    universe = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"]})
    universe_path = tmp_path / "sp100_superset_cleaned.csv"
    universe.to_csv(universe_path, index=False)

    ohlcv_dir = tmp_path / "ohlcv"
    ohlcv_dir.mkdir()

    aaa = pd.DataFrame(
        {
            "date": dates,
            "adjOpen": [10, 11, 12, 13, 14],
            "adjHigh": [11, 12, 13, 14, 15],
            "adjLow": [9, 10, 11, 12, 13],
            "adjClose": [10.5, 11.5, 12.5, 13.5, 14.5],
            "adjVolume": [1000, 1000, 1000, 0, 1000],
        },
    )
    aaa.to_csv(ohlcv_dir / "AAA.csv", index=False)

    bbb = pd.DataFrame(
        {
            "date": dates[1:4],
            "adjOpen": [20, 21, 22],
            "adjHigh": [21, 22, 23],
            "adjLow": [19, 20, 21],
            "adjClose": [20.5, np.nan, 22.5],
            "adjVolume": [2000, 2000, 2000],
        },
    )
    bbb.to_csv(ohlcv_dir / "BBB.csv", index=False)

    bundle = build_pit_masks(
        constituents_path=constituents_path,
        ohlcv_dir=ohlcv_dir,
        lookback=2,
        universe_path=universe_path,
    )

    availability = bundle.availability_mask
    assert availability.loc[dates[0], "AAA"]
    assert not availability.loc[dates[0], "BBB"]
    assert availability.loc[dates[2], "BBB"]
    assert not availability["CCC"].any()

    data_valid = bundle.data_valid_mask
    assert data_valid.loc[dates[0], "AAA"]
    assert not data_valid.loc[dates[3], "AAA"]
    assert data_valid.loc[dates[1], "BBB"]
    assert not data_valid.loc[dates[2], "BBB"]
    assert data_valid.loc[dates[3], "BBB"]
    assert not data_valid["CCC"].any()

    min_history = bundle.min_history_mask
    assert not min_history.loc[dates[0], "AAA"]
    assert min_history.loc[dates[1], "AAA"]
    assert min_history.loc[dates[2], "AAA"]
    assert not min_history.loc[dates[3], "AAA"]
    assert not min_history.loc[dates[4], "AAA"]
    assert not min_history["BBB"].any()

    tradeable = bundle.tradeable_mask
    assert tradeable.loc[dates[1], "AAA"]
    assert tradeable.loc[dates[2], "AAA"]
    assert not tradeable.loc[dates[3], "AAA"]
    assert not tradeable["BBB"].any()
    assert not tradeable["CCC"].any()


def test_build_pit_masks_can_skip_data_valid_scan(tmp_path: Path) -> None:
    dates = pd.date_range("2024-01-02", periods=4, freq="D")
    constituents = pd.DataFrame(
        {
            "date": [*dates, *dates[1:]],
            "ticker": ["AAA", "AAA", "AAA", "AAA", "BBB", "BBB", "BBB"],
        },
    )
    constituents_path = tmp_path / "constituents.csv"
    constituents.to_csv(constituents_path, index=False)

    universe_path = tmp_path / "universe.csv"
    pd.DataFrame({"symbol": ["AAA", "BBB"]}).to_csv(universe_path, index=False)

    ohlcv_dir = tmp_path / "ohlcv"
    ohlcv_dir.mkdir()

    bundle = build_pit_masks(
        constituents_path=constituents_path,
        ohlcv_dir=ohlcv_dir,
        lookback=2,
        universe_path=universe_path,
        include_data_valid_mask=False,
    )

    assert bundle.data_valid_mask.to_numpy(dtype=bool).all()
    assert not bundle.min_history_mask.loc[dates[0], "AAA"]
    assert bundle.min_history_mask.loc[dates[1], "AAA"]
    assert not bundle.tradeable_mask.loc[dates[0], "AAA"]
    assert bundle.tradeable_mask.loc[dates[1], "AAA"]
    assert not bundle.tradeable_mask.loc[dates[0], "BBB"]
    assert bundle.tradeable_mask.loc[dates[2], "BBB"]
