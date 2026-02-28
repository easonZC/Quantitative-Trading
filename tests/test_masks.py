from datetime import date
from pathlib import Path
import sys

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.envs.masks import (
    PITMaskBuilder,
    build_availability_mask,
    build_data_valid_mask,
    build_min_history_mask,
    combine_tradeable_mask,
)


def _write_constituents_csv(tmp_path):
    path = tmp_path / "constituents.csv"
    path.write_text(
        "\n".join(
            [
                "effective_date,ticker,status",
                "2024-01-01,AAPL,active",
                "2024-01-02,MSFT,active",
                "2024-01-03,AAPL,removed",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_availability_mask_from_constituent_events(tmp_path):
    csv_path = _write_constituents_csv(tmp_path)
    builder = PITMaskBuilder(csv_path)
    events = builder.load_constituent_events()

    trading_days = [
        date(2024, 1, 1),
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
    ]
    slot_map = {0: "AAPL", 1: "MSFT", 2: None}
    mask = build_availability_mask(trading_days, slot_map, events)

    expected = np.array(
        [
            [True, False, False],
            [True, True, False],
            [False, True, False],
            [False, True, False],
        ],
        dtype=bool,
    )
    np.testing.assert_array_equal(mask, expected)


def test_data_valid_and_min_history_masks():
    trading_days = [
        date(2024, 1, 1),
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
    ]
    slot_map = {0: "AAPL", 1: "MSFT"}
    ohlcv_records = [
        {"date": "2024-01-01", "ticker": "AAPL", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
        {"date": "2024-01-02", "ticker": "AAPL", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
        {"date": "2024-01-02", "ticker": "MSFT", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
        {"date": "2024-01-03", "ticker": "AAPL", "open": 1, "high": 1, "low": 1, "close": None, "volume": 1},
        {
            "date": "2024-01-03",
            "ticker": "MSFT",
            "open": 1,
            "high": 1,
            "low": 1,
            "close": 1,
            "volume": 1,
            "is_halted": True,
        },
        {"date": "2024-01-04", "ticker": "AAPL", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
        {"date": "2024-01-04", "ticker": "MSFT", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
    ]

    data_valid = build_data_valid_mask(trading_days, slot_map, ohlcv_records)
    expected_data_valid = np.array(
        [
            [True, False],
            [True, True],
            [False, False],
            [True, True],
        ],
        dtype=bool,
    )
    np.testing.assert_array_equal(data_valid, expected_data_valid)

    min_history = build_min_history_mask(data_valid, lookback=2)
    expected_min_history = np.array(
        [
            [False, False],
            [True, False],
            [False, False],
            [False, False],
        ],
        dtype=bool,
    )
    np.testing.assert_array_equal(min_history, expected_min_history)


def test_builder_build_masks_combines_three_masks(tmp_path):
    csv_path = _write_constituents_csv(tmp_path)
    builder = PITMaskBuilder(csv_path)

    trading_days = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    slot_map = {0: "AAPL", 1: "MSFT"}
    ohlcv_records = [
        {"date": "2024-01-01", "ticker": "AAPL", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
        {"date": "2024-01-02", "ticker": "AAPL", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
        {"date": "2024-01-02", "ticker": "MSFT", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
        {"date": "2024-01-03", "ticker": "MSFT", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
        {"date": "2024-01-04", "ticker": "MSFT", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1},
    ]

    bundle = builder.build_masks(
        trading_days=trading_days,
        slot_map=slot_map,
        lookback=1,
        ohlcv_records=ohlcv_records,
    )
    combined = combine_tradeable_mask(
        bundle.availability_mask, bundle.data_valid_mask, bundle.min_history_mask
    )

    np.testing.assert_array_equal(bundle.tradeable_mask, combined)
