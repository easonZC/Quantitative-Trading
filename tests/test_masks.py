import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.envs.masks import build_pit_mask_bundle, load_membership_history


def _write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_load_membership_history_csv_normalizes_and_deduplicates(tmp_path):
    membership_path = tmp_path / "membership.csv"
    _write_csv(
        membership_path,
        ["date", "ticker"],
        [
            {"date": "2024-01-01 00:00:00+00:00", "ticker": "aaa"},
            {"date": "2024-01-01", "ticker": "AAA"},
            {"date": "2024-01-02", "ticker": "bbb"},
        ],
    )

    records = load_membership_history(membership_path)

    assert records == [("2024-01-01", "AAA"), ("2024-01-02", "BBB")]


def test_build_pit_mask_bundle_generates_three_layer_masks(tmp_path):
    membership_path = tmp_path / "membership.csv"
    _write_csv(
        membership_path,
        ["date", "ticker"],
        [
            {"date": "2024-01-01", "ticker": "AAA"},
            {"date": "2024-01-02", "ticker": "AAA"},
            {"date": "2024-01-02", "ticker": "BBB"},
            {"date": "2024-01-03", "ticker": "BBB"},
        ],
    )

    ohlcv_dir = tmp_path / "ohlcv"
    ohlcv_dir.mkdir()

    _write_csv(
        ohlcv_dir / "AAA.csv",
        ["date", "open", "high", "low", "close", "volume"],
        [
            {"date": "2024-01-01", "open": "1", "high": "2", "low": "1", "close": "2", "volume": "10"},
            {"date": "2024-01-02", "open": "1", "high": "2", "low": "1", "close": "2", "volume": "10"},
            {"date": "2024-01-03", "open": "1", "high": "2", "low": "1", "close": "2", "volume": "10"},
        ],
    )

    _write_csv(
        ohlcv_dir / "BBB.csv",
        ["date", "open", "high", "low", "close", "volume"],
        [
            {"date": "2024-01-02", "open": "1", "high": "2", "low": "1", "close": "2", "volume": "10"},
            {"date": "2024-01-03", "open": "1", "high": "2", "low": "1", "close": "", "volume": "10"},
        ],
    )

    bundle = build_pit_mask_bundle(
        membership_path=membership_path,
        ohlcv_dir=ohlcv_dir,
        min_history=2,
    )

    assert bundle.dates == ["2024-01-01", "2024-01-02", "2024-01-03"]
    assert bundle.tickers == ["AAA", "BBB"]

    np.testing.assert_array_equal(
        bundle.availability_mask,
        np.array(
            [
                [True, False],
                [True, True],
                [False, True],
            ],
            dtype=bool,
        ),
    )

    np.testing.assert_array_equal(
        bundle.data_valid_mask,
        np.array(
            [
                [True, False],
                [True, True],
                [True, False],
            ],
            dtype=bool,
        ),
    )

    np.testing.assert_array_equal(
        bundle.min_history_mask,
        np.array(
            [
                [False, False],
                [True, False],
                [True, False],
            ],
            dtype=bool,
        ),
    )

    np.testing.assert_array_equal(
        bundle.tradeable_mask,
        np.array(
            [
                [False, False],
                [True, False],
                [False, False],
            ],
            dtype=bool,
        ),
    )
