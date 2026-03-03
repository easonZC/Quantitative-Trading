from __future__ import annotations

import pandas as pd
import pytest

from src.train import build_period_return_comparison, parse_lean_chart_series


def test_parse_lean_chart_series_extracts_equity_and_benchmark() -> None:
    payload = {
        "Charts": {
            "Strategy Equity": {
                "Series": {
                    "Equity": {
                        "Values": [
                            {"x": 1704067200, "y": 100000.0},
                            {"x": 1704153600, "y": 102500.0},
                        ],
                    },
                },
            },
            "Benchmark": {
                "Series": {
                    "Benchmark": {
                        "Values": [
                            {"x": 1704067200, "y": 300.0},
                            {"x": 1704153600, "y": 303.0},
                        ],
                    },
                },
            },
        },
    }

    parsed = parse_lean_chart_series(payload)
    strategy = parsed["strategy"]
    benchmark = parsed["benchmark"]

    assert list(strategy["value"]) == [100000.0, 102500.0]
    assert list(benchmark["value"]) == [300.0, 303.0]
    assert str(strategy["date"].iloc[0].date()) == "2024-01-01"


def test_parse_lean_chart_series_supports_close_fallback() -> None:
    payload = {
        "Charts": {
            "Strategy Equity": {
                "Series": {
                    "Equity": {
                        "Values": [
                            {"x": 1704067200, "close": 100000.0},
                            {"x": 1704153600, "close": 99500.0},
                        ],
                    },
                },
            },
        },
    }

    parsed = parse_lean_chart_series(payload)
    assert list(parsed["strategy"]["value"]) == [100000.0, 99500.0]
    assert parsed["benchmark"].empty


def test_build_period_return_comparison_produces_excess_return() -> None:
    dates = pd.date_range("2025-01-01", periods=6, freq="B")
    curve_df = pd.DataFrame(
        {
            "date": dates,
            "strategy_index": [1.0, 1.03, 1.01, 1.05, 1.07, 1.10],
            "benchmark_index": [1.0, 1.01, 1.00, 1.02, 1.03, 1.04],
        },
    )

    rows = build_period_return_comparison(curve_df, periods=[3, "ALL"])
    assert [row["period"] for row in rows] == ["3D", "ALL"]

    row_3d = rows[0]
    assert row_3d["strategy_return"] > row_3d["benchmark_return"]
    assert row_3d["excess_return"] > 0.0

    row_all = rows[1]
    assert row_all["n_obs"] == 6
    assert row_all["strategy_return"] == pytest.approx(1.10 / 1.0 - 1.0)
