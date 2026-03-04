from __future__ import annotations

import numpy as np

from src.metrics import (
    METRIC_DICTIONARY,
    PORTFOLIO_METRICS,
    TRADING_METRICS,
    apply_rank_val_score,
    compute_portfolio_metrics,
    compute_rank_val_scores,
    compute_trading_metrics,
)


def test_portfolio_metrics_dictionary_and_values() -> None:
    nav = np.asarray([100.0, 110.0, 99.0, 108.9], dtype=np.float64)
    log_returns = np.log(nav[1:] / nav[:-1])
    payload = compute_portfolio_metrics(
        nav_series=nav,
        log_returns=log_returns,
        trading_days_per_year=252.0,
    )

    expected_total_return = float(nav[-1] / nav[0] - 1.0)
    expected_cagr = float(np.exp(float(log_returns.sum()) * (252.0 / float(log_returns.size))) - 1.0)
    expected_sharpe = float(np.sqrt(252.0) * float(log_returns.mean()) / float(log_returns.std(ddof=1)))
    downside = np.minimum(log_returns, 0.0)
    expected_sortino = float(
        np.sqrt(252.0) * float(log_returns.mean()) / float(np.sqrt(np.mean(np.square(downside)))),
    )
    expected_max_drawdown = float(np.nanmax(np.clip(1.0 - (nav / np.maximum.accumulate(nav)), 0.0, 1.0)))

    assert set(PORTFOLIO_METRICS) == {"total_return", "cagr", "sharpe", "sortino", "max_drawdown"}
    assert payload["total_return"] == expected_total_return
    assert payload["cagr"] == expected_cagr
    assert payload["sharpe"] == expected_sharpe
    assert payload["sortino"] == expected_sortino
    assert payload["max_drawdown"] == expected_max_drawdown


def test_trading_metrics_dictionary_and_values() -> None:
    turnover_dollar = np.asarray([120.0, 0.0, 80.0], dtype=np.float64)
    nav_before_trade = np.asarray([1000.0, 1000.0, 800.0], dtype=np.float64)
    weights_cash = np.asarray([0.40, 0.55, 0.45], dtype=np.float64)
    costs_total = np.asarray([1.0, 0.0, 0.5], dtype=np.float64)

    payload = compute_trading_metrics(
        turnover_dollar=turnover_dollar,
        nav_before_trade=nav_before_trade,
        weights_cash=weights_cash,
        costs_total=costs_total,
    )

    expected_turnover = float(np.mean(turnover_dollar / nav_before_trade))
    assert set(TRADING_METRICS) == {"turnover", "trade_count", "avg_cash_weight", "costs_summary"}
    assert payload["turnover"] == expected_turnover
    assert payload["trade_count"] == 2
    assert payload["avg_cash_weight"] == float(np.mean(weights_cash))
    assert payload["costs_summary"]["total_costs"] == float(np.sum(costs_total))
    assert payload["costs_summary"]["max_costs"] == float(np.max(costs_total))
    assert payload["costs_summary"]["n_obs"] == float(costs_total.size)


def test_rank_based_val_score_formula() -> None:
    rows = [
        {"trial_id": "A", "sharpe": 1.3, "cagr": 0.22, "max_drawdown": 0.14, "turnover": 0.10},
        {"trial_id": "B", "sharpe": 0.9, "cagr": 0.18, "max_drawdown": 0.05, "turnover": 0.03},
        {"trial_id": "C", "sharpe": 0.7, "cagr": 0.09, "max_drawdown": 0.22, "turnover": 0.20},
    ]
    scores = compute_rank_val_scores(
        rows,
        weights={"sharpe": 2.0, "cagr": 2.0, "max_drawdown": 1.0, "turnover": 1.0},
    )
    assert scores == [8.0, 10.0, 18.0]

    enriched = apply_rank_val_score(
        rows,
        weights={"sharpe": 2.0, "cagr": 2.0, "max_drawdown": 1.0, "turnover": 1.0},
    )
    assert [row["val_score"] for row in enriched] == scores


def test_metric_dictionary_groups() -> None:
    assert set(METRIC_DICTIONARY) == {"portfolio", "trading", "scoring"}
    assert set(METRIC_DICTIONARY["portfolio"]) == set(PORTFOLIO_METRICS)
    assert set(METRIC_DICTIONARY["trading"]) == set(TRADING_METRICS)
    assert "val_score" in METRIC_DICTIONARY["scoring"]

