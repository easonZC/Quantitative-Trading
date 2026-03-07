from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


TradingMetricFn = Callable[..., Any]
_EPS = 1e-12


def _to_1d_float_array(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        return array
    finite_mask = np.isfinite(array)
    return array[finite_mask]


def turnover(
    turnover_dollar: Any,
    *,
    nav_before_trade: Any | None = None,
) -> float:
    turnover_values = np.abs(_to_1d_float_array(turnover_dollar))
    if turnover_values.size == 0:
        return 0.0
    if nav_before_trade is None:
        return float(np.mean(turnover_values))

    nav_values = np.abs(_to_1d_float_array(nav_before_trade))
    n = min(int(turnover_values.size), int(nav_values.size))
    if n == 0:
        return 0.0
    turnover_ratio = turnover_values[:n] / np.maximum(nav_values[:n], _EPS)
    return float(np.mean(turnover_ratio))


def trade_count(
    turnover_dollar: Any,
    *,
    min_trade_notional: float = 1e-12,
) -> int:
    turnover_values = np.abs(_to_1d_float_array(turnover_dollar))
    if turnover_values.size == 0:
        return 0
    threshold = max(float(min_trade_notional), 0.0)
    return int(np.sum(turnover_values > threshold))


def avg_cash_weight(weights_cash: Any) -> float:
    cash_weights = _to_1d_float_array(weights_cash)
    if cash_weights.size == 0:
        return 0.0
    return float(np.mean(cash_weights))


def costs_summary(costs_total: Any) -> dict[str, float]:
    costs = np.abs(_to_1d_float_array(costs_total))
    if costs.size == 0:
        return {
            "total_costs": 0.0,
            "mean_costs": 0.0,
            "median_costs": 0.0,
            "p95_costs": 0.0,
            "max_costs": 0.0,
            "n_obs": 0.0,
        }
    return {
        "total_costs": float(np.sum(costs)),
        "mean_costs": float(np.mean(costs)),
        "median_costs": float(np.median(costs)),
        "p95_costs": float(np.percentile(costs, 95)),
        "max_costs": float(np.max(costs)),
        "n_obs": float(costs.size),
    }


def compute_trading_metrics(
    *,
    turnover_dollar: Any,
    weights_cash: Any,
    costs_total: Any,
    nav_before_trade: Any | None = None,
    min_trade_notional: float = 1e-12,
) -> dict[str, Any]:
    return {
        "turnover": turnover(turnover_dollar, nav_before_trade=nav_before_trade),
        "trade_count": trade_count(turnover_dollar, min_trade_notional=min_trade_notional),
        "avg_cash_weight": avg_cash_weight(weights_cash),
        "costs_summary": costs_summary(costs_total),
    }


TRADING_METRICS: dict[str, TradingMetricFn] = {
    "turnover": turnover,
    "trade_count": trade_count,
    "avg_cash_weight": avg_cash_weight,
    "costs_summary": costs_summary,
}

