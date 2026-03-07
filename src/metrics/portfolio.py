from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


PortfolioMetricFn = Callable[..., float]
_EPS = 1e-12


def _to_1d_float_array(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        return array
    finite_mask = np.isfinite(array)
    return array[finite_mask]


def total_return(nav_series: Any) -> float:
    nav = _to_1d_float_array(nav_series)
    if nav.size < 2:
        return 0.0
    start_nav = max(float(nav[0]), _EPS)
    end_nav = max(float(nav[-1]), _EPS)
    return float(end_nav / start_nav - 1.0)


def cagr(
    log_returns: Any,
    *,
    trading_days_per_year: float = 252.0,
) -> float:
    returns = _to_1d_float_array(log_returns)
    if returns.size == 0:
        return 0.0
    annual_scale = float(trading_days_per_year) / max(int(returns.size), 1)
    annualized = np.exp(float(returns.sum()) * annual_scale) - 1.0
    if not np.isfinite(annualized):
        return 0.0
    return float(annualized)


def sharpe(
    log_returns: Any,
    *,
    trading_days_per_year: float = 252.0,
    risk_free_rate: float = 0.0,
) -> float:
    returns = _to_1d_float_array(log_returns)
    if returns.size < 2:
        return 0.0
    daily_rf = float(risk_free_rate) / max(float(trading_days_per_year), _EPS)
    excess = returns - daily_rf
    sigma = float(excess.std(ddof=1))
    if sigma <= _EPS:
        return 0.0
    return float(np.sqrt(float(trading_days_per_year)) * float(excess.mean()) / sigma)


def sortino(
    log_returns: Any,
    *,
    trading_days_per_year: float = 252.0,
    risk_free_rate: float = 0.0,
) -> float:
    returns = _to_1d_float_array(log_returns)
    if returns.size == 0:
        return 0.0
    daily_rf = float(risk_free_rate) / max(float(trading_days_per_year), _EPS)
    excess = returns - daily_rf
    downside = np.minimum(excess, 0.0)
    downside_dev = float(np.sqrt(np.mean(np.square(downside))))
    if downside_dev <= _EPS:
        return 0.0
    return float(np.sqrt(float(trading_days_per_year)) * float(excess.mean()) / downside_dev)


def max_drawdown(nav_series: Any) -> float:
    nav = _to_1d_float_array(nav_series)
    if nav.size == 0:
        return 0.0
    running_max = np.maximum.accumulate(np.maximum(nav, _EPS))
    drawdown = 1.0 - (np.maximum(nav, _EPS) / running_max)
    return float(np.nanmax(np.clip(drawdown, 0.0, 1.0)))


def _derive_log_returns(nav_series: Any) -> np.ndarray:
    nav = _to_1d_float_array(nav_series)
    if nav.size < 2:
        return np.asarray([], dtype=np.float64)
    prev_nav = np.maximum(nav[:-1], _EPS)
    next_nav = np.maximum(nav[1:], _EPS)
    return np.log(next_nav / prev_nav)


def compute_portfolio_metrics(
    *,
    nav_series: Any,
    log_returns: Any | None = None,
    trading_days_per_year: float = 252.0,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    returns = _derive_log_returns(nav_series) if log_returns is None else _to_1d_float_array(log_returns)
    return {
        "total_return": total_return(nav_series),
        "cagr": cagr(returns, trading_days_per_year=trading_days_per_year),
        "sharpe": sharpe(
            returns,
            trading_days_per_year=trading_days_per_year,
            risk_free_rate=risk_free_rate,
        ),
        "sortino": sortino(
            returns,
            trading_days_per_year=trading_days_per_year,
            risk_free_rate=risk_free_rate,
        ),
        "max_drawdown": max_drawdown(nav_series),
    }


PORTFOLIO_METRICS: dict[str, PortfolioMetricFn] = {
    "total_return": total_return,
    "cagr": cagr,
    "sharpe": sharpe,
    "sortino": sortino,
    "max_drawdown": max_drawdown,
}

