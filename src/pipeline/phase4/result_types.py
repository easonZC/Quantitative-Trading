from __future__ import annotations

"""Canonical result dataclasses shared across Phase 4 helpers."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FrictionCandidate:
    k_live: int
    band_weight: float
    band_notional: float
    min_weight: float
    min_trade_notional: float


@dataclass
class FrictionCalibrationResult:
    model_id: str
    variant: str
    algorithm: str
    k_live: int
    band_weight: float
    band_notional: float
    min_weight: float
    min_trade_notional: float
    n_days: int
    avg_orders_per_day: float
    execution_failure_rate: float
    attempted_orders: int
    failed_orders: int
    mean_turnover_ratio: float
    val_sharpe: float
    total_return: float
    max_drawdown: float = 0.0
    fold_id: str = "all"


@dataclass
class FinalBacktestTrackResult:
    track_id: str
    model_id: str
    variant: str
    algorithm: str
    seed: int
    logit_scale: float
    cash_scale: float
    profile_topk: int | None
    k_live: int
    band_weight: float
    band_notional: float
    min_weight: float
    min_trade_notional: float
    n_days: int
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe: float
    max_drawdown: float
    avg_turnover_ratio: float
    avg_orders_per_day: float
    execution_failure_rate: float
    attempted_orders: int
    failed_orders: int
    tracking_error_pct: float
    tracking_passed: bool
    report_path: Path
