from __future__ import annotations

"""Shared Phase 4 candidate selection and ranking helpers."""

from typing import Any

from src.pipeline.phase4.result_types import (
    FinalBacktestTrackResult,
    FrictionCalibrationResult,
    FrictionCandidate,
)


def build_friction_candidates(
    *,
    k_live_values: list[int],
    rebalance_bands: list[dict[str, Any]],
    min_weight_values: list[float] | None = None,
    min_trade_notional_values: list[float] | None = None,
) -> list[FrictionCandidate]:
    resolved_min_weight_values = (
        [0.0, 0.005, 0.01] if min_weight_values is None else [float(v) for v in min_weight_values]
    )
    resolved_min_trade_notional_values = (
        [0.0, 25.0, 50.0]
        if min_trade_notional_values is None
        else [float(v) for v in min_trade_notional_values]
    )
    if not resolved_min_weight_values:
        raise ValueError("min_weight_values cannot be empty.")
    if not resolved_min_trade_notional_values:
        raise ValueError("min_trade_notional_values cannot be empty.")

    candidates: list[FrictionCandidate] = []
    for raw_k in k_live_values:
        k_live = int(raw_k)
        if k_live < 1:
            raise ValueError(f"K_live must be >= 1, got {raw_k!r}")
        for band_cfg in rebalance_bands:
            band_weight = float(band_cfg.get("band_weight", 0.01))
            band_notional = float(band_cfg.get("band_notional", 50.0))
            if band_weight < 0.0:
                raise ValueError(f"band_weight must be >= 0, got {band_weight}")
            if band_notional < 0.0:
                raise ValueError(f"band_notional must be >= 0, got {band_notional}")
            for raw_min_weight in resolved_min_weight_values:
                min_weight = float(raw_min_weight)
                if min_weight < 0.0:
                    raise ValueError(f"min_weight must be >= 0, got {min_weight}")
                for raw_min_trade_notional in resolved_min_trade_notional_values:
                    min_trade_notional = float(raw_min_trade_notional)
                    if min_trade_notional < 0.0:
                        raise ValueError(
                            "min_trade_notional must be >= 0, "
                            f"got {min_trade_notional}",
                        )
                    candidates.append(
                        FrictionCandidate(
                            k_live=k_live,
                            band_weight=band_weight,
                            band_notional=band_notional,
                            min_weight=min_weight,
                            min_trade_notional=min_trade_notional,
                        ),
                    )
    return candidates


def select_friction_best_candidate(
    results: list[FrictionCalibrationResult],
    *,
    order_weight: float,
    failure_weight: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not results:
        raise ValueError("No friction calibration results to aggregate.")

    grouped: dict[tuple[int, float, float, float, float], dict[str, float]] = {}
    for item in results:
        key = (
            int(item.k_live),
            float(item.band_weight),
            float(item.band_notional),
            float(item.min_weight),
            float(item.min_trade_notional),
        )
        bucket = grouped.setdefault(
            key,
            {
                "k_live": float(item.k_live),
                "band_weight": float(item.band_weight),
                "band_notional": float(item.band_notional),
                "min_weight": float(item.min_weight),
                "min_trade_notional": float(item.min_trade_notional),
                "n_models": 0.0,
                "avg_orders_per_day": 0.0,
                "execution_failure_rate": 0.0,
                "mean_turnover_ratio": 0.0,
                "val_sharpe": 0.0,
                "total_return": 0.0,
                "max_drawdown": 0.0,
                "attempted_orders": 0.0,
                "failed_orders": 0.0,
            },
        )
        bucket["n_models"] += 1.0
        bucket["avg_orders_per_day"] += float(item.avg_orders_per_day)
        bucket["execution_failure_rate"] += float(item.execution_failure_rate)
        bucket["mean_turnover_ratio"] += float(item.mean_turnover_ratio)
        bucket["val_sharpe"] += float(item.val_sharpe)
        bucket["total_return"] += float(item.total_return)
        bucket["max_drawdown"] += float(item.max_drawdown)
        bucket["attempted_orders"] += float(item.attempted_orders)
        bucket["failed_orders"] += float(item.failed_orders)

    aggregates: list[dict[str, Any]] = []
    for bucket in grouped.values():
        n_models = max(int(bucket["n_models"]), 1)
        avg_orders_per_day = float(bucket["avg_orders_per_day"] / n_models)
        execution_failure_rate = float(bucket["execution_failure_rate"] / n_models)
        mean_turnover_ratio = float(bucket["mean_turnover_ratio"] / n_models)
        mean_val_sharpe = float(bucket["val_sharpe"] / n_models)
        mean_total_return = float(bucket["total_return"] / n_models)
        mean_max_drawdown = float(bucket["max_drawdown"] / n_models)
        score = float((order_weight * avg_orders_per_day) + (failure_weight * execution_failure_rate))
        aggregates.append(
            {
                "k_live": int(bucket["k_live"]),
                "band_weight": float(bucket["band_weight"]),
                "band_notional": float(bucket["band_notional"]),
                "min_weight": float(bucket["min_weight"]),
                "min_trade_notional": float(bucket["min_trade_notional"]),
                "n_models": n_models,
                "avg_orders_per_day": avg_orders_per_day,
                "execution_failure_rate": execution_failure_rate,
                "mean_turnover_ratio": mean_turnover_ratio,
                "mean_val_sharpe": mean_val_sharpe,
                "mean_total_return": mean_total_return,
                "mean_max_drawdown": mean_max_drawdown,
                "attempted_orders": int(round(bucket["attempted_orders"])),
                "failed_orders": int(round(bucket["failed_orders"])),
                "return": mean_total_return,
                "sharpe": mean_val_sharpe,
                "max_drawdown": mean_max_drawdown,
                "turnover": mean_turnover_ratio,
                "exec_fail_rate": execution_failure_rate,
                "score": score,
            },
        )

    aggregates.sort(
        key=lambda item: (
            float(item["score"]),
            float(item["execution_failure_rate"]),
            float(item["avg_orders_per_day"]),
            int(item["k_live"]),
            float(item["min_weight"]),
            float(item["min_trade_notional"]),
            -float(item["mean_val_sharpe"]),
        ),
    )
    return aggregates[0], aggregates


def extract_locked_friction_candidate(report_payload: dict[str, Any]) -> dict[str, Any]:
    candidate_raw = report_payload.get("best_candidate")
    if isinstance(candidate_raw, dict) and candidate_raw:
        candidate = candidate_raw
    else:
        aggregate = report_payload.get("aggregate_results", [])
        if not isinstance(aggregate, list) or not aggregate:
            raise ValueError("Friction calibration report does not contain best_candidate.")
        candidate = aggregate[0]

    required = ("k_live", "band_weight", "band_notional")
    missing = [key for key in required if key not in candidate]
    if missing:
        raise ValueError(
            "Friction calibration candidate is missing required fields: "
            f"{', '.join(missing)}",
        )

    min_weight_raw = candidate.get("min_weight")
    min_trade_notional_raw = candidate.get("min_trade_notional")

    return {
        "k_live": int(candidate["k_live"]),
        "band_weight": float(candidate["band_weight"]),
        "band_notional": float(candidate["band_notional"]),
        "min_weight": None if min_weight_raw is None else float(min_weight_raw),
        "min_trade_notional": (
            None if min_trade_notional_raw is None else float(min_trade_notional_raw)
        ),
        "avg_orders_per_day": float(candidate.get("avg_orders_per_day", float("nan"))),
        "execution_failure_rate": float(candidate.get("execution_failure_rate", float("nan"))),
        "score": float(candidate.get("score", float("nan"))),
    }


def rank_four_track_results(results: list[FinalBacktestTrackResult]) -> list[FinalBacktestTrackResult]:
    if not results:
        raise ValueError("No final backtest results available for ranking.")
    return sorted(
        results,
        key=lambda item: (
            float(item.sharpe),
            float(item.total_return),
            -float(item.max_drawdown),
            -float(item.execution_failure_rate),
        ),
        reverse=True,
    )


def select_final_backtest_winner(
    results: list[FinalBacktestTrackResult],
) -> tuple[FinalBacktestTrackResult, list[FinalBacktestTrackResult]]:
    leaderboard = rank_four_track_results(results)
    return leaderboard[0], leaderboard
