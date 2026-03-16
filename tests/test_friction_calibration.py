from __future__ import annotations

from src.train import (
    FrictionCalibrationResult,
    build_friction_candidates,
    select_friction_best_candidate,
)


def test_build_friction_candidates_expands_k_and_band_grid() -> None:
    candidates = build_friction_candidates(
        k_live_values=[8, 12],
        rebalance_bands=[
            {"band_weight": 0.005, "band_notional": 25.0},
            {"band_weight": 0.01, "band_notional": 50.0},
        ],
        min_weight_values=[0.0],
        min_trade_notional_values=[0.0],
    )

    assert len(candidates) == 4
    assert candidates[0].k_live == 8
    assert candidates[0].band_weight == 0.005
    assert candidates[-1].k_live == 12
    assert candidates[-1].band_notional == 50.0


def test_select_friction_best_candidate_prefers_lower_score_then_lower_k() -> None:
    results = [
        FrictionCalibrationResult(
            model_id="m1",
            variant="TCN-DeepSets-EntmaxHard",
            algorithm="sac",
            k_live=12,
            band_weight=0.01,
            band_notional=50.0,
            min_weight=0.0,
            min_trade_notional=0.0,
            n_days=10,
            avg_orders_per_day=2.0,
            execution_failure_rate=0.05,
            attempted_orders=20,
            failed_orders=1,
            mean_turnover_ratio=0.2,
            val_sharpe=1.0,
            total_return=0.01,
        ),
        FrictionCalibrationResult(
            model_id="m2",
            variant="PatchTST-None-EntmaxHard",
            algorithm="ppo",
            k_live=12,
            band_weight=0.01,
            band_notional=50.0,
            min_weight=0.0,
            min_trade_notional=0.0,
            n_days=10,
            avg_orders_per_day=2.0,
            execution_failure_rate=0.05,
            attempted_orders=20,
            failed_orders=1,
            mean_turnover_ratio=0.2,
            val_sharpe=0.9,
            total_return=0.01,
        ),
        FrictionCalibrationResult(
            model_id="m1",
            variant="TCN-DeepSets-EntmaxHard",
            algorithm="sac",
            k_live=8,
            band_weight=0.01,
            band_notional=50.0,
            min_weight=0.0,
            min_trade_notional=0.0,
            n_days=10,
            avg_orders_per_day=2.0,
            execution_failure_rate=0.05,
            attempted_orders=20,
            failed_orders=1,
            mean_turnover_ratio=0.2,
            val_sharpe=0.8,
            total_return=0.01,
        ),
        FrictionCalibrationResult(
            model_id="m2",
            variant="PatchTST-None-EntmaxHard",
            algorithm="ppo",
            k_live=8,
            band_weight=0.01,
            band_notional=50.0,
            min_weight=0.0,
            min_trade_notional=0.0,
            n_days=10,
            avg_orders_per_day=2.0,
            execution_failure_rate=0.05,
            attempted_orders=20,
            failed_orders=1,
            mean_turnover_ratio=0.2,
            val_sharpe=0.7,
            total_return=0.01,
        ),
    ]

    best, aggregates = select_friction_best_candidate(
        results,
        order_weight=0.05,
        failure_weight=1.0,
    )

    assert len(aggregates) == 2
    assert best["k_live"] == 8
    assert best["score"] == aggregates[0]["score"]
