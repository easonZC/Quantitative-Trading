from __future__ import annotations

from pathlib import Path

from src.train import (
    FinalBacktestTrackResult,
    extract_locked_friction_candidate,
    rank_four_track_results,
)


def _build_result(*, model_id: str, sharpe: float, total_return: float, max_drawdown: float) -> FinalBacktestTrackResult:
    return FinalBacktestTrackResult(
        track_id=f"track_{model_id}",
        model_id=model_id,
        variant="PatchTST-None-EntmaxHard",
        algorithm="sac",
        seed=1,
        logit_scale=5.0,
        cash_scale=1.0,
        profile_topk=15,
        k_live=8,
        band_weight=0.005,
        band_notional=25.0,
        min_weight=0.0,
        min_trade_notional=0.0,
        n_days=100,
        total_return=total_return,
        cagr=0.1,
        annualized_volatility=0.2,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        avg_turnover_ratio=0.05,
        avg_orders_per_day=0.8,
        execution_failure_rate=0.02,
        attempted_orders=10,
        failed_orders=1,
        tracking_error_pct=0.0,
        tracking_passed=True,
        report_path=Path("/tmp/mock_report.json"),
    )


def test_extract_locked_friction_candidate_prefers_best_candidate() -> None:
    payload = {
        "best_candidate": {
            "k_live": 8,
            "band_weight": 0.005,
            "band_notional": 25.0,
            "score": 0.1,
        },
        "aggregate_results": [
            {
                "k_live": 10,
                "band_weight": 0.01,
                "band_notional": 50.0,
            },
        ],
    }

    candidate = extract_locked_friction_candidate(payload)
    assert candidate["k_live"] == 8
    assert candidate["band_weight"] == 0.005
    assert candidate["band_notional"] == 25.0


def test_rank_four_track_results_uses_sharpe_then_total_return() -> None:
    low = _build_result(model_id="low", sharpe=1.0, total_return=0.10, max_drawdown=0.20)
    high = _build_result(model_id="high", sharpe=1.0, total_return=0.15, max_drawdown=0.30)
    top = _build_result(model_id="top", sharpe=1.2, total_return=0.08, max_drawdown=0.15)

    leaderboard = rank_four_track_results([low, high, top])
    assert [item.model_id for item in leaderboard] == ["top", "high", "low"]
