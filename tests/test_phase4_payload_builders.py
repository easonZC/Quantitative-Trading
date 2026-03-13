from __future__ import annotations

from types import SimpleNamespace

from src.pipeline.phase4_four_track_payloads import (
    build_phase4_four_track_leaderboard_payload,
)
from src.pipeline.phase4_friction_payloads import (
    build_phase4_friction_report_payload,
)
from src.pipeline.phase4_production_payloads import (
    build_phase4_local_production_markdown_lines,
    build_phase4_local_production_report_payload,
    build_phase4_production_artifacts_payload,
    build_phase4_production_summary_metrics,
)
from src.pipeline.phase4_tracking_payloads import (
    build_phase4_track_report_payload,
)


def test_build_phase4_track_report_payload_smoke() -> None:
    payload = build_phase4_track_report_payload(
        manifest={"run_id": "r1"},
        track_id="track_01",
        profile={"model_id": "m1"},
        checkpoint_path="/tmp/model.pth",
        env_kwargs={"topk": 8, "execution_mode": "EOD"},
        use_true_lean=True,
        n_days=10,
        total_return=0.1,
        cagr=0.2,
        annualized_volatility=0.3,
        sharpe=1.2,
        max_drawdown=0.1,
        avg_turnover_ratio=0.05,
        avg_orders_per_day=1.5,
        execution_failure_rate=0.01,
        attempted_orders=12,
        failed_orders=1,
        tracking_threshold_pct=10.0,
        tracking_passed=True,
        tracking_metrics={"max_abs_tracking_error_pct": 3.0},
        artifacts={"local_ledger": "/tmp/local.csv"},
        lean_runtime_state={"lean_root": "/tmp/Lean"},
    )

    assert payload["track_id"] == "track_01"
    assert payload["policy"]["checkpoint_path"] == "/tmp/model.pth"
    assert payload["tracking"]["passed"] is True
    assert payload["execution"]["lean_backend"] == "lean_launcher"
    assert payload["lean_runtime"]["execution_mode"] == "lean_launcher"


def test_build_phase4_friction_report_payload_smoke() -> None:
    payload = build_phase4_friction_report_payload(
        manifest={"run_id": "r2"},
        dry_run=False,
        source_best_models_report="/tmp/best.json",
        start_date="2023-01-03",
        end_date="2023-12-29",
        start_index=0,
        end_index=249,
        max_steps=None,
        order_weight=0.05,
        failure_weight=1.0,
        candidate_grid_size=18,
        model_profiles=[{"model_id": "m1"}],
        best_candidate={"k_live": 8},
        aggregate_results=[{"score": 0.1}],
        per_model_results=[{"model_id": "m1"}],
    )

    assert payload["source_best_models_report"] == "/tmp/best.json"
    assert payload["validation_window"]["n_calendar_days"] == 250
    assert payload["objective"]["order_weight"] == 0.05
    assert payload["candidate_grid_size"] == 18


def test_build_phase4_four_track_leaderboard_payload_smoke() -> None:
    leaderboard = build_phase4_four_track_leaderboard_payload(
        [
            SimpleNamespace(
                track_id="track_01",
                model_id="m1",
                variant="PatchTST-None-EntmaxHard",
                algorithm="sac",
                sharpe=1.5,
                total_return=0.2,
                max_drawdown=0.1,
                tracking_error_pct=2.0,
                report_path="/tmp/track_report.json",
            ),
        ],
    )

    assert leaderboard[0]["rank"] == 1
    assert leaderboard[0]["model_id"] == "m1"
    assert leaderboard[0]["track_report_path"] == "/tmp/track_report.json"


def test_build_phase4_local_production_report_payload_smoke() -> None:
    artifacts = build_phase4_production_artifacts_payload(
        equity_curve_csv="/tmp/equity.csv",
        period_comparison_csv="/tmp/period.csv",
        turnover_summary_csv="/tmp/turnover.csv",
        equity_curve_svg="/tmp/equity.svg",
        period_comparison_svg="/tmp/period.svg",
    )
    summary = build_phase4_production_summary_metrics(
        n_days=20,
        initial_nav=100.0,
        final_nav=110.0,
        total_return=0.1,
        cagr=0.2,
        sharpe=1.1,
        max_drawdown=0.05,
        turnover=0.3,
        total_fees_dollar=2.0,
        benchmark_total_return=0.04,
    )
    payload = build_phase4_local_production_report_payload(
        manifest={"run_id": "r3"},
        dry_run=False,
        source_phase_b_report="/tmp/phase_b.json",
        source_track_report="/tmp/track.json",
        source_lean_ledger="/tmp/lean.csv",
        source_local_ledger="/tmp/local.csv",
        source_lean_result_json=None,
        strategy_source="lean_ledger",
        benchmark_mode="local_ledger",
        benchmark_source="local_ledger",
        summary_metrics=summary,
        turnover_stats={"total_fees_dollar": 2.0, "avg_turnover_ratio": 0.1},
        period_comparison=[{"period": "ALL"}],
        artifacts=artifacts,
        phase_b_metrics={"sharpe": 1.0},
        track_metrics={"n_days": 20},
        lean_chart_points={"strategy": 0, "benchmark": 0},
    )

    assert payload["source_phase_b_report"] == "/tmp/phase_b.json"
    assert payload["benchmark_mode"] == "local_ledger"
    assert payload["artifacts"]["equity_curve_svg"] == "/tmp/equity.svg"
    assert payload["summary_metrics"]["turnover"] == 0.3


def test_build_phase4_local_production_markdown_lines_smoke() -> None:
    lines = build_phase4_local_production_markdown_lines(
        source_phase_b_report="/tmp/phase_b.json",
        source_track_report="/tmp/track.json",
        strategy_source="lean_ledger",
        benchmark_source="local_ledger",
        summary_metrics={
            "total_return": 0.1,
            "benchmark_total_return": 0.05,
            "excess_return": 0.05,
            "sharpe": 1.2,
            "max_drawdown": 0.08,
        },
        turnover_stats={
            "total_fees_dollar": 3.0,
            "avg_turnover_ratio": 0.07,
        },
        equity_curve_svg="/tmp/equity.svg",
        period_svg="/tmp/period.svg",
        equity_curve_csv="/tmp/equity.csv",
        turnover_csv="/tmp/turnover.csv",
    )

    assert lines[0] == "# Production Report"
    assert any("source_phase_b_report" in line for line in lines)
    assert any("total_return" in line for line in lines)
