from __future__ import annotations

from typing import Any


def build_phase4_production_artifacts_payload(
    *,
    equity_curve_csv: str,
    period_comparison_csv: str,
    turnover_summary_csv: str,
    equity_curve_svg: str,
    period_comparison_svg: str,
) -> dict[str, Any]:
    return {
        "equity_curve_csv": str(equity_curve_csv),
        "period_comparison_csv": str(period_comparison_csv),
        "turnover_summary_csv": str(turnover_summary_csv),
        "equity_curve_svg": str(equity_curve_svg),
        "period_comparison_svg": str(period_comparison_svg),
    }


def build_phase4_lean_chart_points_payload(
    *,
    strategy_points: int,
    benchmark_points: int,
) -> dict[str, Any]:
    return {
        "strategy": int(strategy_points),
        "benchmark": int(benchmark_points),
    }


def build_phase4_local_production_summary_metrics(
    *,
    n_days: int,
    initial_nav: float,
    final_nav: float,
    total_return: float,
    benchmark_total_return: float,
    cagr: float,
    annualized_volatility: float,
    sharpe: float,
    max_drawdown: float,
) -> dict[str, Any]:
    return {
        "n_days": int(n_days),
        "initial_nav": float(initial_nav),
        "final_nav": float(final_nav),
        "total_return": float(total_return),
        "benchmark_total_return": float(benchmark_total_return),
        "excess_return": float(total_return - benchmark_total_return),
        "cagr": float(cagr),
        "annualized_volatility": float(annualized_volatility),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown),
    }


def build_phase4_local_production_turnover_stats(
    *,
    total_turnover_dollar: float,
    total_fees_dollar: float,
    avg_turnover_ratio: float,
    p95_turnover_ratio: float,
    avg_daily_fee_bps: float,
    friction_loss_pct_nav: float,
    execution_drag_dollar: float,
    execution_drag_pct: float,
) -> dict[str, Any]:
    return {
        "total_turnover_dollar": float(total_turnover_dollar),
        "total_fees_dollar": float(total_fees_dollar),
        "avg_turnover_ratio": float(avg_turnover_ratio),
        "p95_turnover_ratio": float(p95_turnover_ratio),
        "avg_daily_fee_bps": float(avg_daily_fee_bps),
        "friction_loss_pct_nav": float(friction_loss_pct_nav),
        "execution_drag_dollar": float(execution_drag_dollar),
        "execution_drag_pct": float(execution_drag_pct),
    }


def build_phase4_local_production_report_payload(
    *,
    manifest: dict[str, Any],
    dry_run: bool,
    source_phase_b_report: str,
    source_track_report: str,
    source_lean_ledger: str,
    source_local_ledger: str,
    source_lean_result_json: str | None,
    strategy_source: str,
    benchmark_mode: str,
    benchmark_source: str,
    summary_metrics: dict[str, Any],
    turnover_stats: dict[str, Any],
    period_comparison: list[dict[str, Any]],
    artifacts: dict[str, Any],
    phase_b_metrics: dict[str, Any],
    track_metrics: dict[str, Any],
    lean_chart_points: dict[str, Any],
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "source_phase_b_report": str(source_phase_b_report),
        "source_track_report": str(source_track_report),
        "source_lean_ledger": str(source_lean_ledger),
        "source_local_ledger": str(source_local_ledger),
        "source_lean_result_json": None if source_lean_result_json is None else str(source_lean_result_json),
        "strategy_source": str(strategy_source),
        "benchmark_mode": str(benchmark_mode),
        "benchmark_source": str(benchmark_source),
        "summary_metrics": dict(summary_metrics),
        "turnover_stats": dict(turnover_stats),
        "period_comparison": list(period_comparison),
        "artifacts": dict(artifacts),
        "phase_b_metrics": dict(phase_b_metrics),
        "track_metrics": dict(track_metrics),
        "lean_chart_points": dict(lean_chart_points),
    }


def build_phase4_local_production_markdown_lines(
    *,
    source_phase_b_report: str,
    source_track_report: str,
    strategy_source: str,
    benchmark_source: str,
    summary_metrics: dict[str, Any],
    turnover_stats: dict[str, Any],
    equity_curve_svg: str,
    period_svg: str,
    equity_curve_csv: str,
    turnover_csv: str,
) -> list[str]:
    return [
        "# Production Report",
        "",
        f"- source_phase_b_report: `{source_phase_b_report}`",
        f"- source_track_report: `{source_track_report}`",
        f"- strategy_source: `{strategy_source}`",
        f"- benchmark_source: `{benchmark_source}`",
        "",
        "## Metrics",
        "",
        "| metric | value |",
        "| --- | ---: |",
        f"| total_return | {float(summary_metrics['total_return']):.6f} |",
        f"| benchmark_total_return | {float(summary_metrics['benchmark_total_return']):.6f} |",
        f"| excess_return | {float(summary_metrics['excess_return']):.6f} |",
        f"| sharpe | {float(summary_metrics['sharpe']):.6f} |",
        f"| max_drawdown | {float(summary_metrics['max_drawdown']):.6f} |",
        f"| total_fees_dollar | {float(turnover_stats['total_fees_dollar']):.6f} |",
        f"| avg_turnover_ratio | {float(turnover_stats['avg_turnover_ratio']):.6f} |",
        "",
        "## Artifacts",
        "",
        f"- equity curve: `{equity_curve_svg}`",
        f"- period comparison: `{period_svg}`",
        f"- equity curve csv: `{equity_curve_csv}`",
        f"- turnover summary csv: `{turnover_csv}`",
        "",
    ]


def build_phase4_production_summary_metrics(
    *,
    n_days: int,
    initial_nav: float,
    final_nav: float,
    total_return: float,
    cagr: float,
    sharpe: float,
    max_drawdown: float,
    turnover: float,
    total_fees_dollar: float,
    benchmark_total_return: float,
) -> dict[str, Any]:
    return {
        "n_days": int(n_days),
        "initial_nav": float(initial_nav),
        "final_nav": float(final_nav),
        "total_return": float(total_return),
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown),
        "turnover": float(turnover),
        "total_fees_dollar": float(total_fees_dollar),
        "benchmark_total_return": float(benchmark_total_return),
        "excess_return": float(total_return - benchmark_total_return),
    }


def build_phase4_production_turnover_stats(
    *,
    trade_count: int,
    avg_cash_weight: float,
    costs_summary: dict[str, Any],
    benchmark_source: str,
) -> dict[str, Any]:
    return {
        "trade_count": int(trade_count),
        "avg_cash_weight": float(avg_cash_weight),
        "costs_summary": dict(costs_summary),
        "benchmark_source": str(benchmark_source),
    }


def build_phase4_production_report_payload(
    *,
    manifest: dict[str, Any],
    source_four_track_report: str,
    source_lean_ledger: str,
    source_lean_result_json: str | None,
    benchmark_source: str,
    source_lean_execution_mode: str | None,
    summary_metrics: dict[str, Any],
    turnover_stats: dict[str, Any],
    period_comparison: list[dict[str, Any]],
    artifacts: dict[str, Any],
    lean_chart_points: dict[str, Any],
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "run_mode": "REAL",
        "dry_run": False,
        "source_four_track_report": str(source_four_track_report),
        "source_lean_ledger": str(source_lean_ledger),
        "source_lean_result_json": None if source_lean_result_json is None else str(source_lean_result_json),
        "strategy_source": "lean_ledger",
        "benchmark_source": str(benchmark_source),
        "source_lean_execution_mode": None if source_lean_execution_mode in (None, "") else str(source_lean_execution_mode),
        "summary_metrics": dict(summary_metrics),
        "turnover_stats": dict(turnover_stats),
        "period_comparison": list(period_comparison),
        "artifacts": dict(artifacts),
        "lean_chart_points": dict(lean_chart_points),
    }


def build_phase4_production_markdown_lines(
    *,
    source_four_track_report: str,
    source_lean_ledger: str,
    source_lean_result_json: str | None,
    benchmark_source: str,
    summary_metrics: dict[str, Any],
    equity_curve_svg: str,
    period_svg: str,
    equity_curve_csv: str,
    turnover_csv: str,
) -> list[str]:
    return [
        "# Phase 4 REAL Production Report",
        "",
        "- run_mode: `REAL`",
        f"- source_four_track_report: `{source_four_track_report}`",
        f"- source_lean_ledger: `{source_lean_ledger}`",
        f"- source_lean_result_json: `{source_lean_result_json}`" if source_lean_result_json is not None else "- source_lean_result_json: `None`",
        "- strategy_source: `lean_ledger`",
        f"- benchmark_source: `{benchmark_source}`",
        "",
        "## Summary Metrics",
        "",
        "| metric | value |",
        "| --- | ---: |",
        f"| total_return | {float(summary_metrics['total_return']):.6f} |",
        f"| cagr | {float(summary_metrics['cagr']):.6f} |",
        f"| sharpe | {float(summary_metrics['sharpe']):.6f} |",
        f"| max_drawdown | {float(summary_metrics['max_drawdown']):.6f} |",
        f"| turnover | {float(summary_metrics['turnover']):.6f} |",
        f"| total_fees_dollar | {float(summary_metrics['total_fees_dollar']):.6f} |",
        "",
        "## Artifacts",
        "",
        f"- equity curve: `{equity_curve_svg}`",
        f"- period comparison: `{period_svg}`",
        f"- equity curve csv: `{equity_curve_csv}`",
        f"- turnover summary csv: `{turnover_csv}`",
        "",
    ]
