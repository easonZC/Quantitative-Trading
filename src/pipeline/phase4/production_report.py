from __future__ import annotations

"""Canonical Phase 4 local production report orchestration implementation."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.pipeline.phase4.facade import (
    _build_phase4_lean_chart_points_payload,
    _build_phase4_local_production_markdown_lines,
    _build_phase4_local_production_report_payload,
    _build_phase4_local_production_summary_metrics,
    _build_phase4_local_production_turnover_stats,
    _build_phase4_production_artifacts_payload,
    _compute_max_drawdown,
    _read_ledger_artifact,
    _resolve_artifact_path,
    _resolve_optional_lean_result_path,
    _resolve_phase_b_report_path,
    _write_grouped_bar_chart_svg,
    _write_line_chart_svg,
    build_period_return_comparison,
    parse_lean_chart_series,
)
from src.pipeline.phase4.runtime_helpers import (
    PROJECT_ROOT,
    _build_run_manifest,
    _compute_val_sharpe,
)


def run_production_report(config: dict[str, Any], *, dry_run: bool) -> None:
    seed = int(config.get("seed", 20260303))
    input_cfg = dict(config.get("input", {}))
    report_cfg = dict(config.get("report", {}))
    run_cfg = dict(config.get("run", {}))

    phase_b_report_path = _resolve_phase_b_report_path(input_cfg)
    with phase_b_report_path.open("r", encoding="utf-8") as fp:
        phase_b_payload = json.load(fp) or {}

    track_report_raw = phase_b_payload.get("track_report_path")
    if not track_report_raw:
        raise ValueError(f"Phase-B report does not contain track_report_path: {phase_b_report_path}")
    track_report_path = Path(str(track_report_raw))
    if not track_report_path.is_absolute():
        track_report_path = phase_b_report_path.parent / track_report_path
    if not track_report_path.exists():
        raise FileNotFoundError(f"Phase-B track report does not exist: {track_report_path}")

    with track_report_path.open("r", encoding="utf-8") as fp:
        track_payload = json.load(fp) or {}
    artifacts = dict(track_payload.get("artifacts", {}))

    lean_ledger_path = _resolve_artifact_path(
        artifacts.get("lean_ledger"),
        base_dir=track_report_path.parent,
        label="lean_ledger",
    )
    local_ledger_path = _resolve_artifact_path(
        artifacts.get("local_ledger"),
        base_dir=track_report_path.parent,
        label="local_ledger",
    )

    lean_ledger = _read_ledger_artifact(lean_ledger_path)
    local_ledger = _read_ledger_artifact(local_ledger_path)

    strategy_source = str(report_cfg.get("strategy_source", "lean_ledger")).strip().lower()
    if strategy_source == "local_ledger":
        strategy_frame = local_ledger.copy()
    else:
        strategy_source = "lean_ledger"
        strategy_frame = lean_ledger.copy()

    benchmark_mode = str(report_cfg.get("benchmark_mode", "local_ledger")).strip().lower()
    benchmark_source = "cash"
    benchmark_nav = pd.Series(
        np.full(len(strategy_frame), float(strategy_frame["nav_after_trade"].iloc[0]), dtype=np.float64),
        index=strategy_frame.index,
    )
    optional_lean_benchmark = pd.DataFrame(columns=["date", "value"])
    optional_lean_strategy = pd.DataFrame(columns=["date", "value"])
    lean_result_path: Path | None = None

    if benchmark_mode == "local_ledger":
        benchmark_source = "local_ledger"
        local_by_date = local_ledger.set_index("date")
        benchmark_nav = strategy_frame["date"].map(local_by_date["nav_after_trade"])
        benchmark_nav = benchmark_nav.astype(float).ffill().bfill()
    elif benchmark_mode == "lean_json":
        lean_result_path = _resolve_optional_lean_result_path(input_cfg)
        if lean_result_path is not None:
            with lean_result_path.open("r", encoding="utf-8") as fp:
                lean_result_payload = json.load(fp) or {}
            parsed_series = parse_lean_chart_series(lean_result_payload)
            optional_lean_strategy = parsed_series["strategy"]
            optional_lean_benchmark = parsed_series["benchmark"]
            if not optional_lean_benchmark.empty:
                benchmark_series = optional_lean_benchmark.copy()
                benchmark_series["benchmark_index"] = (
                    benchmark_series["value"] / max(float(benchmark_series["value"].iloc[0]), 1e-12)
                )
                strategy_dates = strategy_frame[["date"]].sort_values("date")
                benchmark_aligned = pd.merge_asof(
                    strategy_dates,
                    benchmark_series[["date", "benchmark_index"]].sort_values("date"),
                    on="date",
                    direction="backward",
                )
                benchmark_aligned["benchmark_index"] = benchmark_aligned["benchmark_index"].ffill().fillna(1.0)
                benchmark_nav = benchmark_aligned["benchmark_index"] * float(strategy_frame["nav_after_trade"].iloc[0])
                benchmark_source = "lean_json_benchmark"
            else:
                benchmark_source = "cash"
                benchmark_nav = pd.Series(
                    np.full(len(strategy_frame), float(strategy_frame["nav_after_trade"].iloc[0]), dtype=np.float64),
                    index=strategy_frame.index,
                )
        else:
            benchmark_source = "cash"
    else:
        benchmark_mode = "cash"

    curve_df = pd.DataFrame(
        {
            "date": strategy_frame["date"],
            "strategy_nav": strategy_frame["nav_after_trade"].astype(float),
            "benchmark_nav": benchmark_nav.astype(float),
        },
    )
    curve_df = curve_df.sort_values("date", kind="mergesort").reset_index(drop=True)
    curve_df["benchmark_nav"] = curve_df["benchmark_nav"].ffill().bfill()
    strategy_start_nav = max(float(curve_df["strategy_nav"].iloc[0]), 1e-12)
    benchmark_start_nav = max(float(curve_df["benchmark_nav"].iloc[0]), 1e-12)
    curve_df["strategy_index"] = curve_df["strategy_nav"] / strategy_start_nav
    curve_df["benchmark_index"] = curve_df["benchmark_nav"] / benchmark_start_nav
    curve_df["excess_index"] = curve_df["strategy_index"] - curve_df["benchmark_index"]

    periods_cfg = report_cfg.get("periods", [5, 20, 60, "YTD", "ALL"])
    periods = list(periods_cfg) if isinstance(periods_cfg, (list, tuple)) else [periods_cfg]
    period_comparison = build_period_return_comparison(curve_df, periods=periods)
    if not period_comparison:
        period_comparison = build_period_return_comparison(curve_df, periods=["ALL"])

    strategy_nav = curve_df["strategy_nav"].to_numpy(dtype=np.float64)
    benchmark_nav_array = curve_df["benchmark_nav"].to_numpy(dtype=np.float64)
    if strategy_nav.size >= 2:
        strategy_log_returns = np.log(
            np.maximum(strategy_nav[1:], 1e-12) / np.maximum(strategy_nav[:-1], 1e-12),
        )
        benchmark_log_returns = np.log(
            np.maximum(benchmark_nav_array[1:], 1e-12) / np.maximum(benchmark_nav_array[:-1], 1e-12),
        )
    else:
        strategy_log_returns = np.asarray([], dtype=np.float64)
        benchmark_log_returns = np.asarray([], dtype=np.float64)

    n_days = int(len(curve_df))
    initial_nav = float(strategy_frame["nav_before_trade"].iloc[0])
    final_nav = float(strategy_nav[-1])
    total_return = final_nav / max(initial_nav, 1e-12) - 1.0
    benchmark_final_nav = float(benchmark_nav_array[-1])
    benchmark_total_return = benchmark_final_nav / max(float(curve_df["benchmark_nav"].iloc[0]), 1e-12) - 1.0
    cagr = float(np.exp(float(strategy_log_returns.sum()) * (252.0 / max(n_days, 1))) - 1.0)
    annualized_volatility = (
        float(np.sqrt(252.0) * float(strategy_log_returns.std(ddof=1)))
        if strategy_log_returns.size >= 2
        else 0.0
    )
    sharpe = _compute_val_sharpe(strategy_log_returns)
    max_drawdown = _compute_max_drawdown(strategy_nav)

    turnover_ratio = strategy_frame["turnover_ratio"].to_numpy(dtype=np.float64)
    fee_ratio = strategy_frame["fee_ratio"].to_numpy(dtype=np.float64)
    total_turnover_dollar = float(strategy_frame["turnover_dollar"].sum())
    total_fees_dollar = float(strategy_frame["fees_dollar"].sum())
    avg_turnover_ratio = float(np.mean(turnover_ratio)) if turnover_ratio.size > 0 else 0.0
    p95_turnover_ratio = float(np.percentile(turnover_ratio, 95)) if turnover_ratio.size > 0 else 0.0
    avg_fee_bps = float(np.mean(fee_ratio) * 10_000.0) if fee_ratio.size > 0 else 0.0
    friction_loss_pct_nav = float(total_fees_dollar / max(initial_nav, 1e-12) * 100.0)
    execution_drag_dollar = float(benchmark_final_nav - final_nav)
    execution_drag_pct = float((benchmark_total_return - total_return) * 100.0)

    turnover_monthly = strategy_frame.copy()
    turnover_monthly["month"] = turnover_monthly["date"].dt.to_period("M").astype(str)
    turnover_monthly_summary = (
        turnover_monthly.groupby("month", as_index=False)
        .agg(
            days=("date", "count"),
            turnover_dollar=("turnover_dollar", "sum"),
            fees_dollar=("fees_dollar", "sum"),
            avg_turnover_ratio=("turnover_ratio", "mean"),
            avg_fee_bps=("fee_ratio", lambda s: float(np.mean(s) * 10_000.0)),
        )
        .sort_values("month", kind="mergesort")
        .reset_index(drop=True)
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/reports")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    equity_curve_csv = run_dir / "production_equity_curve.csv"
    curve_output = curve_df.copy()
    curve_output["date"] = curve_output["date"].dt.strftime("%Y-%m-%d")
    curve_output.to_csv(equity_curve_csv, index=False)

    period_csv = run_dir / "production_period_comparison.csv"
    pd.DataFrame(period_comparison).to_csv(period_csv, index=False)

    turnover_csv = run_dir / "production_turnover_summary.csv"
    turnover_monthly_summary.to_csv(turnover_csv, index=False)

    equity_curve_svg = run_dir / "equity_curve.svg"
    x_labels = curve_df["date"].dt.strftime("%Y-%m-%d").tolist()
    _write_line_chart_svg(
        path=equity_curve_svg,
        title="Production Equity Curve (Strategy vs Benchmark)",
        x_labels=x_labels,
        series_payload=[
            ("Strategy", curve_df["strategy_index"].to_numpy(dtype=np.float64), "#1f77b4"),
            ("Benchmark", curve_df["benchmark_index"].to_numpy(dtype=np.float64), "#ff7f0e"),
        ],
    )

    period_svg = run_dir / "period_benchmark_comparison.svg"
    labels = [str(item["period"]) for item in period_comparison]
    strategy_vals = np.asarray([float(item["strategy_return"]) * 100.0 for item in period_comparison])
    benchmark_vals = np.asarray([float(item["benchmark_return"]) * 100.0 for item in period_comparison])
    _write_grouped_bar_chart_svg(
        path=period_svg,
        title="Period Return Comparison (%)",
        labels=labels,
        strategy_values=strategy_vals,
        benchmark_values=benchmark_vals,
    )

    source_manifest = phase_b_payload.get("manifest", {})
    data_version = str(
        run_cfg.get("data_version", source_manifest.get("data_version", "sp100_phase_b_raw_v1")),
    )
    fee_schedule_id = str(
        run_cfg.get("fee_schedule_id", source_manifest.get("fee_schedule_id", "Moomoo_US_2025_08")),
    )
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_production_report",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
        start_date=curve_df["date"].iloc[0],
        end_date=curve_df["date"].iloc[-1],
    )

    summary_metrics = _build_phase4_local_production_summary_metrics(
        n_days=n_days,
        initial_nav=float(initial_nav),
        final_nav=float(final_nav),
        total_return=float(total_return),
        benchmark_total_return=float(benchmark_total_return),
        cagr=float(cagr),
        annualized_volatility=float(annualized_volatility),
        sharpe=float(sharpe),
        max_drawdown=float(max_drawdown),
    )
    turnover_stats = _build_phase4_local_production_turnover_stats(
        total_turnover_dollar=float(total_turnover_dollar),
        total_fees_dollar=float(total_fees_dollar),
        avg_turnover_ratio=float(avg_turnover_ratio),
        p95_turnover_ratio=float(p95_turnover_ratio),
        avg_daily_fee_bps=float(avg_fee_bps),
        friction_loss_pct_nav=float(friction_loss_pct_nav),
        execution_drag_dollar=float(execution_drag_dollar),
        execution_drag_pct=float(execution_drag_pct),
    )
    artifacts_payload = _build_phase4_production_artifacts_payload(
        equity_curve_csv=str(equity_curve_csv),
        period_comparison_csv=str(period_csv),
        turnover_summary_csv=str(turnover_csv),
        equity_curve_svg=str(equity_curve_svg),
        period_comparison_svg=str(period_svg),
    )
    lean_chart_points = _build_phase4_lean_chart_points_payload(
        strategy_points=int(len(optional_lean_strategy)),
        benchmark_points=int(len(optional_lean_benchmark)),
    )
    source_lean_result_json = None if lean_result_path is None else str(lean_result_path)
    report_payload = _build_phase4_local_production_report_payload(
        manifest=manifest,
        dry_run=bool(dry_run),
        source_phase_b_report=str(phase_b_report_path),
        source_track_report=str(track_report_path),
        source_lean_ledger=str(lean_ledger_path),
        source_local_ledger=str(local_ledger_path),
        source_lean_result_json=source_lean_result_json,
        strategy_source=str(strategy_source),
        benchmark_mode=str(benchmark_mode),
        benchmark_source=str(benchmark_source),
        summary_metrics=summary_metrics,
        turnover_stats=turnover_stats,
        period_comparison=period_comparison,
        artifacts=artifacts_payload,
        phase_b_metrics=dict(phase_b_payload.get("paper_metrics", {})),
        track_metrics=dict(track_payload.get("metrics", {})),
        lean_chart_points=lean_chart_points,
    )

    report_path = run_dir / "production_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    markdown_path = run_dir / "production_report.md"
    markdown_lines = _build_phase4_local_production_markdown_lines(
        source_phase_b_report=str(phase_b_report_path),
        source_track_report=str(track_report_path),
        strategy_source=str(strategy_source),
        benchmark_source=str(benchmark_source),
        summary_metrics=summary_metrics,
        turnover_stats=turnover_stats,
        equity_curve_svg=str(equity_curve_svg),
        period_svg=str(period_svg),
        equity_curve_csv=str(equity_curve_csv),
        turnover_csv=str(turnover_csv),
    )
    markdown_path.write_text("\n".join(markdown_lines), encoding="utf-8")

    print(
        "PRODUCTION_REPORT "
        f"n_days={n_days} "
        f"strategy_total_return={total_return:.6f} "
        f"benchmark_total_return={benchmark_total_return:.6f} "
        f"total_fees_dollar={total_fees_dollar:.6f} "
        f"report={report_path}",
    )
