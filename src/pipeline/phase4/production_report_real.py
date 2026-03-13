from __future__ import annotations

"""Canonical Phase 4 REAL production report orchestration implementation."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.canonical_layers import (
    sync_promoted_artifact_metadata,
    write_experiment_phase_index,
    write_experiment_run_metadata,
)
from src.pipeline.phase4.facade import (
    _build_phase4_lean_chart_points_payload,
    _build_phase4_production_artifacts_payload,
    _build_phase4_production_markdown_lines,
    _build_phase4_production_report_payload,
    _build_phase4_production_summary_metrics,
    _build_phase4_production_turnover_stats,
    _read_ledger_artifact,
    _resolve_artifact_path,
    _resolve_four_track_report_path,
    _resolve_optional_lean_result_path,
    _write_grouped_bar_chart_svg,
    _write_line_chart_svg,
    build_period_return_comparison,
    parse_lean_chart_series,
)
from src.pipeline.phase4.runtime_helpers import (
    PROJECT_ROOT,
    _build_run_manifest,
    _resolve_run_mode,
)


def run_phase4_production_report_real(config: dict[str, Any], *, dry_run: bool) -> None:
    if dry_run:
        raise ValueError("phase4_production_report_real forbids --dry-run; run REAL only.")

    runtime_mode = _resolve_run_mode(config, dry_run=bool(dry_run))
    if runtime_mode != "REAL":
        raise ValueError(
            "phase4_production_report_real requires run_mode=REAL and env.use_tiny_data=false.",
        )

    from src.metrics import compute_portfolio_metrics, compute_trading_metrics

    seed = int(config.get("seed", 20260304))
    input_cfg = dict(config.get("input", {}))
    report_cfg = dict(config.get("report", {}))
    run_cfg = dict(config.get("run", {}))

    four_track_report_path = _resolve_four_track_report_path(input_cfg)
    with four_track_report_path.open("r", encoding="utf-8") as fp:
        track_payload = json.load(fp) or {}

    source_manifest = track_payload.get("manifest", {})
    if not isinstance(source_manifest, dict):
        source_manifest = {}
    source_run_mode = str(
        source_manifest.get("run_mode", track_payload.get("run_mode", "")),
    ).strip().upper()
    if source_run_mode != "REAL":
        raise ValueError(
            "phase4_production_report_real requires four_track report manifest.run_mode=REAL; "
            f"got {source_run_mode or '<missing>'}.",
        )
    lean_runtime_payload = track_payload.get("lean_runtime", {})
    if not isinstance(lean_runtime_payload, dict):
        lean_runtime_payload = {}
    source_execution_mode = str(lean_runtime_payload.get("execution_mode", "")).strip().lower()
    if source_execution_mode == "proxy_ledger_replay":
        raise ValueError(
            "phase4_production_report_real forbids source four_track report generated with "
            "lean_runtime.execution_mode=proxy_ledger_replay.",
        )

    lean_ledger_raw = track_payload.get("source_lean_ledger")
    if lean_ledger_raw is None:
        artifacts = track_payload.get("artifacts", {})
        if isinstance(artifacts, dict):
            lean_ledger_raw = artifacts.get("source_lean_ledger", artifacts.get("lean_ledger"))
    lean_ledger_path = _resolve_artifact_path(
        lean_ledger_raw,
        base_dir=four_track_report_path.parent,
        label="source_lean_ledger",
    )
    lean_ledger = _read_ledger_artifact(lean_ledger_path)
    if lean_ledger.empty:
        raise RuntimeError(f"LEAN ledger is empty: {lean_ledger_path}")

    strategy_frame = lean_ledger.copy()
    strategy_frame["date"] = pd.to_datetime(strategy_frame["date"]).dt.normalize()
    strategy_frame = strategy_frame.sort_values("date", kind="mergesort")
    strategy_frame = strategy_frame.drop_duplicates("date", keep="last").reset_index(drop=True)
    if strategy_frame.empty:
        raise RuntimeError(f"LEAN ledger has no usable rows after normalization: {lean_ledger_path}")

    strategy_nav = strategy_frame["nav"].astype(float)
    benchmark_nav = strategy_nav.copy()
    benchmark_source = "lean_ledger_strategy"
    optional_lean_strategy = pd.DataFrame(columns=["date", "value"])
    optional_lean_benchmark = pd.DataFrame(columns=["date", "value"])
    lean_result_path = _resolve_optional_lean_result_path(input_cfg)

    if lean_result_path is not None:
        with lean_result_path.open("r", encoding="utf-8") as fp:
            lean_result_payload = json.load(fp) or {}
        parsed_series = parse_lean_chart_series(lean_result_payload)
        optional_lean_strategy = parsed_series["strategy"]
        optional_lean_benchmark = parsed_series["benchmark"]
        if not optional_lean_benchmark.empty:
            benchmark_series = optional_lean_benchmark.copy()
            benchmark_series["date"] = (
                pd.to_datetime(benchmark_series["date"]).dt.normalize().astype("datetime64[ns]")
            )
            benchmark_series["benchmark_index"] = (
                benchmark_series["value"] / max(float(benchmark_series["value"].iloc[0]), 1e-12)
            )
            strategy_dates = strategy_frame[["date"]].sort_values("date")
            strategy_dates["date"] = (
                pd.to_datetime(strategy_dates["date"]).dt.normalize().astype("datetime64[ns]")
            )
            benchmark_aligned = pd.merge_asof(
                strategy_dates,
                benchmark_series[["date", "benchmark_index"]].sort_values("date"),
                on="date",
                direction="backward",
            )
            benchmark_aligned["benchmark_index"] = benchmark_aligned["benchmark_index"].ffill().fillna(1.0)
            benchmark_nav = benchmark_aligned["benchmark_index"] * max(float(strategy_nav.iloc[0]), 1e-12)
            benchmark_source = "lean_json_benchmark"

    curve_df = pd.DataFrame(
        {
            "date": strategy_frame["date"],
            "strategy_nav": strategy_nav.astype(float),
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

    trading_days_per_year = float(
        report_cfg.get("trading_days_per_year", source_manifest.get("trading_days_per_year", 252.0)),
    )
    risk_free_rate = float(report_cfg.get("risk_free_rate", 0.0))
    portfolio_metrics = compute_portfolio_metrics(
        nav_series=strategy_frame["nav"].to_numpy(dtype=np.float64),
        log_returns=strategy_frame["log_return"].to_numpy(dtype=np.float64),
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
    )
    trading_metrics = compute_trading_metrics(
        turnover_dollar=strategy_frame["turnover"].to_numpy(dtype=np.float64),
        weights_cash=strategy_frame["weights_cash"].to_numpy(dtype=np.float64),
        costs_total=strategy_frame["costs_total"].to_numpy(dtype=np.float64),
        nav_before_trade=strategy_frame["nav_before_trade"].to_numpy(dtype=np.float64),
        min_trade_notional=float(report_cfg.get("min_trade_notional", 1e-12)),
    )
    costs_summary = dict(trading_metrics.get("costs_summary", {}))

    n_days = int(len(strategy_frame))
    initial_nav = float(strategy_frame["nav_before_trade"].iloc[0])
    final_nav = float(strategy_frame["nav"].iloc[-1])
    benchmark_total_return = (
        float(curve_df["benchmark_nav"].iloc[-1]) / max(float(curve_df["benchmark_nav"].iloc[0]), 1e-12) - 1.0
    )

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
        title="Phase 4 REAL Production Equity Curve (LEAN)",
        x_labels=x_labels,
        series_payload=[
            ("Strategy (LEAN)", curve_df["strategy_index"].to_numpy(dtype=np.float64), "#1f77b4"),
            ("Benchmark", curve_df["benchmark_index"].to_numpy(dtype=np.float64), "#ff7f0e"),
        ],
    )

    period_svg = run_dir / "period_benchmark_comparison.svg"
    labels = [str(item["period"]) for item in period_comparison]
    strategy_vals = np.asarray([float(item["strategy_return"]) * 100.0 for item in period_comparison])
    benchmark_vals = np.asarray([float(item["benchmark_return"]) * 100.0 for item in period_comparison])
    _write_grouped_bar_chart_svg(
        path=period_svg,
        title="Phase 4 REAL Period Return Comparison (%)",
        labels=labels,
        strategy_values=strategy_vals,
        benchmark_values=benchmark_vals,
    )

    data_version = str(run_cfg.get("data_version", source_manifest.get("data_version", "sp100_adj_v1")))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", source_manifest.get("fee_schedule_id", "Moomoo_US_2025_08")))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_production_report_real",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=False,
        start_date=curve_df["date"].iloc[0],
        end_date=curve_df["date"].iloc[-1],
        run_mode="REAL",
    )

    summary_metrics = _build_phase4_production_summary_metrics(
        n_days=n_days,
        initial_nav=float(initial_nav),
        final_nav=float(final_nav),
        total_return=float(portfolio_metrics["total_return"]),
        cagr=float(portfolio_metrics["cagr"]),
        sharpe=float(portfolio_metrics["sharpe"]),
        max_drawdown=float(portfolio_metrics["max_drawdown"]),
        turnover=float(trading_metrics["turnover"]),
        total_fees_dollar=float(costs_summary.get("total_costs", 0.0)),
        benchmark_total_return=float(benchmark_total_return),
    )

    turnover_stats = _build_phase4_production_turnover_stats(
        trade_count=int(trading_metrics["trade_count"]),
        avg_cash_weight=float(trading_metrics["avg_cash_weight"]),
        costs_summary=costs_summary,
        benchmark_source=benchmark_source,
    )
    artifacts = _build_phase4_production_artifacts_payload(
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
    report_payload = _build_phase4_production_report_payload(
        manifest=manifest,
        source_four_track_report=str(four_track_report_path),
        source_lean_ledger=str(lean_ledger_path),
        source_lean_result_json=source_lean_result_json,
        benchmark_source=benchmark_source,
        source_lean_execution_mode=source_execution_mode or None,
        summary_metrics=summary_metrics,
        turnover_stats=turnover_stats,
        period_comparison=period_comparison,
        artifacts=artifacts,
        lean_chart_points=lean_chart_points,
    )

    report_path = run_dir / "production_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    markdown_path = run_dir / "production_report.md"
    markdown_lines = _build_phase4_production_markdown_lines(
        source_four_track_report=str(four_track_report_path),
        source_lean_ledger=str(lean_ledger_path),
        source_lean_result_json=source_lean_result_json,
        benchmark_source=benchmark_source,
        summary_metrics=summary_metrics,
        equity_curve_svg=str(equity_curve_svg),
        period_svg=str(period_svg),
        equity_curve_csv=str(equity_curve_csv),
        turnover_csv=str(turnover_csv),
    )
    markdown_path.write_text("\n".join(markdown_lines), encoding="utf-8")

    print(
        "PHASE4_PRODUCTION_REPORT_REAL "
        f"n_days={n_days} "
        f"total_return={summary_metrics['total_return']:.6f} "
        f"cagr={summary_metrics['cagr']:.6f} "
        f"sharpe={summary_metrics['sharpe']:.6f} "
        f"max_drawdown={summary_metrics['max_drawdown']:.6f} "
        f"turnover={summary_metrics['turnover']:.6f} "
        f"total_fees_dollar={summary_metrics['total_fees_dollar']:.6f} "
        f"report={report_path}",
    )
    sync_promoted_artifact_metadata(
        PROJECT_ROOT,
        category="phase4_production",
        canonical_role="phase4_production_current",
        canonical_report_path=str(report_path),
        legacy_payload_root=str(run_dir),
        payload_summary={
            "manifest_run_id": dict(report_payload.get("manifest", {})).get("run_id"),
            "manifest_model_signature": dict(report_payload.get("manifest", {})).get("model_signature"),
            "manifest_run_mode": dict(report_payload.get("manifest", {})).get("run_mode", report_payload.get("run_mode")),
        },
        source_lineage={
            "source_four_track_report": report_payload.get("source_four_track_report"),
            "source_lean_ledger": report_payload.get("source_lean_ledger"),
        },
        notes=[
            "Canonical metadata now lives under artifacts/promoted/phase4_production/current/.",
            "The production report bundle remains under runs/reports/ for compatibility.",
        ],
    )
    write_experiment_phase_index(
        PROJECT_ROOT,
        phase="phase4",
        payload={
            "current_stage": "production",
            "production_report_path": str(report_path),
            "run_dir": str(run_dir),
            "source_four_track_report": str(four_track_report_path),
        },
    )
    write_experiment_run_metadata(
        PROJECT_ROOT,
        phase="phase4",
        run_id=run_id,
        payload={
            "workflow": "production_report_real",
            "status": "completed",
            "dry_run": False,
            "run_mode": str(manifest.get("run_mode", "")),
            "run_dir": str(run_dir),
            "primary_legacy_root": str(run_dir),
            "primary_report_path": str(report_path),
            "manifest_path": str(manifest_path),
            "promoted_artifact_path": str(report_path),
            "lineage_anchors": {
                "source_four_track_report": str(four_track_report_path),
                "source_lean_ledger": str(lean_ledger_path),
                "source_lean_result_json": None if lean_result_path is None else str(lean_result_path),
            },
        },
    )
