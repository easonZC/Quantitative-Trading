from __future__ import annotations

"""Formal external benchmark reporting for Phase 4 REAL outputs."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.canonical_layers import write_experiment_run_metadata
from src.metrics import compute_portfolio_metrics
from src.pipeline.phase4.paths import resolve_four_track_report_path
from src.pipeline.phase4.reporting import (
    build_period_return_comparison,
    read_ledger_artifact,
    write_grouped_bar_chart_svg,
    write_line_chart_svg,
)
from src.pipeline.phase4.runtime_helpers import (
    PROJECT_ROOT,
    _build_run_manifest,
    _resolve_run_mode,
)


_DEFAULT_BENCHMARKS: tuple[dict[str, Any], ...] = (
    {
        "id": "oex",
        "label": "^OEX",
        "path": "data/benchmark/benchmark_oex.parquet",
        "date_column": "date",
        "cumulative_return_column": "cumulative_return",
    },
    {
        "id": "oef",
        "label": "OEF",
        "path": "data/benchmark/OEF.csv",
        "date_column": "date",
        "price_column": "adjClose",
    },
)


def _resolve_project_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _find_column(frame: pd.DataFrame, candidates: list[str] | tuple[str, ...]) -> str | None:
    lowered = {str(col).strip().lower(): str(col) for col in frame.columns}
    for candidate in candidates:
        actual = lowered.get(str(candidate).strip().lower())
        if actual is not None:
            return actual
    return None


def _normalize_benchmark_frame(frame: pd.DataFrame, benchmark_cfg: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    date_column = str(benchmark_cfg.get("date_column", "")).strip() or None
    if date_column is None:
        date_column = _find_column(frame, ("date", "Date", "datetime", "timestamp"))
    if date_column is None or date_column not in frame.columns:
        raise ValueError(f"Benchmark frame is missing a usable date column: {sorted(frame.columns)}")

    out = frame.copy()
    out[date_column] = pd.to_datetime(out[date_column]).dt.normalize()
    out = out.sort_values(date_column, kind="mergesort")
    out = out.drop_duplicates(date_column, keep="last").reset_index(drop=True)

    cumulative_column = str(benchmark_cfg.get("cumulative_return_column", "")).strip() or None
    price_column = str(benchmark_cfg.get("price_column", "")).strip() or None
    return_column = str(benchmark_cfg.get("return_column", "")).strip() or None
    index_column = str(benchmark_cfg.get("index_column", "")).strip() or None

    chosen_column = ""
    if cumulative_column and cumulative_column in out.columns:
        cumulative = out[cumulative_column].astype(float)
        out["benchmark_index"] = 1.0 + cumulative
        chosen_column = cumulative_column
    elif index_column and index_column in out.columns:
        index_values = out[index_column].astype(float)
        base = max(float(index_values.iloc[0]), 1e-12)
        out["benchmark_index"] = index_values / base
        chosen_column = index_column
    else:
        if price_column is None or price_column not in out.columns:
            price_column = _find_column(
                out,
                (
                    "adjClose",
                    "adj_close",
                    "close",
                    "Close",
                    "value",
                    "nav",
                    "price",
                ),
            )
        if price_column is not None and price_column in out.columns:
            prices = out[price_column].astype(float)
            base = max(float(prices.iloc[0]), 1e-12)
            out["benchmark_index"] = prices / base
            chosen_column = price_column
        else:
            if return_column is None or return_column not in out.columns:
                return_column = _find_column(out, ("daily_return", "return", "daily_ret"))
            if return_column is None or return_column not in out.columns:
                raise ValueError(
                    "Benchmark frame is missing a usable index/price/return column. "
                    f"columns={sorted(out.columns)}",
                )
            returns = out[return_column].astype(float).fillna(0.0)
            out["benchmark_index"] = np.cumprod(1.0 + returns.to_numpy(dtype=np.float64))
            chosen_column = return_column

    out["benchmark_index"] = out["benchmark_index"].astype(float)
    out = out[np.isfinite(out["benchmark_index"].to_numpy(dtype=np.float64))].copy()
    out = out[out["benchmark_index"] > 0.0].copy()
    if out.empty:
        raise ValueError(f"Benchmark frame is empty after normalization: {benchmark_cfg.get('path')}")

    normalized = pd.DataFrame(
        {
            "date": pd.to_datetime(out[date_column]).dt.normalize().astype("datetime64[ns]"),
            "benchmark_index": out["benchmark_index"].astype(float),
        },
    )
    return normalized.reset_index(drop=True), chosen_column


def _load_benchmark_curve(benchmark_cfg: dict[str, Any]) -> tuple[pd.DataFrame, str, Path]:
    path = _resolve_project_path(str(benchmark_cfg["path"]))
    if not path.exists():
        raise FileNotFoundError(f"Benchmark file does not exist: {path}")

    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported benchmark file format: {path}")

    normalized, chosen_column = _normalize_benchmark_frame(frame, benchmark_cfg)
    return normalized, chosen_column, path


def _annualized_volatility(log_returns: np.ndarray, *, trading_days_per_year: float) -> float:
    if log_returns.size < 2:
        return 0.0
    return float(np.sqrt(float(trading_days_per_year)) * float(np.std(log_returns, ddof=1)))


def _compute_relative_metrics(
    *,
    strategy_nav: np.ndarray,
    benchmark_nav: np.ndarray,
    trading_days_per_year: float,
    risk_free_rate: float,
) -> dict[str, float]:
    strategy_prev = np.maximum(strategy_nav[:-1], 1e-12)
    strategy_next = np.maximum(strategy_nav[1:], 1e-12)
    benchmark_prev = np.maximum(benchmark_nav[:-1], 1e-12)
    benchmark_next = np.maximum(benchmark_nav[1:], 1e-12)

    strategy_simple = strategy_next / strategy_prev - 1.0
    benchmark_simple = benchmark_next / benchmark_prev - 1.0
    strategy_log = np.log(strategy_next / strategy_prev)
    benchmark_log = np.log(benchmark_next / benchmark_prev)

    active = strategy_simple - benchmark_simple
    if active.size < 2:
        tracking_error = 0.0
        information_ratio = 0.0
    else:
        active_std = float(np.std(active, ddof=1))
        tracking_error = float(np.sqrt(float(trading_days_per_year)) * active_std) if active_std > 1e-12 else 0.0
        information_ratio = (
            float(np.sqrt(float(trading_days_per_year)) * float(np.mean(active)) / active_std)
            if active_std > 1e-12
            else 0.0
        )

    if benchmark_simple.size < 2:
        beta = 0.0
        correlation = 0.0
    else:
        benchmark_var = float(np.var(benchmark_simple, ddof=1))
        strategy_var = float(np.var(strategy_simple, ddof=1))
        covariance = float(np.cov(strategy_simple, benchmark_simple, ddof=1)[0, 1])
        beta = float(covariance / benchmark_var) if benchmark_var > 1e-12 else 0.0
        correlation = (
            float(np.corrcoef(strategy_simple, benchmark_simple)[0, 1])
            if benchmark_var > 1e-12 and strategy_var > 1e-12
            else 0.0
        )
        if not np.isfinite(correlation):
            correlation = 0.0

    daily_rf = float(risk_free_rate) / max(float(trading_days_per_year), 1e-12)
    alpha_daily = float(np.mean(strategy_simple - daily_rf) - beta * np.mean(benchmark_simple - daily_rf))
    alpha_annualized = float(alpha_daily * float(trading_days_per_year))

    strategy_metrics = compute_portfolio_metrics(
        nav_series=strategy_nav,
        log_returns=strategy_log,
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
    )
    benchmark_metrics = compute_portfolio_metrics(
        nav_series=benchmark_nav,
        log_returns=benchmark_log,
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
    )

    return {
        "strategy_total_return": float(strategy_metrics["total_return"]),
        "benchmark_total_return": float(benchmark_metrics["total_return"]),
        "excess_return": float(strategy_metrics["total_return"] - benchmark_metrics["total_return"]),
        "strategy_cagr": float(strategy_metrics["cagr"]),
        "benchmark_cagr": float(benchmark_metrics["cagr"]),
        "strategy_sharpe": float(strategy_metrics["sharpe"]),
        "benchmark_sharpe": float(benchmark_metrics["sharpe"]),
        "strategy_max_drawdown": float(strategy_metrics["max_drawdown"]),
        "benchmark_max_drawdown": float(benchmark_metrics["max_drawdown"]),
        "strategy_annualized_volatility": float(
            _annualized_volatility(strategy_log, trading_days_per_year=trading_days_per_year),
        ),
        "benchmark_annualized_volatility": float(
            _annualized_volatility(benchmark_log, trading_days_per_year=trading_days_per_year),
        ),
        "tracking_error": float(tracking_error),
        "information_ratio": float(information_ratio),
        "beta": float(beta),
        "alpha_annualized": float(alpha_annualized),
        "correlation": float(correlation),
    }


def _resolve_selected_track(
    *,
    project_root: Path,
    track_payload: dict[str, Any],
    input_cfg: dict[str, Any],
) -> tuple[dict[str, Any], Path, Path | None]:
    requested_track_id = str(input_cfg.get("track_id", "")).strip()
    if not requested_track_id:
        selected_track = dict(track_payload.get("best_track", {}))
        lean_ledger_raw = track_payload.get("source_lean_ledger")
        if lean_ledger_raw is None:
            artifacts = track_payload.get("artifacts", {})
            if isinstance(artifacts, dict):
                lean_ledger_raw = artifacts.get("source_lean_ledger", artifacts.get("lean_ledger"))
        if lean_ledger_raw is None:
            raise ValueError("four_track report does not contain source_lean_ledger.")
        return selected_track, _resolve_project_path(str(lean_ledger_raw)), None

    tracks = track_payload.get("tracks", [])
    if not isinstance(tracks, list):
        raise ValueError("four_track report does not expose a valid tracks list.")

    selected_row = None
    for item in tracks:
        if isinstance(item, dict) and str(item.get("track_id", "")).strip() == requested_track_id:
            selected_row = dict(item)
            break
    if selected_row is None:
        raise ValueError(f"Requested track_id was not found in four_track report: {requested_track_id}")

    child_report_raw = selected_row.get("track_report_path")
    if child_report_raw in (None, ""):
        raise ValueError(f"Requested track row is missing track_report_path: {requested_track_id}")
    child_report_path = Path(str(child_report_raw))
    if not child_report_path.is_absolute():
        child_report_path = project_root / child_report_path
    if not child_report_path.exists():
        raise FileNotFoundError(f"Requested track report does not exist: {child_report_path}")

    with child_report_path.open("r", encoding="utf-8") as fp:
        child_payload = json.load(fp) or {}
    child_artifacts = child_payload.get("artifacts", {})
    if not isinstance(child_artifacts, dict):
        child_artifacts = {}

    lean_ledger_raw = child_artifacts.get("lean_ledger") or child_artifacts.get("lean_ledger_legacy_csv")
    if lean_ledger_raw in (None, ""):
        raise ValueError(f"Requested track report does not contain a usable lean ledger path: {child_report_path}")

    selected_track = {
        **selected_row,
        "track_report_path": str(child_report_path),
        "policy_checkpoint_path": dict(child_payload.get("policy", {})).get("checkpoint_path"),
        "tracking_passed": dict(child_payload.get("tracking", {})).get("passed"),
    }
    return selected_track, _resolve_project_path(str(lean_ledger_raw)), child_report_path


def _build_markdown_lines(
    *,
    source_four_track_report: str,
    source_lean_ledger: str,
    source_track_report: str | None,
    blind_window: dict[str, Any],
    selected_track: dict[str, Any],
    primary_benchmark_id: str,
    comparison_table: list[dict[str, Any]],
    benchmark_reports: list[dict[str, Any]],
) -> list[str]:
    blind_window_start = (
        blind_window.get("resolved_start_date")
        or blind_window.get("start_date")
        or blind_window.get("requested_start_date")
        or "<missing>"
    )
    blind_window_end = (
        blind_window.get("resolved_end_date")
        or blind_window.get("end_date")
        or blind_window.get("requested_end_date")
        or "<missing>"
    )
    lines = [
        "# Phase 4 REAL External Benchmark Report",
        "",
        f"- source_four_track_report: `{source_four_track_report}`",
        f"- source_lean_ledger: `{source_lean_ledger}`",
        f"- primary_benchmark_id: `{primary_benchmark_id}`",
    ]
    if source_track_report is not None:
        lines.append(f"- source_track_report: `{source_track_report}`")
    if blind_window:
        lines.append(f"- blind_window: `{blind_window_start} -> {blind_window_end}`")
    if selected_track:
        lines.extend(
            [
                f"- selected_track_id: `{selected_track.get('track_id', '<missing>')}`",
                f"- selected_model_id: `{selected_track.get('model_id', '<missing>')}`",
                f"- selected_variant: `{selected_track.get('variant', '<missing>')}`",
                f"- selected_algorithm: `{selected_track.get('algorithm', '<missing>')}`",
            ],
        )

    lines.extend(
        [
            "",
            "## Benchmark Comparison",
            "",
            "| benchmark | benchmark_total_return | excess_return | tracking_error | information_ratio | beta | alpha_annualized | correlation |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ],
    )
    for row in comparison_table:
        lines.append(
            f"| {row['benchmark_label']} | "
            f"{float(row['benchmark_total_return']):.6f} | "
            f"{float(row['excess_return']):.6f} | "
            f"{float(row['tracking_error']):.6f} | "
            f"{float(row['information_ratio']):.6f} | "
            f"{float(row['beta']):.6f} | "
            f"{float(row['alpha_annualized']):.6f} | "
            f"{float(row['correlation']):.6f} |"
        )

    for benchmark in benchmark_reports:
        summary = dict(benchmark.get("summary_metrics", {}))
        artifacts = dict(benchmark.get("artifacts", {}))
        lines.extend(
            [
                "",
                f"## {benchmark['benchmark_label']}",
                "",
                f"- benchmark_id: `{benchmark['benchmark_id']}`",
                f"- source_path: `{benchmark['source_path']}`",
                f"- source_column: `{benchmark['source_column']}`",
                "",
                "| metric | value |",
                "| --- | ---: |",
                f"| strategy_total_return | {float(summary['strategy_total_return']):.6f} |",
                f"| benchmark_total_return | {float(summary['benchmark_total_return']):.6f} |",
                f"| excess_return | {float(summary['excess_return']):.6f} |",
                f"| tracking_error | {float(summary['tracking_error']):.6f} |",
                f"| information_ratio | {float(summary['information_ratio']):.6f} |",
                f"| beta | {float(summary['beta']):.6f} |",
                f"| alpha_annualized | {float(summary['alpha_annualized']):.6f} |",
                f"| correlation | {float(summary['correlation']):.6f} |",
                "",
                "### Artifacts",
                "",
                f"- equity_curve_csv: `{artifacts['equity_curve_csv']}`",
                f"- period_comparison_csv: `{artifacts['period_comparison_csv']}`",
                f"- equity_curve_svg: `{artifacts['equity_curve_svg']}`",
                f"- period_comparison_svg: `{artifacts['period_comparison_svg']}`",
            ],
        )
    lines.append("")
    return lines


def run_phase4_external_benchmark_report_real(config: dict[str, Any], *, dry_run: bool) -> None:
    if dry_run:
        raise ValueError("phase4_external_benchmark_report_real forbids --dry-run; run REAL only.")

    runtime_mode = _resolve_run_mode(config, dry_run=bool(dry_run))
    if runtime_mode != "REAL":
        raise ValueError(
            "phase4_external_benchmark_report_real requires run_mode=REAL and env.use_tiny_data=false.",
        )

    seed = int(config.get("seed", 20260304))
    input_cfg = dict(config.get("input", {}))
    report_cfg = dict(config.get("report", {}))
    run_cfg = dict(config.get("run", {}))

    four_track_report_path = resolve_four_track_report_path(PROJECT_ROOT, input_cfg)
    with four_track_report_path.open("r", encoding="utf-8") as fp:
        track_payload = json.load(fp) or {}

    source_manifest = track_payload.get("manifest", {})
    if not isinstance(source_manifest, dict):
        source_manifest = {}
    source_run_mode = str(source_manifest.get("run_mode", track_payload.get("run_mode", ""))).strip().upper()
    if source_run_mode != "REAL":
        raise ValueError(
            "phase4_external_benchmark_report_real requires four_track report manifest.run_mode=REAL; "
            f"got {source_run_mode or '<missing>'}.",
        )

    selected_track, lean_ledger_path, selected_track_report_path = _resolve_selected_track(
        project_root=PROJECT_ROOT,
        track_payload=track_payload,
        input_cfg=input_cfg,
    )
    strategy_frame = read_ledger_artifact(lean_ledger_path)
    if strategy_frame.empty:
        raise RuntimeError(f"LEAN ledger is empty: {lean_ledger_path}")
    strategy_frame["date"] = pd.to_datetime(strategy_frame["date"]).dt.normalize().astype("datetime64[ns]")
    strategy_frame = strategy_frame.sort_values("date", kind="mergesort")
    strategy_frame = strategy_frame.drop_duplicates("date", keep="last").reset_index(drop=True)
    if strategy_frame.empty:
        raise RuntimeError(f"LEAN ledger has no usable rows after normalization: {lean_ledger_path}")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/reports")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    trading_days_per_year = float(
        report_cfg.get("trading_days_per_year", source_manifest.get("trading_days_per_year", 252.0)),
    )
    risk_free_rate = float(report_cfg.get("risk_free_rate", 0.0))
    periods_cfg = report_cfg.get("periods", [5, 20, 60, "YTD", "ALL"])
    periods = list(periods_cfg) if isinstance(periods_cfg, (list, tuple)) else [periods_cfg]
    benchmark_cfgs_raw = report_cfg.get("benchmarks", list(_DEFAULT_BENCHMARKS))
    benchmark_cfgs = list(benchmark_cfgs_raw) if isinstance(benchmark_cfgs_raw, (list, tuple)) else [benchmark_cfgs_raw]
    primary_benchmark_id = str(report_cfg.get("primary_benchmark_id", "oex")).strip().lower()

    strategy_nav = strategy_frame["nav"].to_numpy(dtype=np.float64)
    strategy_dates = pd.DataFrame(
        {"date": pd.to_datetime(strategy_frame["date"]).dt.normalize().astype("datetime64[ns]")},
    )
    strategy_dates = strategy_dates.sort_values("date", kind="mergesort").reset_index(drop=True)

    benchmark_reports: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for raw_cfg in benchmark_cfgs:
        benchmark_cfg = dict(raw_cfg)
        benchmark_id = str(benchmark_cfg.get("id", "")).strip().lower()
        benchmark_label = str(benchmark_cfg.get("label", benchmark_id or "benchmark")).strip()
        if not benchmark_id:
            raise ValueError(f"Benchmark config is missing id: {benchmark_cfg}")

        benchmark_frame, source_column, benchmark_path = _load_benchmark_curve(benchmark_cfg)
        aligned = pd.merge_asof(
            strategy_dates,
            benchmark_frame.sort_values("date"),
            on="date",
            direction="backward",
        )
        aligned["benchmark_index"] = aligned["benchmark_index"].ffill().bfill()
        if aligned["benchmark_index"].isna().all():
            raise RuntimeError(f"Unable to align benchmark index for {benchmark_label}: {benchmark_path}")

        benchmark_nav = aligned["benchmark_index"].astype(float).to_numpy(dtype=np.float64)
        benchmark_nav = benchmark_nav * max(float(strategy_nav[0]), 1e-12)

        curve_df = pd.DataFrame(
            {
                "date": strategy_dates["date"],
                "strategy_nav": strategy_nav,
                "benchmark_nav": benchmark_nav,
            },
        )
        curve_df["strategy_index"] = curve_df["strategy_nav"] / max(float(curve_df["strategy_nav"].iloc[0]), 1e-12)
        curve_df["benchmark_index"] = curve_df["benchmark_nav"] / max(float(curve_df["benchmark_nav"].iloc[0]), 1e-12)
        curve_df["excess_index"] = curve_df["strategy_index"] - curve_df["benchmark_index"]

        period_comparison = build_period_return_comparison(curve_df, periods=periods)
        if not period_comparison:
            period_comparison = build_period_return_comparison(curve_df, periods=["ALL"])

        summary_metrics = _compute_relative_metrics(
            strategy_nav=curve_df["strategy_nav"].to_numpy(dtype=np.float64),
            benchmark_nav=curve_df["benchmark_nav"].to_numpy(dtype=np.float64),
            trading_days_per_year=trading_days_per_year,
            risk_free_rate=risk_free_rate,
        )
        summary_metrics["n_days"] = int(len(curve_df))

        curve_output = curve_df.copy()
        curve_output["date"] = curve_output["date"].dt.strftime("%Y-%m-%d")
        equity_curve_csv = run_dir / f"{benchmark_id}_equity_curve.csv"
        curve_output.to_csv(equity_curve_csv, index=False)

        period_comparison_csv = run_dir / f"{benchmark_id}_period_comparison.csv"
        pd.DataFrame(period_comparison).to_csv(period_comparison_csv, index=False)

        equity_curve_svg = run_dir / f"{benchmark_id}_equity_curve.svg"
        write_line_chart_svg(
            path=equity_curve_svg,
            title=f"Phase 4 REAL External Benchmark Equity Curve ({benchmark_label})",
            x_labels=curve_output["date"].tolist(),
            series_payload=[
                ("Strategy (LEAN)", curve_df["strategy_index"].to_numpy(dtype=np.float64), "#1f77b4"),
                (benchmark_label, curve_df["benchmark_index"].to_numpy(dtype=np.float64), "#ff7f0e"),
            ],
        )

        period_comparison_svg = run_dir / f"{benchmark_id}_period_comparison.svg"
        labels = [str(item["period"]) for item in period_comparison]
        strategy_vals = np.asarray([float(item["strategy_return"]) * 100.0 for item in period_comparison])
        benchmark_vals = np.asarray([float(item["benchmark_return"]) * 100.0 for item in period_comparison])
        write_grouped_bar_chart_svg(
            path=period_comparison_svg,
            title=f"Phase 4 REAL Period Return Comparison ({benchmark_label})",
            labels=labels,
            strategy_values=strategy_vals,
            benchmark_values=benchmark_vals,
        )

        benchmark_report = {
            "benchmark_id": benchmark_id,
            "benchmark_label": benchmark_label,
            "source_path": str(benchmark_path),
            "source_column": str(source_column),
            "summary_metrics": summary_metrics,
            "period_comparison": period_comparison,
            "artifacts": {
                "equity_curve_csv": str(equity_curve_csv),
                "period_comparison_csv": str(period_comparison_csv),
                "equity_curve_svg": str(equity_curve_svg),
                "period_comparison_svg": str(period_comparison_svg),
            },
        }
        benchmark_reports.append(benchmark_report)
        comparison_rows.append(
            {
                "benchmark_id": benchmark_id,
                "benchmark_label": benchmark_label,
                "benchmark_source": str(benchmark_path),
                **summary_metrics,
            },
        )

    comparison_rows = sorted(
        comparison_rows,
        key=lambda item: (0 if str(item["benchmark_id"]) == primary_benchmark_id else 1, -float(item["excess_return"])),
    )
    benchmark_reports = sorted(
        benchmark_reports,
        key=lambda item: (0 if str(item["benchmark_id"]) == primary_benchmark_id else 1, item["benchmark_id"]),
    )

    summary_csv = run_dir / "external_benchmark_summary.csv"
    pd.DataFrame(comparison_rows).to_csv(summary_csv, index=False)

    data_version = str(run_cfg.get("data_version", source_manifest.get("data_version", "sp100_adj_v1")))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", source_manifest.get("fee_schedule_id", "Moomoo_US_2025_08")))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_external_benchmark_report_real",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=False,
        start_date=str(strategy_dates["date"].iloc[0]),
        end_date=str(strategy_dates["date"].iloc[-1]),
        run_mode="REAL",
    )

    report_payload = {
        "manifest": manifest,
        "run_mode": "REAL",
        "dry_run": False,
        "source_four_track_report": str(four_track_report_path),
        "source_lean_ledger": str(lean_ledger_path),
        "source_track_report": None if selected_track_report_path is None else str(selected_track_report_path),
        "blind_window": dict(track_payload.get("blind_window", {})),
        "selected_track": dict(selected_track),
        "primary_benchmark_id": primary_benchmark_id,
        "comparison_table": comparison_rows,
        "benchmarks": benchmark_reports,
        "artifacts": {
            "benchmark_summary_csv": str(summary_csv),
        },
    }

    report_path = run_dir / "external_benchmark_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    markdown_path = run_dir / "external_benchmark_report.md"
    markdown_lines = _build_markdown_lines(
        source_four_track_report=str(four_track_report_path),
        source_lean_ledger=str(lean_ledger_path),
        source_track_report=None if selected_track_report_path is None else str(selected_track_report_path),
        blind_window=dict(track_payload.get("blind_window", {})),
        selected_track=dict(selected_track),
        primary_benchmark_id=primary_benchmark_id,
        comparison_table=comparison_rows,
        benchmark_reports=benchmark_reports,
    )
    markdown_path.write_text("\n".join(markdown_lines), encoding="utf-8")

    write_experiment_run_metadata(
        PROJECT_ROOT,
        phase="phase4",
        run_id=run_id,
        payload={
            "workflow": "external_benchmark_report_real",
            "status": "completed",
            "dry_run": False,
            "run_mode": str(manifest.get("run_mode", "")),
            "run_dir": str(run_dir),
            "primary_report_path": str(report_path),
            "manifest_path": str(manifest_path),
            "lineage_anchors": {
                "source_four_track_report": str(four_track_report_path),
                "source_lean_ledger": str(lean_ledger_path),
                "source_track_report": None if selected_track_report_path is None else str(selected_track_report_path),
            },
        },
    )

    primary_row = comparison_rows[0] if comparison_rows else {}
    print(
        "PHASE4_EXTERNAL_BENCHMARK_REPORT_REAL "
        f"track_id={selected_track.get('track_id', '<missing>')} "
        f"primary_benchmark={primary_row.get('benchmark_id', '<missing>')} "
        f"benchmark_total_return={float(primary_row.get('benchmark_total_return', 0.0)):.6f} "
        f"excess_return={float(primary_row.get('excess_return', 0.0)):.6f} "
        f"tracking_error={float(primary_row.get('tracking_error', 0.0)):.6f} "
        f"report={report_path}",
    )
