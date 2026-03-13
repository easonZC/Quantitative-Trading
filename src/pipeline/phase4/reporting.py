from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.pipeline.phase4.paths import resolve_artifact_path


def _slice_period_frame(curve_df: pd.DataFrame, token: Any) -> tuple[str, pd.DataFrame]:
    if isinstance(token, (int, np.integer)):
        window = max(int(token), 1)
        label = f"{window}D"
        return label, curve_df.iloc[max(0, len(curve_df) - window) :].copy()

    normalized = str(token).strip().upper()
    if normalized == "ALL":
        return "ALL", curve_df.copy()

    end_date = pd.Timestamp(curve_df["date"].iloc[-1])
    if normalized == "YTD":
        start_date = pd.Timestamp(year=end_date.year, month=1, day=1)
    elif normalized == "QTD":
        quarter_month = ((end_date.month - 1) // 3) * 3 + 1
        start_date = pd.Timestamp(year=end_date.year, month=quarter_month, day=1)
    elif normalized == "MTD":
        start_date = pd.Timestamp(year=end_date.year, month=end_date.month, day=1)
    else:
        raise ValueError(f"Unsupported period token: {token!r}")

    sliced = curve_df[curve_df["date"] >= start_date].copy()
    if sliced.empty:
        sliced = curve_df.copy()
    return normalized, sliced


def build_period_return_comparison(
    curve_df: pd.DataFrame,
    *,
    periods: list[Any] | tuple[Any, ...],
) -> list[dict[str, Any]]:
    if curve_df.empty:
        return []
    required = {"date", "strategy_index", "benchmark_index"}
    missing = sorted(required.difference(curve_df.columns))
    if missing:
        raise ValueError(f"Curve frame is missing required columns: {missing}")

    rows: list[dict[str, Any]] = []
    for token in periods:
        label, period_df = _slice_period_frame(curve_df, token)
        if len(period_df) < 2:
            continue
        strategy_start = float(period_df["strategy_index"].iloc[0])
        strategy_end = float(period_df["strategy_index"].iloc[-1])
        benchmark_start = float(period_df["benchmark_index"].iloc[0])
        benchmark_end = float(period_df["benchmark_index"].iloc[-1])
        strategy_return = strategy_end / max(strategy_start, 1e-12) - 1.0
        benchmark_return = benchmark_end / max(benchmark_start, 1e-12) - 1.0
        rows.append(
            {
                "period": label,
                "n_obs": int(len(period_df)),
                "start_date": str(pd.Timestamp(period_df["date"].iloc[0]).date()),
                "end_date": str(pd.Timestamp(period_df["date"].iloc[-1]).date()),
                "strategy_return": float(strategy_return),
                "benchmark_return": float(benchmark_return),
                "excess_return": float(strategy_return - benchmark_return),
            },
        )
    return rows


def prepare_ledger_frame(ledger_df: pd.DataFrame) -> pd.DataFrame:
    from src.metrics import normalize_ledger_frame

    return normalize_ledger_frame(ledger_df)


def read_ledger_artifact(path: Path) -> pd.DataFrame:
    from src.metrics import read_ledger

    return read_ledger(path)


def _escape_svg_text(value: str) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_line_chart_svg(
    *,
    path: Path,
    title: str,
    x_labels: list[str],
    series_payload: list[tuple[str, np.ndarray, str]],
) -> None:
    width = 980
    height = 520
    margin_left = 80
    margin_right = 24
    margin_top = 56
    margin_bottom = 64

    plot_left = float(margin_left)
    plot_right = float(width - margin_right)
    plot_top = float(margin_top)
    plot_bottom = float(height - margin_bottom)
    plot_width = max(plot_right - plot_left, 1.0)
    plot_height = max(plot_bottom - plot_top, 1.0)

    all_values: list[float] = []
    sanitized_series: list[tuple[str, np.ndarray, str]] = []
    for name, raw_values, color in series_payload:
        values = np.asarray(raw_values, dtype=np.float64)
        if values.size == 0:
            continue
        valid_values = values[np.isfinite(values)]
        if valid_values.size == 0:
            continue
        all_values.extend(valid_values.tolist())
        sanitized_series.append((name, values, color))

    if not sanitized_series:
        raise ValueError("Cannot draw line chart without valid series.")

    y_min = float(min(all_values))
    y_max = float(max(all_values))
    if abs(y_max - y_min) < 1e-12:
        y_min -= 0.5
        y_max += 0.5
    if y_min > 0.0:
        y_min = 0.0

    n_points = max(max(values.size for _, values, _ in sanitized_series), 1)

    def to_x(index: int) -> float:
        if n_points <= 1:
            return plot_left + plot_width / 2.0
        ratio = float(index) / float(n_points - 1)
        return plot_left + ratio * plot_width

    def to_y(value: float) -> float:
        ratio = (float(value) - y_min) / (y_max - y_min)
        return plot_bottom - ratio * plot_height

    grid_lines: list[str] = []
    for idx in range(6):
        frac = idx / 5.0
        y_val = y_min + (y_max - y_min) * frac
        y = to_y(y_val)
        grid_lines.append(
            f'<line x1="{plot_left:.2f}" y1="{y:.2f}" x2="{plot_right:.2f}" y2="{y:.2f}" '
            'stroke="#d7dde5" stroke-width="1" />',
        )
        grid_lines.append(
            f'<text x="{plot_left - 8:.2f}" y="{y + 4:.2f}" text-anchor="end" '
            'font-size="11" fill="#374151">'
            f"{y_val:.2f}</text>",
        )

    line_paths: list[str] = []
    for idx, (name, values, color) in enumerate(sanitized_series):
        coords = [f"{to_x(i):.2f},{to_y(v):.2f}" for i, v in enumerate(values)]
        line_paths.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(coords)}" />',
        )
        legend_y = plot_top + 16.0 + idx * 18.0
        line_paths.append(
            f'<line x1="{plot_left + 8:.2f}" y1="{legend_y:.2f}" x2="{plot_left + 30:.2f}" '
            f'y2="{legend_y:.2f}" stroke="{color}" stroke-width="2.5" />',
        )
        line_paths.append(
            f'<text x="{plot_left + 36:.2f}" y="{legend_y + 4:.2f}" font-size="12" fill="#111827">'
            f"{_escape_svg_text(name)}</text>",
        )

    x_tick_specs = [
        (0, x_labels[0] if x_labels else ""),
        (max((n_points - 1) // 2, 0), x_labels[max((len(x_labels) - 1) // 2, 0)] if x_labels else ""),
        (n_points - 1, x_labels[-1] if x_labels else ""),
    ]
    x_ticks: list[str] = []
    for x_idx, label in x_tick_specs:
        x = to_x(x_idx)
        x_ticks.append(
            f'<line x1="{x:.2f}" y1="{plot_bottom:.2f}" x2="{x:.2f}" y2="{plot_bottom + 6:.2f}" '
            'stroke="#9ca3af" stroke-width="1" />',
        )
        x_ticks.append(
            f'<text x="{x:.2f}" y="{plot_bottom + 22:.2f}" text-anchor="middle" '
            'font-size="11" fill="#374151">'
            f"{_escape_svg_text(label)}</text>",
        )

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" />',
        f'<text x="{width / 2:.2f}" y="30" text-anchor="middle" font-size="18" fill="#111827">'
        f"{_escape_svg_text(title)}</text>",
        f'<line x1="{plot_left:.2f}" y1="{plot_top:.2f}" x2="{plot_left:.2f}" y2="{plot_bottom:.2f}" '
        'stroke="#111827" stroke-width="1.2" />',
        f'<line x1="{plot_left:.2f}" y1="{plot_bottom:.2f}" x2="{plot_right:.2f}" y2="{plot_bottom:.2f}" '
        'stroke="#111827" stroke-width="1.2" />',
        *grid_lines,
        *line_paths,
        *x_ticks,
        '</svg>',
    ]
    path.write_text("\n".join(svg_parts) + "\n", encoding="utf-8")


def write_grouped_bar_chart_svg(
    *,
    path: Path,
    title: str,
    labels: list[str],
    strategy_values: np.ndarray,
    benchmark_values: np.ndarray,
) -> None:
    width = 980
    height = 520
    margin_left = 90
    margin_right = 24
    margin_top = 56
    margin_bottom = 80

    plot_left = float(margin_left)
    plot_right = float(width - margin_right)
    plot_top = float(margin_top)
    plot_bottom = float(height - margin_bottom)
    plot_width = max(plot_right - plot_left, 1.0)
    plot_height = max(plot_bottom - plot_top, 1.0)

    strategy_values = np.asarray(strategy_values, dtype=np.float64)
    benchmark_values = np.asarray(benchmark_values, dtype=np.float64)
    if strategy_values.size == 0 or benchmark_values.size == 0:
        raise ValueError("Bar chart requires at least one value in each series.")

    all_values = np.concatenate([strategy_values, benchmark_values, np.array([0.0], dtype=np.float64)])
    y_min = float(np.nanmin(all_values))
    y_max = float(np.nanmax(all_values))
    if abs(y_max - y_min) < 1e-12:
        y_min -= 1.0
        y_max += 1.0

    def to_y(value: float) -> float:
        ratio = (float(value) - y_min) / (y_max - y_min)
        return plot_bottom - ratio * plot_height

    zero_y = to_y(0.0)
    n = max(len(labels), 1)
    group_width = plot_width / n
    bar_width = group_width * 0.28

    bars: list[str] = []
    for idx, label in enumerate(labels):
        center_x = plot_left + group_width * (idx + 0.5)
        s_val = float(strategy_values[idx])
        b_val = float(benchmark_values[idx])

        s_top = to_y(max(s_val, 0.0))
        s_bottom = to_y(min(s_val, 0.0))
        b_top = to_y(max(b_val, 0.0))
        b_bottom = to_y(min(b_val, 0.0))

        bars.append(
            f'<rect x="{center_x - bar_width - 2:.2f}" y="{s_top:.2f}" width="{bar_width:.2f}" '
            f'height="{max(s_bottom - s_top, 1.0):.2f}" fill="#1f77b4" />',
        )
        bars.append(
            f'<rect x="{center_x + 2:.2f}" y="{b_top:.2f}" width="{bar_width:.2f}" '
            f'height="{max(b_bottom - b_top, 1.0):.2f}" fill="#ff7f0e" />',
        )
        bars.append(
            f'<text x="{center_x:.2f}" y="{plot_bottom + 20:.2f}" text-anchor="middle" '
            'font-size="11" fill="#374151">'
            f"{_escape_svg_text(label)}</text>",
        )

    grid: list[str] = []
    for idx in range(6):
        frac = idx / 5.0
        y_val = y_min + (y_max - y_min) * frac
        y = to_y(y_val)
        grid.append(
            f'<line x1="{plot_left:.2f}" y1="{y:.2f}" x2="{plot_right:.2f}" y2="{y:.2f}" '
            'stroke="#d7dde5" stroke-width="1" />',
        )
        grid.append(
            f'<text x="{plot_left - 10:.2f}" y="{y + 4:.2f}" text-anchor="end" '
            'font-size="11" fill="#374151">'
            f"{y_val:.2f}%</text>",
        )

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" />',
        f'<text x="{width / 2:.2f}" y="30" text-anchor="middle" font-size="18" fill="#111827">'
        f"{_escape_svg_text(title)}</text>",
        f'<line x1="{plot_left:.2f}" y1="{plot_top:.2f}" x2="{plot_left:.2f}" y2="{plot_bottom:.2f}" '
        'stroke="#111827" stroke-width="1.2" />',
        f'<line x1="{plot_left:.2f}" y1="{zero_y:.2f}" x2="{plot_right:.2f}" y2="{zero_y:.2f}" '
        'stroke="#111827" stroke-width="1.2" />',
        *grid,
        *bars,
        f'<rect x="{plot_left + 8:.2f}" y="{plot_top + 8:.2f}" width="10" height="10" fill="#1f77b4" />',
        f'<text x="{plot_left + 24:.2f}" y="{plot_top + 17:.2f}" font-size="12" fill="#111827">Strategy</text>',
        f'<rect x="{plot_left + 102:.2f}" y="{plot_top + 8:.2f}" width="10" height="10" fill="#ff7f0e" />',
        f'<text x="{plot_left + 118:.2f}" y="{plot_top + 17:.2f}" font-size="12" fill="#111827">Benchmark</text>',
        '</svg>',
    ]
    path.write_text("\n".join(svg_parts) + "\n", encoding="utf-8")


def compute_max_drawdown(nav_series: np.ndarray) -> float:
    series = np.asarray(nav_series, dtype=np.float64)
    if series.size == 0:
        return 0.0
    running_max = np.maximum.accumulate(series)
    running_max = np.maximum(running_max, 1e-12)
    drawdown = 1.0 - (series / running_max)
    return float(np.nanmax(np.clip(drawdown, 0.0, 1.0)))


def sanitize_track_token(value: str) -> str:
    sanitized = "".join(ch if ch.isalnum() else "_" for ch in str(value))
    sanitized = sanitized.strip("_")
    return sanitized or "track"


def write_phase4_target_weights_csv(
    *,
    path: Path,
    local_steps: list[Any],
    tickers: list[str],
) -> None:
    rows: list[dict[str, Any]] = []
    for record in local_steps:
        for idx, ticker in enumerate(tickers):
            rows.append(
                {
                    "step": int(record.step),
                    "date": str(record.date),
                    "ticker": str(ticker),
                    "target_weight": float(np.asarray(record.w_target, dtype=np.float64)[idx]),
                },
            )
        rows.append(
            {
                "step": int(record.step),
                "date": str(record.date),
                "ticker": "CASH",
                "target_weight": float(np.asarray(record.w_target, dtype=np.float64)[-1]),
            },
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def _relative_error(*, observed: float, reference: float) -> float:
    denominator = max(abs(float(reference)), 1e-12)
    return float(abs(float(observed) - float(reference)) / denominator)


def compute_lean_sanity_real_metrics(
    *,
    local_ledger: pd.DataFrame,
    lean_ledger: pd.DataFrame,
) -> dict[str, float]:
    local = local_ledger.copy()
    lean = lean_ledger.copy()
    local["date"] = pd.to_datetime(local["date"]).dt.normalize()
    lean["date"] = pd.to_datetime(lean["date"]).dt.normalize()

    merged = local[["date", "nav", "turnover", "costs_total"]].merge(
        lean[["date", "nav", "turnover", "costs_total"]],
        on="date",
        how="inner",
        suffixes=("_local", "_lean"),
    )
    if merged.empty:
        raise ValueError("LEAN sanity real metrics require overlapping local/lean ledger dates.")

    nav_local = merged["nav_local"].to_numpy(dtype=np.float64)
    nav_lean = merged["nav_lean"].to_numpy(dtype=np.float64)
    equity_tracking_error = float(
        np.mean(np.abs(nav_local - nav_lean) / np.maximum(np.abs(nav_lean), 1e-12)),
    )

    turnover_local_total = float(np.abs(merged["turnover_local"].to_numpy(dtype=np.float64)).sum())
    turnover_lean_total = float(np.abs(merged["turnover_lean"].to_numpy(dtype=np.float64)).sum())
    cost_local_total = float(np.abs(merged["costs_total_local"].to_numpy(dtype=np.float64)).sum())
    cost_lean_total = float(np.abs(merged["costs_total_lean"].to_numpy(dtype=np.float64)).sum())

    return {
        "n_overlap_days": int(len(merged)),
        "equity_tracking_error": equity_tracking_error,
        "equity_tracking_error_pct": float(equity_tracking_error * 100.0),
        "turnover_local_total": turnover_local_total,
        "turnover_lean_total": turnover_lean_total,
        "turnover_diff": _relative_error(observed=turnover_local_total, reference=turnover_lean_total),
        "cost_local_total": cost_local_total,
        "cost_lean_total": cost_lean_total,
        "cost_diff": _relative_error(observed=cost_local_total, reference=cost_lean_total),
    }


def compute_lean_track_metrics(
    *,
    lean_ledger_path: Path,
    trading_days_per_year: float,
    risk_free_rate: float,
    min_trade_notional: float,
) -> dict[str, float]:
    from src.metrics import compute_portfolio_metrics, compute_trading_metrics

    lean_ledger = read_ledger_artifact(lean_ledger_path)
    if lean_ledger.empty:
        raise RuntimeError(f"LEAN ledger is empty: {lean_ledger_path}")

    nav = lean_ledger["nav"].to_numpy(dtype=np.float64)
    log_returns = lean_ledger["log_return"].to_numpy(dtype=np.float64)
    portfolio = compute_portfolio_metrics(
        nav_series=nav,
        log_returns=log_returns,
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
    )
    volatility = (
        float(np.sqrt(trading_days_per_year) * float(np.std(log_returns, ddof=1)))
        if len(log_returns) >= 2
        else 0.0
    )
    trading = compute_trading_metrics(
        turnover_dollar=lean_ledger["turnover"].to_numpy(dtype=np.float64),
        weights_cash=lean_ledger["weights_cash"].to_numpy(dtype=np.float64),
        costs_total=lean_ledger["costs_total"].to_numpy(dtype=np.float64),
        nav_before_trade=lean_ledger["nav_before_trade"].to_numpy(dtype=np.float64),
        min_trade_notional=float(min_trade_notional),
    )
    costs_summary = dict(trading.get("costs_summary", {}))

    return {
        "n_days": float(len(lean_ledger)),
        "total_return": float(portfolio["total_return"]),
        "cagr": float(portfolio["cagr"]),
        "sharpe": float(portfolio["sharpe"]),
        "sortino": float(portfolio["sortino"]),
        "max_drawdown": float(portfolio["max_drawdown"]),
        "volatility": float(volatility),
        "turnover": float(trading["turnover"]),
        "total_fees_dollar": float(costs_summary.get("total_costs", 0.0)),
    }


def build_phase4_four_track_blind_artifacts(
    *,
    run_dir: Path,
    best_track_report_path: Path,
    periods: list[Any] | tuple[Any, ...],
) -> dict[str, Any]:
    with best_track_report_path.open("r", encoding="utf-8") as fp:
        track_payload = json.load(fp) or {}
    artifacts = dict(track_payload.get("artifacts", {}))

    lean_ledger_path = resolve_artifact_path(
        artifacts.get("lean_ledger"),
        base_dir=best_track_report_path.parent,
        label="lean_ledger",
    )
    local_ledger_path = resolve_artifact_path(
        artifacts.get("local_ledger"),
        base_dir=best_track_report_path.parent,
        label="local_ledger",
    )

    strategy_frame = read_ledger_artifact(lean_ledger_path)
    benchmark_frame = read_ledger_artifact(local_ledger_path)
    strategy_frame["date"] = pd.to_datetime(strategy_frame["date"]).dt.normalize()
    benchmark_frame["date"] = pd.to_datetime(benchmark_frame["date"]).dt.normalize()
    strategy_frame = (
        strategy_frame.sort_values("date", kind="mergesort")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    benchmark_frame = (
        benchmark_frame.sort_values("date", kind="mergesort")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    if strategy_frame.empty or benchmark_frame.empty:
        raise RuntimeError("Cannot build Phase 5.8.3 artifacts with empty ledger frame.")

    benchmark_by_date = benchmark_frame.set_index("date")
    benchmark_nav = strategy_frame["date"].map(benchmark_by_date["nav_after_trade"])
    benchmark_nav = benchmark_nav.astype(float).ffill().bfill()
    if benchmark_nav.isna().all():
        raise RuntimeError("Cannot align benchmark NAV for Phase 5.8.3 artifact export.")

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

    period_comparison = build_period_return_comparison(curve_df, periods=list(periods))
    if not period_comparison:
        period_comparison = build_period_return_comparison(curve_df, periods=["ALL"])

    equity_curve_csv = run_dir / "production_equity_curve.csv"
    curve_output = curve_df.copy()
    curve_output["date"] = curve_output["date"].dt.strftime("%Y-%m-%d")
    curve_output.to_csv(equity_curve_csv, index=False)

    period_csv = run_dir / "production_period_comparison.csv"
    pd.DataFrame(period_comparison).to_csv(period_csv, index=False)

    equity_curve_svg = run_dir / "equity_curve.svg"
    write_line_chart_svg(
        path=equity_curve_svg,
        title="Phase 4 REAL Blind Equity Curve (LEAN vs Local)",
        x_labels=curve_output["date"].tolist(),
        series_payload=[
            ("LEAN", curve_df["strategy_index"].to_numpy(dtype=np.float64), "#1f77b4"),
            ("Local", curve_df["benchmark_index"].to_numpy(dtype=np.float64), "#ff7f0e"),
        ],
    )

    period_svg = run_dir / "period_benchmark_comparison.svg"
    labels = [str(item["period"]) for item in period_comparison]
    strategy_vals = np.asarray([float(item["strategy_return"]) * 100.0 for item in period_comparison])
    benchmark_vals = np.asarray([float(item["benchmark_return"]) * 100.0 for item in period_comparison])
    write_grouped_bar_chart_svg(
        path=period_svg,
        title="Phase 4 REAL Blind Period Return Comparison (%)",
        labels=labels,
        strategy_values=strategy_vals,
        benchmark_values=benchmark_vals,
    )

    return {
        "source_lean_ledger": str(lean_ledger_path),
        "source_local_ledger": str(local_ledger_path),
        "period_comparison": period_comparison,
        "artifacts": {
            "equity_curve_svg": str(equity_curve_svg),
            "period_benchmark_comparison_svg": str(period_svg),
            "production_equity_curve_csv": str(equity_curve_csv),
            "production_period_comparison_csv": str(period_csv),
        },
    }
