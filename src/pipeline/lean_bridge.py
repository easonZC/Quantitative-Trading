from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.pipeline.phase4.reporting import sanitize_track_token, write_phase4_target_weights_csv


def parse_lean_point_timestamp(raw_x: Any) -> pd.Timestamp | None:
    try:
        value = float(raw_x)
    except (TypeError, ValueError):
        return None

    abs_value = abs(value)
    unit = "s"
    if abs_value > 1e14:
        unit = "ns"
    elif abs_value > 1e11:
        unit = "ms"

    try:
        ts = pd.to_datetime(value, unit=unit, utc=True)
    except Exception:
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts.normalize()


def _extract_lean_series_dataframe(
    charts: dict[str, Any],
    *,
    chart_candidates: tuple[str, ...],
    series_candidates: tuple[str, ...],
) -> pd.DataFrame:
    chart_lookup = {str(key).strip().lower(): value for key, value in charts.items()}
    values: list[Any] = []

    for chart_name in chart_candidates:
        chart_obj = chart_lookup.get(chart_name.lower())
        if not isinstance(chart_obj, dict):
            continue
        series_obj = chart_obj.get("Series", chart_obj.get("series", {}))
        if not isinstance(series_obj, dict):
            continue
        series_lookup = {str(key).strip().lower(): value for key, value in series_obj.items()}
        for series_name in series_candidates:
            candidate = series_lookup.get(series_name.lower())
            if not isinstance(candidate, dict):
                continue
            points = candidate.get("Values", candidate.get("values", []))
            if isinstance(points, list) and points:
                values = points
                break
        if values:
            break

    rows: list[dict[str, Any]] = []
    for point in values:
        if isinstance(point, (list, tuple)):
            if not point:
                continue
            ts = parse_lean_point_timestamp(point[0])
            if ts is None:
                continue
            raw_y = point[-1] if len(point) > 1 else None
            try:
                value = float(raw_y)
            except (TypeError, ValueError):
                continue
            rows.append({"date": ts, "value": value})
            continue
        if not isinstance(point, dict):
            continue
        raw_x = point.get("x", point.get("X"))
        ts = parse_lean_point_timestamp(raw_x)
        if ts is None:
            continue
        raw_y = point.get("y", point.get("Y"))
        if raw_y is None:
            raw_y = point.get("close", point.get("Close"))
        if raw_y is None:
            raw_y = point.get("value", point.get("Value"))
        try:
            value = float(raw_y)
        except (TypeError, ValueError):
            continue
        rows.append({"date": ts, "value": value})

    if not rows:
        return pd.DataFrame(columns=["date", "value"])
    frame = pd.DataFrame(rows)
    frame = frame.sort_values("date", kind="mergesort")
    frame = frame.groupby("date", as_index=False)["value"].last()
    return frame.reset_index(drop=True)


def parse_lean_chart_series(result_payload: dict[str, Any]) -> dict[str, pd.DataFrame]:
    charts_raw = result_payload.get("Charts", result_payload.get("charts", {}))
    if not isinstance(charts_raw, dict):
        empty = pd.DataFrame(columns=["date", "value"])
        return {"strategy": empty.copy(), "benchmark": empty.copy()}

    strategy_series = _extract_lean_series_dataframe(
        charts_raw,
        chart_candidates=("Strategy Equity", "Equity", "Portfolio Equity"),
        series_candidates=("Equity", "Strategy Equity", "Performance"),
    )
    benchmark_series = _extract_lean_series_dataframe(
        charts_raw,
        chart_candidates=("Benchmark",),
        series_candidates=("Benchmark", "Benchmark Performance"),
    )
    return {
        "strategy": strategy_series,
        "benchmark": benchmark_series,
    }


def build_phase4_weights_replay_algorithm_source() -> str:
    return (
        "from AlgorithmImports import *\n"
        "import csv\n"
        "import math\n"
        "from datetime import datetime\n"
        "\n"
        "\n"
        "class Phase4WeightsReplayAlgorithm(QCAlgorithm):\n"
        "    def initialize(self):\n"
        "        start_raw = str(self.get_parameter('start_date')).strip()\n"
        "        end_raw = str(self.get_parameter('end_date')).strip()\n"
        "        if not start_raw or not end_raw:\n"
        "            raise ValueError('start_date/end_date parameters are required')\n"
        "        start_parts = [int(x) for x in start_raw.split('-')]\n"
        "        end_parts = [int(x) for x in end_raw.split('-')]\n"
        "        self.set_start_date(start_parts[0], start_parts[1], start_parts[2])\n"
        "        self.set_end_date(end_parts[0], end_parts[1], end_parts[2])\n"
        "\n"
        "        initial_cash_raw = str(self.get_parameter('initial_cash')).strip()\n"
        "        initial_cash = float(initial_cash_raw) if initial_cash_raw else 100000.0\n"
        "        self.set_cash(initial_cash)\n"
        "\n"
        "        benchmark = str(self.get_parameter('benchmark')).strip().upper()\n"
        "        if benchmark:\n"
        "            self.set_benchmark(benchmark)\n"
        "\n"
        "        tickers_csv = str(self.get_parameter('tickers')).strip()\n"
        "        tickers = [token.strip().upper() for token in tickers_csv.split(',') if token.strip()]\n"
        "        if not tickers:\n"
        "            raise ValueError('No tickers were provided in tickers parameter')\n"
        "\n"
        "        self._symbols = {}\n"
        "        for ticker in tickers:\n"
        "            security = self.add_equity(\n"
        "                ticker,\n"
        "                Resolution.DAILY,\n"
        "                data_normalization_mode=DataNormalizationMode.RAW,\n"
        "            )\n"
        "            self._symbols[ticker] = security.symbol\n"
        "\n"
        "        self._weights_by_date = {}\n"
        "        weights_path = str(self.get_parameter('weights_path')).strip()\n"
        "        if not weights_path:\n"
        "            raise ValueError('weights_path parameter is required')\n"
        "\n"
        "        with open(weights_path, 'r', newline='') as csv_file:\n"
        "            reader = csv.DictReader(csv_file)\n"
        "            for row in reader:\n"
        "                ticker = str(row.get('ticker', '')).strip().upper()\n"
        "                if not ticker or ticker == 'CASH':\n"
        "                    continue\n"
        "                date_raw = str(row.get('date', '')).strip()\n"
        "                if not date_raw:\n"
        "                    continue\n"
        "                try:\n"
        "                    date_key = datetime.strptime(date_raw, '%Y-%m-%d').date()\n"
        "                except Exception:\n"
        "                    continue\n"
        "                try:\n"
        "                    weight = float(row.get('target_weight', row.get('w_target', '0')))\n"
        "                except Exception:\n"
        "                    weight = 0.0\n"
        "                if not math.isfinite(weight):\n"
        "                    weight = 0.0\n"
        "                if date_key not in self._weights_by_date:\n"
        "                    self._weights_by_date[date_key] = {}\n"
        "                self._weights_by_date[date_key][ticker] = weight\n"
        "\n"
        "        self._last_rebalance_date = None\n"
        "\n"
        "    def on_data(self, slice):\n"
        "        current_date = self.time.date()\n"
        "        if current_date == self._last_rebalance_date:\n"
        "            return\n"
        "        weights = self._weights_by_date.get(current_date)\n"
        "        if weights is None:\n"
        "            return\n"
        "        self._last_rebalance_date = current_date\n"
        "\n"
        "        targets = []\n"
        "        for ticker, symbol in self._symbols.items():\n"
        "            security = self.Securities[symbol]\n"
        "            if (not security.HasData) or (security.Price is None) or (security.Price <= 0):\n"
        "                continue\n"
        "            weight = float(weights.get(ticker, 0.0))\n"
        "            targets.append(PortfolioTarget(symbol, weight))\n"
        "        if targets:\n"
        "            self.set_holdings(targets, liquidate_existing_holdings=True)\n"
    )


def resolve_lean_results_dir(
    *,
    project_root: Path,
    runtime_state: dict[str, Any],
    track_dir: Path,
) -> Path:
    explicit_results_dir = runtime_state.get("results_dir")
    if explicit_results_dir:
        results_dir = Path(str(explicit_results_dir))
    else:
        results_dir = track_dir / "lean_launcher_results"
    if not results_dir.is_absolute():
        results_dir = project_root / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def resolve_lean_data_dir(
    *,
    project_root: Path,
    runtime_state: dict[str, Any],
    lean_cfg: dict[str, Any],
) -> Path:
    explicit_data_dir = lean_cfg.get("data_dir")
    if explicit_data_dir:
        data_dir = Path(str(explicit_data_dir))
        if not data_dir.is_absolute():
            data_dir = project_root / data_dir
        return data_dir
    lean_root = Path(str(runtime_state["lean_root"]))
    return lean_root / "Data"


def build_phase4_lean_launcher_config_payload(
    *,
    project_root: Path,
    algorithm_id: str,
    algorithm_path: Path,
    data_dir: Path,
    results_dir: Path,
    weights_path: Path,
    tickers: list[str],
    start_date: str,
    end_date: str,
    initial_cash: float,
    benchmark: str,
    python_venv: str | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "environment": "backtesting",
        "algorithm-type-name": "Phase4WeightsReplayAlgorithm",
        "algorithm-language": "Python",
        "algorithm-location": str(algorithm_path),
        "algorithm-id": algorithm_id,
        "backtest-name": algorithm_id,
        "results-destination-folder": str(results_dir),
        "data-folder": str(data_dir),
        "log-handler": "QuantConnect.Logging.CompositeLogHandler",
        "messaging-handler": "QuantConnect.Messaging.Messaging",
        "job-queue-handler": "QuantConnect.Queues.JobQueue",
        "api-handler": "QuantConnect.Api.Api",
        "map-file-provider": "QuantConnect.Data.Auxiliary.LocalDiskMapFileProvider",
        "factor-file-provider": "QuantConnect.Data.Auxiliary.LocalDiskFactorFileProvider",
        "data-provider": "QuantConnect.Lean.Engine.DataFeeds.DefaultDataProvider",
        "data-channel-provider": "DataChannelProvider",
        "object-store": "QuantConnect.Lean.Engine.Storage.LocalObjectStore",
        "data-aggregator": "QuantConnect.Lean.Engine.DataFeeds.AggregationManager",
        "python-additional-paths": [str(project_root)],
        "parameters": {
            "weights_path": str(weights_path),
            "tickers": ",".join(tickers),
            "start_date": str(start_date),
            "end_date": str(end_date),
            "initial_cash": f"{float(initial_cash):.6f}",
            "benchmark": str(benchmark),
        },
        "environments": {
            "backtesting": {
                "live-mode": False,
                "setup-handler": "QuantConnect.Lean.Engine.Setup.BacktestingSetupHandler",
                "result-handler": "QuantConnect.Lean.Engine.Results.BacktestingResultHandler",
                "data-feed-handler": "QuantConnect.Lean.Engine.DataFeeds.FileSystemDataFeed",
                "real-time-handler": "QuantConnect.Lean.Engine.RealTime.BacktestingRealTimeHandler",
                "history-provider": [
                    "QuantConnect.Lean.Engine.HistoricalData.SubscriptionDataReaderHistoryProvider",
                ],
                "transaction-handler": "QuantConnect.Lean.Engine.TransactionHandlers.BacktestingTransactionHandler",
            },
        },
    }
    if python_venv:
        payload["python-venv"] = python_venv
    return payload


def load_lean_result_payload(
    *,
    results_dir: Path,
    algorithm_id: str,
) -> tuple[Path, dict[str, Any]]:
    expected = results_dir / f"{algorithm_id}.json"
    candidates: list[Path] = []
    if expected.exists():
        candidates.append(expected)
    candidates.extend(
        sorted(
            [path for path in results_dir.glob("*.json") if path not in candidates],
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        ),
    )
    for candidate in candidates:
        try:
            with candidate.open("r", encoding="utf-8") as fp:
                payload = json.load(fp) or {}
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        charts = payload.get("Charts", payload.get("charts"))
        if isinstance(charts, dict) and charts:
            return candidate, payload
    raise RuntimeError(
        "LEAN launcher completed but no usable result JSON with charts was found under "
        f"{results_dir}.",
    )


def load_lean_order_events(
    *,
    results_dir: Path,
    algorithm_id: str,
) -> list[dict[str, Any]]:
    expected = results_dir / f"{algorithm_id}-order-events.json"
    candidates: list[Path] = []
    if expected.exists():
        candidates.append(expected)
    candidates.extend(
        sorted(
            [path for path in results_dir.glob("*-order-events.json") if path not in candidates],
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        ),
    )
    for candidate in candidates:
        try:
            with candidate.open("r", encoding="utf-8") as fp:
                payload = json.load(fp) or []
        except Exception:
            continue
        if isinstance(payload, list):
            return payload
    return []


def summarize_lean_order_events(
    order_events: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for event in order_events:
        if not isinstance(event, dict):
            continue
        try:
            fill_qty = float(event.get("fillQuantity", 0.0))
        except (TypeError, ValueError):
            fill_qty = 0.0
        try:
            fill_price = float(event.get("fillPrice", 0.0))
        except (TypeError, ValueError):
            fill_price = 0.0
        if fill_qty == 0.0 or fill_price <= 0.0:
            continue

        notional = abs(fill_qty * fill_price)
        if notional <= 0.0:
            continue

        fee_raw = event.get("orderFeeAmount", 0.0)
        try:
            fee = float(fee_raw)
        except (TypeError, ValueError):
            fee = 0.0

        ts = parse_lean_point_timestamp(event.get("time"))
        if ts is None:
            continue
        date_key = str(pd.Timestamp(ts).date())
        bucket = summary.setdefault(date_key, {"turnover_dollar": 0.0, "fees_dollar": 0.0})
        bucket["turnover_dollar"] += float(notional)
        bucket["fees_dollar"] += float(abs(fee))
    return summary


def build_lean_rows_from_result_payload(
    *,
    local_steps: list[Any],
    result_payload: dict[str, Any],
    initial_cash: float,
    order_event_summary: dict[str, dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    parsed = parse_lean_chart_series(result_payload)
    strategy_series = parsed["strategy"].copy()
    if strategy_series.empty:
        raise RuntimeError("LEAN result JSON does not contain Strategy Equity chart data.")

    strategy_series["date"] = pd.to_datetime(strategy_series["date"]).dt.normalize()
    strategy_series["date"] = strategy_series["date"].astype("datetime64[ns]")
    strategy_series = (
        strategy_series.sort_values("date", kind="mergesort")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    strategy_series = strategy_series.rename(columns={"value": "nav_after_trade"})
    strategy_series["nav_after_trade"] = strategy_series["nav_after_trade"].astype(float)

    local_dates = pd.DataFrame({"date": pd.to_datetime([str(step.date) for step in local_steps])})
    local_dates["date"] = local_dates["date"].dt.normalize().astype("datetime64[ns]")
    local_dates = local_dates.sort_values("date", kind="mergesort")
    aligned = pd.merge_asof(
        local_dates,
        strategy_series[["date", "nav_after_trade"]].sort_values("date", kind="mergesort"),
        on="date",
        direction="backward",
    )
    aligned["nav_after_trade"] = aligned["nav_after_trade"].ffill().bfill()
    if aligned["nav_after_trade"].isna().any():
        raise RuntimeError(
            "LEAN strategy equity cannot be aligned to local ledger dates for Phase4 tracking.",
        )

    nav_values = aligned["nav_after_trade"].to_numpy(dtype=np.float64)
    if nav_values.size != len(local_steps):
        raise RuntimeError("LEAN/local alignment produced mismatched number of rows.")

    lean_rows: list[dict[str, Any]] = []
    prev_nav = float(initial_cash)
    order_summary = order_event_summary or {}
    for record, nav_after in zip(local_steps, nav_values):
        nav_after_value = float(nav_after)
        date_key = str(record.date)
        date_summary = order_summary.get(date_key, {})
        lean_rows.append(
            {
                "step": int(record.step),
                "date": str(record.date),
                "nav_before_trade": float(prev_nav),
                "nav_after_trade": nav_after_value,
                "turnover_dollar": float(date_summary.get("turnover_dollar", 0.0)),
                "fees_dollar": float(date_summary.get("fees_dollar", 0.0)),
                "w_hard": np.asarray(record.w_hard, dtype=np.float64),
            },
        )
        prev_nav = nav_after_value
    return lean_rows


def build_lean_runtime_state(
    *,
    project_root: Path,
    lean_cfg: dict[str, Any],
    execution_mode: str,
) -> dict[str, Any]:
    lean_root = Path(lean_cfg.get("root_dir", "Lean"))
    if not lean_root.is_absolute():
        lean_root = project_root / lean_root
    launcher_config = lean_root / "Launcher" / "config.json"
    launcher_dll = lean_root / "Launcher" / "bin" / "Release" / "QuantConnect.Lean.Launcher.dll"
    dotnet_cfg_raw = lean_cfg.get("dotnet_path")
    dotnet_path = str(dotnet_cfg_raw).strip() if dotnet_cfg_raw is not None else ""
    if dotnet_path:
        resolved_dotnet = Path(dotnet_path)
        if not resolved_dotnet.is_absolute():
            resolved_dotnet = project_root / resolved_dotnet
        dotnet_path = str(resolved_dotnet)
    else:
        discovered = shutil.which("dotnet")
        dotnet_path = "" if discovered is None else str(discovered)
    dotnet_available = bool(dotnet_path and Path(dotnet_path).exists())
    return {
        "lean_root": str(lean_root),
        "launcher_config": str(launcher_config),
        "launcher_config_exists": bool(launcher_config.exists()),
        "launcher_dll": str(launcher_dll),
        "launcher_dll_exists": bool(launcher_dll.exists()),
        "dotnet_available": dotnet_available,
        "dotnet_path": (dotnet_path or None),
        "execution_mode": str(execution_mode),
    }


def assert_real_lean_runtime_available(
    *,
    project_root: Path,
    lean_cfg: dict[str, Any],
    stage_name: str,
) -> dict[str, Any]:
    runtime_state = build_lean_runtime_state(
        project_root=project_root,
        lean_cfg=lean_cfg,
        execution_mode="lean_launcher",
    )
    missing: list[str] = []
    if not bool(runtime_state["launcher_config_exists"]):
        missing.append("Lean/Launcher/config.json")
    if not bool(runtime_state["launcher_dll_exists"]):
        missing.append("Lean/Launcher/bin/Release/QuantConnect.Lean.Launcher.dll")
    if not bool(runtime_state["dotnet_available"]):
        missing.append("dotnet")
    if missing:
        raise RuntimeError(
            f"{stage_name} REAL requires runnable LEAN launcher runtime and forbids proxy_ledger_replay; "
            f"missing={missing}",
        )
    return runtime_state


def assert_real_stage_no_proxy_backend(
    *,
    stage_name: str,
    execution_mode: str,
) -> None:
    mode = str(execution_mode).strip().lower()
    if mode == "proxy_ledger_replay":
        raise RuntimeError(
            f"{stage_name} REAL forbids proxy_ledger_replay backend; got execution_mode={execution_mode!r}.",
        )


def run_true_lean_launcher_backtest(
    *,
    project_root: Path,
    track_id: str,
    track_dir: Path,
    runtime_state: dict[str, Any],
    lean_cfg: dict[str, Any],
    local_steps: list[Any],
    tickers: list[str],
    initial_cash: float,
) -> tuple[list[dict[str, Any]], Path]:
    launcher_dll = Path(str(runtime_state["launcher_dll"]))
    launcher_dir = launcher_dll.parent
    dotnet_exec = str(runtime_state.get("dotnet_path") or "dotnet")

    results_dir = resolve_lean_results_dir(project_root=project_root, runtime_state=runtime_state, track_dir=track_dir)
    data_dir = resolve_lean_data_dir(project_root=project_root, runtime_state=runtime_state, lean_cfg=lean_cfg)
    if not data_dir.exists():
        raise FileNotFoundError(f"LEAN data directory does not exist: {data_dir}")

    weights_path = track_dir / "lean_target_weights.csv"
    write_phase4_target_weights_csv(
        path=weights_path,
        local_steps=local_steps,
        tickers=tickers,
    )

    algorithm_path = track_dir / "phase4_weights_replay_algorithm.py"
    algorithm_path.write_text(build_phase4_weights_replay_algorithm_source(), encoding="utf-8")

    run_token = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    algorithm_id = f"{sanitize_track_token(track_id)}_{run_token}"
    benchmark = str(lean_cfg.get("benchmark", "SPY")).strip().upper()
    if not benchmark:
        benchmark = "SPY"
    python_venv_raw = lean_cfg.get("python_venv")
    python_venv = None if python_venv_raw is None else str(python_venv_raw).strip()
    start_date = str(local_steps[0].date)
    end_date = str(local_steps[-1].date)

    launcher_cfg_path = track_dir / "lean_launcher_config.json"
    launcher_payload = build_phase4_lean_launcher_config_payload(
        project_root=project_root,
        algorithm_id=algorithm_id,
        algorithm_path=algorithm_path,
        data_dir=data_dir,
        results_dir=results_dir,
        weights_path=weights_path,
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        initial_cash=float(initial_cash),
        benchmark=benchmark,
        python_venv=python_venv,
    )
    with launcher_cfg_path.open("w", encoding="utf-8") as fp:
        json.dump(launcher_payload, fp, ensure_ascii=True, indent=2)

    timeout_seconds = int(lean_cfg.get("launcher_timeout_seconds", 1800))
    cmd = [dotnet_exec, str(launcher_dll), "--config", str(launcher_cfg_path)]
    proc = subprocess.run(
        cmd,
        cwd=str(launcher_dir),
        capture_output=True,
        text=True,
        check=False,
        timeout=max(timeout_seconds, 1),
    )
    if proc.returncode != 0:
        stdout_tail = "\n".join(str(proc.stdout or "").splitlines()[-40:])
        stderr_tail = "\n".join(str(proc.stderr or "").splitlines()[-40:])
        try:
            lean_result_path, result_payload = load_lean_result_payload(
                results_dir=results_dir,
                algorithm_id=algorithm_id,
            )
        except Exception as exc:
            raise RuntimeError(
                "LEAN launcher failed for Phase4 REAL "
                f"(track_id={track_id}, returncode={proc.returncode}). "
                f"stdout_tail={stdout_tail!r} stderr_tail={stderr_tail!r} config={launcher_cfg_path}",
            ) from exc

        print(
            "LEAN launcher returned non-zero exit code but produced results; "
            f"returncode={proc.returncode} track_id={track_id} result={lean_result_path}",
        )
        order_events = load_lean_order_events(results_dir=results_dir, algorithm_id=algorithm_id)
        order_summary = summarize_lean_order_events(order_events)
        lean_rows = build_lean_rows_from_result_payload(
            local_steps=local_steps,
            result_payload=result_payload,
            initial_cash=float(initial_cash),
            order_event_summary=order_summary,
        )
        return lean_rows, lean_result_path

    lean_result_path, result_payload = load_lean_result_payload(
        results_dir=results_dir,
        algorithm_id=algorithm_id,
    )
    order_events = load_lean_order_events(results_dir=results_dir, algorithm_id=algorithm_id)
    order_summary = summarize_lean_order_events(order_events)
    lean_rows = build_lean_rows_from_result_payload(
        local_steps=local_steps,
        result_payload=result_payload,
        initial_cash=float(initial_cash),
        order_event_summary=order_summary,
    )
    return lean_rows, lean_result_path
