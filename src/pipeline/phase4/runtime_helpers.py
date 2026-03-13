from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _append_local_deps() -> None:
    preferred = PROJECT_ROOT / ".depslite"
    if preferred.exists():
        preferred_str = str(preferred)
        if preferred_str not in sys.path:
            sys.path.insert(0, preferred_str)
        return

    fallback = PROJECT_ROOT / ".deps"
    if fallback.exists():
        fallback_str = str(fallback)
        if fallback_str not in sys.path:
            sys.path.insert(0, fallback_str)


def _resolve_bool_flag(
    raw: Any,
    *,
    stage_name: str,
    field_name: str,
    default: bool = False,
) -> bool:
    if raw is None:
        return bool(default)
    if isinstance(raw, bool):
        return raw
    token = str(raw).strip().lower()
    if token in {"1", "true", "yes", "y", "on"}:
        return True
    if token in {"0", "false", "no", "n", "off", ""}:
        return False
    raise ValueError(f"{stage_name} field '{field_name}' expects bool-like value, got {raw!r}")


def _create_tiny_dataset(
    root: Path,
    *,
    num_days: int,
    start_date: str = "2024-01-02",
) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range(start_date, periods=num_days)
    tickers = ["AAA", "BBB", "CCC"]

    constituents = pd.DataFrame(
        {
            "date": np.repeat(dates.values, len(tickers)),
            "ticker": np.tile(tickers, len(dates)),
        },
    )
    constituents_path = root / "constituents.csv"
    constituents.to_csv(constituents_path, index=False)

    universe_path = root / "universe.csv"
    pd.DataFrame({"symbol": tickers}).to_csv(universe_path, index=False)

    ohlcv_dir = root / "ohlcv"
    ohlcv_dir.mkdir(exist_ok=True)

    base_price = {"AAA": 100.0, "BBB": 70.0, "CCC": 40.0}
    drift = {"AAA": 0.40, "BBB": -0.15, "CCC": 0.25}

    snapshot_rows: list[dict[str, Any]] = []
    exec_rows: list[dict[str, Any]] = []

    for ticker in tickers:
        base = base_price[ticker]
        slope = drift[ticker]
        idx = np.arange(num_days, dtype=np.float64)
        close = base + slope * idx + 0.8 * np.sin(idx / 2.0)
        open_px = close * (1.0 + 0.001)
        high = close * (1.0 + 0.01)
        low = close * (1.0 - 0.01)
        volume = 500_000.0 + 10_000.0 * idx

        df = pd.DataFrame(
            {
                "date": dates,
                "adjOpen": open_px,
                "adjHigh": high,
                "adjLow": low,
                "adjClose": close,
                "adjVolume": volume,
            },
        )
        df.to_csv(ohlcv_dir / f"{ticker}.csv", index=False)

        for d, c, o, h, l, v in zip(dates, close, open_px, high, low, volume):
            snapshot_rows.append(
                {
                    "date": d,
                    "symbol": ticker,
                    "open_sofar": o,
                    "high_sofar": h,
                    "low_sofar": l,
                    "close_1545": c,
                    "volume_sofar": v,
                    "bars_count_sofar": 377,
                },
            )
            exec_rows.append(
                {
                    "date": d,
                    "symbol": ticker,
                    "timestamp": f"{d.date()} 20:59:00+00:00",
                    "close": c,
                },
            )

    macro = pd.DataFrame(
        {
            "date": dates,
            "VIX": np.linspace(12.0, 17.0, num_days),
            "T10Y2Y": np.linspace(1.2, 0.6, num_days),
            "oex_mom_20d": np.linspace(-0.02, 0.03, num_days),
        },
    )
    macro_path = root / "macro.csv"
    macro.to_csv(macro_path, index=False)

    snapshot_path = root / "snapshot_1545.csv"
    pd.DataFrame(snapshot_rows).to_csv(snapshot_path, index=False)

    exec_path = root / "exec_sequence.csv"
    pd.DataFrame(exec_rows).to_csv(exec_path, index=False)

    return {
        "constituents_path": constituents_path,
        "universe_path": universe_path,
        "ohlcv_dir": ohlcv_dir,
        "macro_path": macro_path,
        "snapshot_path": snapshot_path,
        "exec_path": exec_path,
    }


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _parse_calendar_date(value: Any, *, field_name: str) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(value)
    except Exception as exc:
        raise ValueError(f"Invalid date for {field_name}: {value!r}") from exc
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts.normalize()


def _resolve_eval_window_indices(
    *,
    calendar: pd.DatetimeIndex,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> tuple[int, int]:
    if end_date < start_date:
        raise ValueError(f"Validation end date {end_date.date()} is before start date {start_date.date()}.")

    start_idx = int(calendar.searchsorted(start_date, side="left"))
    end_idx = int(calendar.searchsorted(end_date, side="right")) - 1
    if start_idx >= len(calendar) or end_idx < 0:
        raise ValueError(
            "Validation window has no overlap with env calendar: "
            f"{start_date.date()} -> {end_date.date()}",
        )

    start_idx = max(0, start_idx)
    end_idx = min(len(calendar) - 1, end_idx)
    if end_idx < start_idx:
        raise ValueError(
            "Resolved validation window is empty after clipping: "
            f"{start_date.date()} -> {end_date.date()}",
        )
    return start_idx, end_idx


def _resolve_dataset_paths(
    env_cfg: dict[str, Any],
    *,
    prefix: str,
) -> tuple[dict[str, Path], tempfile.TemporaryDirectory[str] | None]:
    lookback = int(env_cfg.get("lookback", 8))
    tiny_days = int(env_cfg.get("tiny_days", max(lookback + 4, 12)))
    tiny_start_date = str(env_cfg.get("tiny_start_date", "2024-01-02"))

    if bool(env_cfg.get("use_tiny_data", True)):
        holder = tempfile.TemporaryDirectory(prefix=prefix)
        tiny_paths = _create_tiny_dataset(
            Path(holder.name),
            num_days=tiny_days,
            start_date=tiny_start_date,
        )
        return tiny_paths, holder

    paths = {
        "constituents_path": Path(env_cfg["constituents_path"]),
        "universe_path": Path(env_cfg["universe_path"]),
        "ohlcv_dir": Path(env_cfg["ohlcv_dir"]),
        "macro_path": Path(env_cfg["macro_path"]),
        "snapshot_path": Path(env_cfg["intraday_snapshot_path"]),
        "exec_path": Path(env_cfg["intraday_exec_path"]),
    }
    return paths, None


def _build_fee_schedule_from_env_cfg(env_cfg: dict[str, Any]) -> Any:
    from src.envs import FeeSchedule

    return FeeSchedule(
        commission_bps=float(env_cfg.get("commission_bps", 0.0)),
        slippage_bps=float(env_cfg.get("slippage_bps", 5.0)),
        sec_fee_rate=float(env_cfg.get("sec_fee_rate", 0.0)),
        sec_fee_min=float(env_cfg.get("sec_fee_min", 0.0)),
        taf_per_share=float(env_cfg.get("taf_per_share", 0.0)),
        taf_min=float(env_cfg.get("taf_min", 0.0)),
        taf_max=float(env_cfg.get("taf_max", 0.0)),
    )


def _build_env_kwargs(
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    *,
    logit_scale: float,
    cash_scale: float,
    topk: int | None,
) -> dict[str, Any]:
    return {
        "execution_mode": env_cfg.get("execution_mode", "EOD"),
        "lookback": int(env_cfg.get("lookback", 8)),
        "initial_cash": float(env_cfg.get("initial_cash", 4_000.0)),
        "ohlcv_dir": tiny_paths["ohlcv_dir"],
        "intraday_snapshot_path": tiny_paths["snapshot_path"],
        "intraday_exec_path": tiny_paths["exec_path"],
        "macro_path": tiny_paths["macro_path"],
        "constituents_path": tiny_paths["constituents_path"],
        "universe_path": tiny_paths["universe_path"],
        "universe_col": env_cfg.get("universe_col", "symbol"),
        "fee_schedule": fee_schedule,
        "logit_scale": float(logit_scale),
        "cash_scale": float(cash_scale),
        "simplex_mode": env_cfg.get("simplex_mode", "entmax15"),
        "topk": topk,
        "min_weight": float(env_cfg.get("min_weight", 0.0)),
        "band_weight": float(env_cfg.get("band_weight", 0.0)),
        "band_notional": float(env_cfg.get("band_notional", 0.0)),
        "min_trade_notional": float(env_cfg.get("min_trade_notional", 0.0)),
        "force_stock_exposure": env_cfg.get("force_stock_exposure"),
        "enable_data_cache": _resolve_bool_flag(
            env_cfg.get("enable_data_cache", True),
            stage_name="env",
            field_name="enable_data_cache",
            default=True,
        ),
        "enable_disk_cache": _resolve_bool_flag(
            env_cfg.get("enable_disk_cache", False),
            stage_name="env",
            field_name="enable_disk_cache",
            default=False,
        ),
        "disk_cache_dir": str(env_cfg.get("disk_cache_dir", "runs/cache/env_prepared")),
        "disk_cache_lock_timeout_sec": float(env_cfg.get("disk_cache_lock_timeout_sec", 180.0)),
        "skip_data_valid_mask": _resolve_bool_flag(
            env_cfg.get("skip_data_valid_mask", False),
            stage_name="env",
            field_name="skip_data_valid_mask",
            default=False,
        ),
        "episode_start_date": env_cfg.get("episode_start_date"),
        "episode_end_date": env_cfg.get("episode_end_date"),
    }


MANIFEST_REQUIRED_FIELDS = (
    "run_mode",
    "dry_run",
    "data_version",
    "start_date",
    "end_date",
    "lookback",
    "trading_days_per_year",
    "seed",
    "git_sha",
)


def _normalize_manifest_date(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "none":
        return None
    try:
        return str(pd.Timestamp(text).date())
    except Exception:
        return text


def _extract_first_config_value(
    config: dict[str, Any],
    *,
    sections: tuple[str, ...],
    keys: tuple[str, ...],
) -> Any:
    for section in sections:
        section_cfg = config.get(section, {})
        if not isinstance(section_cfg, dict):
            continue
        for key in keys:
            if key in section_cfg and section_cfg[key] is not None:
                return section_cfg[key]
    return None


def _infer_manifest_window(config: dict[str, Any], *, dry_run: bool) -> tuple[str | None, str | None]:
    sections = ("paper", "backtest", "calibration", "lean_sanity", "run", "env")
    if dry_run:
        start_keys = (
            "dry_run_start_date",
            "dry_run_tiny_start_date",
            "tiny_start_date",
            "start_date",
            "val_start_date",
            "test_start_date",
        )
        end_keys = ("dry_run_end_date", "end_date", "val_end_date", "test_end_date")
        tiny_days_keys = ("dry_run_tiny_days", "tiny_days")
    else:
        start_keys = ("start_date", "val_start_date", "test_start_date", "tiny_start_date")
        end_keys = ("end_date", "val_end_date", "test_end_date")
        tiny_days_keys = ("tiny_days",)

    resolved_start = _normalize_manifest_date(
        _extract_first_config_value(config, sections=sections, keys=start_keys),
    )
    resolved_end = _normalize_manifest_date(
        _extract_first_config_value(config, sections=sections, keys=end_keys),
    )
    if resolved_start is not None and resolved_end is None:
        tiny_days_raw = _extract_first_config_value(config, sections=sections, keys=tiny_days_keys)
        if tiny_days_raw is not None:
            tiny_days = int(tiny_days_raw)
            if tiny_days > 0:
                timeline = pd.bdate_range(start=resolved_start, periods=tiny_days)
                if len(timeline) > 0:
                    resolved_end = str(pd.Timestamp(timeline[-1]).date())
    return resolved_start, resolved_end


def _resolve_run_mode(config: dict[str, Any], *, dry_run: bool) -> str:
    run_cfg = dict(config.get("run", {}))
    env_cfg = dict(config.get("env", {}))
    use_tiny_data = bool(env_cfg.get("use_tiny_data", False))

    explicit_mode = run_cfg.get("run_mode")
    if explicit_mode is not None:
        mode = str(explicit_mode).strip().upper()
        if mode not in {"SMOKE", "REAL"}:
            raise ValueError(f"Unsupported run mode: {explicit_mode}")
        if mode == "REAL" and use_tiny_data:
            raise ValueError("REAL mode forbids env.use_tiny_data=true")
        return mode

    return "SMOKE" if dry_run or use_tiny_data else "REAL"


def _hydrate_manifest(
    *,
    manifest: dict[str, Any],
    config: dict[str, Any],
    dry_run: bool,
    start_date: Any = None,
    end_date: Any = None,
    lookback: int | None = None,
    trading_days_per_year: int | None = None,
    run_mode: str | None = None,
) -> dict[str, Any]:
    hydrated = dict(manifest)
    env_cfg = dict(config.get("env", {}))
    run_cfg = dict(config.get("run", {}))

    resolved_mode = str(
        run_mode if run_mode is not None else hydrated.get("run_mode", _resolve_run_mode(config, dry_run=dry_run)),
    ).strip().upper()
    if resolved_mode not in {"SMOKE", "REAL"}:
        raise ValueError(f"Unsupported run mode: {resolved_mode}")
    if resolved_mode == "REAL" and bool(env_cfg.get("use_tiny_data", False)):
        raise ValueError("REAL mode forbids env.use_tiny_data=true")
    hydrated["run_mode"] = resolved_mode
    hydrated["dry_run"] = bool(hydrated.get("dry_run", dry_run))

    git_sha = str(hydrated.get("git_sha", hydrated.get("git_hash", "unknown")))
    hydrated["git_sha"] = git_sha
    hydrated["git_hash"] = str(hydrated.get("git_hash", git_sha))

    if hydrated.get("data_version") in (None, ""):
        hydrated["data_version"] = str(run_cfg.get("data_version", "unknown"))

    seed_value = hydrated.get("seed", config.get("seed", 0))
    hydrated["seed"] = int(seed_value)

    resolved_lookback = lookback if lookback is not None else hydrated.get("lookback", env_cfg.get("lookback"))
    hydrated["lookback"] = None if resolved_lookback is None else int(resolved_lookback)

    resolved_trading_days = (
        trading_days_per_year
        if trading_days_per_year is not None
        else hydrated.get("trading_days_per_year", run_cfg.get("trading_days_per_year", 252))
    )
    hydrated["trading_days_per_year"] = None if resolved_trading_days is None else int(resolved_trading_days)

    resolved_start = _normalize_manifest_date(start_date if start_date is not None else hydrated.get("start_date"))
    resolved_end = _normalize_manifest_date(end_date if end_date is not None else hydrated.get("end_date"))
    if resolved_start is None or resolved_end is None:
        inferred_start, inferred_end = _infer_manifest_window(config, dry_run=dry_run)
        if resolved_start is None:
            resolved_start = inferred_start
        if resolved_end is None:
            resolved_end = inferred_end
    hydrated["start_date"] = resolved_start
    hydrated["end_date"] = resolved_end

    for key in MANIFEST_REQUIRED_FIELDS:
        hydrated.setdefault(key, None)

    return hydrated


def _build_run_manifest(
    *,
    run_id: str,
    seed: int,
    data_version: str,
    model_signature: str,
    fee_schedule_id: str,
    config: dict[str, Any],
    dry_run: bool,
    start_date: Any = None,
    end_date: Any = None,
    lookback: int | None = None,
    trading_days_per_year: int | None = None,
    run_mode: str | None = None,
) -> dict[str, Any]:
    try:
        git_sha = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=PROJECT_ROOT,
                text=True,
            )
            .strip()
        )
    except Exception:
        git_sha = "unknown"

    config_blob = json.dumps(config, sort_keys=True, ensure_ascii=True).encode("utf-8")
    config_hash = hashlib.sha256(config_blob).hexdigest()[:16]
    raw_manifest = {
        "run_id": run_id,
        "seed": int(seed),
        "git_sha": git_sha,
        "git_hash": git_sha,
        "data_version": data_version,
        "config_hash": config_hash,
        "model_signature": model_signature,
        "fee_schedule_id": fee_schedule_id,
    }
    return _hydrate_manifest(
        manifest=raw_manifest,
        config=config,
        dry_run=dry_run,
        start_date=start_date,
        end_date=end_date,
        lookback=lookback,
        trading_days_per_year=trading_days_per_year,
        run_mode=run_mode,
    )


def _compute_val_sharpe(log_returns: np.ndarray) -> float:
    if log_returns.size < 2:
        return 0.0
    sigma = float(log_returns.std(ddof=1))
    if sigma <= 1e-12:
        return 0.0
    return float(np.sqrt(252.0) * float(log_returns.mean()) / sigma)
