from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


LEDGER_REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "nav",
    "log_return",
    "turnover",
    "costs_total",
    "weights_cash",
    "weights_assets",
)

_LEGACY_LEDGER_REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "nav_before_trade",
    "nav_after_trade",
    "turnover_dollar",
    "fees_dollar",
)


def _ensure_parquet_engine() -> None:
    if "pyarrow" in sys.modules or "fastparquet" in sys.modules:
        return
    root = Path(__file__).resolve().parents[2]
    site_packages = root / ".venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if site_packages.exists():
        site_packages_str = str(site_packages)
        if site_packages_str not in sys.path:
            sys.path.insert(0, site_packages_str)


def _coerce_weights_assets(value: Any) -> list[float]:
    if isinstance(value, np.ndarray):
        return [float(x) for x in value.reshape(-1).tolist()]
    if isinstance(value, (list, tuple)):
        return [float(x) for x in value]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        token = value.strip()
        if not token:
            return []
        parsed = json.loads(token)
        if isinstance(parsed, (list, tuple)):
            return [float(x) for x in parsed]
    return []


def _coerce_weights_cash(value: Any, *, fallback_assets: list[float]) -> float:
    try:
        cash = float(value)
    except (TypeError, ValueError):
        cash = float(1.0 - float(np.sum(fallback_assets)))
    if not np.isfinite(cash):
        cash = float(1.0 - float(np.sum(fallback_assets)))
    return float(cash)


def _coerce_date_column(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out = out.sort_values("date", kind="mergesort")
    out = out.drop_duplicates("date", keep="last")
    return out.reset_index(drop=True)


def _inject_required_columns_from_legacy(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["nav"] = out["nav_after_trade"].astype(float)
    out["turnover"] = out["turnover_dollar"].astype(float)
    out["costs_total"] = out["fees_dollar"].astype(float)

    nav_array = out["nav"].to_numpy(dtype=np.float64)
    prev_nav = np.roll(nav_array, 1)
    first_nav = float(out["nav_before_trade"].iloc[0])
    prev_nav[0] = first_nav
    out["log_return"] = np.log(np.maximum(nav_array, 1e-12) / np.maximum(prev_nav, 1e-12))

    if "weights_assets" not in out.columns and "w_hard" in out.columns:
        out["weights_assets"] = [
            np.asarray(value, dtype=np.float64).reshape(-1)[:-1].tolist()
            for value in out["w_hard"]
        ]
    if "weights_cash" not in out.columns and "w_hard" in out.columns:
        out["weights_cash"] = [
            float(np.asarray(value, dtype=np.float64).reshape(-1)[-1]) for value in out["w_hard"]
        ]
    if "weights_assets" not in out.columns:
        out["weights_assets"] = [[] for _ in range(len(out))]
    if "weights_cash" not in out.columns:
        out["weights_cash"] = np.nan
    return out


def normalize_ledger_frame(ledger_df: pd.DataFrame) -> pd.DataFrame:
    frame = _coerce_date_column(ledger_df)
    columns = set(frame.columns)
    required = set(LEDGER_REQUIRED_COLUMNS)
    legacy = set(_LEGACY_LEDGER_REQUIRED_COLUMNS)

    if not required.issubset(columns):
        if not legacy.issubset(columns):
            missing_required = sorted(required.difference(columns))
            missing_legacy = sorted(legacy.difference(columns))
            raise ValueError(
                "Ledger frame is missing required schema columns. "
                f"required_missing={missing_required}, legacy_missing={missing_legacy}",
            )
        frame = _inject_required_columns_from_legacy(frame)

    frame["nav"] = frame["nav"].astype(float)
    frame["log_return"] = frame["log_return"].astype(float)
    frame["turnover"] = frame["turnover"].astype(float)
    frame["costs_total"] = frame["costs_total"].astype(float)

    weights_assets = [_coerce_weights_assets(value) for value in frame["weights_assets"]]
    frame["weights_cash"] = [
        _coerce_weights_cash(value, fallback_assets=assets)
        for value, assets in zip(frame["weights_cash"], weights_assets)
    ]
    frame["weights_assets"] = [json.dumps(assets, ensure_ascii=True) for assets in weights_assets]

    if "nav_before_trade" not in frame.columns:
        scale = np.exp(np.clip(frame["log_return"].to_numpy(dtype=np.float64), -50.0, 50.0))
        frame["nav_before_trade"] = frame["nav"].to_numpy(dtype=np.float64) / np.maximum(scale, 1e-12)
    else:
        frame["nav_before_trade"] = frame["nav_before_trade"].astype(float)

    frame["nav_after_trade"] = frame["nav"].astype(float)
    frame["turnover_dollar"] = frame["turnover"].astype(float)
    frame["fees_dollar"] = frame["costs_total"].astype(float)
    base_nav = frame["nav_before_trade"].abs().clip(lower=1e-12)
    frame["turnover_ratio"] = frame["turnover_dollar"] / base_nav
    frame["fee_ratio"] = frame["fees_dollar"] / base_nav

    return frame.reset_index(drop=True)


def read_ledger(path: str | Path) -> pd.DataFrame:
    ledger_path = Path(path)
    suffix = ledger_path.suffix.lower()
    if suffix == ".parquet":
        _ensure_parquet_engine()
        try:
            raw = pd.read_parquet(ledger_path)
        except Exception:
            raw = pd.read_csv(ledger_path)
    elif suffix == ".csv":
        raw = pd.read_csv(ledger_path)
    else:
        raise ValueError(f"Unsupported ledger format: {ledger_path}")
    return normalize_ledger_frame(raw)


def write_ledger(frame: pd.DataFrame, path: str | Path) -> None:
    ledger_path = Path(path)
    normalized = normalize_ledger_frame(frame)
    suffix = ledger_path.suffix.lower()
    if suffix == ".parquet":
        _ensure_parquet_engine()
        try:
            normalized.to_parquet(ledger_path, index=False)
        except Exception:
            normalized.to_csv(ledger_path, index=False)
    elif suffix == ".csv":
        normalized.to_csv(ledger_path, index=False)
    else:
        raise ValueError(f"Unsupported ledger format: {ledger_path}")
