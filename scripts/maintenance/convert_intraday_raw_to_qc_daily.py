#!/usr/bin/env python
"""Convert intraday raw snapshot parquet into QC daily data (RAW) format.

Output structure under data/lean/Data:
  equity/usa/daily/{symbol}.zip (contains {symbol}.csv)
  equity/usa/map_files/{symbol}.csv
  equity/usa/factor_files/{symbol}.csv (if missing)
"""
from __future__ import annotations

import io
import math
import zipfile
from pathlib import Path
import shutil

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_PATH = ROOT / "data" / "intraday" / "raw" / "snapshot_1545.parquet"
OUTPUT_ROOT = ROOT / "data" / "lean" / "Data" / "equity" / "usa"
DAILY_DIR = OUTPUT_ROOT / "daily"
MAP_DIR = OUTPUT_ROOT / "map_files"
FACTOR_DIR = OUTPUT_ROOT / "factor_files"
LEAN_DATA_ROOT = ROOT / "Lean" / "Data"

PRICE_SCALE = 10000
MAP_END_DATE = "20501231"
DEFAULT_EXCHANGE = "Q"


def _ensure_dirs() -> None:
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    FACTOR_DIR.mkdir(parents=True, exist_ok=True)


def _sync_support_dirs() -> None:
    src_symbol_props = LEAN_DATA_ROOT / "symbol-properties"
    if src_symbol_props.exists():
        dest = ROOT / "data" / "lean" / "Data" / "symbol-properties"
        dest.mkdir(parents=True, exist_ok=True)
        for item in src_symbol_props.glob("*"):
            if item.is_file():
                shutil.copy2(item, dest / item.name)

    src_market_hours = LEAN_DATA_ROOT / "market-hours"
    if src_market_hours.exists():
        dest = ROOT / "data" / "lean" / "Data" / "market-hours"
        dest.mkdir(parents=True, exist_ok=True)
        for item in src_market_hours.glob("*"):
            if item.is_file():
                shutil.copy2(item, dest / item.name)

    src_interest = LEAN_DATA_ROOT / "alternative" / "interest-rate" / "usa" / "interest-rate.csv"
    if src_interest.exists():
        dest = ROOT / "data" / "lean" / "Data" / "alternative" / "interest-rate" / "usa"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_interest, dest / "interest-rate.csv")


def _sync_map_files(symbols: set[str]) -> None:
    src_map = LEAN_DATA_ROOT / "equity" / "usa" / "map_files"
    if src_map.exists():
        for item in src_map.glob("*.csv"):
            shutil.copy2(item, MAP_DIR / item.name)

    missing = [sym for sym in symbols if not (MAP_DIR / f"{sym}.csv").exists()]
    for sym in missing:
        _ensure_map_file(sym, first_date="20240102")


def _qc_price(value: float) -> int:
    return int(round(float(value) * PRICE_SCALE))


def _build_daily_lines(frame: pd.DataFrame) -> list[str]:
    frame = frame.dropna(
        subset=["open_sofar", "high_sofar", "low_sofar", "close_1545", "volume_sofar"],
    ).copy()
    if frame.empty:
        return []

    frame["date"] = pd.to_datetime(frame["date"]).dt.tz_localize(None).dt.normalize()

    grouped = frame.groupby("date", as_index=False).agg(
        open=("open_sofar", "first"),
        high=("high_sofar", "max"),
        low=("low_sofar", "min"),
        close=("close_1545", "last"),
        volume=("volume_sofar", "last"),
    )

    lines: list[str] = []
    for _, row in grouped.iterrows():
        date = row["date"]
        open_px = float(row["open"])
        high_px = float(row["high"])
        low_px = float(row["low"])
        close_px = float(row["close"])
        vol = float(row["volume"])
        if not all(math.isfinite(x) for x in (open_px, high_px, low_px, close_px, vol)):
            continue
        if close_px <= 0 or high_px <= 0 or low_px <= 0 or open_px <= 0:
            continue
        date_str = date.strftime("%Y%m%d 00:00")
        line = (
            f"{date_str},"
            f"{_qc_price(open_px)},"
            f"{_qc_price(high_px)},"
            f"{_qc_price(low_px)},"
            f"{_qc_price(close_px)},"
            f"{int(round(vol))}"
        )
        lines.append(line)

    return lines


def _write_zip(symbol_lower: str, lines: list[str]) -> None:
    zip_path = DAILY_DIR / f"{symbol_lower}.zip"
    csv_name = f"{symbol_lower}.csv"
    payload = "\n".join(lines) + "\n"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(csv_name, payload)


def _ensure_map_file(symbol_lower: str, first_date: str) -> None:
    map_path = MAP_DIR / f"{symbol_lower}.csv"
    if map_path.exists():
        return
    map_path.write_text(
        f"{first_date},{symbol_lower},{DEFAULT_EXCHANGE}\n"
        f"{MAP_END_DATE},{symbol_lower},{DEFAULT_EXCHANGE}\n",
        encoding="utf-8",
    )


def _ensure_factor_file(symbol_lower: str, first_date: str, close_price: float) -> None:
    factor_path = FACTOR_DIR / f"{symbol_lower}.csv"
    if factor_path.exists():
        return
    factor_path.write_text(
        f"{first_date},1,1,{float(close_price):.4f}\n",
        encoding="utf-8",
    )


def main() -> None:
    if not SNAPSHOT_PATH.exists():
        raise FileNotFoundError(f"Missing snapshot parquet: {SNAPSHOT_PATH}")

    _ensure_dirs()
    _sync_support_dirs()

    df = pd.read_parquet(SNAPSHOT_PATH)
    required = {
        "date",
        "symbol",
        "open_sofar",
        "high_sofar",
        "low_sofar",
        "close_1545",
        "volume_sofar",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Snapshot parquet missing columns: {sorted(missing)}")

    df["symbol"] = df["symbol"].astype(str).str.strip()
    df = df[df["symbol"] != ""]

    symbols_seen: set[str] = set()
    total_symbols = 0
    total_rows = 0
    for symbol, frame in df.groupby("symbol"):
        symbol_lower = symbol.lower()
        symbols_seen.add(symbol_lower)
        lines = _build_daily_lines(frame)
        if not lines:
            continue
        _write_zip(symbol_lower, lines)
        total_symbols += 1
        total_rows += len(lines)

        # first_date is first line date
        first_date = lines[0].split(",", 1)[0].split(" ", 1)[0]
        last_close = float(lines[-1].split(",")[4]) / PRICE_SCALE
        _ensure_map_file(symbol_lower, first_date)
        _ensure_factor_file(symbol_lower, first_date, last_close)

    _sync_map_files(symbols_seen)

    print(
        f"QC daily conversion done: symbols={total_symbols} rows={total_rows} "
        f"output={DAILY_DIR}"
    )


if __name__ == "__main__":
    main()
