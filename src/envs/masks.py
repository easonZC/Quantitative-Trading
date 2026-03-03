from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

MembershipRecord = tuple[str, str]

_DATE_COLUMNS = ("date", "trading_date", "datetime", "timestamp")
_TICKER_COLUMNS = ("ticker", "symbol", "asset")
_RAW_OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
_ADJ_OHLCV_COLUMNS = ("adjOpen", "adjHigh", "adjLow", "adjClose", "adjVolume")
_MISSING_TOKENS = {"", "na", "nan", "null", "none"}


@dataclass(frozen=True)
class MaskBundle:
    """Container for the three-layer mask contract in ARCHITECTURE.md."""

    dates: list[str]
    tickers: list[str]
    availability_mask: np.ndarray
    data_valid_mask: np.ndarray
    min_history_mask: np.ndarray
    tradeable_mask: np.ndarray


def load_membership_history(path: str | Path) -> list[MembershipRecord]:
    """Load PIT membership records from CSV or parquet.

    Returns sorted unique (date, ticker) pairs normalized as ISO date strings and
    upper-case tickers.
    """

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Membership file does not exist: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        records = _load_membership_from_csv(file_path)
    elif suffix in {".parquet", ".pq"}:
        records = _load_membership_from_parquet(file_path)
    else:
        raise ValueError(f"Unsupported membership format: {file_path.suffix}")

    return sorted(set(records))


def load_ohlcv_valid_dates(
    ohlcv_dir: str | Path,
    tickers: Sequence[str] | None = None,
) -> dict[str, set[str]]:
    """Load per-ticker valid trading dates from CSV OHLCV files.

    Validity is detected from rows with a parseable date and non-missing values on
    standard OHLCV columns (raw or adjusted).
    """

    directory = Path(ohlcv_dir)
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"OHLCV directory does not exist: {directory}")

    if tickers is None:
        csv_files = sorted(directory.glob("*.csv"))
        expected_tickers = [path.stem.upper() for path in csv_files]
    else:
        expected_tickers = [ticker.strip().upper() for ticker in tickers if ticker.strip()]
        csv_files = [directory / f"{ticker}.csv" for ticker in expected_tickers]

    price_dates: dict[str, set[str]] = {}
    for file_path in csv_files:
        ticker = file_path.stem.upper()
        if not file_path.exists():
            price_dates[ticker] = set()
            continue
        price_dates[ticker] = _load_single_ohlcv_csv(file_path)

    for ticker in expected_tickers:
        price_dates.setdefault(ticker, set())

    return price_dates


def build_availability_mask(
    membership: Iterable[MembershipRecord],
    dates: Sequence[str],
    tickers: Sequence[str],
) -> np.ndarray:
    """Build availability mask from PIT membership records."""

    date_index = {value: idx for idx, value in enumerate(dates)}
    ticker_index = {value: idx for idx, value in enumerate(tickers)}
    mask = np.zeros((len(dates), len(tickers)), dtype=bool)

    for raw_date, raw_ticker in membership:
        date = _normalize_date(raw_date)
        ticker = _normalize_ticker(raw_ticker)
        row = date_index.get(date)
        col = ticker_index.get(ticker)
        if row is not None and col is not None:
            mask[row, col] = True

    return mask


def build_data_valid_mask(
    valid_price_dates: Mapping[str, set[str]],
    dates: Sequence[str],
    tickers: Sequence[str],
) -> np.ndarray:
    """Build data_valid_mask from per-ticker valid price dates."""

    date_index = {value: idx for idx, value in enumerate(dates)}
    ticker_index = {value: idx for idx, value in enumerate(tickers)}
    mask = np.zeros((len(dates), len(tickers)), dtype=bool)

    for raw_ticker, raw_dates in valid_price_dates.items():
        ticker = _normalize_ticker(raw_ticker)
        col = ticker_index.get(ticker)
        if col is None:
            continue
        for raw_date in raw_dates:
            date = _normalize_date(raw_date)
            row = date_index.get(date)
            if row is not None:
                mask[row, col] = True

    return mask


def build_min_history_mask(data_valid_mask: np.ndarray, min_history: int) -> np.ndarray:
    """Build min_history_mask using cumulative valid observations per ticker."""

    if min_history < 1:
        raise ValueError("min_history must be >= 1")

    if data_valid_mask.ndim != 2:
        raise ValueError("data_valid_mask must be a 2D array")

    history_counts = np.cumsum(data_valid_mask.astype(np.int32), axis=0)
    return history_counts >= int(min_history)


def build_pit_mask_bundle(
    membership_path: str | Path,
    ohlcv_dir: str | Path,
    min_history: int,
    dates: Sequence[str] | None = None,
    tickers: Sequence[str] | None = None,
) -> MaskBundle:
    """Phase 1.1 entry point for PIT mask generation.

    This builds the three-layer masks and combines them to tradeable_mask:
    availability_mask & data_valid_mask & min_history_mask.
    """

    membership = load_membership_history(membership_path)

    if dates is None:
        date_values = sorted({date for date, _ in membership})
    else:
        date_values = sorted({_normalize_date(value) for value in dates})

    if tickers is None:
        ticker_values = sorted({_normalize_ticker(ticker) for _, ticker in membership})
    else:
        ticker_values = sorted({_normalize_ticker(value) for value in tickers})

    availability_mask = build_availability_mask(membership, date_values, ticker_values)

    valid_price_dates = load_ohlcv_valid_dates(ohlcv_dir=ohlcv_dir, tickers=ticker_values)
    data_valid_mask = build_data_valid_mask(valid_price_dates, date_values, ticker_values)

    min_history_mask = build_min_history_mask(data_valid_mask=data_valid_mask, min_history=min_history)
    tradeable_mask = availability_mask & data_valid_mask & min_history_mask

    return MaskBundle(
        dates=date_values,
        tickers=ticker_values,
        availability_mask=availability_mask,
        data_valid_mask=data_valid_mask,
        min_history_mask=min_history_mask,
        tradeable_mask=tradeable_mask,
    )


def _load_membership_from_csv(path: Path) -> list[MembershipRecord]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return []

        date_column = _find_column(reader.fieldnames, _DATE_COLUMNS)
        ticker_column = _find_column(reader.fieldnames, _TICKER_COLUMNS)
        if date_column is None or ticker_column is None:
            raise ValueError(
                f"Membership CSV must include date+ticker columns: {path}"
            )

        records: list[MembershipRecord] = []
        for row in reader:
            records.append(
                (
                    _normalize_date(row.get(date_column, "")),
                    _normalize_ticker(row.get(ticker_column, "")),
                )
            )

    return records


def _load_membership_from_parquet(path: Path) -> list[MembershipRecord]:
    try:
        import pandas as pd  # type: ignore

        frame = pd.read_parquet(path)
        columns = list(frame.columns)
        date_column = _find_column(columns, _DATE_COLUMNS)
        ticker_column = _find_column(columns, _TICKER_COLUMNS)
        if date_column is None or ticker_column is None:
            raise ValueError(
                f"Membership parquet must include date+ticker columns: {path}"
            )

        records = [
            (_normalize_date(raw_date), _normalize_ticker(raw_ticker))
            for raw_date, raw_ticker in zip(frame[date_column], frame[ticker_column])
        ]
        return records
    except ModuleNotFoundError:
        pass

    try:
        import pyarrow.parquet as pq  # type: ignore

        table = pq.read_table(path)
        date_column = _find_column(table.column_names, _DATE_COLUMNS)
        ticker_column = _find_column(table.column_names, _TICKER_COLUMNS)
        if date_column is None or ticker_column is None:
            raise ValueError(
                f"Membership parquet must include date+ticker columns: {path}"
            )

        date_values = table.column(date_column).to_pylist()
        ticker_values = table.column(ticker_column).to_pylist()
        return [
            (_normalize_date(raw_date), _normalize_ticker(raw_ticker))
            for raw_date, raw_ticker in zip(date_values, ticker_values)
        ]
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Parquet loading requires pandas or pyarrow. Install project requirements first."
        ) from exc


def _load_single_ohlcv_csv(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return set()

        date_column = _find_column(reader.fieldnames, _DATE_COLUMNS)
        if date_column is None:
            raise ValueError(f"OHLCV CSV is missing a date column: {path}")

        value_columns = _resolve_ohlcv_value_columns(reader.fieldnames, date_column)
        valid_dates: set[str] = set()

        for row in reader:
            raw_date = row.get(date_column, "")
            if not raw_date:
                continue

            if not _has_all_values(row, value_columns):
                continue

            valid_dates.add(_normalize_date(raw_date))

    return valid_dates


def _resolve_ohlcv_value_columns(fieldnames: Sequence[str], date_column: str) -> list[str]:
    names = {name.lower(): name for name in fieldnames}

    raw_columns = [names[column.lower()] for column in _RAW_OHLCV_COLUMNS if column.lower() in names]
    if len(raw_columns) == len(_RAW_OHLCV_COLUMNS):
        return raw_columns

    adj_columns = [names[column.lower()] for column in _ADJ_OHLCV_COLUMNS if column.lower() in names]
    if len(adj_columns) == len(_ADJ_OHLCV_COLUMNS):
        return adj_columns

    fallback_columns = [name for name in fieldnames if name != date_column]
    if not fallback_columns:
        raise ValueError("OHLCV CSV must include at least one data column")

    return fallback_columns


def _has_all_values(row: Mapping[str, str], columns: Sequence[str]) -> bool:
    for column in columns:
        value = row.get(column)
        if value is None:
            return False
        if str(value).strip().lower() in _MISSING_TOKENS:
            return False
    return True


def _find_column(fieldnames: Sequence[str], candidates: Sequence[str]) -> str | None:
    normalized = {name.lower(): name for name in fieldnames if name}
    for candidate in candidates:
        matched = normalized.get(candidate.lower())
        if matched is not None:
            return matched
    return None


def _normalize_ticker(value: object) -> str:
    ticker = str(value).strip().upper()
    if not ticker:
        raise ValueError("Ticker value cannot be empty")
    return ticker


def _normalize_date(value: object) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError("Date value cannot be empty")

    normalized = text.replace("Z", "+00:00")

    try:
        if len(normalized) == 10:
            parsed = datetime.strptime(normalized, "%Y-%m-%d")
        else:
            parsed = datetime.fromisoformat(normalized)
        return parsed.date().isoformat()
    except ValueError:
        try:
            return datetime.strptime(normalized[:10], "%Y-%m-%d").date().isoformat()
        except ValueError as exc:
            raise ValueError(f"Unsupported date value: {value}") from exc


__all__ = [
    "MaskBundle",
    "build_availability_mask",
    "build_data_valid_mask",
    "build_min_history_mask",
    "build_pit_mask_bundle",
    "load_membership_history",
    "load_ohlcv_valid_dates",
]
