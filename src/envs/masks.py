from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


ACTIVE_STATUSES = {"1", "true", "t", "active", "in", "add", "added", "yes", "y"}
INACTIVE_STATUSES = {"0", "false", "f", "inactive", "out", "remove", "removed", "no", "n"}


@dataclass(frozen=True)
class ConstituentEvent:
    effective_date: date
    ticker: str
    is_active: bool


@dataclass(frozen=True)
class MaskBundle:
    availability_mask: np.ndarray
    data_valid_mask: np.ndarray
    min_history_mask: np.ndarray

    @property
    def tradeable_mask(self) -> np.ndarray:
        return combine_tradeable_mask(
            self.availability_mask, self.data_valid_mask, self.min_history_mask
        )


def _normalize_ticker(value: Any) -> str:
    text = str(value).strip().upper()
    if not text:
        raise ValueError("Ticker must be a non-empty string.")
    return text


def _parse_date(value: Any) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    if value is None:
        raise ValueError("Date value cannot be None.")

    text = str(value).strip()
    if not text:
        raise ValueError("Date text cannot be empty.")
    text = text.replace("/", "-")
    try:
        return date.fromisoformat(text[:10])
    except ValueError as exc:
        raise ValueError(f"Unsupported date format: {value!r}") from exc


def _parse_status(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    if isinstance(value, (int, np.integer)):
        return bool(value)
    if isinstance(value, float):
        return False if math.isnan(value) else bool(value)

    text = str(value).strip().lower()
    if not text:
        return True
    if text in ACTIVE_STATUSES:
        return True
    if text in INACTIVE_STATUSES:
        return False
    raise ValueError(f"Unrecognized membership status: {value!r}")


def _is_finite_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    if isinstance(value, (float, np.floating)):
        return not math.isnan(float(value))
    return True


def _normalize_days(trading_days: Sequence[Any]) -> list[date]:
    if not trading_days:
        raise ValueError("trading_days cannot be empty.")
    return [_parse_date(day) for day in trading_days]


def _sorted_slots(slot_map: Mapping[int, str | None]) -> tuple[list[int], list[str | None]]:
    if not slot_map:
        raise ValueError("slot_map cannot be empty.")
    slot_ids = sorted(slot_map.keys())
    slot_tickers: list[str | None] = []
    for slot_id in slot_ids:
        ticker = slot_map[slot_id]
        if ticker is None or str(ticker).strip() == "":
            slot_tickers.append(None)
        else:
            slot_tickers.append(_normalize_ticker(ticker))
    return slot_ids, slot_tickers


def load_records(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]

    if suffix in {".parquet", ".pq"}:
        try:
            import pandas as pd
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Reading parquet requires pandas (and a parquet engine)."
            ) from exc
        return pd.read_parquet(file_path).to_dict(orient="records")

    raise ValueError(f"Unsupported file type: {suffix}. Only .csv and .parquet are supported.")


def parse_constituent_events(
    records: Iterable[Mapping[str, Any]],
    *,
    date_col: str = "effective_date",
    ticker_col: str = "ticker",
    status_col: str = "status",
) -> list[ConstituentEvent]:
    events: list[ConstituentEvent] = []
    for row in records:
        if date_col not in row:
            raise KeyError(f"Missing date column: {date_col}")
        if ticker_col not in row:
            raise KeyError(f"Missing ticker column: {ticker_col}")
        events.append(
            ConstituentEvent(
                effective_date=_parse_date(row[date_col]),
                ticker=_normalize_ticker(row[ticker_col]),
                is_active=_parse_status(row.get(status_col)),
            )
        )

    events.sort(key=lambda item: item.effective_date)
    return events


def build_availability_mask(
    trading_days: Sequence[Any],
    slot_map: Mapping[int, str | None],
    events: Sequence[ConstituentEvent],
) -> np.ndarray:
    days = _normalize_days(trading_days)
    _, slot_tickers = _sorted_slots(slot_map)
    sorted_events = sorted(events, key=lambda item: item.effective_date)

    active_by_ticker: dict[str, bool] = {}
    availability_mask = np.zeros((len(days), len(slot_tickers)), dtype=bool)
    event_idx = 0

    for day_idx, day in enumerate(days):
        while event_idx < len(sorted_events) and sorted_events[event_idx].effective_date <= day:
            event = sorted_events[event_idx]
            active_by_ticker[event.ticker] = event.is_active
            event_idx += 1

        for slot_idx, ticker in enumerate(slot_tickers):
            if ticker is not None:
                availability_mask[day_idx, slot_idx] = active_by_ticker.get(ticker, False)

    return availability_mask


def build_data_valid_mask(
    trading_days: Sequence[Any],
    slot_map: Mapping[int, str | None],
    ohlcv_records: Iterable[Mapping[str, Any]],
    *,
    date_col: str = "date",
    ticker_col: str = "ticker",
    required_fields: Sequence[str] = ("open", "high", "low", "close", "volume"),
    halt_col: str = "is_halted",
) -> np.ndarray:
    days = _normalize_days(trading_days)
    _, slot_tickers = _sorted_slots(slot_map)

    valid_lookup: dict[tuple[date, str], bool] = {}
    for row in ohlcv_records:
        if date_col not in row or ticker_col not in row:
            continue
        ticker = _normalize_ticker(row[ticker_col])
        halted = bool(row.get(halt_col, False))
        has_required_data = all(_is_finite_value(row.get(field)) for field in required_fields)
        key = (_parse_date(row[date_col]), ticker)
        valid_lookup[key] = valid_lookup.get(key, False) or (not halted and has_required_data)

    data_valid_mask = np.zeros((len(days), len(slot_tickers)), dtype=bool)
    for day_idx, day in enumerate(days):
        for slot_idx, ticker in enumerate(slot_tickers):
            if ticker is None:
                continue
            data_valid_mask[day_idx, slot_idx] = valid_lookup.get((day, ticker), False)

    return data_valid_mask


def build_min_history_mask(data_valid_mask: np.ndarray, lookback: int) -> np.ndarray:
    if lookback <= 0:
        raise ValueError("lookback must be >= 1.")
    if data_valid_mask.ndim != 2:
        raise ValueError("data_valid_mask must be a 2D array.")

    streak = np.zeros(data_valid_mask.shape[1], dtype=np.int64)
    min_history_mask = np.zeros_like(data_valid_mask, dtype=bool)

    for day_idx in range(data_valid_mask.shape[0]):
        streak = np.where(data_valid_mask[day_idx], streak + 1, 0)
        min_history_mask[day_idx] = streak >= lookback

    return min_history_mask


def combine_tradeable_mask(
    availability_mask: np.ndarray,
    data_valid_mask: np.ndarray,
    min_history_mask: np.ndarray,
) -> np.ndarray:
    if (
        availability_mask.shape != data_valid_mask.shape
        or availability_mask.shape != min_history_mask.shape
    ):
        raise ValueError("All masks must have identical shapes.")
    return availability_mask & data_valid_mask & min_history_mask


class PITMaskBuilder:
    """
    Phase 1.1 skeleton for loading PIT constituent history and building masks.
    """

    def __init__(
        self,
        constituents_path: str | Path,
        *,
        ohlcv_path: str | Path | None = None,
        constituent_date_col: str = "effective_date",
        constituent_ticker_col: str = "ticker",
        constituent_status_col: str = "status",
    ) -> None:
        self.constituents_path = Path(constituents_path)
        self.ohlcv_path = Path(ohlcv_path) if ohlcv_path else None
        self.constituent_date_col = constituent_date_col
        self.constituent_ticker_col = constituent_ticker_col
        self.constituent_status_col = constituent_status_col

    def load_constituent_events(self) -> list[ConstituentEvent]:
        records = load_records(self.constituents_path)
        return parse_constituent_events(
            records,
            date_col=self.constituent_date_col,
            ticker_col=self.constituent_ticker_col,
            status_col=self.constituent_status_col,
        )

    def load_ohlcv_records(self) -> list[dict[str, Any]]:
        if self.ohlcv_path is None:
            return []
        return load_records(self.ohlcv_path)

    def build_masks(
        self,
        *,
        trading_days: Sequence[Any],
        slot_map: Mapping[int, str | None],
        lookback: int,
        ohlcv_records: Iterable[Mapping[str, Any]] | None = None,
    ) -> MaskBundle:
        events = self.load_constituent_events()
        availability = build_availability_mask(trading_days, slot_map, events)

        if ohlcv_records is None:
            ohlcv_records = self.load_ohlcv_records()
        data_valid = build_data_valid_mask(trading_days, slot_map, ohlcv_records)
        min_history = build_min_history_mask(data_valid, lookback)

        return MaskBundle(
            availability_mask=availability,
            data_valid_mask=data_valid,
            min_history_mask=min_history,
        )
