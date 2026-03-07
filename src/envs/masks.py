from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MaskBundle:
    availability_mask: pd.DataFrame
    data_valid_mask: pd.DataFrame
    min_history_mask: pd.DataFrame

    @property
    def tradeable_mask(self) -> pd.DataFrame:
        return self.availability_mask & self.data_valid_mask & self.min_history_mask

    @property
    def calendar(self) -> pd.DatetimeIndex:
        return self.availability_mask.index

    @property
    def tickers(self) -> list[str]:
        return list(self.availability_mask.columns)


def build_pit_masks(
    constituents_path: str | Path,
    ohlcv_dir: str | Path,
    lookback: int,
    universe_path: str | Path | None = None,
    universe_col: str = "symbol",
    include_data_valid_mask: bool = True,
) -> MaskBundle:
    if lookback < 1:
        raise ValueError("lookback must be >= 1")

    constituents = _load_constituents(constituents_path)
    calendar = pd.DatetimeIndex(sorted(constituents["date"].unique()), name="date")
    tickers = _load_tickers(constituents, universe_path=universe_path, universe_col=universe_col)

    availability_mask = _build_availability_mask(
        constituents=constituents,
        calendar=calendar,
        tickers=tickers,
    )
    if include_data_valid_mask:
        data_valid_mask = _build_data_valid_mask(
            calendar=calendar,
            tickers=tickers,
            ohlcv_dir=ohlcv_dir,
        )
    else:
        data_valid_mask = pd.DataFrame(True, index=calendar, columns=tickers, dtype=bool)
    min_history_mask = _build_min_history_mask(
        data_valid_mask=data_valid_mask,
        lookback=lookback,
    )

    return MaskBundle(
        availability_mask=availability_mask,
        data_valid_mask=data_valid_mask,
        min_history_mask=min_history_mask,
    )


def _load_constituents(constituents_path: str | Path) -> pd.DataFrame:
    path = Path(constituents_path)
    if path.suffix.lower() == ".parquet":
        constituents_df = pd.read_parquet(path)
    else:
        constituents_df = pd.read_csv(path)
    required_columns = {"date", "ticker"}
    missing = required_columns - set(constituents_df.columns)
    if missing:
        raise ValueError(f"Missing required constituent columns: {sorted(missing)}")

    out = constituents_df.loc[:, ["date", "ticker"]].copy()
    out["date"] = _normalize_dates(out["date"])
    out["ticker"] = out["ticker"].astype(str).str.strip()
    out = out.dropna(subset=["date", "ticker"])
    out = out[out["ticker"] != ""]
    return out


def _load_tickers(
    constituents: pd.DataFrame,
    universe_path: str | Path | None,
    universe_col: str,
) -> list[str]:
    if universe_path is None:
        return sorted(constituents["ticker"].unique().tolist())

    universe_df = pd.read_csv(universe_path)
    if universe_col not in universe_df.columns:
        raise ValueError(
            f"Universe column '{universe_col}' not found in {universe_path}",
        )

    tickers = (
        universe_df[universe_col]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda s: s != ""]
        .tolist()
    )
    return list(dict.fromkeys(tickers))


def _build_availability_mask(
    constituents: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    tickers: list[str],
) -> pd.DataFrame:
    availability_mask = pd.DataFrame(False, index=calendar, columns=tickers, dtype=bool)
    frame = constituents[constituents["ticker"].isin(tickers)].copy()
    frame["in_index"] = True
    pivot = frame.pivot_table(
        index="date",
        columns="ticker",
        values="in_index",
        aggfunc="max",
        fill_value=False,
    )
    availability_mask.loc[pivot.index, pivot.columns] = pivot.astype(bool)
    return availability_mask


def _build_data_valid_mask(
    calendar: pd.DatetimeIndex,
    tickers: list[str],
    ohlcv_dir: str | Path,
) -> pd.DataFrame:
    ohlcv_root = Path(ohlcv_dir)
    data_valid_mask = pd.DataFrame(False, index=calendar, columns=tickers, dtype=bool)

    for ticker in tickers:
        csv_path = ohlcv_root / f"{ticker}.csv"
        if not csv_path.exists():
            continue

        df = pd.read_csv(csv_path)
        if "date" not in df.columns:
            continue

        dates = _normalize_dates(df["date"])
        feature_cols = [column for column in df.columns if column != "date"]
        if not feature_cols:
            continue

        feature_values = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        valid_rows = np.isfinite(feature_values).all(axis=1) & dates.notna().to_numpy(dtype=bool, copy=False)

        close_idx = [idx for idx, column in enumerate(feature_cols) if "close" in column.lower()]
        if close_idx:
            valid_rows &= (feature_values[:, close_idx] > 0.0).all(axis=1)

        volume_idx = [idx for idx, column in enumerate(feature_cols) if "volume" in column.lower()]
        if volume_idx:
            valid_rows &= (feature_values[:, volume_idx] > 0.0).all(axis=1)

        valid_dates = pd.DatetimeIndex(dates.loc[valid_rows].unique())
        valid_dates = valid_dates.intersection(calendar)
        data_valid_mask.loc[valid_dates, ticker] = True

    return data_valid_mask


def _build_min_history_mask(
    data_valid_mask: pd.DataFrame,
    lookback: int,
) -> pd.DataFrame:
    values = data_valid_mask.to_numpy(dtype=np.int16, copy=False)
    n_rows, n_cols = values.shape
    out = np.zeros((n_rows, n_cols), dtype=bool)

    if n_rows == 0:
        return pd.DataFrame(out, index=data_valid_mask.index, columns=data_valid_mask.columns)

    if lookback <= 1:
        out = values.astype(bool, copy=False)
        return pd.DataFrame(out, index=data_valid_mask.index, columns=data_valid_mask.columns)

    if n_rows >= lookback:
        cumsum = np.cumsum(values, axis=0, dtype=np.int32)
        rolling = cumsum[lookback - 1 :].copy()
        if lookback < n_rows:
            rolling[1:] -= cumsum[:-lookback]
        out[lookback - 1 :] = rolling == lookback

    return pd.DataFrame(out, index=data_valid_mask.index, columns=data_valid_mask.columns)


def _normalize_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
