from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RollingTSNormalizer:
    window: int = 60
    min_periods: int | None = None
    eps: float = 1e-8
    clip_value: float | None = 20.0

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError("window must be >= 1")
        if self.min_periods is not None and not (1 <= self.min_periods <= self.window):
            raise ValueError("min_periods must be within [1, window]")
        if self.eps <= 0:
            raise ValueError("eps must be > 0")
        if self.clip_value is not None and self.clip_value <= 0:
            raise ValueError("clip_value must be > 0 when provided")

    def normalize_ohlcv(
        self,
        features: pd.DataFrame,
        asset_level: int | str | None = None,
    ) -> pd.DataFrame:
        return self._normalize_features(
            features=features,
            apply_log_volume=True,
            asset_level=asset_level,
        )

    def normalize_macro(self, features: pd.DataFrame) -> pd.DataFrame:
        return self._normalize_features(
            features=features,
            apply_log_volume=False,
            asset_level=None,
        )

    @property
    def _effective_min_periods(self) -> int:
        return self.window if self.min_periods is None else self.min_periods

    def _normalize_features(
        self,
        features: pd.DataFrame,
        apply_log_volume: bool,
        asset_level: int | str | None,
    ) -> pd.DataFrame:
        if features.empty:
            return features.copy()

        if isinstance(features.index, pd.MultiIndex):
            level = _resolve_asset_level(features.index, asset_level)
            normalized = self._normalize_multiindex(
                features=features,
                asset_level=level,
                apply_log_volume=apply_log_volume,
            )
            return normalized.reindex(features.index)

        return self._normalize_single_frame(features, apply_log_volume=apply_log_volume)

    def _normalize_multiindex(
        self,
        features: pd.DataFrame,
        asset_level: int,
        apply_log_volume: bool,
    ) -> pd.DataFrame:
        sorted_features = features.sort_index(level=0)
        grouped = sorted_features.groupby(level=asset_level, group_keys=False, sort=False)

        def _per_asset(group: pd.DataFrame) -> pd.DataFrame:
            normalized = self._normalize_single_frame(
                group.droplevel(asset_level),
                apply_log_volume=apply_log_volume,
            )
            normalized.index = group.index
            return normalized

        normalized = grouped.apply(_per_asset)
        return normalized.reindex(sorted_features.index)

    def _normalize_single_frame(
        self,
        features: pd.DataFrame,
        apply_log_volume: bool,
    ) -> pd.DataFrame:
        sorted_features = features.sort_index()
        numeric = sorted_features.apply(pd.to_numeric, errors="coerce")

        if apply_log_volume:
            for column in numeric.columns:
                if _is_volume_column(column):
                    numeric[column] = np.log1p(numeric[column].clip(lower=0.0))

        rolling_mean = numeric.rolling(
            window=self.window,
            min_periods=self._effective_min_periods,
        ).mean().shift(1)
        rolling_std = numeric.rolling(
            window=self.window,
            min_periods=self._effective_min_periods,
        ).std(ddof=0).shift(1)

        normalized = (numeric - rolling_mean) / (rolling_std + self.eps)
        normalized = normalized.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if self.clip_value is not None:
            clip_bound = float(self.clip_value)
            normalized = normalized.clip(lower=-clip_bound, upper=clip_bound)
        normalized = normalized.astype(np.float32)
        return normalized.reindex(features.index)


def normalize_ohlcv_ts(
    features: pd.DataFrame,
    window: int = 60,
    min_periods: int | None = None,
    eps: float = 1e-8,
    clip_value: float | None = 20.0,
    asset_level: int | str | None = None,
) -> pd.DataFrame:
    normalizer = RollingTSNormalizer(
        window=window,
        min_periods=min_periods,
        eps=eps,
        clip_value=clip_value,
    )
    return normalizer.normalize_ohlcv(features=features, asset_level=asset_level)


def normalize_macro_ts(
    features: pd.DataFrame,
    window: int = 60,
    min_periods: int | None = None,
    eps: float = 1e-8,
    clip_value: float | None = 20.0,
) -> pd.DataFrame:
    normalizer = RollingTSNormalizer(
        window=window,
        min_periods=min_periods,
        eps=eps,
        clip_value=clip_value,
    )
    return normalizer.normalize_macro(features=features)


def _is_volume_column(column: Hashable) -> bool:
    if isinstance(column, tuple):
        return any("volume" in str(part).lower() for part in column)
    return "volume" in str(column).lower()


def _resolve_asset_level(index: pd.MultiIndex, asset_level: int | str | None) -> int:
    if asset_level is None:
        return index.nlevels - 1
    if isinstance(asset_level, str):
        if asset_level not in index.names:
            raise ValueError(f"asset_level '{asset_level}' not found in MultiIndex names")
        return index.names.index(asset_level)
    if not (-index.nlevels <= asset_level < index.nlevels):
        raise ValueError(f"asset_level {asset_level} out of bounds for MultiIndex")
    return asset_level % index.nlevels
