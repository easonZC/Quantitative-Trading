from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _validate_params(window: int, eps: float) -> None:
    if window <= 0:
        raise ValueError("window must be >= 1.")
    if eps <= 0.0:
        raise ValueError("eps must be > 0.")


def rolling_ts_zscore(values: np.ndarray, *, window: int = 60, eps: float = 1e-8) -> np.ndarray:
    """
    Rolling TS-only z-score along the time axis (axis=0).

    For each timestamp t:
      z_t = (x_t - mean(x_{t-window:t})) / std(x_{t-window:t})
    The history window never includes x_t itself, which avoids leakage.
    """

    _validate_params(window, eps)
    array = np.asarray(values, dtype=np.float64)
    if array.ndim < 1:
        raise ValueError("values must have at least 1 dimension with time axis at dim=0.")
    if array.shape[0] == 0:
        return np.zeros_like(array, dtype=np.float64)

    time_steps = array.shape[0]
    flat = array.reshape(time_steps, -1)
    finite = np.isfinite(flat)
    safe_flat = np.where(finite, flat, 0.0)

    prefix_sum = np.zeros((time_steps + 1, flat.shape[1]), dtype=np.float64)
    prefix_sq_sum = np.zeros_like(prefix_sum)
    prefix_count = np.zeros((time_steps + 1, flat.shape[1]), dtype=np.int64)

    np.cumsum(safe_flat, axis=0, out=prefix_sum[1:])
    np.cumsum(safe_flat * safe_flat, axis=0, out=prefix_sq_sum[1:])
    np.cumsum(finite.astype(np.int64), axis=0, out=prefix_count[1:])

    output = np.zeros_like(flat, dtype=np.float64)

    for t in range(time_steps):
        start = max(0, t - window)
        hist_sum = prefix_sum[t] - prefix_sum[start]
        hist_sq_sum = prefix_sq_sum[t] - prefix_sq_sum[start]
        hist_count = prefix_count[t] - prefix_count[start]

        valid_hist = hist_count > 0
        if not np.any(valid_hist):
            continue

        mean = np.zeros_like(hist_sum)
        mean[valid_hist] = hist_sum[valid_hist] / hist_count[valid_hist]

        var = np.zeros_like(hist_sum)
        var[valid_hist] = hist_sq_sum[valid_hist] / hist_count[valid_hist] - mean[valid_hist] ** 2
        np.maximum(var, 0.0, out=var)
        std = np.sqrt(var)

        can_scale = valid_hist & (std > eps) & finite[t]
        output[t, can_scale] = (flat[t, can_scale] - mean[can_scale]) / std[can_scale]

    return output.reshape(array.shape)


def normalize_stock_features(
    stock_features: np.ndarray, *, window: int = 60, eps: float = 1e-8
) -> np.ndarray:
    """
    TS-only rolling normalization for stock features.
    Expected shape: [T, N, F] (or any shape with time axis at dim=0).
    """

    array = np.asarray(stock_features)
    if array.ndim < 3:
        raise ValueError("stock_features must be at least 3D: [T, N, F].")
    return rolling_ts_zscore(array, window=window, eps=eps)


def normalize_macro_features(
    macro_features: np.ndarray, *, window: int = 60, eps: float = 1e-8
) -> np.ndarray:
    """
    TS-only rolling normalization for macro/context features.
    Expected shape: [T, D_macro].
    """

    array = np.asarray(macro_features)
    if array.ndim != 2:
        raise ValueError("macro_features must be 2D: [T, D_macro].")
    return rolling_ts_zscore(array, window=window, eps=eps)


@dataclass(frozen=True)
class RollingTSNormalizer:
    window: int = 60
    eps: float = 1e-8

    def normalize_stock(self, stock_features: np.ndarray) -> np.ndarray:
        return normalize_stock_features(stock_features, window=self.window, eps=self.eps)

    def normalize_macro(self, macro_features: np.ndarray) -> np.ndarray:
        return normalize_macro_features(macro_features, window=self.window, eps=self.eps)
