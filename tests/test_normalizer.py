from pathlib import Path
import sys

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.envs.normalizer import (
    normalize_macro_features,
    normalize_stock_features,
    rolling_ts_zscore,
)


def test_rolling_ts_zscore_is_future_leak_free():
    series = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]])
    series_with_changed_future = series.copy()
    series_with_changed_future[-1, 0] = 1_000_000.0

    norm_a = rolling_ts_zscore(series, window=3)
    norm_b = rolling_ts_zscore(series_with_changed_future, window=3)

    np.testing.assert_allclose(norm_a[:-1], norm_b[:-1], atol=1e-12)


def test_rolling_ts_zscore_boundary_window_behavior():
    series = np.array([[1.0], [2.0], [3.0], [4.0]])
    norm = rolling_ts_zscore(series, window=2)

    expected = np.array([[0.0], [0.0], [3.0], [3.0]])
    np.testing.assert_allclose(norm, expected, atol=1e-12)


def test_stock_and_macro_use_same_ts_normalization_protocol():
    base = np.array(
        [
            [10.0, 20.0],
            [11.0, 21.0],
            [12.0, 19.0],
            [13.0, 22.0],
            [14.0, 23.0],
        ]
    )
    macro = base.copy()
    stock = base[:, :, None]

    macro_norm = normalize_macro_features(macro, window=3)
    stock_norm = normalize_stock_features(stock, window=3)[:, :, 0]

    np.testing.assert_allclose(stock_norm, macro_norm, atol=1e-12)
