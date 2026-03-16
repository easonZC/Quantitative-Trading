import numpy as np
import pandas as pd
import pytest

from src.envs import RollingTSNormalizer


def test_ohlcv_normalizer_uses_only_past_statistics() -> None:
    dates = pd.date_range("2024-01-02", periods=5, freq="D")
    features = pd.DataFrame(
        {
            "adjClose": [10.0, 11.0, 12.0, 13.0, 500.0],
            "adjVolume": [100.0, 120.0, 140.0, 160.0, 100000.0],
        },
        index=dates,
    )

    normalizer = RollingTSNormalizer(window=3, min_periods=3, eps=1e-12)
    normalized = normalizer.normalize_ohlcv(features)

    assert (normalized.iloc[:3] == 0.0).all().all()

    close_hist = np.array([10.0, 11.0, 12.0])
    volume_hist = np.log1p(np.array([100.0, 120.0, 140.0]))
    expected_close = (13.0 - close_hist.mean()) / (close_hist.std(ddof=0) + 1e-12)
    expected_volume = (np.log1p(160.0) - volume_hist.mean()) / (
        volume_hist.std(ddof=0) + 1e-12
    )

    assert normalized.loc[dates[3], "adjClose"] == pytest.approx(expected_close)
    assert normalized.loc[dates[3], "adjVolume"] == pytest.approx(expected_volume)

    mutated = features.copy()
    mutated.loc[dates[4], "adjClose"] = 1e9
    mutated.loc[dates[4], "adjVolume"] = 1e12
    normalized_mutated = normalizer.normalize_ohlcv(mutated)

    pd.testing.assert_frame_equal(
        normalized.loc[: dates[3]],
        normalized_mutated.loc[: dates[3]],
    )


def test_ohlcv_multiindex_is_normalized_per_asset() -> None:
    dates = pd.date_range("2024-01-02", periods=4, freq="D")
    index = pd.MultiIndex.from_product(
        [dates, ["AAA", "BBB"]],
        names=["date", "ticker"],
    )
    features = pd.DataFrame(
        {
            "adjClose": [1.0, 100.0, 2.0, 200.0, 3.0, 300.0, 4.0, 400.0],
            "adjVolume": [10.0, 1000.0, 11.0, 1100.0, 12.0, 1200.0, 13.0, 1300.0],
        },
        index=index,
    )

    normalizer = RollingTSNormalizer(window=2, min_periods=2, eps=1e-12)
    normalized = normalizer.normalize_ohlcv(features, asset_level="ticker")

    expected = (3.0 - 1.5) / (0.5 + 1e-12)
    assert normalized.loc[(dates[2], "AAA"), "adjClose"] == pytest.approx(expected)


def test_macro_normalizer_has_no_future_leakage() -> None:
    dates = pd.date_range("2024-01-02", periods=4, freq="D")
    macro = pd.DataFrame(
        {
            "vix": [10.0, 12.0, 14.0, 16.0],
            "spread": [0.2, 0.4, 0.5, 0.6],
        },
        index=dates,
    )

    normalizer = RollingTSNormalizer(window=2, min_periods=2, eps=1e-12)
    normalized = normalizer.normalize_macro(macro)

    assert (normalized.iloc[:2] == 0.0).all().all()

    expected_vix = (14.0 - 11.0) / (1.0 + 1e-12)
    assert normalized.loc[dates[2], "vix"] == pytest.approx(expected_vix)

    mutated = macro.copy()
    mutated.loc[dates[3], "vix"] = 1000.0
    normalized_mutated = normalizer.normalize_macro(mutated)

    pd.testing.assert_frame_equal(
        normalized.loc[: dates[2]],
        normalized_mutated.loc[: dates[2]],
    )


def test_normalizer_clips_extreme_zscores_to_bound() -> None:
    features = pd.DataFrame(
        {
            "adjClose": [1.0, 1.0, 1.0, 100.0],
            "adjVolume": [100.0, 100.0, 100.0, 1_000_000.0],
        },
        index=pd.date_range("2024-01-01", periods=4, freq="D"),
    )

    normalizer = RollingTSNormalizer(window=3, min_periods=3, eps=1e-12, clip_value=3.0)
    normalized = normalizer.normalize_ohlcv(features)

    assert float(normalized.iloc[-1]["adjClose"]) == pytest.approx(3.0)
    assert float(normalized.iloc[-1]["adjVolume"]) == pytest.approx(3.0)
