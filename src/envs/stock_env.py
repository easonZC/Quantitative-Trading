from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .masks import build_pit_masks
from .ts_normalizer import RollingTSNormalizer

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    gym = None
    spaces = None

try:
    import torch
    from entmax import entmax15
except ImportError:  # pragma: no cover
    entmax15 = None
    torch = None


_OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


if gym is None:  # pragma: no cover
    _EnvBase = object
else:
    _EnvBase = gym.Env


@dataclass(frozen=True)
class FeeSchedule:
    commission_bps: float = 0.0
    slippage_bps: float = 5.0
    sec_fee_rate: float = 0.0
    sec_fee_min: float = 0.0
    taf_per_share: float = 0.000195
    taf_min: float = 0.01
    taf_max: float = 9.79


class StockEnv(_EnvBase):
    """Core Scheme-A trading environment with EOD/INTRADAY execution modes."""

    metadata = {"render_modes": []}
    _DISK_CACHE_SCHEMA_VERSION = 2
    _PREPARED_DATA_CACHE: dict[
        tuple[Any, ...],
        tuple[pd.DatetimeIndex, list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ] = {}

    def __init__(
        self,
        execution_mode: str = "EOD",
        lookback: int = 60,
        initial_cash: float = 4_000.0,
        ohlcv_dir: str | Path = "data/base/ohlcv/adj",
        intraday_snapshot_path: str | Path = "data/intraday/adj/snapshot_1545_adj.parquet",
        intraday_exec_path: str | Path = "data/intraday/adj/exec_sequence_adj_v2.parquet",
        macro_path: str | Path = "data/features/macro/merged_macro_features.parquet",
        constituents_path: str | Path = "data/base/sp100_constituents_history.parquet",
        universe_path: str | Path = "data/base/sp100_superset_cleaned.csv",
        universe_col: str = "symbol",
        normalizer: RollingTSNormalizer | None = None,
        fee_schedule: FeeSchedule | None = None,
        logit_scale: float = 5.0,
        cash_scale: float = 1.0,
        simplex_mode: str = "entmax15",
        topk: int | None = 15,
        min_weight: float = 0.01,
        band_weight: float = 0.01,
        band_notional: float = 50.0,
        min_trade_notional: float = 25.0,
        force_stock_exposure: float | None = None,
        skip_data_valid_mask: bool = False,
        enable_data_cache: bool = True,
        enable_disk_cache: bool = False,
        disk_cache_dir: str | Path = "runs/cache/env_prepared",
        disk_cache_lock_timeout_sec: float = 180.0,
        rich_info: bool = True,
        emit_step_info: bool = True,
        random_reset_start: bool = False,
        min_episode_steps: int | None = None,
        episode_start_date: str | pd.Timestamp | None = None,
        episode_end_date: str | pd.Timestamp | None = None,
    ) -> None:
        if spaces is None:
            raise ImportError("gymnasium is required to instantiate StockEnv")
        if lookback < 1:
            raise ValueError("lookback must be >= 1")
        if initial_cash <= 0:
            raise ValueError("initial_cash must be > 0")

        self.execution_mode = _canonical_execution_mode(execution_mode)
        self.lookback = int(lookback)
        self.initial_cash = float(initial_cash)

        self._ohlcv_dir = Path(ohlcv_dir)
        self._intraday_snapshot_path = Path(intraday_snapshot_path)
        self._intraday_exec_path = Path(intraday_exec_path)
        self._macro_path = Path(macro_path)
        self._constituents_path = Path(constituents_path)
        self._universe_path = Path(universe_path)
        self._universe_col = universe_col

        self._normalizer = normalizer or RollingTSNormalizer(
            window=self.lookback,
            min_periods=self.lookback,
        )
        self._fee_schedule = fee_schedule or FeeSchedule()

        self.logit_scale = float(logit_scale)
        self.cash_scale = float(cash_scale)
        self.simplex_mode = _canonical_simplex_mode(simplex_mode)
        self.topk = None if topk is None else int(topk)
        self.min_weight = float(min_weight)
        self.band_weight = float(band_weight)
        self.band_notional = float(band_notional)
        self.min_trade_notional = float(min_trade_notional)
        if force_stock_exposure is None:
            self.force_stock_exposure = None
        else:
            exposure = float(force_stock_exposure)
            if exposure < 0.0 or exposure > 1.0:
                raise ValueError("force_stock_exposure must be within [0, 1]")
            self.force_stock_exposure = exposure
        self.skip_data_valid_mask = bool(skip_data_valid_mask)
        self.enable_data_cache = bool(enable_data_cache)
        self.enable_disk_cache = bool(enable_disk_cache)
        self._disk_cache_dir = Path(disk_cache_dir)
        self._disk_cache_lock_timeout_sec = float(disk_cache_lock_timeout_sec)
        self.rich_info = bool(rich_info)
        self.emit_step_info = bool(emit_step_info)
        self._rebalance_band_enabled = bool(
            (self.band_weight > 0.0) or (self.band_notional > 0.0) or (self.min_trade_notional > 0.0),
        )
        self._enforce_min_trade_notional = bool(self.min_trade_notional > 0.0)
        self.random_reset_start = bool(random_reset_start)
        if min_episode_steps is None:
            self.min_episode_steps = None
        else:
            value = int(min_episode_steps)
            if value < 1:
                raise ValueError("min_episode_steps must be >= 1 when provided")
            self.min_episode_steps = value

        prepared = self._prepare_data_cached()
        self._calendar, self._tickers = prepared[0], prepared[1]
        self._feature_cube = np.ascontiguousarray(np.asarray(prepared[2], dtype=np.float32))
        self._macro = np.ascontiguousarray(np.asarray(prepared[3], dtype=np.float32))
        self._prices = np.ascontiguousarray(np.asarray(prepared[4], dtype=np.float64))
        self._tradeable = np.ascontiguousarray(np.asarray(prepared[5], dtype=bool))

        self._episode_start_index, self._episode_end_index = _resolve_episode_bounds(
            self._calendar,
            episode_start_date=episode_start_date,
            episode_end_date=episode_end_date,
        )
        self.num_steps = self._episode_end_index - self._episode_start_index + 1
        self.num_assets = len(self._tickers)
        self.num_features = self._feature_cube.shape[-1]
        self.num_macro = self._macro.shape[-1]
        self._tradeable_f32 = np.ascontiguousarray(self._tradeable, dtype=np.float32)
        self._macro_f32 = np.ascontiguousarray(self._macro, dtype=np.float32)
        feature_cube_ntf = np.transpose(self._feature_cube, (1, 0, 2))
        if self.lookback > 1:
            lookback_pad = np.zeros(
                (self.num_assets, self.lookback - 1, self.num_features),
                dtype=np.float32,
            )
            self._feature_cube_ntf_padded = np.ascontiguousarray(
                np.concatenate([lookback_pad, feature_cube_ntf], axis=1),
            )
        else:
            self._feature_cube_ntf_padded = np.ascontiguousarray(feature_cube_ntf)

        if self.topk is not None:
            self.topk = max(1, min(self.topk, self.num_assets))

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.num_assets + 1,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict(
            {
                "x_adj": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(self.num_assets, self.lookback, self.num_features),
                    dtype=np.float32,
                ),
                "tradeable_mask": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.num_assets,),
                    dtype=np.float32,
                ),
                "macro": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(self.num_macro,),
                    dtype=np.float32,
                ),
                "w_prev": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.num_assets + 1,),
                    dtype=np.float32,
                ),
                "delta_exec": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(self.num_assets + 1,),
                    dtype=np.float32,
                ),
            },
        )

        self._t = 0
        self._cash = self.initial_cash
        self._shares = np.zeros(self.num_assets, dtype=np.float64)
        self._w_prev = np.zeros(self.num_assets + 1, dtype=np.float32)
        self._w_prev[-1] = 1.0
        self._delta_exec = np.zeros(self.num_assets + 1, dtype=np.float32)
        self._last_nav = self.initial_cash
        self._w_current_buf = np.empty(self.num_assets + 1, dtype=np.float64)
        self._w_hard_buf = np.empty(self.num_assets + 1, dtype=np.float64)
        self._action_clip_buf = np.empty(self.num_assets + 1, dtype=np.float64)
        self._logits_buf = np.empty(self.num_assets + 1, dtype=np.float64)
        self._stock_soft_buf = np.empty(self.num_assets, dtype=np.float64)
        self._topk_stock_buf = np.empty(self.num_assets, dtype=np.float64)
        self._target_weight_buf = np.empty(self.num_assets + 1, dtype=np.float64)
        self._band_stock_target_buf = np.empty(self.num_assets, dtype=np.float64)
        self._band_abs_delta_buf = np.empty(self.num_assets, dtype=np.float64)
        self._band_notional_delta_buf = np.empty(self.num_assets, dtype=np.float64)
        self._band_keep_mask_buf = np.empty(self.num_assets, dtype=bool)
        self._band_tiny_mask_buf = np.empty(self.num_assets, dtype=bool)
        self._band_weight_out_buf = np.empty(self.num_assets + 1, dtype=np.float64)
        self._force_weight_out_buf = np.empty(self.num_assets + 1, dtype=np.float64)
        self._safe_prices_buf = np.empty(self.num_assets, dtype=np.float64)
        self._current_values_buf = np.empty(self.num_assets, dtype=np.float64)
        self._target_values_buf = np.empty(self.num_assets, dtype=np.float64)
        self._delta_values_buf = np.empty(self.num_assets, dtype=np.float64)
        self._sell_values_buf = np.empty(self.num_assets, dtype=np.float64)
        self._buy_values_buf = np.empty(self.num_assets, dtype=np.float64)
        self._sell_shares_buf = np.empty(self.num_assets, dtype=np.float64)
        self._buy_shares_buf = np.empty(self.num_assets, dtype=np.float64)
        self._sell_notional_buf = np.empty(self.num_assets, dtype=np.float64)
        self._buy_notional_buf = np.empty(self.num_assets, dtype=np.float64)
        self._sell_fees_buf = np.empty(self.num_assets, dtype=np.float64)
        self._buy_fees_buf = np.empty(self.num_assets, dtype=np.float64)
        self._price_valid_mask_buf = np.empty(self.num_assets, dtype=bool)
        self._sell_mask_buf = np.empty(self.num_assets, dtype=bool)
        self._buy_mask_buf = np.empty(self.num_assets, dtype=bool)
        self._fee_tmp_buf = np.empty(self.num_assets, dtype=np.float64)
        self._w_hard_f32_buf = np.empty(self.num_assets + 1, dtype=np.float32)
        self._w_target_f32_buf = np.empty(self.num_assets + 1, dtype=np.float32)

        self._assert_array_layout("feature_cube", self._feature_cube, np.float32)
        self._assert_array_layout("feature_cube_ntf_padded", self._feature_cube_ntf_padded, np.float32)
        self._assert_array_layout("macro", self._macro, np.float32)
        self._assert_array_layout("macro_f32", self._macro_f32, np.float32)
        self._assert_array_layout("tradeable_f32", self._tradeable_f32, np.float32)
        self._assert_array_layout("w_prev", self._w_prev, np.float32)
        self._assert_array_layout("delta_exec", self._delta_exec, np.float32)

    @staticmethod
    def _assert_array_layout(name: str, array: np.ndarray, dtype: np.dtype[Any] | type[Any]) -> None:
        expected = np.dtype(dtype)
        if array.dtype != expected or not array.flags["C_CONTIGUOUS"]:
            raise ValueError(
                f"{name} must be {expected} and C-contiguous, got dtype={array.dtype}, "
                f"c_contiguous={bool(array.flags['C_CONTIGUOUS'])}",
            )

    @property
    def calendar(self) -> pd.DatetimeIndex:
        return self._calendar

    @property
    def tickers(self) -> list[str]:
        return list(self._tickers)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if gym is not None:
            super().reset(seed=seed)

        start_index = self._episode_start_index
        if options and "start_index" in options:
            start_index = int(options["start_index"])
        elif self.random_reset_start:
            max_start_index = self._episode_end_index
            if self.min_episode_steps is not None:
                max_start_index = self._episode_end_index - self.min_episode_steps + 1
            if max_start_index < self._episode_start_index:
                max_start_index = self._episode_start_index
            if max_start_index > self._episode_start_index:
                start_index = int(self.np_random.integers(self._episode_start_index, max_start_index + 1))
            else:
                start_index = self._episode_start_index
        start_index = max(self._episode_start_index, min(start_index, self._episode_end_index))

        self._t = start_index
        self._cash = self.initial_cash
        self._shares.fill(0.0)
        self._w_prev.fill(0.0)
        self._w_prev[-1] = 1.0
        self._delta_exec.fill(0.0)
        self._last_nav = self.initial_cash

        observation = self._build_observation(self._t)
        info = {
            "date": self._calendar[self._t],
            "nav": self._last_nav,
            "execution_mode": self.execution_mode,
            "episode_start_date": self._calendar[self._episode_start_index],
            "episode_end_date": self._calendar[self._episode_end_index],
        }
        return observation, info

    def step(
        self,
        action_t: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self._t > self._episode_end_index:
            raise RuntimeError("Episode already finished; call reset() before step().")

        action = np.asarray(action_t, dtype=np.float32)
        if action.shape != (self.num_assets + 1,):
            raise ValueError(
                f"action shape must be {(self.num_assets + 1,)}, got {action.shape}",
            )

        date_t = self._calendar[self._t]
        prices_t = self._prices[self._t]
        mask_t = self._tradeable[self._t]

        nav_before_trade = self._calculate_nav(prices_t)
        w_current = self._compute_portfolio_weights(
            prices_t,
            nav_before_trade,
            out=self._w_current_buf,
        )

        w_target = self._action_to_target_weights(action=action, tradeable_mask=mask_t)
        if self._rebalance_band_enabled:
            w_target = self._apply_rebalance_band(
                w_target=w_target,
                w_current=w_current,
                tradeable_mask=mask_t,
                nav=nav_before_trade,
            )
        if self.force_stock_exposure is not None:
            w_target = self._apply_force_stock_exposure(w_target=w_target)

        nav_after_trade, turnover_dollar, fees_dollar = self._rebalance_to_target(
            w_target=w_target,
            prices=prices_t,
            nav_reference=nav_before_trade,
        )

        nav_after_trade = max(nav_after_trade, 1e-12)
        reward = float(np.log(nav_after_trade / max(self._last_nav, 1e-12)))

        w_hard64 = self._compute_portfolio_weights(
            prices_t,
            nav_after_trade,
            out=self._w_hard_buf,
        )
        np.copyto(self._w_hard_f32_buf, w_hard64, casting="unsafe")
        np.copyto(self._w_target_f32_buf, w_target, casting="unsafe")
        np.subtract(self._w_hard_f32_buf, self._w_target_f32_buf, out=self._delta_exec)
        np.copyto(self._w_prev, self._w_hard_f32_buf)
        self._last_nav = nav_after_trade

        self._t += 1
        terminated = self._t > self._episode_end_index
        truncated = False
        obs_index = min(self._t, self._episode_end_index)

        if self.emit_step_info:
            info = {
                "date": date_t,
                "execution_mode": self.execution_mode,
                "nav": float(nav_after_trade),
                "nav_before_trade": float(nav_before_trade),
                "turnover_dollar": float(turnover_dollar),
                "turnover_ratio": float(turnover_dollar / max(nav_before_trade, 1e-12)),
                "fees_dollar": float(fees_dollar),
            }
            if self.rich_info:
                info.update(
                    {
                        "w_target": self._w_target_f32_buf.copy(),
                        "w_hard": self._w_hard_f32_buf.copy(),
                        "tradeable_mask": mask_t.astype(np.bool_, copy=False),
                        "fill_prices": prices_t.astype(np.float32, copy=False),
                        "shares": self._shares.astype(np.float32),
                    },
                )
        else:
            info = {}

        return self._build_observation(obs_index), reward, terminated, truncated, info

    def _prepare_data(
        self,
    ) -> tuple[pd.DatetimeIndex, list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mask_bundle = build_pit_masks(
            constituents_path=self._constituents_path,
            ohlcv_dir=self._ohlcv_dir,
            lookback=self.lookback,
            universe_path=self._universe_path,
            universe_col=self._universe_col,
            include_data_valid_mask=not self.skip_data_valid_mask,
        )

        calendar = mask_bundle.calendar
        tickers = mask_bundle.tickers

        if self.execution_mode == "EOD":
            raw_stock, price_df = self._load_eod_panel(calendar=calendar, tickers=tickers)
        else:
            raw_stock, price_df = self._load_intraday_panel(calendar=calendar, tickers=tickers)

        normalized_stock = self._normalizer.normalize_ohlcv(raw_stock, asset_level="ticker")
        feature_cube = normalized_stock.to_numpy(dtype=np.float32).reshape(
            len(calendar),
            len(tickers),
            len(_OHLCV_COLUMNS),
        )

        macro = self._load_macro(calendar)
        normalized_macro = self._normalizer.normalize_macro(macro)
        macro_values = normalized_macro.to_numpy(dtype=np.float32)

        valid_price_mask = price_df.notna() & np.isfinite(price_df) & (price_df > 0.0)
        if self.skip_data_valid_mask:
            availability_df = mask_bundle.availability_mask.reindex(index=calendar, columns=tickers, fill_value=False)
            min_history_mask = _build_min_history_mask_from_valid_price_mask(
                valid_price_mask,
                lookback=self.lookback,
            )
            tradeable_df = availability_df & valid_price_mask & min_history_mask
        else:
            tradeable_df = mask_bundle.tradeable_mask.reindex(index=calendar, columns=tickers, fill_value=False)
            tradeable_df = tradeable_df & valid_price_mask

        prices = (
            price_df.replace([np.inf, -np.inf], np.nan)
            .ffill()
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        tradeable = tradeable_df.to_numpy(dtype=bool)

        return calendar, tickers, feature_cube, macro_values, prices, tradeable

    def _build_data_cache_key(self) -> tuple[Any, ...]:
        normalizer_window = int(getattr(self._normalizer, "window", self.lookback))
        normalizer_min_periods = int(getattr(self._normalizer, "min_periods", self.lookback))
        return (
            int(self._DISK_CACHE_SCHEMA_VERSION),
            self.execution_mode,
            int(self.lookback),
            str(self._ohlcv_dir.resolve()),
            str(self._intraday_snapshot_path.resolve()),
            str(self._intraday_exec_path.resolve()),
            str(self._macro_path.resolve()),
            str(self._constituents_path.resolve()),
            str(self._universe_path.resolve()),
            str(self._universe_col),
            int(self.skip_data_valid_mask),
            str(type(self._normalizer).__name__),
            normalizer_window,
            normalizer_min_periods,
            float(getattr(self._normalizer, "eps", 1e-8)),
            getattr(self._normalizer, "clip_value", None),
        )

    def _build_disk_cache_hash(self, cache_key: tuple[Any, ...]) -> str:
        payload = json.dumps(list(cache_key), ensure_ascii=True, separators=(",", ":"), default=str)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def _resolve_disk_cache_entry_dir(self, cache_key: tuple[Any, ...]) -> Path:
        digest = self._build_disk_cache_hash(cache_key)
        return self._disk_cache_dir / digest

    def _load_prepared_data_from_disk_cache(
        self,
        cache_key: tuple[Any, ...],
    ) -> tuple[pd.DatetimeIndex, list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        entry_dir = self._resolve_disk_cache_entry_dir(cache_key)
        manifest_path = entry_dir / "manifest.json"
        feature_path = entry_dir / "feature_cube.npy"
        macro_path = entry_dir / "macro.npy"
        prices_path = entry_dir / "prices.npy"
        tradeable_path = entry_dir / "tradeable.npy"
        dates_path = entry_dir / "dates.npy"
        tickers_path = entry_dir / "tickers.npy"
        required_paths = (
            manifest_path,
            feature_path,
            macro_path,
            prices_path,
            tradeable_path,
            dates_path,
            tickers_path,
        )
        if not all(path.exists() for path in required_paths):
            return None

        try:
            with manifest_path.open("r", encoding="utf-8") as fp:
                manifest = json.load(fp)
            if int(manifest.get("schema_version", -1)) != int(self._DISK_CACHE_SCHEMA_VERSION):
                return None

            feature_cube = np.load(feature_path, mmap_mode="r", allow_pickle=False)
            macro = np.load(macro_path, mmap_mode="r", allow_pickle=False)
            prices = np.load(prices_path, mmap_mode="r", allow_pickle=False)
            tradeable = np.load(tradeable_path, mmap_mode="r", allow_pickle=False)
            dates_ns = np.load(dates_path, allow_pickle=False)
            tickers_arr = np.load(tickers_path, allow_pickle=False)
        except Exception:
            return None

        calendar = pd.DatetimeIndex(np.asarray(dates_ns, dtype=np.int64).astype("datetime64[ns]"), name="date")
        tickers = [str(item) for item in np.asarray(tickers_arr, dtype=str).tolist()]
        print(
            "ENV_DISK_CACHE_HIT "
            f"key={self._build_disk_cache_hash(cache_key)} "
            f"path={entry_dir}",
            flush=True,
        )
        return calendar, tickers, feature_cube, macro, prices, tradeable

    def _write_prepared_data_to_disk_cache(
        self,
        cache_key: tuple[Any, ...],
        prepared: tuple[pd.DatetimeIndex, list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        calendar, tickers, feature_cube, macro, prices, tradeable = prepared
        entry_dir = self._resolve_disk_cache_entry_dir(cache_key)
        entry_dir.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = entry_dir.parent / (
            f".{entry_dir.name}.tmp.{os.getpid()}.{int(time.time() * 1_000_000)}"
        )
        temp_dir.mkdir(parents=True, exist_ok=False)

        try:
            np.save(temp_dir / "feature_cube.npy", np.asarray(feature_cube, dtype=np.float32), allow_pickle=False)
            np.save(temp_dir / "macro.npy", np.asarray(macro, dtype=np.float32), allow_pickle=False)
            np.save(temp_dir / "prices.npy", np.asarray(prices, dtype=np.float64), allow_pickle=False)
            np.save(temp_dir / "tradeable.npy", np.asarray(tradeable, dtype=bool), allow_pickle=False)
            np.save(temp_dir / "dates.npy", np.asarray(calendar.asi8, dtype=np.int64), allow_pickle=False)
            np.save(temp_dir / "tickers.npy", np.asarray(tickers, dtype=str), allow_pickle=False)
            manifest = {
                "schema_version": int(self._DISK_CACHE_SCHEMA_VERSION),
                "cache_key_hash": self._build_disk_cache_hash(cache_key),
                "created_at_utc": pd.Timestamp.utcnow().isoformat(),
                "shapes": {
                    "feature_cube": list(np.asarray(feature_cube).shape),
                    "macro": list(np.asarray(macro).shape),
                    "prices": list(np.asarray(prices).shape),
                    "tradeable": list(np.asarray(tradeable).shape),
                },
            }
            with (temp_dir / "manifest.json").open("w", encoding="utf-8") as fp:
                json.dump(manifest, fp, ensure_ascii=True, indent=2)
            try:
                os.replace(temp_dir, entry_dir)
            except OSError:
                if entry_dir.exists():
                    shutil.rmtree(temp_dir, ignore_errors=True)
                else:
                    raise
            print(
                "ENV_DISK_CACHE_WRITE "
                f"key={self._build_disk_cache_hash(cache_key)} "
                f"path={entry_dir}",
                flush=True,
            )
        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

    def _acquire_disk_cache_lock(self, lock_path: Path) -> int | None:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + max(1.0, self._disk_cache_lock_timeout_sec)
        while True:
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode("utf-8"))
                return fd
            except FileExistsError:
                if time.monotonic() >= deadline:
                    return None
                time.sleep(0.2)

    @staticmethod
    def _release_disk_cache_lock(lock_path: Path, lock_fd: int | None) -> None:
        if lock_fd is None:
            return
        try:
            os.close(lock_fd)
        except OSError:
            pass
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass

    def _prepare_data_cached(
        self,
    ) -> tuple[pd.DatetimeIndex, list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self.enable_data_cache:
            return self._prepare_data()

        cache_key = self._build_data_cache_key()
        cached = self._PREPARED_DATA_CACHE.get(cache_key)
        if cached is not None:
            return cached

        if self.enable_disk_cache:
            disk_cached = self._load_prepared_data_from_disk_cache(cache_key)
            if disk_cached is not None:
                self._PREPARED_DATA_CACHE[cache_key] = disk_cached
                return disk_cached

            lock_path = self._resolve_disk_cache_entry_dir(cache_key).with_suffix(".lock")
            lock_fd = self._acquire_disk_cache_lock(lock_path)
            try:
                disk_cached = self._load_prepared_data_from_disk_cache(cache_key)
                if disk_cached is not None:
                    prepared = disk_cached
                else:
                    prepared = self._prepare_data()
                    if lock_fd is not None:
                        self._write_prepared_data_to_disk_cache(cache_key, prepared)
            finally:
                self._release_disk_cache_lock(lock_path, lock_fd)

            self._PREPARED_DATA_CACHE[cache_key] = prepared
            return prepared

        prepared = self._prepare_data()
        self._PREPARED_DATA_CACHE[cache_key] = prepared
        return prepared

    def _load_eod_panel(
        self,
        calendar: pd.DatetimeIndex,
        tickers: list[str],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        full_index = pd.MultiIndex.from_product([calendar, tickers], names=["date", "ticker"])
        panel = pd.DataFrame(index=full_index, columns=list(_OHLCV_COLUMNS), dtype=np.float64)
        close_df = pd.DataFrame(np.nan, index=calendar, columns=tickers, dtype=np.float64)

        for ticker in tickers:
            csv_path = self._ohlcv_dir / f"{ticker}.csv"
            if not csv_path.exists():
                continue

            raw_df = _read_table(csv_path)
            if "date" not in raw_df.columns:
                continue

            rename_map = _resolve_ohlcv_columns(raw_df.columns)
            if rename_map is None:
                continue

            local = raw_df.loc[:, ["date", *rename_map.keys()]].copy()
            local["date"] = _normalize_dates(local["date"])
            local = local.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
            local = local.set_index("date").sort_index()
            local = local.rename(columns=rename_map)
            local = local.apply(pd.to_numeric, errors="coerce")
            local = local.reindex(calendar)

            panel.loc[pd.IndexSlice[:, ticker], :] = local[list(_OHLCV_COLUMNS)].to_numpy()
            close_df.loc[:, ticker] = local["close"]

        panel = panel.fillna(0.0)
        return panel, close_df

    def _load_intraday_panel(
        self,
        calendar: pd.DatetimeIndex,
        tickers: list[str],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        snapshot = _read_table(self._intraday_snapshot_path)
        required_snapshot_cols = {
            "date",
            "symbol",
            "open_sofar",
            "high_sofar",
            "low_sofar",
            "close_1545",
            "volume_sofar",
        }
        missing_snapshot = required_snapshot_cols - set(snapshot.columns)
        if missing_snapshot:
            raise ValueError(
                f"Missing intraday snapshot columns: {sorted(missing_snapshot)}",
            )

        snapshot = snapshot.copy()
        snapshot["date"] = _normalize_dates(snapshot["date"])
        snapshot["symbol"] = snapshot["symbol"].astype(str).str.strip()
        snapshot = snapshot[snapshot["symbol"].isin(tickers)]
        snapshot = snapshot.dropna(subset=["date", "symbol"])
        snapshot = snapshot.sort_values(["date", "symbol"]).drop_duplicates(
            subset=["date", "symbol"],
            keep="last",
        )

        feature_map = {
            "open_sofar": "open",
            "high_sofar": "high",
            "low_sofar": "low",
            "close_1545": "close",
            "volume_sofar": "volume",
        }
        panel = (
            snapshot.set_index(["date", "symbol"])[list(feature_map.keys())]
            .rename(columns=feature_map)
            .reindex(pd.MultiIndex.from_product([calendar, tickers], names=["date", "ticker"]))
            .fillna(0.0)
        )

        exec_df = _read_table(self._intraday_exec_path)
        required_exec_cols = {"date", "symbol", "close"}
        missing_exec = required_exec_cols - set(exec_df.columns)
        if missing_exec:
            raise ValueError(f"Missing intraday exec columns: {sorted(missing_exec)}")

        exec_df = exec_df.copy()
        exec_df["date"] = _normalize_dates(exec_df["date"])
        exec_df["symbol"] = exec_df["symbol"].astype(str).str.strip()
        exec_df = exec_df[exec_df["symbol"].isin(tickers)]
        exec_df = exec_df.dropna(subset=["date", "symbol"])

        sort_columns = ["date", "symbol"]
        if "timestamp" in exec_df.columns:
            exec_df["timestamp"] = pd.to_datetime(exec_df["timestamp"], utc=True, errors="coerce")
            sort_columns.append("timestamp")

        exec_df = exec_df.sort_values(sort_columns)
        last_exec = exec_df.groupby(["date", "symbol"], as_index=False).tail(1)
        close_df = (
            last_exec.pivot(index="date", columns="symbol", values="close")
            .reindex(index=calendar, columns=tickers)
            .apply(pd.to_numeric, errors="coerce")
        )

        return panel, close_df

    def _load_macro(self, calendar: pd.DatetimeIndex) -> pd.DataFrame:
        macro = _read_table(self._macro_path)
        if "date" not in macro.columns:
            raise ValueError(f"Macro file is missing 'date' column: {self._macro_path}")

        macro = macro.copy()
        macro["date"] = _normalize_dates(macro["date"])
        macro = macro.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
        macro = macro.set_index("date").sort_index()

        numeric_columns = [
            column
            for column in macro.columns
            if pd.api.types.is_numeric_dtype(macro[column])
        ]
        if not numeric_columns:
            macro = pd.DataFrame({"macro_dummy": 0.0}, index=macro.index)
            numeric_columns = ["macro_dummy"]

        macro = macro.loc[:, numeric_columns].apply(pd.to_numeric, errors="coerce")
        macro = macro.reindex(calendar).ffill().fillna(0.0)
        return macro

    def _build_observation(self, index: int) -> dict[str, np.ndarray]:
        return {
            "x_adj": self._slice_lookback(index),
            "tradeable_mask": self._tradeable_f32[index],
            "macro": self._macro_f32[index],
            "w_prev": self._w_prev,
            "delta_exec": self._delta_exec,
        }

    def _slice_lookback(self, index: int) -> np.ndarray:
        padded_index = int(index) + self.lookback - 1
        return self._feature_cube_ntf_padded[:, padded_index - self.lookback + 1 : padded_index + 1, :]

    def _action_to_target_weights(
        self,
        action: np.ndarray,
        tradeable_mask: np.ndarray,
    ) -> np.ndarray:
        np.clip(action, -1.0, 1.0, out=self._action_clip_buf)
        np.multiply(
            self._action_clip_buf[:-1],
            self.logit_scale,
            out=self._logits_buf[:-1],
        )
        self._logits_buf[:-1][~tradeable_mask] = -1e9
        self._logits_buf[-1] = self._action_clip_buf[-1] * self.cash_scale

        w_soft = _sparse_simplex(self._logits_buf, mode=self.simplex_mode)
        stock_soft = self._stock_soft_buf
        stock_soft[:] = w_soft[:-1]
        np.multiply(stock_soft, tradeable_mask, out=stock_soft)

        if self.topk is not None and self.topk < self.num_assets:
            valid_indices = np.flatnonzero(tradeable_mask)
            if valid_indices.size > self.topk:
                scores = stock_soft[valid_indices]
                local_idx = np.argpartition(scores, -self.topk)[-self.topk:]
                keep = valid_indices[local_idx]
                self._topk_stock_buf.fill(0.0)
                self._topk_stock_buf[keep] = stock_soft[keep]
                stock_soft[:] = self._topk_stock_buf

        if self.min_weight > 0.0:
            stock_soft[stock_soft < self.min_weight] = 0.0

        stock_mass = float(stock_soft.sum())
        cash_weight = float(w_soft[-1])
        out = self._target_weight_buf

        if stock_mass <= 0.0:
            out.fill(0.0)
            out[-1] = 1.0
            return out

        out[:-1] = stock_soft * (max(0.0, 1.0 - cash_weight) / stock_mass)
        out[-1] = cash_weight
        np.clip(out, 0.0, 1.0, out=out)
        total = float(out.sum())
        if total <= 0.0:
            out.fill(0.0)
            out[-1] = 1.0
            return out
        out /= total
        return out

    def _apply_rebalance_band(
        self,
        w_target: np.ndarray,
        w_current: np.ndarray,
        tradeable_mask: np.ndarray,
        nav: float,
    ) -> np.ndarray:
        band = max(self.band_weight, self.band_notional / max(nav, 1e-12))

        stock_target = self._band_stock_target_buf
        stock_target[:] = w_target[:-1]
        stock_current = w_current[:-1]

        abs_delta = self._band_abs_delta_buf
        np.subtract(stock_target, stock_current, out=abs_delta)
        np.abs(abs_delta, out=abs_delta)
        keep_current = self._band_keep_mask_buf
        np.less(abs_delta, band, out=keep_current)
        notional_delta = self._band_notional_delta_buf
        np.multiply(abs_delta, nav, out=notional_delta)
        tiny_notional = self._band_tiny_mask_buf
        np.less(notional_delta, self.min_trade_notional, out=tiny_notional)
        np.logical_or(keep_current, tiny_notional, out=keep_current)
        np.logical_and(keep_current, tradeable_mask, out=keep_current)

        stock_target[keep_current] = stock_current[keep_current]
        np.multiply(stock_target, tradeable_mask, out=stock_target)

        if self.min_weight > 0.0:
            stock_target[stock_target < self.min_weight] = 0.0

        np.clip(stock_target, 0.0, 1.0, out=stock_target)
        stock_sum = float(stock_target.sum())

        out = self._band_weight_out_buf
        out.fill(0.0)
        if stock_sum <= 0.0:
            out[-1] = 1.0
            return out

        if stock_sum <= 1.0:
            out[:-1] = stock_target
        else:
            np.divide(stock_target, stock_sum, out=out[:-1])
        out[-1] = max(0.0, 1.0 - out[:-1].sum())
        out /= max(out.sum(), 1e-12)
        return out

    def _apply_force_stock_exposure(
        self,
        *,
        w_target: np.ndarray,
    ) -> np.ndarray:
        target = self.force_stock_exposure
        if target is None:
            return w_target
        target = float(target)
        out = self._force_weight_out_buf
        out.fill(0.0)
        if target <= 0.0:
            out[-1] = 1.0
            return out

        stock = w_target[:-1]
        stock_sum = float(stock.sum())
        if stock_sum <= 0.0:
            out[-1] = 1.0
            return out

        scale = target / stock_sum
        np.multiply(stock, scale, out=out[:-1])
        out[-1] = max(0.0, 1.0 - out[:-1].sum())
        total = float(out.sum())
        if total <= 0.0:
            out.fill(0.0)
            out[-1] = 1.0
            return out
        out /= total
        return out

    def _rebalance_to_target(
        self,
        w_target: np.ndarray,
        prices: np.ndarray,
        nav_reference: float,
    ) -> tuple[float, float, float]:
        safe_prices = self._safe_prices_buf
        np.maximum(prices, 0.0, out=safe_prices)

        current_values = self._current_values_buf
        np.multiply(self._shares, safe_prices, out=current_values)

        target_values = self._target_values_buf
        np.multiply(
            w_target[:-1].astype(np.float64, copy=False),
            float(nav_reference),
            out=target_values,
        )
        delta_values = self._delta_values_buf
        np.subtract(target_values, current_values, out=delta_values)

        sell_values = self._sell_values_buf
        np.negative(delta_values, out=sell_values)
        np.clip(sell_values, 0.0, None, out=sell_values)
        buy_values = self._buy_values_buf
        np.clip(delta_values, 0.0, None, out=buy_values)

        valid_price_mask = self._price_valid_mask_buf
        np.greater(safe_prices, 0.0, out=valid_price_mask)
        sell_shares = self._sell_shares_buf
        sell_shares.fill(0.0)
        np.divide(sell_values, safe_prices, out=sell_shares, where=valid_price_mask)
        buy_shares = self._buy_shares_buf
        buy_shares.fill(0.0)
        np.divide(buy_values, safe_prices, out=buy_shares, where=valid_price_mask)

        shares_to_sell = sell_shares
        np.minimum(shares_to_sell, self._shares, out=shares_to_sell)
        sell_notional = self._sell_notional_buf
        np.multiply(shares_to_sell, safe_prices, out=sell_notional)
        if self._enforce_min_trade_notional:
            sell_mask = self._sell_mask_buf
            np.greater_equal(sell_notional, self.min_trade_notional, out=sell_mask)
            np.multiply(shares_to_sell, sell_mask, out=shares_to_sell)
            np.multiply(sell_notional, sell_mask, out=sell_notional)
        sell_fees = self._sell_fees_buf
        self._estimate_trade_fee_vec(sell_notional, shares_to_sell, side="sell", out=sell_fees)

        self._shares -= shares_to_sell
        self._cash += float(sell_notional.sum() - sell_fees.sum())

        shares_to_buy = buy_shares
        buy_notional = self._buy_notional_buf
        np.multiply(shares_to_buy, safe_prices, out=buy_notional)
        if self._enforce_min_trade_notional:
            buy_mask = self._buy_mask_buf
            np.greater_equal(buy_notional, self.min_trade_notional, out=buy_mask)
            np.multiply(shares_to_buy, buy_mask, out=shares_to_buy)
            np.multiply(buy_notional, buy_mask, out=buy_notional)
        buy_fees = self._buy_fees_buf
        self._estimate_trade_fee_vec(buy_notional, shares_to_buy, side="buy", out=buy_fees)

        total_required = float(buy_notional.sum() + buy_fees.sum())
        if total_required > self._cash > 0.0:
            shares_to_buy *= float(self._cash / total_required)

        np.multiply(shares_to_buy, safe_prices, out=buy_notional)
        if self._enforce_min_trade_notional:
            buy_mask = self._buy_mask_buf
            np.greater_equal(buy_notional, self.min_trade_notional, out=buy_mask)
            np.multiply(shares_to_buy, buy_mask, out=shares_to_buy)
            np.multiply(buy_notional, buy_mask, out=buy_notional)
        self._estimate_trade_fee_vec(buy_notional, shares_to_buy, side="buy", out=buy_fees)

        total_cost = float(buy_notional.sum() + buy_fees.sum())
        if total_cost > self._cash > 0.0:
            shrink = float(self._cash / total_cost)
            shares_to_buy *= shrink
            buy_notional *= shrink
            self._estimate_trade_fee_vec(buy_notional, shares_to_buy, side="buy", out=buy_fees)
            total_cost = float(buy_notional.sum() + buy_fees.sum())

        self._shares += shares_to_buy
        self._cash -= total_cost

        nav_after = self._calculate_nav(safe_prices)
        total_turnover = float(sell_notional.sum() + buy_notional.sum())
        total_fees = float(sell_fees.sum() + buy_fees.sum())
        return nav_after, total_turnover, total_fees

    def _estimate_trade_fee_vec(
        self,
        notional: np.ndarray,
        shares: np.ndarray,
        side: str,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        schedule = self._fee_schedule
        notional_64 = np.asarray(notional, dtype=np.float64)
        shares_64 = np.asarray(shares, dtype=np.float64)
        if out is None:
            fees = np.empty_like(notional_64, dtype=np.float64)
        else:
            fees = out

        np.multiply(notional_64, schedule.commission_bps / 10_000.0, out=fees)
        fees += notional_64 * schedule.slippage_bps / 10_000.0

        if side != "sell":
            return fees

        tmp = self._fee_tmp_buf
        if schedule.sec_fee_rate > 0.0:
            np.multiply(notional_64, schedule.sec_fee_rate, out=tmp)
            np.maximum(tmp, schedule.sec_fee_min, out=tmp)
            np.copyto(tmp, 0.0, where=notional_64 <= 0.0)
            fees += tmp

        np.multiply(shares_64, schedule.taf_per_share, out=tmp)
        np.clip(tmp, schedule.taf_min, schedule.taf_max, out=tmp)
        np.copyto(tmp, 0.0, where=shares_64 <= 0.0)
        fees += tmp
        return fees

    def _estimate_trade_fee(self, notional: float, shares: float, side: str) -> float:
        schedule = self._fee_schedule
        commission = notional * schedule.commission_bps / 10_000.0
        slippage = notional * schedule.slippage_bps / 10_000.0

        sec = 0.0
        taf = 0.0
        if side == "sell":
            sec = max(schedule.sec_fee_min, notional * schedule.sec_fee_rate) if schedule.sec_fee_rate > 0 else 0.0
            taf = min(schedule.taf_max, max(schedule.taf_min, shares * schedule.taf_per_share))

        return float(commission + slippage + sec + taf)

    def _calculate_nav(self, prices: np.ndarray) -> float:
        stock_value = float(np.dot(self._shares, prices))
        return float(self._cash + stock_value)

    def _compute_portfolio_weights(
        self,
        prices: np.ndarray,
        nav: float,
        *,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        if out is None:
            weights = np.zeros(self.num_assets + 1, dtype=np.float64)
        else:
            weights = out
            weights.fill(0.0)
        if nav <= 0.0:
            weights[-1] = 1.0
            return weights

        stock_values = np.clip(self._shares * prices, 0.0, None)
        weights[:-1] = stock_values / nav
        weights[-1] = max(0.0, self._cash / nav)
        weights /= max(weights.sum(), 1e-12)
        return weights


def _build_min_history_mask_from_valid_price_mask(
    valid_price_mask: pd.DataFrame,
    *,
    lookback: int,
) -> pd.DataFrame:
    values = valid_price_mask.to_numpy(dtype=np.int16, copy=False)
    n_rows, n_cols = values.shape
    out = np.zeros((n_rows, n_cols), dtype=bool)

    if n_rows == 0:
        return pd.DataFrame(out, index=valid_price_mask.index, columns=valid_price_mask.columns)

    if lookback <= 1:
        out = values.astype(bool, copy=False)
        return pd.DataFrame(out, index=valid_price_mask.index, columns=valid_price_mask.columns)

    if n_rows >= lookback:
        cumsum = np.cumsum(values, axis=0, dtype=np.int32)
        rolling = cumsum[lookback - 1 :].copy()
        if lookback < n_rows:
            rolling[1:] -= cumsum[:-lookback]
        out[lookback - 1 :] = rolling == lookback

    return pd.DataFrame(out, index=valid_price_mask.index, columns=valid_price_mask.columns)


def _canonical_execution_mode(mode: str) -> str:
    normalized = mode.strip().upper()
    if normalized in {"EOD", "EOD_MOC"}:
        return "EOD"
    if normalized in {"INTRADAY", "INTRADAY_1545_MOC", "PSEUDO_MOC_FRACTIONAL"}:
        return "INTRADAY"
    raise ValueError(f"Unsupported execution_mode: {mode}")


def _canonical_simplex_mode(mode: str) -> str:
    normalized = str(mode).strip().lower()
    aliases = {
        "entmax": "entmax15",
        "entmax15": "entmax15",
        "sparsemax": "sparsemax",
        "softmax": "softmax",
    }
    resolved = aliases.get(normalized)
    if resolved is None:
        raise ValueError(f"Unsupported simplex_mode: {mode}")
    return resolved


def _resolve_ohlcv_columns(columns: pd.Index) -> dict[str, str] | None:
    candidates = [
        {
            "adjOpen": "open",
            "adjHigh": "high",
            "adjLow": "low",
            "adjClose": "close",
            "adjVolume": "volume",
        },
        {
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
        },
    ]

    for mapping in candidates:
        if set(mapping.keys()).issubset(columns):
            return mapping
    return None


def _normalize_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()


def _read_table(path: str | Path) -> pd.DataFrame:
    table_path = Path(path)
    if table_path.suffix.lower() == ".parquet":
        return pd.read_parquet(table_path)
    return pd.read_csv(table_path)


def _normalize_optional_date(
    value: str | pd.Timestamp | None,
    *,
    field_name: str,
) -> pd.Timestamp | None:
    if value is None:
        return None
    parsed = pd.Timestamp(value)
    if pd.isna(parsed):
        raise ValueError(f"{field_name} is invalid: {value!r}")
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert(None)
    return parsed.normalize()


def _resolve_episode_bounds(
    calendar: pd.DatetimeIndex,
    *,
    episode_start_date: str | pd.Timestamp | None,
    episode_end_date: str | pd.Timestamp | None,
) -> tuple[int, int]:
    if len(calendar) == 0:
        raise ValueError("calendar must contain at least one date")

    start_idx = 0
    end_idx = len(calendar) - 1

    parsed_start = _normalize_optional_date(
        episode_start_date,
        field_name="episode_start_date",
    )
    if parsed_start is not None:
        start_candidates = np.flatnonzero(calendar >= parsed_start)
        if start_candidates.size == 0:
            raise ValueError(
                f"episode_start_date={parsed_start.date()} is after available data end={calendar[-1].date()}",
            )
        start_idx = int(start_candidates[0])

    parsed_end = _normalize_optional_date(
        episode_end_date,
        field_name="episode_end_date",
    )
    if parsed_end is not None:
        end_candidates = np.flatnonzero(calendar <= parsed_end)
        if end_candidates.size == 0:
            raise ValueError(
                f"episode_end_date={parsed_end.date()} is before available data start={calendar[0].date()}",
            )
        end_idx = int(end_candidates[-1])

    if start_idx > end_idx:
        raise ValueError(
            f"episode_start_date={calendar[start_idx].date()} is after episode_end_date={calendar[end_idx].date()}",
        )

    return start_idx, end_idx


def _sparse_simplex(logits: np.ndarray, *, mode: str = "entmax15") -> np.ndarray:
    if mode in {"entmax15", "sparsemax", "softmax"}:
        resolved_mode = mode
    else:
        resolved_mode = _canonical_simplex_mode(mode)
    finite_logits = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(finite_logits).all():
        finite_logits = finite_logits.copy()
        finite_logits[~np.isfinite(finite_logits)] = -1e9

    if resolved_mode == "entmax15" and entmax15 is not None and torch is not None:
        with torch.no_grad():
            tensor = torch.as_tensor(finite_logits, dtype=torch.float32)
            weights = entmax15(tensor, dim=-1).cpu().numpy()
        weights = weights.astype(np.float64, copy=False)
        total = float(weights.sum())
        if total > 0.0:
            return weights / total

    if resolved_mode in {"entmax15", "sparsemax"}:
        return _sparsemax_simplex(finite_logits)

    return _softmax_simplex(finite_logits)


def _softmax_simplex(finite_logits: np.ndarray) -> np.ndarray:
    shifted = finite_logits - np.max(finite_logits)
    exp = np.exp(shifted)
    total = float(exp.sum())
    if total <= 0.0:
        out = np.zeros_like(finite_logits, dtype=np.float64)
        out[-1] = 1.0
        return out
    return (exp / total).astype(np.float64)


def _sparsemax_simplex(finite_logits: np.ndarray) -> np.ndarray:
    z = np.asarray(finite_logits, dtype=np.float64).reshape(-1)
    z_sorted = np.sort(z)[::-1]
    cumsum = np.cumsum(z_sorted)
    ks = np.arange(1, z_sorted.size + 1, dtype=np.float64)
    tau = (cumsum - 1.0) / ks
    support = z_sorted > tau
    if not np.any(support):
        out = np.zeros_like(z, dtype=np.float64)
        out[-1] = 1.0
        return out

    k = int(np.flatnonzero(support)[-1]) + 1
    tau_k = tau[k - 1]
    projected = np.maximum(z - tau_k, 0.0)
    total = float(projected.sum())
    if total <= 0.0:
        out = np.zeros_like(z, dtype=np.float64)
        out[int(np.argmax(z))] = 1.0
        return out
    return projected / total
