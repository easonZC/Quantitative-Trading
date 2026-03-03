from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class MatrixVariant:
    temporal: str
    mixer: str
    execution_mapping: str

    @property
    def signature(self) -> str:
        return f"{self.temporal}-{self.mixer}-{self.execution_mapping}"


@dataclass
class MatrixTrialResult:
    variant: MatrixVariant
    seed: int
    logit_scale: float
    cash_scale: float
    val_sharpe: float
    total_return: float
    checkpoint_path: Path


def _append_local_deps() -> None:
    preferred = PROJECT_ROOT / ".depslite"
    if preferred.exists():
        preferred_str = str(preferred)
        if preferred_str not in sys.path:
            sys.path.insert(0, preferred_str)
        return

    fallback = PROJECT_ROOT / ".deps"
    if fallback.exists():
        fallback_str = str(fallback)
        if fallback_str not in sys.path:
            sys.path.insert(0, fallback_str)


def _load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")

    with config_path.open("r", encoding="utf-8") as fp:
        config = yaml.safe_load(fp) or {}
    if not isinstance(config, dict):
        raise ValueError("Config root must be a mapping/dict.")
    return config


def _create_tiny_dataset(root: Path, *, num_days: int) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2024-01-02", periods=num_days)
    tickers = ["AAA", "BBB", "CCC"]

    constituents = pd.DataFrame(
        {
            "date": np.repeat(dates.values, len(tickers)),
            "ticker": np.tile(tickers, len(dates)),
        },
    )
    constituents_path = root / "constituents.csv"
    constituents.to_csv(constituents_path, index=False)

    universe_path = root / "universe.csv"
    pd.DataFrame({"symbol": tickers}).to_csv(universe_path, index=False)

    ohlcv_dir = root / "ohlcv"
    ohlcv_dir.mkdir(exist_ok=True)

    base_price = {"AAA": 100.0, "BBB": 70.0, "CCC": 40.0}
    drift = {"AAA": 0.40, "BBB": -0.15, "CCC": 0.25}

    snapshot_rows: list[dict[str, Any]] = []
    exec_rows: list[dict[str, Any]] = []

    for ticker in tickers:
        base = base_price[ticker]
        slope = drift[ticker]
        idx = np.arange(num_days, dtype=np.float64)
        close = base + slope * idx + 0.8 * np.sin(idx / 2.0)
        open_px = close * (1.0 + 0.001)
        high = close * (1.0 + 0.01)
        low = close * (1.0 - 0.01)
        volume = 500_000.0 + 10_000.0 * idx

        df = pd.DataFrame(
            {
                "date": dates,
                "adjOpen": open_px,
                "adjHigh": high,
                "adjLow": low,
                "adjClose": close,
                "adjVolume": volume,
            },
        )
        df.to_csv(ohlcv_dir / f"{ticker}.csv", index=False)

        for d, c, o, h, l, v in zip(dates, close, open_px, high, low, volume):
            snapshot_rows.append(
                {
                    "date": d,
                    "symbol": ticker,
                    "open_sofar": o,
                    "high_sofar": h,
                    "low_sofar": l,
                    "close_1545": c,
                    "volume_sofar": v,
                    "bars_count_sofar": 377,
                },
            )
            exec_rows.append(
                {
                    "date": d,
                    "symbol": ticker,
                    "timestamp": f"{d.date()} 20:59:00+00:00",
                    "close": c,
                },
            )

    macro = pd.DataFrame(
        {
            "date": dates,
            "VIX": np.linspace(12.0, 17.0, num_days),
            "T10Y2Y": np.linspace(1.2, 0.6, num_days),
            "oex_mom_20d": np.linspace(-0.02, 0.03, num_days),
        },
    )
    macro_path = root / "macro.csv"
    macro.to_csv(macro_path, index=False)

    snapshot_path = root / "snapshot_1545.csv"
    pd.DataFrame(snapshot_rows).to_csv(snapshot_path, index=False)

    exec_path = root / "exec_sequence.csv"
    pd.DataFrame(exec_rows).to_csv(exec_path, index=False)

    return {
        "constituents_path": constituents_path,
        "universe_path": universe_path,
        "ohlcv_dir": ohlcv_dir,
        "macro_path": macro_path,
        "snapshot_path": snapshot_path,
        "exec_path": exec_path,
    }


def _to_float(value: Any) -> float:
    if value is None:
        return float("nan")
    return float(value)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def build_equal_weight_target(tradeable_mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(tradeable_mask, dtype=np.float32).reshape(-1) > 0.5
    target = np.zeros(mask.shape[0] + 1, dtype=np.float32)
    active_count = int(mask.sum())
    if active_count <= 0:
        target[-1] = 1.0
        return target

    target[:-1][mask] = 1.0 / float(active_count)
    return target


def build_matrix_variants() -> list[MatrixVariant]:
    temporal_backbones = ("TCN", "Mamba", "PatchTST")
    cross_asset_mixers = ("None", "Attn", "DeepSets")
    execution_mappings = ("EntmaxOnly", "EntmaxHard")
    return [
        MatrixVariant(temporal=temporal, mixer=mixer, execution_mapping=execution_mapping)
        for temporal in temporal_backbones
        for mixer in cross_asset_mixers
        for execution_mapping in execution_mappings
    ]


def build_matrix_trial_grid(
    variants: list[MatrixVariant],
    *,
    seeds: list[int],
    logit_scales: list[float],
    cash_scales: list[float],
) -> list[tuple[MatrixVariant, int, float, float]]:
    return [
        (variant, int(seed), float(logit_scale), float(cash_scale))
        for variant in variants
        for seed in seeds
        for logit_scale in logit_scales
        for cash_scale in cash_scales
    ]


def _resolve_dataset_paths(
    env_cfg: dict[str, Any],
    *,
    prefix: str,
) -> tuple[dict[str, Path], tempfile.TemporaryDirectory[str] | None]:
    lookback = int(env_cfg.get("lookback", 8))
    tiny_days = int(env_cfg.get("tiny_days", max(lookback + 4, 12)))

    if bool(env_cfg.get("use_tiny_data", True)):
        holder = tempfile.TemporaryDirectory(prefix=prefix)
        tiny_paths = _create_tiny_dataset(Path(holder.name), num_days=tiny_days)
        return tiny_paths, holder

    paths = {
        "constituents_path": Path(env_cfg["constituents_path"]),
        "universe_path": Path(env_cfg["universe_path"]),
        "ohlcv_dir": Path(env_cfg["ohlcv_dir"]),
        "macro_path": Path(env_cfg["macro_path"]),
        "snapshot_path": Path(env_cfg["intraday_snapshot_path"]),
        "exec_path": Path(env_cfg["intraday_exec_path"]),
    }
    return paths, None


def _build_fee_schedule_from_env_cfg(env_cfg: dict[str, Any]) -> Any:
    from src.envs import FeeSchedule

    return FeeSchedule(
        commission_bps=float(env_cfg.get("commission_bps", 0.0)),
        slippage_bps=float(env_cfg.get("slippage_bps", 5.0)),
        sec_fee_rate=float(env_cfg.get("sec_fee_rate", 0.0)),
        sec_fee_min=float(env_cfg.get("sec_fee_min", 0.0)),
        taf_per_share=float(env_cfg.get("taf_per_share", 0.0)),
        taf_min=float(env_cfg.get("taf_min", 0.0)),
        taf_max=float(env_cfg.get("taf_max", 0.0)),
    )


def _build_env_kwargs(
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    *,
    logit_scale: float,
    cash_scale: float,
    topk: int | None,
) -> dict[str, Any]:
    return {
        "execution_mode": env_cfg.get("execution_mode", "EOD"),
        "lookback": int(env_cfg.get("lookback", 8)),
        "initial_cash": float(env_cfg.get("initial_cash", 4_000.0)),
        "ohlcv_dir": tiny_paths["ohlcv_dir"],
        "intraday_snapshot_path": tiny_paths["snapshot_path"],
        "intraday_exec_path": tiny_paths["exec_path"],
        "macro_path": tiny_paths["macro_path"],
        "constituents_path": tiny_paths["constituents_path"],
        "universe_path": tiny_paths["universe_path"],
        "universe_col": env_cfg.get("universe_col", "symbol"),
        "fee_schedule": fee_schedule,
        "logit_scale": float(logit_scale),
        "cash_scale": float(cash_scale),
        "topk": topk,
        "min_weight": float(env_cfg.get("min_weight", 0.0)),
        "band_weight": float(env_cfg.get("band_weight", 0.0)),
        "band_notional": float(env_cfg.get("band_notional", 0.0)),
        "min_trade_notional": float(env_cfg.get("min_trade_notional", 0.0)),
    }


def _build_run_manifest(
    *,
    run_id: str,
    seed: int,
    data_version: str,
    model_signature: str,
    fee_schedule_id: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    try:
        git_hash = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=PROJECT_ROOT,
                text=True,
            )
            .strip()
        )
    except Exception:
        git_hash = "unknown"

    config_blob = json.dumps(config, sort_keys=True, ensure_ascii=True).encode("utf-8")
    config_hash = hashlib.sha256(config_blob).hexdigest()[:16]
    return {
        "run_id": run_id,
        "seed": int(seed),
        "git_hash": git_hash,
        "data_version": data_version,
        "config_hash": config_hash,
        "model_signature": model_signature,
        "fee_schedule_id": fee_schedule_id,
    }


def _compute_val_sharpe(log_returns: np.ndarray) -> float:
    if log_returns.size < 2:
        return 0.0
    sigma = float(log_returns.std(ddof=1))
    if sigma <= 1e-12:
        return 0.0
    return float(np.sqrt(252.0) * float(log_returns.mean()) / sigma)


def _resolve_execution_topk(
    execution_mapping: str,
    env_cfg: dict[str, Any],
) -> int | None:
    if execution_mapping == "EntmaxOnly":
        return None
    if execution_mapping == "EntmaxHard":
        topk = env_cfg.get("topk")
        if topk is None:
            return 15
        return int(topk)
    raise ValueError(f"Unsupported execution_mapping: {execution_mapping}")


def run_tcn_sac_sanity(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    import torch
    from gymnasium import spaces
    from stable_baselines3 import SAC
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from src.envs import FeeSchedule, StockEnv
    from src.models.encoders import TCNTemporalEncoder

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)
    torch.manual_seed(seed)

    env_cfg = dict(config.get("env", {}))
    lookback = int(env_cfg.get("lookback", 8))
    tiny_days = int(env_cfg.get("tiny_days", max(lookback + 4, 12)))

    dataset_holder: tempfile.TemporaryDirectory[str] | None = None
    if bool(env_cfg.get("use_tiny_data", True)):
        dataset_holder = tempfile.TemporaryDirectory(prefix="tcn_sac_sanity_")
        tiny_paths = _create_tiny_dataset(Path(dataset_holder.name), num_days=tiny_days)
    else:
        tiny_paths = {
            "constituents_path": Path(env_cfg["constituents_path"]),
            "universe_path": Path(env_cfg["universe_path"]),
            "ohlcv_dir": Path(env_cfg["ohlcv_dir"]),
            "macro_path": Path(env_cfg["macro_path"]),
            "snapshot_path": Path(env_cfg["intraday_snapshot_path"]),
            "exec_path": Path(env_cfg["intraday_exec_path"]),
        }

    fee_schedule = FeeSchedule(
        commission_bps=float(env_cfg.get("commission_bps", 0.0)),
        slippage_bps=float(env_cfg.get("slippage_bps", 5.0)),
        sec_fee_rate=float(env_cfg.get("sec_fee_rate", 0.0)),
        sec_fee_min=float(env_cfg.get("sec_fee_min", 0.0)),
        taf_per_share=float(env_cfg.get("taf_per_share", 0.0)),
        taf_min=float(env_cfg.get("taf_min", 0.0)),
        taf_max=float(env_cfg.get("taf_max", 0.0)),
    )

    env_kwargs = {
        "execution_mode": env_cfg.get("execution_mode", "EOD"),
        "lookback": lookback,
        "initial_cash": float(env_cfg.get("initial_cash", 4_000.0)),
        "ohlcv_dir": tiny_paths["ohlcv_dir"],
        "intraday_snapshot_path": tiny_paths["snapshot_path"],
        "intraday_exec_path": tiny_paths["exec_path"],
        "macro_path": tiny_paths["macro_path"],
        "constituents_path": tiny_paths["constituents_path"],
        "universe_path": tiny_paths["universe_path"],
        "universe_col": env_cfg.get("universe_col", "symbol"),
        "fee_schedule": fee_schedule,
        "logit_scale": float(env_cfg.get("logit_scale", 5.0)),
        "cash_scale": float(env_cfg.get("cash_scale", 1.0)),
        "topk": env_cfg.get("topk", 2),
        "min_weight": float(env_cfg.get("min_weight", 0.0)),
        "band_weight": float(env_cfg.get("band_weight", 0.0)),
        "band_notional": float(env_cfg.get("band_notional", 0.0)),
        "min_trade_notional": float(env_cfg.get("min_trade_notional", 0.0)),
    }

    def make_env() -> StockEnv:
        return StockEnv(**env_kwargs)

    sanity_env = make_env()
    try:
        sanity_env.reset(seed=seed)
        action = sanity_env.action_space.sample()
        _, reward, terminated, truncated, info = sanity_env.step(action)
    finally:
        sanity_env.close()

    print(
        "SANITY_ENV_STEP "
        f"reward={reward:.6f} "
        f"nav={float(info['nav']):.2f} "
        f"terminated={terminated} "
        f"truncated={truncated}",
    )

    tcn_cfg = dict(config.get("model", {}).get("tcn", {}))
    rl_cfg = dict(config.get("rl", {}))

    class TCNMaskAwareExtractor(BaseFeaturesExtractor):
        def __init__(
            self,
            observation_space: spaces.Dict,
            *,
            tcn_channels: tuple[int, ...],
            kernel_size: int,
            dropout: float,
        ) -> None:
            x_shape = observation_space.spaces["x_adj"].shape
            n_assets, _, n_features = x_shape
            macro_dim = observation_space.spaces["macro"].shape[0]
            w_prev_dim = observation_space.spaces["w_prev"].shape[0]
            features_dim = int(tcn_channels[-1] + macro_dim + w_prev_dim + w_prev_dim)

            super().__init__(observation_space, features_dim=features_dim)
            self.encoder = TCNTemporalEncoder(
                input_features=int(n_features),
                channels=tcn_channels,
                kernel_size=kernel_size,
                dropout=dropout,
            )

        def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
            x_adj = observations["x_adj"]
            tradeable_mask = observations["tradeable_mask"] > 0.5

            h_stock = self.encoder(x_adj)
            mask_expanded = tradeable_mask.unsqueeze(-1).to(dtype=h_stock.dtype)
            h_stock = h_stock * mask_expanded
            denom = mask_expanded.sum(dim=1).clamp(min=1.0)
            pooled = h_stock.sum(dim=1) / denom

            macro = observations["macro"]
            w_prev = observations["w_prev"]
            delta_exec = observations["delta_exec"]
            return torch.cat([pooled, macro, w_prev, delta_exec], dim=-1)

    policy_kwargs = {
        "features_extractor_class": TCNMaskAwareExtractor,
        "features_extractor_kwargs": {
            "tcn_channels": tuple(int(v) for v in tcn_cfg.get("channels", [32, 32, 32, 32])),
            "kernel_size": int(tcn_cfg.get("kernel_size", 2)),
            "dropout": float(tcn_cfg.get("dropout", 0.2)),
        },
        "net_arch": [int(v) for v in rl_cfg.get("net_arch", [128, 128])],
    }

    total_timesteps = int(
        rl_cfg.get("dry_run_timesteps", 32) if dry_run else rl_cfg.get("total_timesteps", 10_000),
    )
    vec_env = DummyVecEnv([make_env])

    model = SAC(
        policy="MultiInputPolicy",
        env=vec_env,
        learning_rate=float(rl_cfg.get("learning_rate", 3e-4)),
        buffer_size=int(rl_cfg.get("buffer_size", 512)),
        learning_starts=int(rl_cfg.get("learning_starts", 4)),
        batch_size=int(rl_cfg.get("batch_size", 8)),
        tau=float(rl_cfg.get("tau", 0.005)),
        gamma=float(rl_cfg.get("gamma", 0.99)),
        train_freq=(int(rl_cfg.get("train_freq", 1)), "step"),
        gradient_steps=int(rl_cfg.get("gradient_steps", 1)),
        policy_kwargs=policy_kwargs,
        seed=seed,
        device="cpu",
        verbose=0,
    )

    try:
        model.learn(total_timesteps=total_timesteps, progress_bar=False)
    finally:
        vec_env.close()
        if dataset_holder is not None:
            dataset_holder.cleanup()

    actor_loss = _to_float(model.logger.name_to_value.get("train/actor_loss"))
    critic_loss = _to_float(model.logger.name_to_value.get("train/critic_loss"))
    ent_coef_loss = _to_float(model.logger.name_to_value.get("train/ent_coef_loss"))

    if not np.isfinite(actor_loss) or not np.isfinite(critic_loss):
        raise RuntimeError(
            "SAC losses were not produced; increase dry_run_timesteps/learning settings.",
        )

    print(
        "SANITY_LOSS "
        f"actor_loss={actor_loss:.6f} "
        f"critic_loss={critic_loss:.6f} "
        f"ent_coef_loss={ent_coef_loss:.6f}",
    )


def run_tcn_bc_pretrain(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    import torch
    import torch.nn.functional as F
    from entmax import entmax15
    from torch import nn

    from src.envs import FeeSchedule, StockEnv
    from src.models.encoders import TCNTemporalEncoder

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)
    torch.manual_seed(seed)

    env_cfg = dict(config.get("env", {}))
    lookback = int(env_cfg.get("lookback", 8))
    tiny_days = int(env_cfg.get("tiny_days", max(lookback + 4, 12)))

    dataset_holder: tempfile.TemporaryDirectory[str] | None = None
    if bool(env_cfg.get("use_tiny_data", True)):
        dataset_holder = tempfile.TemporaryDirectory(prefix="tcn_bc_pretrain_")
        tiny_paths = _create_tiny_dataset(Path(dataset_holder.name), num_days=tiny_days)
    else:
        tiny_paths = {
            "constituents_path": Path(env_cfg["constituents_path"]),
            "universe_path": Path(env_cfg["universe_path"]),
            "ohlcv_dir": Path(env_cfg["ohlcv_dir"]),
            "macro_path": Path(env_cfg["macro_path"]),
            "snapshot_path": Path(env_cfg["intraday_snapshot_path"]),
            "exec_path": Path(env_cfg["intraday_exec_path"]),
        }

    fee_schedule = FeeSchedule(
        commission_bps=float(env_cfg.get("commission_bps", 0.0)),
        slippage_bps=float(env_cfg.get("slippage_bps", 5.0)),
        sec_fee_rate=float(env_cfg.get("sec_fee_rate", 0.0)),
        sec_fee_min=float(env_cfg.get("sec_fee_min", 0.0)),
        taf_per_share=float(env_cfg.get("taf_per_share", 0.0)),
        taf_min=float(env_cfg.get("taf_min", 0.0)),
        taf_max=float(env_cfg.get("taf_max", 0.0)),
    )

    env = StockEnv(
        execution_mode=env_cfg.get("execution_mode", "EOD"),
        lookback=lookback,
        initial_cash=float(env_cfg.get("initial_cash", 4_000.0)),
        ohlcv_dir=tiny_paths["ohlcv_dir"],
        intraday_snapshot_path=tiny_paths["snapshot_path"],
        intraday_exec_path=tiny_paths["exec_path"],
        macro_path=tiny_paths["macro_path"],
        constituents_path=tiny_paths["constituents_path"],
        universe_path=tiny_paths["universe_path"],
        universe_col=env_cfg.get("universe_col", "symbol"),
        fee_schedule=fee_schedule,
        logit_scale=float(env_cfg.get("logit_scale", 5.0)),
        cash_scale=float(env_cfg.get("cash_scale", 1.0)),
        topk=env_cfg.get("topk"),
        min_weight=float(env_cfg.get("min_weight", 0.0)),
        band_weight=float(env_cfg.get("band_weight", 0.0)),
        band_notional=float(env_cfg.get("band_notional", 0.0)),
        min_trade_notional=float(env_cfg.get("min_trade_notional", 0.0)),
    )

    obs_buffer: dict[str, list[np.ndarray]] = {}
    target_buffer: list[np.ndarray] = []
    try:
        obs, _ = env.reset(seed=seed)
        obs_buffer = {key: [] for key in obs}

        while True:
            for key, value in obs.items():
                obs_buffer[key].append(np.asarray(value, dtype=np.float32))

            target = build_equal_weight_target(obs["tradeable_mask"])
            target_buffer.append(target)

            expert_action = np.clip(2.0 * target - 1.0, -1.0, 1.0).astype(np.float32)
            obs, _, terminated, truncated, _ = env.step(expert_action)
            if terminated or truncated:
                break
    finally:
        env.close()
        if dataset_holder is not None:
            dataset_holder.cleanup()

    if not target_buffer:
        raise RuntimeError("BC pretraining dataset is empty.")

    obs_tensor = {
        key: torch.as_tensor(np.stack(values, axis=0), dtype=torch.float32)
        for key, values in obs_buffer.items()
    }
    target_tensor = torch.as_tensor(np.stack(target_buffer, axis=0), dtype=torch.float32)

    model_cfg = dict(config.get("model", {}).get("tcn", {}))
    bc_cfg = dict(config.get("bc", {}))
    stock_logit_scale = float(bc_cfg.get("stock_logit_scale", env_cfg.get("logit_scale", 5.0)))
    num_samples = int(target_tensor.shape[0])

    class TCNBCPolicy(nn.Module):
        def __init__(
            self,
            *,
            input_features: int,
            macro_dim: int,
            tcn_channels: tuple[int, ...],
            kernel_size: int,
            dropout: float,
            hidden_dim: int,
        ) -> None:
            super().__init__()
            self.encoder = TCNTemporalEncoder(
                input_features=input_features,
                channels=tcn_channels,
                kernel_size=kernel_size,
                dropout=dropout,
            )
            stock_in_dim = self.encoder.output_dim + macro_dim + 2
            cash_in_dim = self.encoder.output_dim + macro_dim + 2
            self.stock_head = nn.Sequential(
                nn.Linear(stock_in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            self.cash_head = nn.Sequential(
                nn.Linear(cash_in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
            x_adj = observations["x_adj"]
            tradeable_mask = observations["tradeable_mask"] > 0.5
            macro = observations["macro"]
            w_prev = observations["w_prev"]
            delta_exec = observations["delta_exec"]

            h_stock = self.encoder(x_adj)

            macro_expanded = macro.unsqueeze(1).expand(-1, h_stock.shape[1], -1)
            stock_state = torch.cat(
                [
                    h_stock,
                    macro_expanded,
                    w_prev[:, :-1].unsqueeze(-1),
                    delta_exec[:, :-1].unsqueeze(-1),
                ],
                dim=-1,
            )
            stock_logits = self.stock_head(stock_state).squeeze(-1)

            mask_expanded = tradeable_mask.unsqueeze(-1).to(dtype=h_stock.dtype)
            pooled = (h_stock * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1.0)
            cash_state = torch.cat([pooled, macro, w_prev[:, -1:], delta_exec[:, -1:]], dim=-1)
            cash_logits = self.cash_head(cash_state)
            return torch.cat([stock_logits, cash_logits], dim=-1)

    def logits_to_weights(logits: torch.Tensor, tradeable_mask: torch.Tensor) -> torch.Tensor:
        stock_logits = logits[:, :-1] * stock_logit_scale
        stock_logits = stock_logits.masked_fill(~tradeable_mask, -1e9)
        mapped_logits = torch.cat([stock_logits, logits[:, -1:]], dim=-1)
        return entmax15(mapped_logits, dim=-1)

    model = TCNBCPolicy(
        input_features=int(obs_tensor["x_adj"].shape[-1]),
        macro_dim=int(obs_tensor["macro"].shape[-1]),
        tcn_channels=tuple(int(v) for v in model_cfg.get("channels", [32, 32, 32, 32])),
        kernel_size=int(model_cfg.get("kernel_size", 2)),
        dropout=float(model_cfg.get("dropout", 0.2)),
        hidden_dim=int(model_cfg.get("bc_hidden_dim", 64)),
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(bc_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(bc_cfg.get("weight_decay", 0.0)),
    )

    batch_size = max(1, int(bc_cfg.get("batch_size", 16)))
    epochs = int(bc_cfg.get("dry_run_epochs", 8) if dry_run else bc_cfg.get("epochs", 200))

    def evaluate_full_loss() -> float:
        model.eval()
        with torch.no_grad():
            logits = model(obs_tensor)
            pred_weights = logits_to_weights(logits, obs_tensor["tradeable_mask"] > 0.5)
            return float(F.mse_loss(pred_weights, target_tensor).item())

    init_loss = evaluate_full_loss()
    for _ in range(epochs):
        permutation = torch.randperm(num_samples)
        model.train()
        for start in range(0, num_samples, batch_size):
            idx = permutation[start : start + batch_size]
            batch_obs = {key: value[idx] for key, value in obs_tensor.items()}
            batch_target = target_tensor[idx]
            batch_mask = batch_obs["tradeable_mask"] > 0.5

            logits = model(batch_obs)
            pred_weights = logits_to_weights(logits, batch_mask)
            loss = F.mse_loss(pred_weights, batch_target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    final_loss = evaluate_full_loss()
    if not np.isfinite(final_loss):
        raise RuntimeError("BC pretraining produced non-finite loss.")

    print(
        "BC_PRETRAIN "
        f"samples={num_samples} "
        f"epochs={epochs} "
        f"init_mse={init_loss:.6f} "
        f"final_mse={final_loss:.6f}",
    )

    checkpoint_path_cfg = bc_cfg.get("checkpoint_path")
    if checkpoint_path_cfg and not dry_run:
        checkpoint_path = Path(checkpoint_path_cfg)
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_ROOT / checkpoint_path
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "seed": seed,
                "config": config,
                "final_mse": final_loss,
            },
            checkpoint_path,
        )
        print(f"BC_CHECKPOINT path={checkpoint_path}")


def _build_temporal_encoder(
    temporal_name: str,
    *,
    input_features: int,
    model_cfg: dict[str, Any],
) -> Any:
    from src.models.encoders import (
        MambaTemporalEncoder,
        PatchTSTTemporalEncoder,
        TCNTemporalEncoder,
    )

    if temporal_name == "TCN":
        tcn_cfg = dict(model_cfg.get("tcn", {}))
        return TCNTemporalEncoder(
            input_features=input_features,
            channels=tuple(int(v) for v in tcn_cfg.get("channels", [32, 32, 32, 32])),
            kernel_size=int(tcn_cfg.get("kernel_size", 2)),
            dropout=float(tcn_cfg.get("dropout", 0.2)),
        )
    if temporal_name == "Mamba":
        mamba_cfg = dict(model_cfg.get("mamba", {}))
        return MambaTemporalEncoder(
            input_features=input_features,
            d_model=int(mamba_cfg.get("d_model", 64)),
            d_conv=int(mamba_cfg.get("d_conv", 4)),
            n_layers=int(mamba_cfg.get("n_layers", 2)),
            dropout=float(mamba_cfg.get("dropout", 0.1)),
        )
    if temporal_name == "PatchTST":
        patch_cfg = dict(model_cfg.get("patchtst", {}))
        return PatchTSTTemporalEncoder(
            input_features=input_features,
            d_model=int(patch_cfg.get("d_model", 64)),
            patch_len=int(patch_cfg.get("patch_len", 4)),
            stride=int(patch_cfg.get("stride", 4)),
            n_heads=int(patch_cfg.get("n_heads", 4)),
            num_layers=int(patch_cfg.get("num_layers", 2)),
            dropout=float(patch_cfg.get("dropout", 0.1)),
            max_patches=int(patch_cfg.get("max_patches", 64)),
        )
    raise ValueError(f"Unsupported temporal encoder: {temporal_name}")


def _build_cross_asset_mixer(
    mixer_name: str,
    *,
    d_model: int,
    model_cfg: dict[str, Any],
) -> Any:
    from src.models.mixers import (
        CrossAssetAttentionMixer,
        DeepSetsMixer,
        IdentityCrossAssetMixer,
    )

    if mixer_name == "None":
        return IdentityCrossAssetMixer()
    if mixer_name == "Attn":
        mixer_cfg = dict(model_cfg.get("mixer_attn", {}))
        return CrossAssetAttentionMixer(
            d_model=d_model,
            n_heads=int(mixer_cfg.get("n_heads", 4)),
            dropout=float(mixer_cfg.get("dropout", 0.0)),
        )
    if mixer_name == "DeepSets":
        mixer_cfg = dict(model_cfg.get("mixer_deepsets", {}))
        return DeepSetsMixer(
            d_model=d_model,
            hidden_dim=int(mixer_cfg.get("hidden_dim", d_model)),
            dropout=float(mixer_cfg.get("dropout", 0.0)),
        )
    raise ValueError(f"Unsupported cross-asset mixer: {mixer_name}")


def _evaluate_matrix_policy(
    model: Any,
    *,
    env_kwargs: dict[str, Any],
    seed: int,
) -> tuple[float, float]:
    from src.envs import StockEnv

    eval_env = StockEnv(**env_kwargs)
    try:
        obs, _ = eval_env.reset(seed=seed)
        returns: list[float] = []
        nav_start = float(eval_env.initial_cash)
        nav_end = nav_start

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            returns.append(float(reward))
            nav_end = float(info["nav"])
            if terminated or truncated:
                break
    finally:
        eval_env.close()

    val_sharpe = _compute_val_sharpe(np.asarray(returns, dtype=np.float64))
    total_return = float(nav_end / max(nav_start, 1e-12) - 1.0)
    return val_sharpe, total_return


def _run_single_matrix_trial(
    *,
    variant: MatrixVariant,
    seed: int,
    logit_scale: float,
    cash_scale: float,
    env_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    rl_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    run_dir: Path,
    dry_run: bool,
) -> MatrixTrialResult:
    _append_local_deps()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    import torch
    from gymnasium import spaces
    from stable_baselines3 import SAC
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from src.envs import StockEnv

    _set_seed(seed)
    torch.manual_seed(seed)

    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)
    topk = _resolve_execution_topk(variant.execution_mapping, env_cfg)
    env_kwargs = _build_env_kwargs(
        env_cfg=env_cfg,
        tiny_paths=tiny_paths,
        fee_schedule=fee_schedule,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        topk=topk,
    )

    probe_env = StockEnv(**env_kwargs)
    try:
        obs_space = probe_env.observation_space
        input_features = int(obs_space.spaces["x_adj"].shape[-1])
    finally:
        probe_env.close()

    class MatrixFeatureExtractor(BaseFeaturesExtractor):
        def __init__(
            self,
            observation_space: spaces.Dict,
            *,
            temporal_name: str,
            mixer_name: str,
            model_cfg_local: dict[str, Any],
        ) -> None:
            macro_dim = int(observation_space.spaces["macro"].shape[0])
            w_prev_dim = int(observation_space.spaces["w_prev"].shape[0])
            temporal = _build_temporal_encoder(
                temporal_name=temporal_name,
                input_features=input_features,
                model_cfg=model_cfg_local,
            )
            d_model = int(temporal.output_dim)
            features_dim = int((2 * d_model) + macro_dim + w_prev_dim + w_prev_dim)
            super().__init__(observation_space, features_dim=features_dim)
            self.temporal = temporal
            self.mixer = _build_cross_asset_mixer(
                mixer_name=mixer_name,
                d_model=d_model,
                model_cfg=model_cfg_local,
            )

        def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
            x_adj = observations["x_adj"]
            tradeable_mask = observations["tradeable_mask"] > 0.5
            macro = observations["macro"]
            w_prev = observations["w_prev"]
            delta_exec = observations["delta_exec"]

            h_stock = self.temporal(x_adj)
            h_mixed = self.mixer(h_stock, tradeable_mask)
            h_final = torch.cat([h_stock, h_mixed], dim=-1)
            mask_expanded = tradeable_mask.unsqueeze(-1).to(dtype=h_final.dtype)
            pooled = (h_final * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1.0)
            return torch.cat([pooled, macro, w_prev, delta_exec], dim=-1)

    policy_kwargs = {
        "features_extractor_class": MatrixFeatureExtractor,
        "features_extractor_kwargs": {
            "temporal_name": variant.temporal,
            "mixer_name": variant.mixer,
            "model_cfg_local": model_cfg,
        },
        "net_arch": [int(v) for v in rl_cfg.get("net_arch", [128, 128])],
    }

    total_timesteps = int(
        rl_cfg.get("dry_run_timesteps", 48) if dry_run else rl_cfg.get("total_timesteps", 20_000),
    )

    def make_env() -> StockEnv:
        return StockEnv(**env_kwargs)

    vec_env = DummyVecEnv([make_env])
    model = SAC(
        policy="MultiInputPolicy",
        env=vec_env,
        learning_rate=float(rl_cfg.get("learning_rate", 3e-4)),
        buffer_size=int(rl_cfg.get("buffer_size", 512)),
        learning_starts=int(rl_cfg.get("learning_starts", 4)),
        batch_size=int(rl_cfg.get("batch_size", 8)),
        tau=float(rl_cfg.get("tau", 0.005)),
        gamma=float(rl_cfg.get("gamma", 0.99)),
        train_freq=(int(rl_cfg.get("train_freq", 1)), "step"),
        gradient_steps=int(rl_cfg.get("gradient_steps", 1)),
        policy_kwargs=policy_kwargs,
        seed=seed,
        device="cpu",
        verbose=0,
    )

    try:
        model.learn(total_timesteps=total_timesteps, progress_bar=False)
    finally:
        vec_env.close()

    val_sharpe, total_return = _evaluate_matrix_policy(
        model,
        env_kwargs=env_kwargs,
        seed=seed + 17,
    )

    checkpoint_path = run_dir / "checkpoints" / f"{variant.signature}_seed{seed}_ls{logit_scale:g}_cs{cash_scale:g}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy_state_dict": model.policy.state_dict(),
            "seed": seed,
            "variant": variant.signature,
            "logit_scale": logit_scale,
            "cash_scale": cash_scale,
            "val_sharpe": val_sharpe,
            "total_return": total_return,
        },
        checkpoint_path,
    )
    return MatrixTrialResult(
        variant=variant,
        seed=seed,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        val_sharpe=val_sharpe,
        total_return=total_return,
        checkpoint_path=checkpoint_path,
    )


def run_matrix_18_sac(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)

    env_cfg = dict(config.get("env", {}))
    model_cfg = dict(config.get("model", {}))
    rl_cfg = dict(config.get("rl", {}))
    matrix_cfg = dict(config.get("matrix", {}))
    run_cfg = dict(config.get("run", {}))

    variants = build_matrix_variants()
    seed_grid = [seed] if dry_run else [int(v) for v in matrix_cfg.get("seeds", [seed])]
    logit_scales = [float(v) for v in matrix_cfg.get("logit_scales", [1.0, 5.0, 15.0])]
    cash_scales = [float(v) for v in matrix_cfg.get("cash_scales", [1.0])]
    trial_grid = build_matrix_trial_grid(
        variants,
        seeds=seed_grid,
        logit_scales=logit_scales,
        cash_scales=cash_scales,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/matrix")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    data_version = str(run_cfg.get("data_version", "tiny_synth_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="matrix_3x3x2_sac",
        fee_schedule_id=fee_schedule_id,
        config=config,
    )

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="matrix_18_sac_",
    )

    results: list[MatrixTrialResult] = []
    try:
        for index, (variant, trial_seed, logit_scale, cash_scale) in enumerate(trial_grid, start=1):
            result = _run_single_matrix_trial(
                variant=variant,
                seed=trial_seed,
                logit_scale=logit_scale,
                cash_scale=cash_scale,
                env_cfg=env_cfg,
                model_cfg=model_cfg,
                rl_cfg=rl_cfg,
                tiny_paths=tiny_paths,
                run_dir=run_dir,
                dry_run=dry_run,
            )
            results.append(result)
            print(
                "MATRIX_TRIAL "
                f"idx={index}/{len(trial_grid)} "
                f"variant={result.variant.signature} "
                f"seed={result.seed} "
                f"logit_scale={result.logit_scale:.2f} "
                f"cash_scale={result.cash_scale:.2f} "
                f"val_sharpe={result.val_sharpe:.6f} "
                f"total_return={result.total_return:.6f}",
            )
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    if not results:
        raise RuntimeError("Matrix run did not produce any trial results.")

    by_variant: dict[str, MatrixTrialResult] = {}
    for result in results:
        signature = result.variant.signature
        current = by_variant.get(signature)
        if current is None or result.val_sharpe > current.val_sharpe:
            by_variant[signature] = result

    best_overall = max(results, key=lambda x: x.val_sharpe)
    leaderboard = [
        {
            "variant": item.variant.signature,
            "seed": item.seed,
            "logit_scale": item.logit_scale,
            "cash_scale": item.cash_scale,
            "val_sharpe": item.val_sharpe,
            "total_return": item.total_return,
            "checkpoint_path": str(item.checkpoint_path),
        }
        for item in sorted(by_variant.values(), key=lambda x: x.val_sharpe, reverse=True)
    ]

    report_payload = {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "n_variants": len(variants),
        "n_trials": len(results),
        "trial_grid": {
            "seeds": seed_grid,
            "logit_scales": logit_scales,
            "cash_scales": cash_scales,
        },
        "checkpoint_metric": "val_sharpe",
        "best_overall": {
            "variant": best_overall.variant.signature,
            "seed": best_overall.seed,
            "logit_scale": best_overall.logit_scale,
            "cash_scale": best_overall.cash_scale,
            "val_sharpe": best_overall.val_sharpe,
            "total_return": best_overall.total_return,
            "checkpoint_path": str(best_overall.checkpoint_path),
        },
        "leaderboard": leaderboard,
    }

    report_path = run_dir / "matrix_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    for signature in sorted(by_variant):
        item = by_variant[signature]
        print(
            "MATRIX_BEST "
            f"variant={signature} "
            f"seed={item.seed} "
            f"logit_scale={item.logit_scale:.2f} "
            f"cash_scale={item.cash_scale:.2f} "
            f"val_sharpe={item.val_sharpe:.6f}",
        )
    print(
        "MATRIX_DONE "
        f"trials={len(results)} "
        f"best_variant={best_overall.variant.signature} "
        f"val_sharpe={best_overall.val_sharpe:.6f} "
        f"report={report_path}",
    )


def _resolve_matrix_report_path(promotion_cfg: dict[str, Any]) -> Path:
    report_path_cfg = promotion_cfg.get("matrix_report_path")
    if report_path_cfg:
        report_path = Path(report_path_cfg)
        if not report_path.is_absolute():
            report_path = PROJECT_ROOT / report_path
        if report_path.is_dir():
            report_path = report_path / "matrix_report.json"
        if report_path.exists():
            return report_path
        raise FileNotFoundError(f"Matrix report does not exist: {report_path}")

    matrix_root = Path(promotion_cfg.get("matrix_root", "runs/matrix"))
    if not matrix_root.is_absolute():
        matrix_root = PROJECT_ROOT / matrix_root
    candidates = sorted(matrix_root.glob("*/matrix_report.json"))
    if not candidates:
        raise FileNotFoundError(f"No matrix_report.json found under: {matrix_root}")
    return candidates[-1]


def _parse_variant_signature(signature: str) -> tuple[str, str, str]:
    parts = signature.split("-")
    if len(parts) != 3:
        raise ValueError(f"Invalid variant signature: {signature}")
    temporal, mixer, execution_mapping = parts
    return temporal, mixer, execution_mapping


def _select_group_key(
    *,
    temporal: str,
    mixer: str,
    execution_mapping: str,
    signature: str,
    group_by: str,
) -> str:
    if group_by == "temporal":
        return temporal
    if group_by == "mixer":
        return mixer
    if group_by == "execution_mapping":
        return execution_mapping
    if group_by == "variant":
        return signature
    raise ValueError(f"Unsupported group_by setting: {group_by}")


def run_extract_baseline_models(config: dict[str, Any], *, dry_run: bool) -> None:
    promotion_cfg = dict(config.get("promotion", {}))
    group_by = str(promotion_cfg.get("group_by", "temporal"))
    top_k_per_group = int(promotion_cfg.get("top_k_per_group", 1))
    min_val_sharpe = float(promotion_cfg.get("min_val_sharpe", 0.0))
    min_total_return = float(promotion_cfg.get("min_total_return", -np.inf))

    if top_k_per_group <= 0:
        raise ValueError("top_k_per_group must be >= 1")

    report_path = _resolve_matrix_report_path(promotion_cfg)
    with report_path.open("r", encoding="utf-8") as fp:
        matrix_report = json.load(fp)

    leaderboard_raw = list(matrix_report.get("leaderboard", []))
    if not leaderboard_raw:
        raise RuntimeError(f"Matrix report has empty leaderboard: {report_path}")

    leaderboard = sorted(
        leaderboard_raw,
        key=lambda x: float(x.get("val_sharpe", float("-inf"))),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    selected_counts: dict[str, int] = {}
    for item in leaderboard:
        signature = str(item["variant"])
        temporal, mixer, execution_mapping = _parse_variant_signature(signature)
        group_key = _select_group_key(
            temporal=temporal,
            mixer=mixer,
            execution_mapping=execution_mapping,
            signature=signature,
            group_by=group_by,
        )
        if selected_counts.get(group_key, 0) >= top_k_per_group:
            continue

        val_sharpe = float(item.get("val_sharpe", float("-inf")))
        total_return = float(item.get("total_return", float("-inf")))
        if val_sharpe < min_val_sharpe or total_return < min_total_return:
            continue

        checkpoint_path = Path(str(item["checkpoint_path"]))
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_ROOT / checkpoint_path
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint missing for {signature}: {checkpoint_path}")

        rank = selected_counts.get(group_key, 0) + 1
        selected_counts[group_key] = rank
        selected.append(
            {
                "group_key": group_key,
                "group_rank": rank,
                "variant": signature,
                "temporal": temporal,
                "mixer": mixer,
                "execution_mapping": execution_mapping,
                "seed": int(item["seed"]),
                "logit_scale": float(item["logit_scale"]),
                "cash_scale": float(item["cash_scale"]),
                "val_sharpe": val_sharpe,
                "total_return": total_return,
                "checkpoint_path": checkpoint_path,
            },
        )

    if not selected:
        raise RuntimeError(
            "No eligible baseline models found after filtering "
            f"(min_val_sharpe={min_val_sharpe}, min_total_return={min_total_return}).",
        )

    output_dir = Path(promotion_cfg.get("output_dir", "baseline_models"))
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    promoted_records: list[dict[str, Any]] = []
    for item in selected:
        suffix = ""
        if top_k_per_group > 1:
            suffix = f"_r{item['group_rank']}"
        destination_name = (
            f"{item['temporal']}_{item['mixer']}_{item['execution_mapping']}_SAC_base{suffix}.pth"
        )
        destination_path = output_dir / destination_name

        if not dry_run:
            shutil.copy2(item["checkpoint_path"], destination_path)

        promoted_records.append(
            {
                "group_key": item["group_key"],
                "group_rank": item["group_rank"],
                "variant": item["variant"],
                "seed": item["seed"],
                "logit_scale": item["logit_scale"],
                "cash_scale": item["cash_scale"],
                "val_sharpe": item["val_sharpe"],
                "total_return": item["total_return"],
                "source_checkpoint_path": str(item["checkpoint_path"]),
                "baseline_checkpoint_path": str(destination_path),
            },
        )
        print(
            "BASELINE_PROMOTE "
            f"group={item['group_key']} "
            f"rank={item['group_rank']} "
            f"variant={item['variant']} "
            f"val_sharpe={item['val_sharpe']:.6f} "
            f"dst={destination_path}",
        )

    report = {
        "source_matrix_report": str(report_path),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(dry_run),
        "selection_rule": {
            "group_by": group_by,
            "top_k_per_group": top_k_per_group,
            "min_val_sharpe": min_val_sharpe,
            "min_total_return": min_total_return,
        },
        "selected_models": promoted_records,
    }
    report_path = output_dir / "baseline_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=True, indent=2)

    print(
        "BASELINE_DONE "
        f"selected={len(promoted_records)} "
        f"group_by={group_by} "
        f"output={output_dir} "
        f"report={report_path}",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Training entrypoint")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML config (example: conf/train/tcn_sac_sanity.yaml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the short smoke setting for sanity check.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    config = _load_config(args.config)
    runner = str(config.get("runner", "tcn_sac_sanity")).strip().lower()
    if runner == "tcn_sac_sanity":
        run_tcn_sac_sanity(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "tcn_bc_pretrain":
        run_tcn_bc_pretrain(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "matrix_18_sac":
        run_matrix_18_sac(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "extract_baseline_models":
        run_extract_baseline_models(config=config, dry_run=bool(args.dry_run))
        return
    raise ValueError(f"Unknown runner: {runner}")


if __name__ == "__main__":
    main()
