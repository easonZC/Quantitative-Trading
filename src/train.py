from __future__ import annotations

import argparse
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TCN + SAC sanity runner")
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
    run_tcn_sac_sanity(config=config, dry_run=bool(args.dry_run))


if __name__ == "__main__":
    main()
