from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.backtest.quantconnect import (
    LedgerStep,
    compute_tracking_metrics,
    replay_lean_ledger,
    rollout_local_env,
)
from src.envs import FeeSchedule
from src.train import _create_tiny_dataset


def test_replay_lean_ledger_matches_handcrafted_step() -> None:
    local_steps = [
        LedgerStep(
            step=0,
            date="2024-01-02",
            nav_before_trade=1000.0,
            nav_after_trade=1000.0,
            turnover_dollar=600.0,
            fees_dollar=0.0,
            w_target=np.array([0.6, 0.0, 0.4], dtype=np.float64),
            w_hard=np.array([0.6, 0.0, 0.4], dtype=np.float64),
            fill_prices=np.array([10.0, 20.0], dtype=np.float64),
            tradeable_mask=np.array([True, True]),
            action=np.array([1.0, -1.0, 0.0], dtype=np.float64),
        ),
    ]
    fee_schedule = FeeSchedule(
        commission_bps=0.0,
        slippage_bps=0.0,
        sec_fee_rate=0.0,
        sec_fee_min=0.0,
        taf_per_share=0.0,
        taf_min=0.0,
        taf_max=0.0,
    )
    lean_rows = replay_lean_ledger(
        local_steps,
        initial_cash=1000.0,
        fee_schedule=fee_schedule,
        min_trade_notional=0.0,
        num_assets=2,
    )
    metrics = compute_tracking_metrics(local_steps, lean_rows)
    assert metrics["max_abs_tracking_error_pct"] == pytest.approx(0.0)
    assert lean_rows[0]["nav_after_trade"] == pytest.approx(1000.0)


def test_local_vs_lean_replay_stays_aligned(tmp_path: Path) -> None:
    pytest.importorskip("gymnasium")
    from src.envs import StockEnv

    tiny_paths = _create_tiny_dataset(tmp_path, num_days=14)
    fee_schedule = FeeSchedule(
        commission_bps=0.0,
        slippage_bps=5.0,
        sec_fee_rate=0.0,
        sec_fee_min=0.0,
        taf_per_share=0.0,
        taf_min=0.0,
        taf_max=0.0,
    )

    env = StockEnv(
        execution_mode="INTRADAY",
        lookback=4,
        initial_cash=4_000.0,
        ohlcv_dir=tiny_paths["ohlcv_dir"],
        intraday_snapshot_path=tiny_paths["snapshot_path"],
        intraday_exec_path=tiny_paths["exec_path"],
        macro_path=tiny_paths["macro_path"],
        constituents_path=tiny_paths["constituents_path"],
        universe_path=tiny_paths["universe_path"],
        universe_col="symbol",
        fee_schedule=fee_schedule,
        logit_scale=5.0,
        cash_scale=1.0,
        topk=2,
        min_weight=0.0,
        band_weight=0.0,
        band_notional=0.0,
        min_trade_notional=0.0,
    )

    try:
        local_steps = rollout_local_env(env, seed=20260303, max_steps=6)
        lean_rows = replay_lean_ledger(
            local_steps,
            initial_cash=env.initial_cash,
            fee_schedule=fee_schedule,
            min_trade_notional=env.min_trade_notional,
            num_assets=env.num_assets,
        )
    finally:
        env.close()

    metrics = compute_tracking_metrics(local_steps, lean_rows)
    assert int(metrics["n_steps"]) == 6
    assert metrics["max_abs_tracking_error_pct"] < 1e-5
