from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.envs import FeeSchedule
from src.metrics import normalize_ledger_frame, write_ledger


@dataclass
class LedgerStep:
    step: int
    date: str
    nav_before_trade: float
    nav_after_trade: float
    turnover_dollar: float
    fees_dollar: float
    w_target: np.ndarray
    w_hard: np.ndarray
    fill_prices: np.ndarray
    tradeable_mask: np.ndarray
    action: np.ndarray


def _deterministic_policy_action(observation: dict[str, np.ndarray], step: int) -> np.ndarray:
    x_adj = np.asarray(observation["x_adj"], dtype=np.float64)
    mask = np.asarray(observation["tradeable_mask"], dtype=np.float64) > 0.5
    macro = np.asarray(observation["macro"], dtype=np.float64)
    w_prev = np.asarray(observation["w_prev"], dtype=np.float64)

    close_feature = x_adj[:, -1, 3]
    mean_feature = x_adj[:, :, 3].mean(axis=1)
    score = close_feature + 0.35 * mean_feature - 0.20 * w_prev[:-1]

    centered = score - float(np.nanmean(score)) if score.size > 0 else score
    scale = float(np.nanstd(centered))
    if scale > 1e-12:
        centered = centered / scale
    centered = np.clip(centered, -4.0, 4.0)

    stock_action = np.tanh(centered + 0.1 * np.sin(step / 3.0))
    stock_action = np.where(mask, stock_action, -1.0)

    macro_bias = 0.0 if macro.size == 0 else float(np.clip(np.nanmean(macro), -3.0, 3.0))
    cash_action = float(np.tanh(-0.15 * macro_bias + 0.10 * np.cos(step / 5.0)))
    action = np.concatenate([stock_action, np.array([cash_action], dtype=np.float64)])
    return np.clip(action, -1.0, 1.0).astype(np.float32)


def rollout_local_env(
    env: Any,
    *,
    seed: int,
    max_steps: int | None,
) -> list[LedgerStep]:
    observation, _ = env.reset(seed=int(seed))
    records: list[LedgerStep] = []

    step = 0
    while True:
        if max_steps is not None and step >= int(max_steps):
            break

        action = _deterministic_policy_action(observation, step=step)
        next_obs, _, terminated, truncated, info = env.step(action)

        record = LedgerStep(
            step=step,
            date=str(pd.Timestamp(info["date"]).date()),
            nav_before_trade=float(info["nav_before_trade"]),
            nav_after_trade=float(info["nav"]),
            turnover_dollar=float(info["turnover_dollar"]),
            fees_dollar=float(info["fees_dollar"]),
            w_target=np.asarray(info["w_target"], dtype=np.float64),
            w_hard=np.asarray(info["w_hard"], dtype=np.float64),
            fill_prices=np.asarray(info["fill_prices"], dtype=np.float64),
            tradeable_mask=np.asarray(info["tradeable_mask"], dtype=bool),
            action=np.asarray(action, dtype=np.float64),
        )
        records.append(record)

        step += 1
        observation = next_obs
        if bool(terminated) or bool(truncated):
            break

    return records


def _estimate_trade_fee(
    *,
    notional: float,
    shares: float,
    side: str,
    fee_schedule: FeeSchedule,
) -> float:
    commission = notional * float(fee_schedule.commission_bps) / 10_000.0
    slippage = notional * float(fee_schedule.slippage_bps) / 10_000.0

    sec_fee = 0.0
    taf_fee = 0.0
    if side == "sell":
        sec_rate = float(fee_schedule.sec_fee_rate)
        sec_min = float(fee_schedule.sec_fee_min)
        if sec_rate > 0.0:
            sec_fee = max(sec_min, notional * sec_rate)

        taf_per_share = float(fee_schedule.taf_per_share)
        taf_min = float(fee_schedule.taf_min)
        taf_max = float(fee_schedule.taf_max)
        taf_fee = min(taf_max, max(taf_min, shares * taf_per_share))

    return float(commission + slippage + sec_fee + taf_fee)


def replay_lean_ledger(
    local_steps: list[LedgerStep],
    *,
    initial_cash: float,
    fee_schedule: FeeSchedule,
    min_trade_notional: float,
    num_assets: int,
) -> list[dict[str, Any]]:
    cash = float(initial_cash)
    shares = np.zeros(int(num_assets), dtype=np.float64)
    replay_rows: list[dict[str, Any]] = []

    for record in local_steps:
        prices = np.asarray(record.fill_prices, dtype=np.float64)
        safe_prices = np.where(prices > 0.0, prices, 0.0)

        nav_before_trade = float(cash + np.dot(shares, safe_prices))
        current_values = shares * safe_prices
        # Replay against the locally executed post-trade weights rather than
        # the pre-execution target weights so reconciliation follows the
        # realized local ledger path.
        target_values = np.asarray(record.w_hard[:-1], dtype=np.float64) * float(record.nav_after_trade)
        delta_values = target_values - current_values

        sell_values = np.clip(-delta_values, 0.0, None)
        buy_values = np.clip(delta_values, 0.0, None)

        sell_shares = np.divide(
            sell_values,
            safe_prices,
            out=np.zeros_like(sell_values),
            where=safe_prices > 0.0,
        )
        buy_shares = np.divide(
            buy_values,
            safe_prices,
            out=np.zeros_like(buy_values),
            where=safe_prices > 0.0,
        )

        turnover_dollar = 0.0
        fees_dollar = 0.0

        for idx in np.flatnonzero(sell_shares > 0.0):
            quantity = min(float(sell_shares[idx]), float(shares[idx]))
            if quantity <= 0.0:
                continue
            notional = float(quantity * safe_prices[idx])
            if notional < float(min_trade_notional):
                continue

            fee = _estimate_trade_fee(
                notional=notional,
                shares=quantity,
                side="sell",
                fee_schedule=fee_schedule,
            )
            shares[idx] -= quantity
            cash += notional - fee
            turnover_dollar += notional
            fees_dollar += fee

        desired_buy_notional = float((buy_shares * safe_prices).sum())
        desired_buy_fees = 0.0
        for idx in np.flatnonzero(buy_shares > 0.0):
            notional = float(buy_shares[idx] * safe_prices[idx])
            if notional < float(min_trade_notional):
                continue
            desired_buy_fees += _estimate_trade_fee(
                notional=notional,
                shares=float(buy_shares[idx]),
                side="buy",
                fee_schedule=fee_schedule,
            )

        buy_scale = 1.0
        total_required = desired_buy_notional + desired_buy_fees
        if total_required > cash > 0.0:
            buy_scale = cash / total_required

        for idx in np.flatnonzero(buy_shares > 0.0):
            quantity = float(buy_shares[idx] * buy_scale)
            notional = float(quantity * safe_prices[idx])
            if notional < float(min_trade_notional):
                continue

            fee = _estimate_trade_fee(
                notional=notional,
                shares=quantity,
                side="buy",
                fee_schedule=fee_schedule,
            )
            total_cost = notional + fee
            if total_cost > cash + 1e-9:
                continue

            shares[idx] += quantity
            cash -= total_cost
            turnover_dollar += notional
            fees_dollar += fee

        nav_after_trade = float(cash + np.dot(shares, safe_prices))
        if nav_after_trade <= 1e-12:
            w_hard = np.zeros(int(num_assets) + 1, dtype=np.float64)
            w_hard[-1] = 1.0
        else:
            stock_values = np.clip(shares * safe_prices, 0.0, None)
            w_hard = np.zeros(int(num_assets) + 1, dtype=np.float64)
            w_hard[:-1] = stock_values / nav_after_trade
            w_hard[-1] = max(0.0, cash / nav_after_trade)
            w_hard /= max(w_hard.sum(), 1e-12)

        replay_rows.append(
            {
                "step": int(record.step),
                "date": record.date,
                "nav_before_trade": nav_before_trade,
                "nav_after_trade": nav_after_trade,
                "turnover_dollar": float(turnover_dollar),
                "fees_dollar": float(fees_dollar),
                "w_hard": w_hard,
            },
        )

    return replay_rows


def compute_tracking_metrics(
    local_steps: list[LedgerStep],
    lean_rows: list[dict[str, Any]],
) -> dict[str, float]:
    if len(local_steps) != len(lean_rows):
        raise ValueError("Local steps and LEAN rows must have the same length.")
    if not local_steps:
        raise ValueError("No ledger rows were generated for reconciliation.")

    local_nav = np.array([row.nav_after_trade for row in local_steps], dtype=np.float64)
    lean_nav = np.array([float(row["nav_after_trade"]) for row in lean_rows], dtype=np.float64)
    nav_diff = lean_nav - local_nav
    rel_error = np.abs(nav_diff) / np.maximum(np.abs(local_nav), 1e-12)

    return {
        "n_steps": float(len(local_steps)),
        "local_final_nav": float(local_nav[-1]),
        "lean_final_nav": float(lean_nav[-1]),
        "terminal_nav_abs_diff": float(abs(nav_diff[-1])),
        "terminal_tracking_error_pct": float(rel_error[-1] * 100.0),
        "max_abs_nav_diff": float(np.max(np.abs(nav_diff))),
        "mean_abs_nav_diff": float(np.mean(np.abs(nav_diff))),
        "rmse_nav_diff": float(np.sqrt(np.mean(nav_diff**2))),
        "max_abs_tracking_error_pct": float(np.max(rel_error) * 100.0),
        "mean_abs_tracking_error_pct": float(np.mean(rel_error) * 100.0),
    }


def export_reconciliation_artifacts(
    *,
    run_dir: Path,
    tickers: list[str],
    local_steps: list[LedgerStep],
    lean_rows: list[dict[str, Any]],
    metrics: dict[str, float],
) -> dict[str, str]:
    run_dir.mkdir(parents=True, exist_ok=True)

    local_df_raw = pd.DataFrame(
        [
            {
                "step": record.step,
                "date": record.date,
                "nav_before_trade": record.nav_before_trade,
                "nav_after_trade": record.nav_after_trade,
                "turnover_dollar": record.turnover_dollar,
                "fees_dollar": record.fees_dollar,
                "w_hard": np.asarray(record.w_hard, dtype=np.float64),
            }
            for record in local_steps
        ],
    )
    lean_df_raw = pd.DataFrame(lean_rows)

    local_df = normalize_ledger_frame(local_df_raw)
    lean_df = normalize_ledger_frame(lean_df_raw)

    tracking_df = pd.DataFrame(
        {
            "step": local_df["step"],
            "date": local_df["date"],
            "local_nav": local_df["nav"],
            "lean_nav": lean_df["nav"],
        },
    )
    tracking_df["nav_abs_diff"] = (tracking_df["lean_nav"] - tracking_df["local_nav"]).abs()
    tracking_df["tracking_error_pct"] = (
        tracking_df["nav_abs_diff"] / tracking_df["local_nav"].abs().clip(lower=1e-12) * 100.0
    )

    ledger_dir = run_dir / "ledger"
    ledger_dir.mkdir(parents=True, exist_ok=True)

    local_path = ledger_dir / "local_ledger.parquet"
    lean_path = ledger_dir / "lean_ledger.parquet"
    tracking_path = run_dir / "tracking_error.csv"
    metrics_path = run_dir / "tracking_metrics.json"
    local_csv_path = run_dir / "local_ledger.csv"
    lean_csv_path = run_dir / "lean_ledger.csv"

    write_ledger(local_df, local_path)
    write_ledger(lean_df, lean_path)
    write_ledger(local_df, local_csv_path)
    write_ledger(lean_df, lean_csv_path)
    tracking_df.to_csv(tracking_path, index=False)
    pd.Series(metrics).to_json(metrics_path, force_ascii=True, indent=2)

    weights_rows: list[dict[str, Any]] = []
    for local_record, lean_record in zip(local_steps, lean_rows):
        w_hard_lean = np.asarray(lean_record["w_hard"], dtype=np.float64)
        for idx, ticker in enumerate(tickers):
            weights_rows.append(
                {
                    "step": local_record.step,
                    "date": local_record.date,
                    "ticker": ticker,
                    "tradeable_mask": int(local_record.tradeable_mask[idx]),
                    "w_target": float(local_record.w_target[idx]),
                    "w_hard_local": float(local_record.w_hard[idx]),
                    "w_hard_lean": float(w_hard_lean[idx]),
                    "fill_price": float(local_record.fill_prices[idx]),
                    "logit_action": float(local_record.action[idx]),
                },
            )

    cash_rows = [
        {
            "step": local_record.step,
            "date": local_record.date,
            "ticker": "CASH",
            "tradeable_mask": 1,
            "w_target": float(local_record.w_target[-1]),
            "w_hard_local": float(local_record.w_hard[-1]),
            "w_hard_lean": float(np.asarray(lean_record["w_hard"], dtype=np.float64)[-1]),
            "fill_price": 1.0,
            "logit_action": float(local_record.action[-1]),
        }
        for local_record, lean_record in zip(local_steps, lean_rows)
    ]
    weights_df = pd.DataFrame(weights_rows + cash_rows)
    weights_path = run_dir / "weights_bridge.csv"
    weights_df.to_csv(weights_path, index=False)

    return {
        "ledger_dir": str(ledger_dir),
        "local_ledger": str(local_path),
        "lean_ledger": str(lean_path),
        "local_ledger_legacy_csv": str(local_csv_path),
        "lean_ledger_legacy_csv": str(lean_csv_path),
        "tracking_error": str(tracking_path),
        "tracking_metrics": str(metrics_path),
        "weights_bridge": str(weights_path),
    }
