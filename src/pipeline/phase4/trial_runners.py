from __future__ import annotations

"""Shared Phase 4 trial runners extracted from train_impl compatibility surface."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.pipeline.phase4.facade import (
    _build_phase4_track_report_payload,
    _compute_max_drawdown,
    _run_true_lean_launcher_backtest,
)
from src.pipeline.phase4.policy_loading import _load_phase4_track_policy
from src.pipeline.phase4.result_types import (
    FinalBacktestTrackResult,
    FrictionCalibrationResult,
    FrictionCandidate,
)
from src.pipeline.phase4.runtime_helpers import _compute_val_sharpe


def _build_calibration_action(
    observation: dict[str, np.ndarray],
    *,
    step: int,
    profile_key: str,
    cash_bias: float,
) -> np.ndarray:
    x_adj = np.asarray(observation["x_adj"], dtype=np.float64)
    mask = np.asarray(observation["tradeable_mask"], dtype=np.float64) > 0.5
    macro = np.asarray(observation["macro"], dtype=np.float64)
    w_prev = np.asarray(observation["w_prev"], dtype=np.float64)

    profile_hash = int(hashlib.sha256(profile_key.encode("utf-8")).hexdigest()[:8], 16)
    phase = float((profile_hash % 360) * np.pi / 180.0)
    inertia = 0.12 + 0.03 * float((profile_hash >> 4) % 5)
    micro_wave = 0.06 + 0.02 * float((profile_hash >> 9) % 4)

    close_feature = x_adj[:, -1, 3]
    mean_feature = x_adj[:, :, 3].mean(axis=1)
    macro_bias = 0.0 if macro.size == 0 else float(np.clip(np.nanmean(macro), -3.0, 3.0))

    score = close_feature + 0.35 * mean_feature - inertia * w_prev[:-1]
    score = score + micro_wave * np.sin((step / 4.0) + phase)
    score = score + 0.03 * np.cos(np.arange(score.shape[0], dtype=np.float64) * 0.17 + phase)

    centered = score - float(np.nanmean(score)) if score.size > 0 else score
    scale = float(np.nanstd(centered))
    if scale > 1e-12:
        centered = centered / scale
    centered = np.clip(centered, -4.0, 4.0)

    stock_action = np.tanh(centered + 0.1 * np.sin(step / 3.0 + phase))
    stock_action = np.where(mask, stock_action, -1.0)

    cash_action = float(
        np.tanh((-0.20 * macro_bias) + (0.10 * np.cos(step / 5.0 + phase)) + cash_bias),
    )
    action = np.concatenate([stock_action, np.array([cash_action], dtype=np.float64)])
    return np.clip(action, -1.0, 1.0).astype(np.float32)


def _run_single_final_backtest_track(
    *,
    track_id: str,
    profile: dict[str, Any],
    env_kwargs: dict[str, Any],
    fee_schedule: Any,
    start_idx: int,
    end_idx: int,
    max_steps: int | None,
    tracking_threshold_pct: float,
    track_dir: Path,
    manifest: dict[str, Any],
    lean_cfg: dict[str, Any] | None = None,
    lean_runtime_state: dict[str, Any] | None = None,
    use_true_lean: bool = False,
) -> FinalBacktestTrackResult:
    from src.backtest.quantconnect import (
        LedgerStep,
        compute_tracking_metrics,
        export_reconciliation_artifacts,
        replay_lean_ledger,
    )
    from src.envs import StockEnv

    env = StockEnv(**env_kwargs)
    try:
        policy, checkpoint_path = _load_phase4_track_policy(profile, env=env)
        observation, _ = env.reset(seed=int(profile["seed"]), options={"start_index": int(start_idx)})
        prev_w_hard = np.asarray(observation["w_prev"], dtype=np.float64)
        expected_action_dim = int(np.prod(env.action_space.shape))

        total_steps = int(end_idx - start_idx + 1)
        if max_steps is not None:
            total_steps = max(0, min(total_steps, int(max_steps)))

        local_steps: list[LedgerStep] = []
        returns: list[float] = []
        nav_series: list[float] = []
        turnover_ratios: list[float] = []
        attempted_orders = 0
        failed_orders = 0
        executed_orders = 0
        steps_done = 0

        while steps_done < total_steps:
            action_raw, _ = policy.predict(observation, deterministic=True)
            action = np.asarray(action_raw, dtype=np.float32).reshape(-1)
            if action.shape[0] != expected_action_dim:
                raise RuntimeError(
                    "Policy action dimension mismatch: "
                    f"expected {expected_action_dim}, got {action.shape[0]} "
                    f"(track_id={track_id}, model_id={profile.get('model_id')})",
                )
            action = np.clip(action, -1.0, 1.0).astype(np.float32)

            next_obs, reward, terminated, truncated, info = env.step(action)

            nav_before = float(info["nav_before_trade"])
            min_trade_notional = float(env.min_trade_notional)
            w_target = np.asarray(info["w_target"], dtype=np.float64)
            w_hard = np.asarray(info["w_hard"], dtype=np.float64)

            desired_notional = np.abs(w_target[:-1] - prev_w_hard[:-1]) * nav_before
            executed_notional = np.abs(w_hard[:-1] - prev_w_hard[:-1]) * nav_before
            attempt_mask = desired_notional >= min_trade_notional
            fail_mask = attempt_mask & (executed_notional + 1e-9 < desired_notional * 0.95)
            executed_mask = executed_notional >= min_trade_notional * 0.5

            attempted_orders += int(attempt_mask.sum())
            failed_orders += int(fail_mask.sum())
            executed_orders += int(executed_mask.sum())

            local_steps.append(
                LedgerStep(
                    step=steps_done,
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
                ),
            )

            returns.append(float(reward))
            nav_series.append(float(info["nav"]))
            turnover_ratios.append(float(info["turnover_ratio"]))

            steps_done += 1
            prev_w_hard = w_hard
            observation = next_obs
            if terminated or truncated:
                break

        if not local_steps:
            raise RuntimeError(f"Final backtest track {track_id} generated no ledger rows.")

        lean_result_path: Path | None = None
        if use_true_lean:
            if lean_cfg is None or lean_runtime_state is None:
                raise ValueError(
                    "_run_single_final_backtest_track(use_true_lean=True) requires lean_cfg and "
                    "lean_runtime_state.",
                )
            lean_rows, lean_result_path = _run_true_lean_launcher_backtest(
                track_id=track_id,
                track_dir=track_dir,
                runtime_state=lean_runtime_state,
                lean_cfg=lean_cfg,
                local_steps=local_steps,
                tickers=list(env.tickers),
                initial_cash=float(env.initial_cash),
            )
        else:
            lean_rows = replay_lean_ledger(
                local_steps,
                initial_cash=float(env.initial_cash),
                fee_schedule=fee_schedule,
                min_trade_notional=float(env.min_trade_notional),
                num_assets=int(env.num_assets),
            )
        tracking_metrics = compute_tracking_metrics(local_steps, lean_rows)
        artifacts = export_reconciliation_artifacts(
            run_dir=track_dir,
            tickers=env.tickers,
            local_steps=local_steps,
            lean_rows=lean_rows,
            metrics=tracking_metrics,
        )
        if lean_result_path is not None:
            artifacts["lean_result_json"] = str(lean_result_path)

        log_returns = np.asarray(returns, dtype=np.float64)
        n_days = max(int(len(local_steps)), 1)
        total_return = float(nav_series[-1] / max(float(env.initial_cash), 1e-12) - 1.0)
        annualized_volatility = (
            float(np.sqrt(252.0) * float(log_returns.std(ddof=1))) if log_returns.size >= 2 else 0.0
        )
        cagr = float(np.exp(float(log_returns.sum()) * (252.0 / n_days)) - 1.0)
        sharpe = _compute_val_sharpe(log_returns)
        max_drawdown = _compute_max_drawdown(np.asarray(nav_series, dtype=np.float64))
        avg_turnover_ratio = float(np.mean(turnover_ratios)) if turnover_ratios else 0.0
        avg_orders_per_day = float(executed_orders / n_days)
        execution_failure_rate = float(failed_orders / max(attempted_orders, 1))
        tracking_error_pct = float(tracking_metrics["max_abs_tracking_error_pct"])
        tracking_passed = tracking_error_pct <= float(tracking_threshold_pct)
    finally:
        env.close()

    track_report = _build_phase4_track_report_payload(
        manifest=manifest,
        track_id=track_id,
        profile=profile,
        checkpoint_path=str(checkpoint_path),
        env_kwargs=env_kwargs,
        use_true_lean=use_true_lean,
        n_days=n_days,
        total_return=total_return,
        cagr=cagr,
        annualized_volatility=annualized_volatility,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        avg_turnover_ratio=avg_turnover_ratio,
        avg_orders_per_day=avg_orders_per_day,
        execution_failure_rate=execution_failure_rate,
        attempted_orders=int(attempted_orders),
        failed_orders=int(failed_orders),
        tracking_threshold_pct=float(tracking_threshold_pct),
        tracking_passed=bool(tracking_passed),
        tracking_metrics=tracking_metrics,
        artifacts=artifacts,
        lean_runtime_state=lean_runtime_state,
    )
    report_path = track_dir / "track_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(track_report, fp, ensure_ascii=True, indent=2)

    return FinalBacktestTrackResult(
        track_id=track_id,
        model_id=str(profile["model_id"]),
        variant=str(profile["variant"]),
        algorithm=str(profile["algorithm"]),
        seed=int(profile["seed"]),
        logit_scale=float(profile["logit_scale"]),
        cash_scale=float(profile["cash_scale"]),
        profile_topk=None if profile.get("profile_topk") is None else int(profile["profile_topk"]),
        k_live=int(env_kwargs.get("topk")) if env_kwargs.get("topk") is not None else -1,
        band_weight=float(env_kwargs.get("band_weight", 0.0)),
        band_notional=float(env_kwargs.get("band_notional", 0.0)),
        min_weight=float(env_kwargs.get("min_weight", 0.0)),
        min_trade_notional=float(env_kwargs.get("min_trade_notional", 0.0)),
        n_days=n_days,
        total_return=total_return,
        cagr=cagr,
        annualized_volatility=annualized_volatility,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        avg_turnover_ratio=avg_turnover_ratio,
        avg_orders_per_day=avg_orders_per_day,
        execution_failure_rate=execution_failure_rate,
        attempted_orders=int(attempted_orders),
        failed_orders=int(failed_orders),
        tracking_error_pct=tracking_error_pct,
        tracking_passed=bool(tracking_passed),
        report_path=report_path,
    )


def _run_single_friction_trial(
    *,
    env_kwargs: dict[str, Any],
    profile: dict[str, Any],
    candidate: FrictionCandidate,
    start_idx: int,
    end_idx: int,
    max_steps: int | None,
    fold_id: str = "all",
) -> FrictionCalibrationResult:
    from src.envs import StockEnv

    env = StockEnv(**env_kwargs)
    try:
        observation, _ = env.reset(seed=int(profile["seed"]), options={"start_index": int(start_idx)})
        prev_w_hard = np.asarray(observation["w_prev"], dtype=np.float64)

        total_steps = int(end_idx - start_idx + 1)
        if max_steps is not None:
            total_steps = max(0, min(total_steps, int(max_steps)))

        returns: list[float] = []
        nav_series: list[float] = [float(env.initial_cash)]
        attempted_orders = 0
        failed_orders = 0
        executed_orders = 0
        turnover_ratio_sum = 0.0
        nav_end = float(env.initial_cash)
        steps_done = 0

        profile_key = f"{profile['variant']}|{profile['algorithm']}|{profile['model_id']}"
        cash_bias = float(np.tanh((profile["cash_scale"] - 1.0) * 0.3))

        while steps_done < total_steps:
            action = _build_calibration_action(
                observation,
                step=steps_done,
                profile_key=profile_key,
                cash_bias=cash_bias,
            )
            observation, reward, terminated, truncated, info = env.step(action)

            nav_before = float(info["nav_before_trade"])
            min_trade_notional = float(env.min_trade_notional)
            w_target = np.asarray(info["w_target"], dtype=np.float64)
            w_hard = np.asarray(info["w_hard"], dtype=np.float64)

            desired_notional = np.abs(w_target[:-1] - prev_w_hard[:-1]) * nav_before
            executed_notional = np.abs(w_hard[:-1] - prev_w_hard[:-1]) * nav_before
            attempt_mask = desired_notional >= min_trade_notional
            fail_mask = attempt_mask & (executed_notional + 1e-9 < desired_notional * 0.95)
            executed_mask = executed_notional >= min_trade_notional * 0.5

            attempted_orders += int(attempt_mask.sum())
            failed_orders += int(fail_mask.sum())
            executed_orders += int(executed_mask.sum())

            turnover_ratio_sum += float(info["turnover_ratio"])
            returns.append(float(reward))
            nav_end = float(info["nav"])
            nav_series.append(nav_end)
            prev_w_hard = w_hard
            steps_done += 1

            if terminated or truncated:
                break

        n_days = max(steps_done, 1)
        avg_orders_per_day = float(executed_orders / n_days)
        execution_failure_rate = float(failed_orders / max(attempted_orders, 1))
        mean_turnover_ratio = float(turnover_ratio_sum / n_days)
        val_sharpe = _compute_val_sharpe(np.asarray(returns, dtype=np.float64))
        total_return = float(nav_end / max(float(env.initial_cash), 1e-12) - 1.0)
        max_drawdown = _compute_max_drawdown(np.asarray(nav_series, dtype=np.float64))
    finally:
        env.close()

    return FrictionCalibrationResult(
        model_id=str(profile["model_id"]),
        variant=str(profile["variant"]),
        algorithm=str(profile["algorithm"]),
        k_live=int(candidate.k_live),
        band_weight=float(candidate.band_weight),
        band_notional=float(candidate.band_notional),
        min_weight=float(candidate.min_weight),
        min_trade_notional=float(candidate.min_trade_notional),
        n_days=int(n_days),
        avg_orders_per_day=avg_orders_per_day,
        execution_failure_rate=execution_failure_rate,
        attempted_orders=int(attempted_orders),
        failed_orders=int(failed_orders),
        mean_turnover_ratio=mean_turnover_ratio,
        val_sharpe=val_sharpe,
        total_return=total_return,
        max_drawdown=max_drawdown,
        fold_id=str(fold_id),
    )
