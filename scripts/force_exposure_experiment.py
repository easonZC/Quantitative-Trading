#!/usr/bin/env python3
from __future__ import annotations

import ast
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import train_impl as impl
from src.envs import StockEnv


def _compute_holdings_summary(local_ledger: pd.DataFrame) -> dict[str, float]:
    if local_ledger.empty:
        return {
            "avg_cash_weight": 0.0,
            "avg_holdings": 0.0,
            "avg_top1_weight": 0.0,
            "avg_top5_weight": 0.0,
            "zero_stock_days": 0.0,
        }

    cash = local_ledger["weights_cash"].to_numpy(dtype=np.float64)
    raw_assets = local_ledger["weights_assets"].to_numpy()
    parsed_assets = []
    for item in raw_assets:
        if isinstance(item, str):
            try:
                parsed_assets.append(ast.literal_eval(item))
            except (ValueError, SyntaxError):
                parsed_assets.append([])
        else:
            parsed_assets.append(item)
    weights_assets = np.vstack(parsed_assets) if parsed_assets else np.zeros((0, 0), dtype=np.float64)

    if weights_assets.size == 0:
        return {
            "avg_cash_weight": float(np.mean(cash)) if cash.size else 0.0,
            "avg_holdings": 0.0,
            "avg_top1_weight": 0.0,
            "avg_top5_weight": 0.0,
            "zero_stock_days": float(len(local_ledger)),
        }

    mask = weights_assets > 1e-9
    avg_holdings = float(np.mean(mask.sum(axis=1))) if mask.size else 0.0

    top1 = np.max(weights_assets, axis=1)
    if weights_assets.shape[1] >= 5:
        top5 = np.sort(weights_assets, axis=1)[:, -5:].sum(axis=1)
    else:
        top5 = weights_assets.sum(axis=1)

    zero_stock_days = float(np.sum(weights_assets.sum(axis=1) <= 1e-12))

    return {
        "avg_cash_weight": float(np.mean(cash)) if cash.size else 0.0,
        "avg_holdings": avg_holdings,
        "avg_top1_weight": float(np.mean(top1)),
        "avg_top5_weight": float(np.mean(top5)),
        "zero_stock_days": zero_stock_days,
    }


def _resolve_target_profile(best_models_report: Path, model_id: str) -> dict[str, Any]:
    profiles = impl._load_final_backtest_model_profiles(best_models_report, dry_run=False, max_tracks=4)
    for profile in profiles:
        if str(profile.get("model_id")) == model_id:
            return profile
    raise RuntimeError(f"Target model_id not found in best_models_report: {model_id}")


def _build_env_kwargs(
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    *,
    profile: dict[str, Any],
    force_stock_exposure: float | None,
) -> dict[str, Any]:
    env_kwargs = impl._build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profile["logit_scale"]),
        cash_scale=float(profile["cash_scale"]),
        topk=8,
    )
    env_kwargs["band_weight"] = 0.005
    env_kwargs["band_notional"] = 25.0
    env_kwargs["min_weight"] = 0.0
    env_kwargs["min_trade_notional"] = 25.0
    env_kwargs["force_stock_exposure"] = force_stock_exposure
    return env_kwargs


def _run_local_replay(
    *,
    profile: dict[str, Any],
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    start_idx: int,
    end_idx: int,
    setting_name: str,
    force_stock_exposure: float | None,
    output_root: Path,
) -> dict[str, Any]:
    env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        profile=profile,
        force_stock_exposure=force_stock_exposure,
    )
    track_slug = impl._sanitize_track_token(profile["model_id"])
    track_dir = output_root / f"{track_slug}_{setting_name}_local"
    track_dir.mkdir(parents=True, exist_ok=True)

    result = impl._run_single_final_backtest_track(
        track_id=f"{track_slug}_{setting_name}_local",
        profile=profile,
        env_kwargs=env_kwargs,
        fee_schedule=fee_schedule,
        start_idx=start_idx,
        end_idx=end_idx,
        max_steps=None,
        tracking_threshold_pct=10.0,
        track_dir=track_dir,
        manifest={},
        lean_cfg=None,
        lean_runtime_state=None,
        use_true_lean=False,
    )

    with result.report_path.open("r", encoding="utf-8") as fp:
        track_payload = json.load(fp) or {}
    artifacts = dict(track_payload.get("artifacts", {}))
    local_ledger_path = impl._resolve_artifact_path(
        artifacts.get("local_ledger"),
        base_dir=result.report_path.parent,
        label="local_ledger",
    )
    local_ledger = pd.read_parquet(local_ledger_path)
    holdings = _compute_holdings_summary(local_ledger)
    total_fees = float(local_ledger["costs_total"].sum()) if "costs_total" in local_ledger else 0.0

    metrics = dict(track_payload.get("metrics", {}))
    tracking_error_pct = float(
        track_payload.get("tracking", {})
        .get("metrics", {})
        .get("max_abs_tracking_error_pct", 0.0)
    )
    warning_threshold = 10.0
    veto_threshold = 25.0
    if tracking_error_pct > veto_threshold:
        tracking_flag = "veto"
    elif tracking_error_pct > warning_threshold:
        tracking_flag = "warning"
    else:
        tracking_flag = "ok"

    return {
        "backend": "local_replay",
        "setting": setting_name,
        "model_id": profile["model_id"],
        "force_stock_exposure": "" if force_stock_exposure is None else float(force_stock_exposure),
        "total_return": float(metrics.get("total_return", 0.0)),
        "cagr": float(metrics.get("cagr", 0.0)),
        "sharpe": float(metrics.get("sharpe", 0.0)),
        "sortino": float(metrics.get("sortino", 0.0)),
        "max_drawdown": float(metrics.get("max_drawdown", 0.0)),
        "volatility": float(metrics.get("annualized_volatility", 0.0)),
        "turnover": float(metrics.get("avg_turnover_ratio", 0.0)),
        "total_fees": total_fees,
        "avg_cash_weight": holdings["avg_cash_weight"],
        "avg_holdings": holdings["avg_holdings"],
        "avg_top1_weight": holdings["avg_top1_weight"],
        "avg_top5_weight": holdings["avg_top5_weight"],
        "zero_stock_days": holdings["zero_stock_days"],
        "tracking_error_pct": tracking_error_pct,
        "tracking_flag": tracking_flag,
        "track_report_path": str(result.report_path),
        "local_ledger_path": str(local_ledger_path),
    }


def _run_true_lean(
    *,
    profile: dict[str, Any],
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    lean_cfg: dict[str, Any],
    runtime_state: dict[str, Any],
    start_idx: int,
    end_idx: int,
    setting_name: str,
    force_stock_exposure: float | None,
    output_root: Path,
    trading_days_per_year: float,
    risk_free_rate: float,
) -> dict[str, Any]:
    env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        profile=profile,
        force_stock_exposure=force_stock_exposure,
    )
    track_slug = impl._sanitize_track_token(profile["model_id"])
    track_dir = output_root / f"{track_slug}_{setting_name}_lean"
    track_dir.mkdir(parents=True, exist_ok=True)

    result = impl._run_single_final_backtest_track(
        track_id=f"{track_slug}_{setting_name}_lean",
        profile=profile,
        env_kwargs=env_kwargs,
        fee_schedule=fee_schedule,
        start_idx=start_idx,
        end_idx=end_idx,
        max_steps=None,
        tracking_threshold_pct=10.0,
        track_dir=track_dir,
        manifest={},
        lean_cfg=lean_cfg,
        lean_runtime_state=runtime_state,
        use_true_lean=True,
    )

    with result.report_path.open("r", encoding="utf-8") as fp:
        track_payload = json.load(fp) or {}
    artifacts = dict(track_payload.get("artifacts", {}))
    local_ledger_path = impl._resolve_artifact_path(
        artifacts.get("local_ledger"),
        base_dir=result.report_path.parent,
        label="local_ledger",
    )
    lean_ledger_path = impl._resolve_artifact_path(
        artifacts.get("lean_ledger"),
        base_dir=result.report_path.parent,
        label="lean_ledger",
    )
    local_ledger = pd.read_parquet(local_ledger_path)
    holdings = _compute_holdings_summary(local_ledger)

    lean_metrics = impl._compute_lean_track_metrics(
        lean_ledger_path=lean_ledger_path,
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
        min_trade_notional=float(env_kwargs["min_trade_notional"]),
    )

    tracking_error_pct = float(
        track_payload.get("tracking", {})
        .get("metrics", {})
        .get("max_abs_tracking_error_pct", 0.0)
    )
    warning_threshold = 10.0
    veto_threshold = 25.0
    if tracking_error_pct > veto_threshold:
        tracking_flag = "veto"
    elif tracking_error_pct > warning_threshold:
        tracking_flag = "warning"
    else:
        tracking_flag = "ok"

    return {
        "backend": "true_lean",
        "setting": setting_name,
        "model_id": profile["model_id"],
        "force_stock_exposure": "" if force_stock_exposure is None else float(force_stock_exposure),
        "total_return": float(lean_metrics.get("total_return", 0.0)),
        "cagr": float(lean_metrics.get("cagr", 0.0)),
        "sharpe": float(lean_metrics.get("sharpe", 0.0)),
        "sortino": float(lean_metrics.get("sortino", 0.0)),
        "max_drawdown": float(lean_metrics.get("max_drawdown", 0.0)),
        "volatility": float(lean_metrics.get("volatility", 0.0)),
        "turnover": float(lean_metrics.get("turnover", 0.0)),
        "total_fees": float(lean_metrics.get("total_fees_dollar", 0.0)),
        "avg_cash_weight": holdings["avg_cash_weight"],
        "avg_holdings": holdings["avg_holdings"],
        "avg_top1_weight": holdings["avg_top1_weight"],
        "avg_top5_weight": holdings["avg_top5_weight"],
        "zero_stock_days": holdings["zero_stock_days"],
        "tracking_error_pct": tracking_error_pct,
        "tracking_flag": tracking_flag,
        "track_report_path": str(result.report_path),
        "local_ledger_path": str(local_ledger_path),
        "lean_ledger_path": str(lean_ledger_path),
    }


def main() -> None:
    config_path = Path("conf/train/phase4_four_track_lean_final_real.yaml")
    config = impl._load_config(str(config_path))
    impl._resolve_run_mode(config, dry_run=False)

    input_cfg = dict(config.get("input", {}))
    env_cfg = dict(config.get("env", {}))
    lean_cfg = dict(config.get("lean", {}))
    phase_cfg = dict(config.get("four_track_final_real", {}))

    lean_cfg.setdefault("dotnet_path", "/root/.dotnet/dotnet")

    os.environ["PATH"] = f"/root/.dotnet:{os.environ.get('PATH', '')}"
    os.environ["PYTHONNET_PYDLL"] = "/root/autodl-tmp/Quantitative-Trading/.phase3-py311/lib/libpython3.11.so"

    best_models_report = Path(str(input_cfg.get("best_models_report", "best_models/best_models_report.json")))
    if not best_models_report.is_absolute():
        best_models_report = impl.PROJECT_ROOT / best_models_report

    target_model_id = "diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql"
    profile = _resolve_target_profile(best_models_report, target_model_id)

    tiny_paths, dataset_holder = impl._resolve_dataset_paths(env_cfg, prefix="force_exposure_experiment_")
    fee_schedule = impl._build_fee_schedule_from_env_cfg(env_cfg)

    probe_env_kwargs = impl._build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profile["logit_scale"]),
        cash_scale=float(profile["cash_scale"]),
        topk=8,
    )
    probe_env = StockEnv(**probe_env_kwargs)
    try:
        start_date = impl._parse_calendar_date(
            phase_cfg.get("blind_start_date", impl.PHASE4_REAL_BLIND_START_DATE),
            field_name="four_track_final_real.blind_start_date",
        )
        end_date = impl._parse_calendar_date(
            phase_cfg.get("blind_end_date", impl.PHASE4_REAL_BLIND_END_DATE),
            field_name="four_track_final_real.blind_end_date",
        )
        start_idx, end_idx = impl._resolve_eval_window_indices(
            calendar=probe_env.calendar,
            start_date=start_date,
            end_date=end_date,
        )
    finally:
        probe_env.close()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_root = Path("runs/sensitivity") / f"force_exposure_{run_id}"
    if not output_root.is_absolute():
        output_root = (impl.PROJECT_ROOT / output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    settings = [
        ("A_baseline", None),
        ("B_force_full", 1.0),
        ("C_force_0_95", 0.95),
    ]

    rows: list[dict[str, Any]] = []
    try:
        for setting_name, exposure in settings:
            rows.append(
                _run_local_replay(
                    profile=profile,
                    env_cfg=env_cfg,
                    tiny_paths=tiny_paths,
                    fee_schedule=fee_schedule,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    setting_name=setting_name,
                    force_stock_exposure=exposure,
                    output_root=output_root,
                ),
            )

        runtime_state = impl._assert_real_lean_runtime_available(
            lean_cfg=lean_cfg,
            stage_name="force_exposure_experiment",
        )
        impl._assert_real_stage_no_proxy_backend(
            stage_name="force_exposure_experiment",
            execution_mode=str(runtime_state.get("execution_mode", "")),
        )

        for setting_name, exposure in settings:
            rows.append(
                _run_true_lean(
                    profile=profile,
                    env_cfg=env_cfg,
                    tiny_paths=tiny_paths,
                    fee_schedule=fee_schedule,
                    lean_cfg=lean_cfg,
                    runtime_state=runtime_state,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    setting_name=setting_name,
                    force_stock_exposure=exposure,
                    output_root=output_root,
                    trading_days_per_year=float(phase_cfg.get("trading_days_per_year", 252.0)),
                    risk_free_rate=float(phase_cfg.get("risk_free_rate", 0.0)),
                ),
            )
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    output_csv = output_root / "force_exposure_results.csv"
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"Wrote {output_csv}")


if __name__ == "__main__":
    main()
