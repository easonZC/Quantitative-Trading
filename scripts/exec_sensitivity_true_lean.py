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
    if weights_assets.ndim == 1:
        weights_assets = weights_assets.reshape(1, -1)

    mask = weights_assets > 1e-9
    avg_holdings = float(np.mean(mask.sum(axis=1))) if mask.size else 0.0

    if weights_assets.size == 0:
        avg_top1 = 0.0
        avg_top5 = 0.0
    else:
        top1 = np.max(weights_assets, axis=1)
        if weights_assets.shape[1] >= 5:
            top5 = np.sort(weights_assets, axis=1)[:, -5:].sum(axis=1)
        else:
            top5 = weights_assets.sum(axis=1)
        avg_top1 = float(np.mean(top1))
        avg_top5 = float(np.mean(top5))

    return {
        "avg_cash_weight": float(np.mean(cash)) if cash.size else 0.0,
        "avg_holdings": avg_holdings,
        "avg_top1_weight": avg_top1,
        "avg_top5_weight": avg_top5,
    }


def _resolve_report_path(raw: str, *, base_dir: Path) -> Path:
    path = Path(str(raw))
    if not path.is_absolute():
        path = base_dir / path
    return path


def main() -> None:
    config_path = Path("conf/train/phase4_four_track_lean_final_real.yaml")
    config = impl._load_config(str(config_path))
    impl._resolve_run_mode(config, dry_run=False)

    input_cfg = dict(config.get("input", {}))
    env_cfg = dict(config.get("env", {}))
    lean_cfg = dict(config.get("lean", {}))
    run_cfg = dict(config.get("run", {}))
    phase_cfg = dict(config.get("four_track_final_real", {}))

    lean_cfg.setdefault("dotnet_path", "/root/.dotnet/dotnet")

    os.environ["PATH"] = f"/root/.dotnet:{os.environ.get('PATH', '')}"
    os.environ["PYTHONNET_PYDLL"] = "/root/autodl-tmp/Quantitative-Trading/.phase3-py311/lib/libpython3.11.so"

    best_models_report = Path(str(input_cfg.get("best_models_report", "best_models/best_models_report.json")))
    if not best_models_report.is_absolute():
        best_models_report = impl.PROJECT_ROOT / best_models_report

    profiles = impl._load_final_backtest_model_profiles(best_models_report, dry_run=False, max_tracks=4)
    target_model_ids = {
        "diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql",
        "non_diffusion_r2_PatchTST-Attn-EntmaxHard_sac",
    }
    profiles = [profile for profile in profiles if profile["model_id"] in target_model_ids]
    if len(profiles) != 2:
        raise RuntimeError(f"Expected 2 target profiles, got {len(profiles)}: {[p['model_id'] for p in profiles]}")

    tiny_paths, dataset_holder = impl._resolve_dataset_paths(env_cfg, prefix="exec_sensitivity_true_lean_")
    fee_schedule = impl._build_fee_schedule_from_env_cfg(env_cfg)

    probe_env_kwargs = impl._build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profiles[0]["logit_scale"]),
        cash_scale=float(profiles[0]["cash_scale"]),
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
        resolved_start = pd.Timestamp(probe_env.calendar[start_idx]).date()
        resolved_end = pd.Timestamp(probe_env.calendar[end_idx]).date()
    finally:
        probe_env.close()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_root = Path("runs/sensitivity") / f"exec_limits_{run_id}_lean"
    if not output_root.is_absolute():
        output_root = (impl.PROJECT_ROOT / output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    data_version = str(run_cfg.get("data_version", "sp100_adj_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = impl._build_run_manifest(
        run_id=run_id,
        seed=int(config.get("seed", 20260304)),
        data_version=data_version,
        model_signature="exec_sensitivity_true_lean",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=False,
        start_date=resolved_start,
        end_date=resolved_end,
        run_mode="REAL",
    )

    runtime_state = impl._assert_real_lean_runtime_available(
        lean_cfg=lean_cfg,
        stage_name="exec_sensitivity_true_lean",
    )
    impl._assert_real_stage_no_proxy_backend(
        stage_name="exec_sensitivity_true_lean",
        execution_mode=str(runtime_state.get("execution_mode", "")),
    )

    settings = [
        ("A_baseline", dict(k_live=8, band_weight=0.005, band_notional=25.0, min_weight=0.0, min_trade_notional=25.0)),
        ("C_permissive", dict(k_live=8, band_weight=0.0, band_notional=0.0, min_weight=0.0, min_trade_notional=0.0)),
    ]

    rows: list[dict[str, Any]] = []
    try:
        for profile in profiles:
            for setting_name, setting in settings:
                env_kwargs = impl._build_env_kwargs(
                    env_cfg,
                    tiny_paths,
                    fee_schedule,
                    logit_scale=float(profile["logit_scale"]),
                    cash_scale=float(profile["cash_scale"]),
                    topk=int(setting["k_live"]),
                )
                env_kwargs["band_weight"] = float(setting["band_weight"])
                env_kwargs["band_notional"] = float(setting["band_notional"])
                env_kwargs["min_weight"] = float(setting["min_weight"])
                env_kwargs["min_trade_notional"] = float(setting["min_trade_notional"])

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
                    manifest=manifest,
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

                lean_metrics = impl._compute_lean_track_metrics(
                    lean_ledger_path=lean_ledger_path,
                    trading_days_per_year=float(phase_cfg.get("trading_days_per_year", 252.0)),
                    risk_free_rate=float(phase_cfg.get("risk_free_rate", 0.0)),
                    min_trade_notional=float(setting["min_trade_notional"]),
                )

                local_ledger = pd.read_parquet(local_ledger_path)
                holdings = _compute_holdings_summary(local_ledger)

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

                rows.append(
                    {
                        "setting": setting_name,
                        "model_id": profile["model_id"],
                        "k_live": setting["k_live"],
                        "band_weight": setting["band_weight"],
                        "band_notional": setting["band_notional"],
                        "min_weight": setting["min_weight"],
                        "min_trade_notional": setting["min_trade_notional"],
                        "total_return": lean_metrics["total_return"],
                        "cagr": lean_metrics["cagr"],
                        "sharpe": lean_metrics["sharpe"],
                        "sortino": lean_metrics["sortino"],
                        "max_drawdown": lean_metrics["max_drawdown"],
                        "volatility": lean_metrics["volatility"],
                        "turnover": lean_metrics["turnover"],
                        "total_fees": lean_metrics["total_fees_dollar"],
                        "avg_cash_weight": holdings["avg_cash_weight"],
                        "avg_holdings": holdings["avg_holdings"],
                        "avg_top1_weight": holdings["avg_top1_weight"],
                        "avg_top5_weight": holdings["avg_top5_weight"],
                        "tracking_error_pct": tracking_error_pct,
                        "tracking_flag": tracking_flag,
                        "track_report_path": str(result.report_path),
                        "local_ledger_path": str(local_ledger_path),
                        "lean_ledger_path": str(lean_ledger_path),
                    },
                )
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    output_csv = output_root / "exec_sensitivity_true_lean.csv"
    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Wrote {output_csv}")


if __name__ == "__main__":
    main()
