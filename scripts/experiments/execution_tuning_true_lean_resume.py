#!/usr/bin/env python3
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import train_impl as impl
from src.envs import StockEnv
from src.metrics import read_ledger


TARGET_MODEL_ID = "diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql"


def _parse_weights_assets(series: pd.Series) -> np.ndarray:
    assets = []
    for item in series.to_numpy():
        if isinstance(item, str):
            try:
                assets.append(json.loads(item))
            except json.JSONDecodeError:
                try:
                    assets.append(ast.literal_eval(item))
                except (SyntaxError, ValueError):
                    assets.append([])
        else:
            assets.append(item)
    if not assets:
        return np.zeros((0, 0), dtype=np.float64)
    return np.vstack([np.asarray(row, dtype=np.float64).reshape(-1) for row in assets])


def _holdings_metrics(ledger: pd.DataFrame) -> dict[str, float]:
    if ledger.empty:
        return {
            "avg_cash_weight": 0.0,
            "avg_holdings": 0.0,
            "avg_top1_weight": 0.0,
            "avg_top5_weight": 0.0,
            "avg_top10_weight": 0.0,
            "effective_holdings": 0.0,
            "zero_stock_days": 0.0,
        }

    weights_assets = _parse_weights_assets(ledger["weights_assets"])
    weights_cash = ledger["weights_cash"].to_numpy(dtype=np.float64)

    if weights_assets.size == 0:
        return {
            "avg_cash_weight": float(np.mean(weights_cash)) if weights_cash.size else 0.0,
            "avg_holdings": 0.0,
            "avg_top1_weight": 0.0,
            "avg_top5_weight": 0.0,
            "avg_top10_weight": 0.0,
            "effective_holdings": 0.0,
            "zero_stock_days": float(len(ledger)),
        }

    mask = weights_assets > 1e-9
    avg_holdings = float(np.mean(mask.sum(axis=1)))

    sorted_weights = np.sort(weights_assets, axis=1)
    top1 = sorted_weights[:, -1]
    top5 = sorted_weights[:, -5:].sum(axis=1) if weights_assets.shape[1] >= 5 else sorted_weights.sum(axis=1)
    top10 = (
        sorted_weights[:, -10:].sum(axis=1) if weights_assets.shape[1] >= 10 else sorted_weights.sum(axis=1)
    )

    sum_sq = np.sum(np.square(weights_assets), axis=1)
    effective = np.where(sum_sq > 1e-12, 1.0 / sum_sq, 0.0)

    zero_stock_days = float(np.sum(weights_assets.sum(axis=1) <= 1e-12))

    return {
        "avg_cash_weight": float(np.mean(weights_cash)) if weights_cash.size else 0.0,
        "avg_holdings": avg_holdings,
        "avg_top1_weight": float(np.mean(top1)),
        "avg_top5_weight": float(np.mean(top5)),
        "avg_top10_weight": float(np.mean(top10)),
        "effective_holdings": float(np.mean(effective)),
        "zero_stock_days": zero_stock_days,
    }


def _tracking_flag(tracking_error_pct: float) -> str:
    if tracking_error_pct > 25.0:
        return "veto"
    if tracking_error_pct > 10.0:
        return "warning"
    return "ok"


def _select_true_lean_candidates(local_df: pd.DataFrame) -> list[str]:
    grid_df = local_df[local_df["setting_id"] != "baseline"].copy()
    if grid_df.empty:
        return ["baseline"]

    best_sharpe = grid_df.sort_values("sharpe", ascending=False).iloc[0]["setting_id"]
    best_return = grid_df.sort_values("total_return", ascending=False).iloc[0]["setting_id"]

    grid_df["rank_sharpe"] = grid_df["sharpe"].rank(ascending=False, method="min")
    grid_df["rank_return"] = grid_df["total_return"].rank(ascending=False, method="min")
    grid_df["rank_dd"] = grid_df["max_drawdown"].rank(ascending=True, method="min")
    grid_df["rank_score"] = (grid_df["rank_sharpe"] + grid_df["rank_return"] + grid_df["rank_dd"]) / 3.0
    balanced = grid_df.sort_values("rank_score", ascending=True).iloc[0]["setting_id"]

    ordered = ["baseline", best_sharpe, balanced]
    unique = []
    for setting_id in ordered:
        if setting_id not in unique:
            unique.append(setting_id)

    if len(unique) < 3 and best_return not in unique:
        unique.append(best_return)
    return unique[:3]


def _resolve_latest_output_root() -> Path:
    for root in (Path("analysis/phase4/sensitivity"), Path("runs/sensitivity")):
        candidates = sorted(root.glob("exec_tuning_grid_*"))
        if candidates:
            latest = candidates[-1]
            if not latest.is_absolute():
                latest = (impl.PROJECT_ROOT / latest).resolve()
            return latest
    raise FileNotFoundError("No exec_tuning_grid_* directory found under analysis/phase4/sensitivity or runs/sensitivity.")


def _resolve_target_profile(best_models_report: Path) -> dict[str, Any]:
    profiles = impl._load_final_backtest_model_profiles(best_models_report, dry_run=False, max_tracks=4)
    for profile in profiles:
        if str(profile.get("model_id")) == TARGET_MODEL_ID:
            return profile
    raise RuntimeError(f"Target model_id not found: {TARGET_MODEL_ID}")


def _build_env_kwargs(
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    *,
    profile: dict[str, Any],
    k_live: int,
    band_weight: float,
    force_stock_exposure: float | None,
) -> dict[str, Any]:
    env_kwargs = impl._build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profile["logit_scale"]),
        cash_scale=float(profile["cash_scale"]),
        topk=int(k_live),
    )
    env_kwargs["band_weight"] = float(band_weight)
    env_kwargs["band_notional"] = 25.0
    env_kwargs["min_weight"] = 0.0
    env_kwargs["min_trade_notional"] = 25.0
    env_kwargs["force_stock_exposure"] = force_stock_exposure
    return env_kwargs


def _run_true_lean_setting(
    *,
    profile: dict[str, Any],
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    lean_cfg: dict[str, Any],
    runtime_state: dict[str, Any],
    start_idx: int,
    end_idx: int,
    trading_days_per_year: float,
    risk_free_rate: float,
    setting: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        profile=profile,
        k_live=int(setting["k_live"]),
        band_weight=float(setting["band_weight"]),
        force_stock_exposure=setting["force_stock_exposure"],
    )
    track_slug = impl._sanitize_track_token(profile["model_id"])
    track_dir = output_root / f"{track_slug}_{setting['setting_id']}_lean"
    track_dir.mkdir(parents=True, exist_ok=True)

    result = impl._run_single_final_backtest_track(
        track_id=f"{track_slug}_{setting['setting_id']}_lean",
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
    def _resolve_artifact(raw: Any, *, label: str) -> Path:
        if raw is None:
            raise FileNotFoundError(f"Missing artifact: {label}")
        path = Path(str(raw))
        if path.is_absolute() and path.exists():
            return path
        candidate = (result.report_path.parent / path).resolve()
        if candidate.exists():
            return candidate
        candidate = (impl.PROJECT_ROOT / path).resolve()
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Artifact for {label} does not exist: {path}")

    local_ledger_path = _resolve_artifact(artifacts.get("local_ledger"), label="local_ledger")
    lean_ledger_path = _resolve_artifact(artifacts.get("lean_ledger"), label="lean_ledger")
    local_ledger = read_ledger(local_ledger_path)
    lean_metrics = impl._compute_lean_track_metrics(
        lean_ledger_path=lean_ledger_path,
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
        min_trade_notional=25.0,
    )
    holdings = _holdings_metrics(local_ledger)
    tracking_error_pct = float(
        track_payload.get("tracking", {})
        .get("metrics", {})
        .get("max_abs_tracking_error_pct", 0.0)
    )

    return {
        "backend": "true_lean",
        "setting_id": setting["setting_id"],
        "force_stock_exposure": setting["force_stock_exposure"],
        "k_live": setting["k_live"],
        "band_weight": setting["band_weight"],
        "band_notional": 25.0,
        "min_weight": 0.0,
        "min_trade_notional": 25.0,
        "total_return": lean_metrics["total_return"],
        "cagr": lean_metrics["cagr"],
        "sharpe": lean_metrics["sharpe"],
        "sortino": lean_metrics["sortino"],
        "max_drawdown": lean_metrics["max_drawdown"],
        "volatility": lean_metrics["volatility"],
        "turnover": lean_metrics["turnover"],
        "total_fees": lean_metrics["total_fees_dollar"],
        **holdings,
        "tracking_error_pct": tracking_error_pct,
        "tracking_flag": _tracking_flag(tracking_error_pct),
        "track_report_path": str(result.report_path),
        "local_ledger_path": str(local_ledger_path),
        "lean_ledger_path": str(lean_ledger_path),
    }


def main() -> None:
    output_root = _resolve_latest_output_root()
    if not output_root.is_absolute():
        output_root = (impl.PROJECT_ROOT / output_root).resolve()
    local_csv = output_root / "execution_tuning_local.csv"
    if not local_csv.exists():
        raise FileNotFoundError(f"Missing local CSV: {local_csv}")

    local_df = pd.read_csv(local_csv)
    candidates = _select_true_lean_candidates(local_df)
    candidate_settings = []
    for setting_id in candidates:
        row = local_df[local_df["setting_id"] == setting_id].iloc[0].to_dict()
        candidate_settings.append(
            {
                "setting_id": setting_id,
                "force_stock_exposure": None if pd.isna(row.get("force_stock_exposure")) else float(row["force_stock_exposure"]),
                "k_live": int(row["k_live"]),
                "band_weight": float(row["band_weight"]),
            },
        )

    config_path = Path("conf/train/phase4_four_track_lean_final_real.yaml")
    config = impl._load_config(str(config_path))
    impl._resolve_run_mode(config, dry_run=False)

    env_cfg = dict(config.get("env", {}))
    lean_cfg = dict(config.get("lean", {}))
    phase_cfg = dict(config.get("four_track_final_real", {}))
    input_cfg = dict(config.get("input", {}))

    lean_cfg.setdefault("dotnet_path", "/root/.dotnet/dotnet")
    os.environ["PATH"] = f"/root/.dotnet:{os.environ.get('PATH', '')}"
    os.environ["PYTHONNET_PYDLL"] = "/root/autodl-tmp/Quantitative-Trading/.phase3-py311/lib/libpython3.11.so"

    best_models_report = impl._resolve_best_models_report_path(input_cfg)

    profile = _resolve_target_profile(best_models_report)
    tiny_paths, dataset_holder = impl._resolve_dataset_paths(env_cfg, prefix="execution_tuning_grid_resume_")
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

    trading_days_per_year = float(phase_cfg.get("trading_days_per_year", 252.0))
    risk_free_rate = float(phase_cfg.get("risk_free_rate", 0.0))

    runtime_state = impl._assert_real_lean_runtime_available(
        lean_cfg=lean_cfg,
        stage_name="execution_tuning_grid_resume",
    )
    impl._assert_real_stage_no_proxy_backend(
        stage_name="execution_tuning_grid_resume",
        execution_mode=str(runtime_state.get("execution_mode", "")),
    )

    true_rows = []
    try:
        for setting in candidate_settings:
            true_rows.append(
                _run_true_lean_setting(
                    profile=profile,
                    env_cfg=env_cfg,
                    tiny_paths=tiny_paths,
                    fee_schedule=fee_schedule,
                    lean_cfg=lean_cfg,
                    runtime_state=runtime_state,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    trading_days_per_year=trading_days_per_year,
                    risk_free_rate=risk_free_rate,
                    setting=setting,
                    output_root=output_root,
                ),
            )
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    true_df = pd.DataFrame(true_rows)
    true_csv = output_root / "execution_tuning_true_lean.csv"
    true_json = output_root / "execution_tuning_true_lean.json"
    true_df.to_csv(true_csv, index=False)
    true_df.to_json(true_json, orient="records", indent=2)

    print(json.dumps({"output_root": str(output_root), "true_lean_csv": str(true_csv), "candidates": candidates}, indent=2))


if __name__ == "__main__":
    main()
