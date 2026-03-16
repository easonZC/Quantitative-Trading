#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import train_impl as impl
from src.metrics import read_ledger
from scripts.experiments.phase4_analysis_paths import resolve_latest_exec_tuning_grid_root
from scripts.experiments.phase4_experiment_helpers import (
    build_execution_env_kwargs,
    build_phase4_track_row,
    compute_holdings_summary,
    configure_true_lean_process_env,
    require_real_lean_runtime,
    resolve_phase4_eval_window,
    resolve_target_profile,
    run_phase4_track,
    select_true_lean_candidates,
)


TARGET_MODEL_ID = "diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql"


def _resolve_latest_output_root() -> Path:
    output_root = resolve_latest_exec_tuning_grid_root()
    if not output_root.is_absolute():
        output_root = (impl.PROJECT_ROOT / output_root).resolve()
    return output_root


def _resolve_target_profile(best_models_report: Path) -> dict[str, Any]:
    return resolve_target_profile(best_models_report, model_id=TARGET_MODEL_ID)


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
    return build_execution_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        profile=profile,
        topk=int(k_live),
        band_weight=float(band_weight),
        force_stock_exposure=force_stock_exposure,
    )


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
    track = run_phase4_track(
        profile=profile,
        env_kwargs=env_kwargs,
        fee_schedule=fee_schedule,
        start_idx=start_idx,
        end_idx=end_idx,
        output_root=output_root,
        track_token=f"{setting['setting_id']}_lean",
        manifest={},
        lean_cfg=lean_cfg,
        lean_runtime_state=runtime_state,
        use_true_lean=True,
    )
    local_ledger = read_ledger(track.local_ledger_path)
    lean_metrics = impl._compute_lean_track_metrics(
        lean_ledger_path=track.lean_ledger_path,
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
        min_trade_notional=25.0,
    )
    holdings = compute_holdings_summary(local_ledger)
    return build_phase4_track_row(
        base_fields={
            "backend": "true_lean",
            "setting_id": setting["setting_id"],
            "force_stock_exposure": setting["force_stock_exposure"],
            "k_live": setting["k_live"],
            "band_weight": setting["band_weight"],
            "band_notional": 25.0,
            "min_weight": 0.0,
            "min_trade_notional": 25.0,
        },
        metrics={
            "total_return": lean_metrics["total_return"],
            "cagr": lean_metrics["cagr"],
            "sharpe": lean_metrics["sharpe"],
            "sortino": lean_metrics["sortino"],
            "max_drawdown": lean_metrics["max_drawdown"],
            "volatility": lean_metrics["volatility"],
            "turnover": lean_metrics["turnover"],
            "total_fees": lean_metrics["total_fees_dollar"],
        },
        holdings=holdings,
        track=track,
        include_lean_ledger_path=True,
    )


def _settings_from_local_df(local_df: pd.DataFrame) -> list[dict[str, Any]]:
    settings: list[dict[str, Any]] = []
    for _, row in local_df.iterrows():
        settings.append(
            {
                "setting_id": row["setting_id"],
                "force_stock_exposure": (
                    None if pd.isna(row.get("force_stock_exposure")) else float(row["force_stock_exposure"])
                ),
                "k_live": int(row["k_live"]),
                "band_weight": float(row["band_weight"]),
            },
        )
    return settings


def _all_settings_selector(local_df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return _settings_from_local_df(local_df), {}


def _candidate_settings_selector(local_df: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates = select_true_lean_candidates(local_df)
    local_rows = {str(row["setting_id"]): row for _, row in local_df.iterrows()}
    settings: list[dict[str, Any]] = []
    for setting_id in candidates:
        row = local_rows[setting_id]
        settings.append(
            {
                "setting_id": setting_id,
                "force_stock_exposure": (
                    None if pd.isna(row.get("force_stock_exposure")) else float(row["force_stock_exposure"])
                ),
                "k_live": int(row["k_live"]),
                "band_weight": float(row["band_weight"]),
            },
        )
    return settings, {"candidates": candidates}


def _run_execution_tuning_true_lean(
    *,
    dataset_prefix: str,
    stage_name: str,
    output_csv_name: str,
    output_json_name: str,
    settings_selector: Callable[[pd.DataFrame], tuple[list[dict[str, Any]], dict[str, Any]]],
) -> None:
    output_root = _resolve_latest_output_root()
    local_csv = output_root / "execution_tuning_local.csv"
    if not local_csv.exists():
        raise FileNotFoundError(f"Missing local CSV: {local_csv}")

    local_df = pd.read_csv(local_csv)
    settings, summary_extra = settings_selector(local_df)

    config_path = Path("conf/train/phase4_four_track_lean_final_real.yaml")
    config = impl._load_config(str(config_path))
    impl._resolve_run_mode(config, dry_run=False)

    env_cfg = dict(config.get("env", {}))
    lean_cfg = dict(config.get("lean", {}))
    phase_cfg = dict(config.get("four_track_final_real", {}))
    input_cfg = dict(config.get("input", {}))

    configure_true_lean_process_env(lean_cfg)

    best_models_report = impl._resolve_best_models_report_path(input_cfg)
    profile = _resolve_target_profile(best_models_report)
    tiny_paths, dataset_holder = impl._resolve_dataset_paths(env_cfg, prefix=dataset_prefix)
    fee_schedule = impl._build_fee_schedule_from_env_cfg(env_cfg)

    start_idx, end_idx, _, _ = resolve_phase4_eval_window(
        env_cfg,
        tiny_paths,
        fee_schedule,
        profile=profile,
        phase_cfg=phase_cfg,
    )

    trading_days_per_year = float(phase_cfg.get("trading_days_per_year", 252.0))
    risk_free_rate = float(phase_cfg.get("risk_free_rate", 0.0))
    runtime_state = require_real_lean_runtime(lean_cfg, stage_name=stage_name)

    true_rows: list[dict[str, Any]] = []
    try:
        for setting in settings:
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
    true_csv = output_root / output_csv_name
    true_json = output_root / output_json_name
    true_df.to_csv(true_csv, index=False)
    true_df.to_json(true_json, orient="records", indent=2)

    summary = {
        "output_root": str(output_root),
        "true_lean_csv": str(true_csv),
    }
    summary.update(summary_extra)
    print(json.dumps(summary, indent=2))


def run_execution_tuning_true_lean_full() -> None:
    _run_execution_tuning_true_lean(
        dataset_prefix="execution_tuning_grid_full_",
        stage_name="execution_tuning_grid_full",
        output_csv_name="execution_tuning_true_lean_full.csv",
        output_json_name="execution_tuning_true_lean_full.json",
        settings_selector=_all_settings_selector,
    )


def run_execution_tuning_true_lean_resume() -> None:
    _run_execution_tuning_true_lean(
        dataset_prefix="execution_tuning_grid_resume_",
        stage_name="execution_tuning_grid_resume",
        output_csv_name="execution_tuning_true_lean.csv",
        output_json_name="execution_tuning_true_lean.json",
        settings_selector=_candidate_settings_selector,
    )
