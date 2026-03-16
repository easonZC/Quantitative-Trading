#!/usr/bin/env python3
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import train_impl as impl
from scripts.experiments.phase4_analysis_paths import resolve_phase4_sensitivity_run_dir
from scripts.experiments.phase4_experiment_helpers import (
    build_execution_env_kwargs,
    build_phase4_track_row,
    compute_holdings_summary,
    configure_true_lean_process_env,
    require_real_lean_runtime,
    resolve_phase4_eval_window,
    resolve_target_profile,
    run_phase4_track,
)


def _resolve_target_profile(best_models_report: Path, model_id: str) -> dict[str, Any]:
    return resolve_target_profile(best_models_report, model_id=model_id)


def _build_env_kwargs(
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    *,
    profile: dict[str, Any],
    force_stock_exposure: float | None,
) -> dict[str, Any]:
    return build_execution_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        profile=profile,
        topk=8,
        force_stock_exposure=force_stock_exposure,
    )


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
    track = run_phase4_track(
        profile=profile,
        env_kwargs=env_kwargs,
        fee_schedule=fee_schedule,
        start_idx=start_idx,
        end_idx=end_idx,
        output_root=output_root,
        track_token=f"{setting_name}_local",
        manifest={},
        use_true_lean=False,
    )
    local_ledger = pd.read_parquet(track.local_ledger_path)
    holdings = compute_holdings_summary(local_ledger)
    total_fees = float(local_ledger["costs_total"].sum()) if "costs_total" in local_ledger else 0.0

    metrics = dict(track.track_payload.get("metrics", {}))

    return build_phase4_track_row(
        base_fields={
            "backend": "local_replay",
            "setting": setting_name,
            "model_id": profile["model_id"],
            "force_stock_exposure": "" if force_stock_exposure is None else float(force_stock_exposure),
        },
        metrics={
            "total_return": float(metrics.get("total_return", 0.0)),
            "cagr": float(metrics.get("cagr", 0.0)),
            "sharpe": float(metrics.get("sharpe", 0.0)),
            "sortino": float(metrics.get("sortino", 0.0)),
            "max_drawdown": float(metrics.get("max_drawdown", 0.0)),
            "volatility": float(metrics.get("annualized_volatility", 0.0)),
            "turnover": float(metrics.get("avg_turnover_ratio", 0.0)),
            "total_fees": total_fees,
        },
        holdings=holdings,
        track=track,
    )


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
    track = run_phase4_track(
        profile=profile,
        env_kwargs=env_kwargs,
        fee_schedule=fee_schedule,
        start_idx=start_idx,
        end_idx=end_idx,
        output_root=output_root,
        track_token=f"{setting_name}_lean",
        manifest={},
        lean_cfg=lean_cfg,
        lean_runtime_state=runtime_state,
        use_true_lean=True,
    )
    local_ledger = pd.read_parquet(track.local_ledger_path)
    holdings = compute_holdings_summary(local_ledger)

    lean_metrics = impl._compute_lean_track_metrics(
        lean_ledger_path=track.lean_ledger_path,
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
        min_trade_notional=float(env_kwargs["min_trade_notional"]),
    )

    return build_phase4_track_row(
        base_fields={
            "backend": "true_lean",
            "setting": setting_name,
            "model_id": profile["model_id"],
            "force_stock_exposure": "" if force_stock_exposure is None else float(force_stock_exposure),
        },
        metrics={
            "total_return": float(lean_metrics.get("total_return", 0.0)),
            "cagr": float(lean_metrics.get("cagr", 0.0)),
            "sharpe": float(lean_metrics.get("sharpe", 0.0)),
            "sortino": float(lean_metrics.get("sortino", 0.0)),
            "max_drawdown": float(lean_metrics.get("max_drawdown", 0.0)),
            "volatility": float(lean_metrics.get("volatility", 0.0)),
            "turnover": float(lean_metrics.get("turnover", 0.0)),
            "total_fees": float(lean_metrics.get("total_fees_dollar", 0.0)),
        },
        holdings=holdings,
        track=track,
        include_lean_ledger_path=True,
    )


def main() -> None:
    config_path = Path("conf/train/phase4_four_track_lean_final_real.yaml")
    config = impl._load_config(str(config_path))
    impl._resolve_run_mode(config, dry_run=False)

    input_cfg = dict(config.get("input", {}))
    env_cfg = dict(config.get("env", {}))
    lean_cfg = dict(config.get("lean", {}))
    phase_cfg = dict(config.get("four_track_final_real", {}))

    configure_true_lean_process_env(lean_cfg)

    best_models_report = impl._resolve_best_models_report_path(input_cfg)

    target_model_id = "diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql"
    profile = _resolve_target_profile(best_models_report, target_model_id)

    tiny_paths, dataset_holder = impl._resolve_dataset_paths(env_cfg, prefix="force_exposure_experiment_")
    fee_schedule = impl._build_fee_schedule_from_env_cfg(env_cfg)

    start_idx, end_idx, _, _ = resolve_phase4_eval_window(
        env_cfg,
        tiny_paths,
        fee_schedule,
        profile=profile,
        phase_cfg=phase_cfg,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_root = resolve_phase4_sensitivity_run_dir(f"force_exposure_{run_id}")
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

        runtime_state = require_real_lean_runtime(
            lean_cfg,
            stage_name="force_exposure_experiment",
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
