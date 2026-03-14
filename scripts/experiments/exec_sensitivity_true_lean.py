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
    resolve_target_profiles,
    run_phase4_track,
)


def main() -> None:
    config_path = Path("conf/train/phase4_four_track_lean_final_real.yaml")
    config = impl._load_config(str(config_path))
    impl._resolve_run_mode(config, dry_run=False)

    input_cfg = dict(config.get("input", {}))
    env_cfg = dict(config.get("env", {}))
    lean_cfg = dict(config.get("lean", {}))
    run_cfg = dict(config.get("run", {}))
    phase_cfg = dict(config.get("four_track_final_real", {}))

    configure_true_lean_process_env(lean_cfg)

    best_models_report = impl._resolve_best_models_report_path(input_cfg)

    profiles = resolve_target_profiles(
        best_models_report,
        model_ids=[
            "diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql",
            "non_diffusion_r2_PatchTST-Attn-EntmaxHard_sac",
        ],
    )

    tiny_paths, dataset_holder = impl._resolve_dataset_paths(env_cfg, prefix="exec_sensitivity_true_lean_")
    fee_schedule = impl._build_fee_schedule_from_env_cfg(env_cfg)

    start_idx, end_idx, resolved_start, resolved_end = resolve_phase4_eval_window(
        env_cfg,
        tiny_paths,
        fee_schedule,
        profile=profiles[0],
        phase_cfg=phase_cfg,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_root = resolve_phase4_sensitivity_run_dir(f"exec_limits_{run_id}_lean")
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

    runtime_state = require_real_lean_runtime(
        lean_cfg,
        stage_name="exec_sensitivity_true_lean",
    )

    settings = [
        ("A_baseline", dict(k_live=8, band_weight=0.005, band_notional=25.0, min_weight=0.0, min_trade_notional=25.0)),
        ("C_permissive", dict(k_live=8, band_weight=0.0, band_notional=0.0, min_weight=0.0, min_trade_notional=0.0)),
    ]

    rows: list[dict[str, Any]] = []
    try:
        for profile in profiles:
            for setting_name, setting in settings:
                env_kwargs = build_execution_env_kwargs(
                    env_cfg,
                    tiny_paths,
                    fee_schedule,
                    profile=profile,
                    topk=int(setting["k_live"]),
                    band_weight=float(setting["band_weight"]),
                    band_notional=float(setting["band_notional"]),
                    min_weight=float(setting["min_weight"]),
                    min_trade_notional=float(setting["min_trade_notional"]),
                )

                track = run_phase4_track(
                    profile=profile,
                    env_kwargs=env_kwargs,
                    fee_schedule=fee_schedule,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    output_root=output_root,
                    track_token=f"{setting_name}_lean",
                    manifest=manifest,
                    lean_cfg=lean_cfg,
                    lean_runtime_state=runtime_state,
                    use_true_lean=True,
                )

                lean_metrics = impl._compute_lean_track_metrics(
                    lean_ledger_path=track.lean_ledger_path,
                    trading_days_per_year=float(phase_cfg.get("trading_days_per_year", 252.0)),
                    risk_free_rate=float(phase_cfg.get("risk_free_rate", 0.0)),
                    min_trade_notional=float(setting["min_trade_notional"]),
                )

                local_ledger = pd.read_parquet(track.local_ledger_path)
                holdings = compute_holdings_summary(local_ledger)

                rows.append(
                    build_phase4_track_row(
                        base_fields={
                            "setting": setting_name,
                            "model_id": profile["model_id"],
                            "k_live": setting["k_live"],
                            "band_weight": setting["band_weight"],
                            "band_notional": setting["band_notional"],
                            "min_weight": setting["min_weight"],
                            "min_trade_notional": setting["min_trade_notional"],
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
                    ),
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
