from __future__ import annotations

"""Canonical Phase 4 local physical friction calibration orchestration implementation."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.pipeline.phase4.facade import (
    _build_phase4_friction_per_model_results,
    _build_phase4_friction_report_payload,
)
from src.pipeline.phase4.profile_loading import (
    _load_calibration_model_profiles,
    _resolve_best_models_report_path,
)
from src.pipeline.phase4.runtime_helpers import (
    PROJECT_ROOT,
    _append_local_deps,
    _build_env_kwargs,
    _build_fee_schedule_from_env_cfg,
    _build_run_manifest,
    _parse_calendar_date,
    _resolve_dataset_paths,
    _resolve_eval_window_indices,
    _set_seed,
)
from src.pipeline.phase4.selection_helpers import (
    build_friction_candidates,
    select_friction_best_candidate,
)
from src.pipeline.phase4.trial_runners import _run_single_friction_trial



def run_physical_friction_calibration(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.envs import StockEnv

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)

    env_cfg = dict(config.get("env", {}))
    calib_cfg = dict(config.get("calibration", {}))
    run_cfg = dict(config.get("run", {}))
    input_cfg = dict(config.get("input", {}))

    if dry_run and bool(calib_cfg.get("dry_run_use_tiny_data", True)):
        env_cfg["use_tiny_data"] = True
        env_cfg["tiny_days"] = int(calib_cfg.get("dry_run_tiny_days", env_cfg.get("tiny_days", 120)))
        env_cfg["tiny_start_date"] = str(calib_cfg.get("dry_run_tiny_start_date", "2023-01-03"))

    start_date = _parse_calendar_date(
        calib_cfg.get("val_start_date", "2023-01-03"),
        field_name="calibration.val_start_date",
    )
    end_date = _parse_calendar_date(
        calib_cfg.get("val_end_date", "2023-12-29"),
        field_name="calibration.val_end_date",
    )
    if end_date >= pd.Timestamp("2024-01-01"):
        raise ValueError(
            "Phase 4.2 calibration must use a pre-2024 validation window; "
            f"got val_end_date={end_date.date()}",
        )

    k_live_values = [int(v) for v in calib_cfg.get("k_live_grid", [8, 10, 12, 15, 18])]
    rebalance_bands = list(
        calib_cfg.get(
            "rebalance_band_grid",
            [
                {"band_weight": 0.005, "band_notional": 25.0},
                {"band_weight": 0.01, "band_notional": 50.0},
                {"band_weight": 0.015, "band_notional": 75.0},
            ],
        ),
    )
    min_weight_values = [float(v) for v in calib_cfg.get("min_weight_grid", [0.0, 0.005, 0.01])]
    min_trade_notional_values = [
        float(v) for v in calib_cfg.get("min_trade_notional_grid", [0.0, 25.0, 50.0])
    ]
    candidates = build_friction_candidates(
        k_live_values=k_live_values,
        rebalance_bands=rebalance_bands,
        min_weight_values=min_weight_values,
        min_trade_notional_values=min_trade_notional_values,
    )
    if dry_run:
        max_candidates = max(1, int(calib_cfg.get("dry_run_max_candidates", 4)))
        candidates = candidates[:max_candidates]
    if not candidates:
        raise ValueError("No friction candidates were generated from calibration grid.")

    report_path = _resolve_best_models_report_path(input_cfg)
    profiles = _load_calibration_model_profiles(
        report_path,
        dry_run=dry_run,
        max_models=int(calib_cfg.get("dry_run_max_models", 2)),
    )

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="friction_calibration_",
    )
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)

    probe_env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profiles[0]["logit_scale"]),
        cash_scale=float(profiles[0]["cash_scale"]),
        topk=int(candidates[0].k_live),
    )

    probe_env = StockEnv(**probe_env_kwargs)
    try:
        calendar = probe_env.calendar
        start_idx, end_idx = _resolve_eval_window_indices(
            calendar=calendar,
            start_date=start_date,
            end_date=end_date,
        )
    finally:
        probe_env.close()

    max_steps = None
    if dry_run:
        max_steps = int(calib_cfg.get("dry_run_max_steps", 40))

    results: list[Any] = []
    try:
        for candidate in candidates:
            for profile in profiles:
                env_kwargs = _build_env_kwargs(
                    env_cfg,
                    tiny_paths,
                    fee_schedule,
                    logit_scale=float(profile["logit_scale"]),
                    cash_scale=float(profile["cash_scale"]),
                    topk=int(candidate.k_live),
                )
                env_kwargs["band_weight"] = float(candidate.band_weight)
                env_kwargs["band_notional"] = float(candidate.band_notional)
                env_kwargs["min_weight"] = float(candidate.min_weight)
                env_kwargs["min_trade_notional"] = float(candidate.min_trade_notional)

                trial = _run_single_friction_trial(
                    env_kwargs=env_kwargs,
                    profile=profile,
                    candidate=candidate,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    max_steps=max_steps,
                )
                results.append(trial)
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    objective_cfg = dict(calib_cfg.get("objective", {}))
    order_weight = float(objective_cfg.get("order_weight", 0.05))
    failure_weight = float(objective_cfg.get("failure_weight", 1.0))
    best_candidate, aggregate_results = select_friction_best_candidate(
        results,
        order_weight=order_weight,
        failure_weight=failure_weight,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/friction_calibration")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    data_version = str(run_cfg.get("data_version", "sp100_adj_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_friction_calibration",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
        start_date=start_date,
        end_date=end_date,
    )

    per_model_payload = _build_phase4_friction_per_model_results(results)

    report_payload = _build_phase4_friction_report_payload(
        manifest=manifest,
        dry_run=bool(dry_run),
        source_best_models_report=str(report_path),
        start_date=str(start_date.date()),
        end_date=str(end_date.date()),
        start_index=int(start_idx),
        end_index=int(end_idx),
        max_steps=max_steps,
        order_weight=order_weight,
        failure_weight=failure_weight,
        candidate_grid_size=int(len(candidates)),
        model_profiles=profiles,
        best_candidate=best_candidate,
        aggregate_results=aggregate_results,
        per_model_results=per_model_payload,
    )

    report_file = run_dir / "friction_calibration_report.json"
    with report_file.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    pd.DataFrame(aggregate_results).to_csv(run_dir / "friction_calibration_aggregate.csv", index=False)
    pd.DataFrame(per_model_payload).to_csv(run_dir / "friction_calibration_per_model.csv", index=False)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    print(
        "FRICTION_CALIBRATION "
        f"candidates={len(candidates)} "
        f"models={len(profiles)} "
        f"best_k_live={int(best_candidate['k_live'])} "
        f"best_band_weight={float(best_candidate['band_weight']):.6f} "
        f"best_band_notional={float(best_candidate['band_notional']):.2f} "
        f"best_min_weight={float(best_candidate.get('min_weight', 0.0)):.6f} "
        f"best_min_trade_notional={float(best_candidate.get('min_trade_notional', 0.0)):.2f} "
        f"avg_orders_per_day={float(best_candidate['avg_orders_per_day']):.4f} "
        f"execution_failure_rate={float(best_candidate['execution_failure_rate']):.6f} "
        f"score={float(best_candidate['score']):.6f} "
        f"report={report_file}",
    )
