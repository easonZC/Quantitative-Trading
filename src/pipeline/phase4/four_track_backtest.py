from __future__ import annotations

"""Canonical Phase 4 four-track backtest orchestration implementation."""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.pipeline.phase4.facade import (
    _build_phase4_four_track_leaderboard_payload,
    _build_phase4_four_track_report_payload,
    _build_phase4_four_track_tracks_payload,
    _build_phase4_proxy_lean_runtime_payload,
    _resolve_friction_report_path,
    _sanitize_track_token,
)
from src.pipeline.phase4.profile_loading import (
    _load_final_backtest_model_profiles,
    _resolve_best_models_report_path,
)
from src.pipeline.phase4.result_types import FinalBacktestTrackResult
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
    extract_locked_friction_candidate,
    select_final_backtest_winner,
)
from src.pipeline.phase4.trial_runners import _run_single_final_backtest_track


def run_four_track_lean_final_backtest(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.envs import StockEnv

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)

    input_cfg = dict(config.get("input", {}))
    backtest_cfg = dict(config.get("backtest", {}))
    env_cfg = dict(config.get("env", {}))
    lean_cfg = dict(config.get("lean", {}))
    run_cfg = dict(config.get("run", {}))

    if dry_run and bool(backtest_cfg.get("dry_run_use_tiny_data", True)):
        env_cfg["use_tiny_data"] = True
        env_cfg["tiny_start_date"] = str(
            backtest_cfg.get("dry_run_tiny_start_date", env_cfg.get("tiny_start_date", "2023-01-03")),
        )
        env_cfg["tiny_days"] = int(backtest_cfg.get("dry_run_tiny_days", env_cfg.get("tiny_days", 320)))

    start_date = _parse_calendar_date(
        backtest_cfg.get("test_start_date", "2024-01-01"),
        field_name="backtest.test_start_date",
    )
    end_date = _parse_calendar_date(
        backtest_cfg.get("test_end_date", "2026-02-20"),
        field_name="backtest.test_end_date",
    )

    best_models_report = _resolve_best_models_report_path(input_cfg)
    profiles = _load_final_backtest_model_profiles(
        best_models_report,
        dry_run=dry_run,
        max_tracks=int(backtest_cfg.get("dry_run_max_tracks", 2)),
    )
    if not dry_run and len(profiles) > 4:
        profiles = profiles[:4]
    if not dry_run and len(profiles) < 4:
        raise RuntimeError(
            "Phase 4.3 requires four finalist models; "
            f"got {len(profiles)} model(s) from {best_models_report}",
        )

    friction_report_path = _resolve_friction_report_path(input_cfg)
    with friction_report_path.open("r", encoding="utf-8") as fp:
        friction_payload = json.load(fp) or {}
    locked_candidate = extract_locked_friction_candidate(friction_payload)
    k_live = int(locked_candidate["k_live"])
    band_weight = float(locked_candidate["band_weight"])
    band_notional = float(locked_candidate["band_notional"])
    min_weight_locked = locked_candidate.get("min_weight")
    min_trade_notional_locked = locked_candidate.get("min_trade_notional")
    min_weight = (
        float(env_cfg.get("min_weight", 0.0))
        if min_weight_locked is None
        else float(min_weight_locked)
    )
    min_trade_notional = (
        float(env_cfg.get("min_trade_notional", 0.0))
        if min_trade_notional_locked is None
        else float(min_trade_notional_locked)
    )

    threshold_raw = float(backtest_cfg.get("max_tracking_error_pct", 10.0))
    tracking_threshold_pct = threshold_raw * 100.0 if threshold_raw <= 1.0 else threshold_raw

    max_steps = backtest_cfg.get("max_steps")
    if dry_run:
        max_steps = int(backtest_cfg.get("dry_run_max_steps", 40))
    elif max_steps is not None:
        max_steps = int(max_steps)

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="four_track_lean_final_",
    )
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)

    probe_env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profiles[0]["logit_scale"]),
        cash_scale=float(profiles[0]["cash_scale"]),
        topk=k_live,
    )
    probe_env_kwargs["band_weight"] = band_weight
    probe_env_kwargs["band_notional"] = band_notional
    probe_env_kwargs["min_weight"] = min_weight
    probe_env_kwargs["min_trade_notional"] = min_trade_notional

    probe_env = StockEnv(**probe_env_kwargs)
    try:
        calendar = probe_env.calendar
        start_idx, end_idx = _resolve_eval_window_indices(
            calendar=calendar,
            start_date=start_date,
            end_date=end_date,
        )
        resolved_start_date = pd.Timestamp(calendar[start_idx]).date()
        resolved_end_date = pd.Timestamp(calendar[end_idx]).date()
    finally:
        probe_env.close()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/reports")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    data_version = str(run_cfg.get("data_version", "sp100_adj_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_four_track_lean_final_backtest",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
        start_date=resolved_start_date,
        end_date=resolved_end_date,
    )

    results: list[FinalBacktestTrackResult] = []
    track_profiles: dict[str, dict[str, Any]] = {}
    try:
        for idx, profile in enumerate(profiles, start=1):
            env_kwargs = _build_env_kwargs(
                env_cfg,
                tiny_paths,
                fee_schedule,
                logit_scale=float(profile["logit_scale"]),
                cash_scale=float(profile["cash_scale"]),
                topk=k_live,
            )
            env_kwargs["band_weight"] = band_weight
            env_kwargs["band_notional"] = band_notional
            env_kwargs["min_weight"] = min_weight
            env_kwargs["min_trade_notional"] = min_trade_notional

            track_id = f"track_{idx:02d}"
            track_slug = _sanitize_track_token(profile["model_id"])
            track_dir = run_dir / f"{track_id}_{track_slug}"
            track_dir.mkdir(parents=True, exist_ok=True)

            result = _run_single_final_backtest_track(
                track_id=track_id,
                profile=profile,
                env_kwargs=env_kwargs,
                fee_schedule=fee_schedule,
                start_idx=start_idx,
                end_idx=end_idx,
                max_steps=max_steps,
                tracking_threshold_pct=float(tracking_threshold_pct),
                track_dir=track_dir,
                manifest=manifest,
            )
            results.append(result)
            track_profiles[result.track_id] = dict(profile)
            print(
                "FOUR_TRACK_TRIAL "
                f"track={result.track_id} "
                f"model={result.model_id} "
                f"variant={result.variant} "
                f"algorithm={result.algorithm} "
                f"sharpe={result.sharpe:.6f} "
                f"total_return={result.total_return:.6f} "
                f"tracking_error_pct={result.tracking_error_pct:.6f} "
                f"report={result.report_path}",
            )
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    best_track, leaderboard = select_final_backtest_winner(results)

    lean_root = Path(lean_cfg.get("root_dir", "Lean"))
    if not lean_root.is_absolute():
        lean_root = PROJECT_ROOT / lean_root
    launcher_config = lean_root / "Launcher" / "config.json"
    launcher_dll = lean_root / "Launcher" / "bin" / "Release" / "QuantConnect.Lean.Launcher.dll"
    runtime_state = _build_phase4_proxy_lean_runtime_payload(
        lean_root=str(lean_root),
        launcher_config=str(launcher_config),
        launcher_config_exists=bool(launcher_config.exists()),
        launcher_dll=str(launcher_dll),
        launcher_dll_exists=bool(launcher_dll.exists()),
        dotnet_available=bool(shutil.which("dotnet")),
        execution_mode="proxy_ledger_replay",
    )

    tracks_payload = _build_phase4_four_track_tracks_payload(
        results,
        track_profiles=track_profiles,
    )

    leaderboard_payload = _build_phase4_four_track_leaderboard_payload(leaderboard)

    report_payload = _build_phase4_four_track_report_payload(
        manifest=manifest,
        dry_run=bool(dry_run),
        source_best_models_report=str(best_models_report),
        source_friction_report=str(friction_report_path),
        requested_start_date=str(start_date.date()),
        requested_end_date=str(end_date.date()),
        resolved_start_date=str(resolved_start_date),
        resolved_end_date=str(resolved_end_date),
        start_index=int(start_idx),
        end_index=int(end_idx),
        max_steps=max_steps,
        locked_execution_params=locked_candidate,
        tracking_threshold_pct=float(tracking_threshold_pct),
        lean_runtime=runtime_state,
        tracks=tracks_payload,
        leaderboard=leaderboard_payload,
    )

    report_path = run_dir / "four_track_final_backtest_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    pd.DataFrame(leaderboard_payload).to_csv(run_dir / "four_track_leaderboard.csv", index=False)
    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    failed_tracking = [item for item in results if not item.tracking_passed]
    print(
        "FOUR_TRACK_DONE "
        f"tracks={len(results)} "
        f"best_track={best_track.track_id} "
        f"best_model={best_track.model_id} "
        f"best_sharpe={best_track.sharpe:.6f} "
        f"best_total_return={best_track.total_return:.6f} "
        f"report={report_path}",
    )

    if failed_tracking:
        failed_ids = ", ".join(item.track_id for item in failed_tracking)
        raise RuntimeError(
            "Final four-track backtest tracking check failed for: "
            f"{failed_ids} (threshold_pct={tracking_threshold_pct:.6f})",
        )
