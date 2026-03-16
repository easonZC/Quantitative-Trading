from __future__ import annotations

"""Canonical Phase 4 REAL LEAN sanity orchestration implementation."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.canonical_layers import write_experiment_phase_index, write_experiment_run_metadata
from src.pipeline.phase4.facade import (
    _assert_real_lean_runtime_available,
    _assert_real_stage_no_proxy_backend,
    _build_phase4_lean_sanity_model_report_payload,
    _build_phase4_lean_sanity_model_result_payload,
    _build_phase4_lean_sanity_real_report_payload,
    _compute_lean_sanity_real_metrics,
    _sanitize_track_token,
)
from src.pipeline.phase4.profile_loading import (
    _load_final_backtest_model_profiles,
    _resolve_best_models_report_path,
    _resolve_profile_best_model_path,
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
    _resolve_run_mode,
    _set_seed,
)
from src.pipeline.phase4.trial_runners import _run_single_final_backtest_track


def run_phase4_lean_sanity_real(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.envs import StockEnv
    from src.metrics import read_ledger

    if dry_run:
        raise ValueError("phase4_lean_sanity_real forbids --dry-run; run REAL only.")

    runtime_mode = _resolve_run_mode(config, dry_run=bool(dry_run))
    if runtime_mode != "REAL":
        raise ValueError("phase4_lean_sanity_real requires run_mode=REAL and env.use_tiny_data=false.")

    seed = int(config.get("seed", 20260304))
    _set_seed(seed)

    input_cfg = dict(config.get("input", {}))
    env_cfg = dict(config.get("env", {}))
    sanity_cfg = dict(config.get("lean_sanity_real", {}))
    lean_cfg = dict(config.get("lean", {}))
    run_cfg = dict(config.get("run", {}))

    start_date = _parse_calendar_date(
        sanity_cfg.get("start_date", "2024-01-01"),
        field_name="lean_sanity_real.start_date",
    )
    end_date = _parse_calendar_date(
        sanity_cfg.get("end_date", "2024-03-29"),
        field_name="lean_sanity_real.end_date",
    )
    if end_date < start_date:
        raise ValueError(
            "lean_sanity_real.end_date must be >= lean_sanity_real.start_date; "
            f"got start={start_date.date()} end={end_date.date()}",
        )

    max_steps_raw = sanity_cfg.get("max_steps")
    max_steps = None if max_steps_raw is None else int(max_steps_raw)
    if max_steps is not None and max_steps <= 0:
        raise ValueError(f"lean_sanity_real.max_steps must be positive when set, got {max_steps}.")

    threshold_raw = float(
        sanity_cfg.get(
            "max_equity_tracking_error_pct",
            sanity_cfg.get("max_tracking_error_pct", 10.0),
        ),
    )
    threshold_ratio = threshold_raw / 100.0 if threshold_raw > 1.0 else threshold_raw
    threshold_pct = float(threshold_ratio * 100.0)
    if threshold_ratio <= 0.0:
        raise ValueError(
            "lean_sanity_real.max_equity_tracking_error_pct must be > 0 "
            f"(or ratio > 0), got {threshold_raw}.",
        )

    best_models_report = _resolve_best_models_report_path(input_cfg)
    if not best_models_report.exists():
        raise FileNotFoundError(f"best_models report not found: {best_models_report}")

    with best_models_report.open("r", encoding="utf-8") as fp:
        best_models_payload = json.load(fp) or {}
    selected_models = best_models_payload.get("selected_models", [])
    if not isinstance(selected_models, list):
        raise RuntimeError(f"Invalid selected_models in {best_models_report}; expected list.")
    if len(selected_models) != 4:
        raise RuntimeError(
            "Phase 5.8.1 requires exactly 4 selected models "
            f"(Top-2 diffusion + Top-2 non-diffusion), got {len(selected_models)}.",
        )

    source_manifest = best_models_payload.get("manifest", {})
    source_run_mode = str(
        source_manifest.get("run_mode", ""),
    ).strip().upper()
    if source_run_mode != "REAL":
        raise ValueError(
            "phase4_lean_sanity_real requires best_models_report manifest.run_mode=REAL; "
            f"got {source_run_mode or '<missing>'}.",
        )

    group_counts = {"diffusion": 0, "non_diffusion": 0}
    for item in selected_models:
        group = str(item.get("group", "")).strip().lower()
        if group in group_counts:
            group_counts[group] += 1
    if group_counts["diffusion"] != 2 or group_counts["non_diffusion"] != 2:
        raise RuntimeError(
            "Phase 5.8.1 requires Top-2 diffusion + Top-2 non-diffusion; "
            f"got diffusion={group_counts['diffusion']}, "
            f"non_diffusion={group_counts['non_diffusion']}.",
        )

    profiles = _load_final_backtest_model_profiles(
        best_models_report,
        dry_run=False,
        max_tracks=4,
    )
    if len(profiles) != 4:
        raise RuntimeError(
            "Phase 5.8.1 requires 4 model profiles from best_models_report; "
            f"got {len(profiles)}.",
        )

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="phase4_lean_sanity_real_",
    )
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)

    probe_topk_raw = profiles[0].get("profile_topk", env_cfg.get("topk", 15))
    probe_topk = None if probe_topk_raw is None else int(probe_topk_raw)
    probe_env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profiles[0]["logit_scale"]),
        cash_scale=float(profiles[0]["cash_scale"]),
        topk=probe_topk,
    )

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
        model_signature="phase4_lean_sanity_real",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=False,
        start_date=resolved_start_date,
        end_date=resolved_end_date,
        run_mode="REAL",
    )

    runtime_state = _assert_real_lean_runtime_available(
        lean_cfg=lean_cfg,
        stage_name="phase4_lean_sanity_real",
    )
    _assert_real_stage_no_proxy_backend(
        stage_name="phase4_lean_sanity_real",
        execution_mode=str(runtime_state.get("execution_mode", "")),
    )

    model_results: list[dict[str, Any]] = []
    failed_models: list[dict[str, Any]] = []
    try:
        for idx, profile in enumerate(profiles, start=1):
            profile_topk_raw = profile.get("profile_topk", env_cfg.get("topk", 15))
            profile_topk = None if profile_topk_raw is None else int(profile_topk_raw)
            env_kwargs = _build_env_kwargs(
                env_cfg,
                tiny_paths,
                fee_schedule,
                logit_scale=float(profile["logit_scale"]),
                cash_scale=float(profile["cash_scale"]),
                topk=profile_topk,
            )

            track_id = f"model_{idx:02d}"
            track_slug = _sanitize_track_token(str(profile["model_id"]))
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
                tracking_threshold_pct=threshold_pct,
                track_dir=track_dir,
                manifest=manifest,
                lean_cfg=lean_cfg,
                lean_runtime_state=runtime_state,
                use_true_lean=True,
            )

            with result.report_path.open("r", encoding="utf-8") as fp:
                track_payload = json.load(fp) or {}
            artifacts = dict(track_payload.get("artifacts", {}))

            local_ledger_path = Path(str(artifacts.get("local_ledger", "")))
            lean_ledger_path = Path(str(artifacts.get("lean_ledger", "")))
            if not local_ledger_path.exists() or not lean_ledger_path.exists():
                raise RuntimeError(
                    "LEAN sanity REAL missing ledger artifacts for "
                    f"{profile['model_id']}: local={local_ledger_path}, lean={lean_ledger_path}",
                )

            local_ledger = read_ledger(local_ledger_path)
            lean_ledger = read_ledger(lean_ledger_path)
            sanity_metrics = _compute_lean_sanity_real_metrics(
                local_ledger=local_ledger,
                lean_ledger=lean_ledger,
            )
            equity_tracking_error = float(sanity_metrics["equity_tracking_error"])
            passed = bool(equity_tracking_error < threshold_ratio)

            best_model_path = _resolve_profile_best_model_path(profile)
            sanity_report_payload = _build_phase4_lean_sanity_model_report_payload(
                manifest=manifest,
                model_id=str(profile["model_id"]),
                best_model_path=str(best_model_path),
                source_checkpoint_path=profile.get("source_checkpoint_path"),
                git_sha=str(manifest.get("git_sha", "unknown")),
                threshold_ratio=float(threshold_ratio),
                threshold_pct=float(threshold_pct),
                sanity_metrics=sanity_metrics,
                legacy_max_abs_tracking_error_pct=float(result.tracking_error_pct),
                passed=bool(passed),
                artifacts=artifacts,
                track_report_path=str(result.report_path),
            )
            sanity_report_path = track_dir / "sanity_report.json"
            with sanity_report_path.open("w", encoding="utf-8") as fp:
                json.dump(sanity_report_payload, fp, ensure_ascii=True, indent=2)

            model_result = _build_phase4_lean_sanity_model_result_payload(
                track_id=track_id,
                model_id=str(profile["model_id"]),
                variant=str(profile["variant"]),
                algorithm=str(profile["algorithm"]),
                best_model_path=str(best_model_path),
                source_checkpoint_path=profile.get("source_checkpoint_path"),
                equity_tracking_error=float(equity_tracking_error),
                equity_tracking_error_pct=float(sanity_metrics["equity_tracking_error_pct"]),
                turnover_diff=float(sanity_metrics["turnover_diff"]),
                cost_diff=float(sanity_metrics["cost_diff"]),
                passed=bool(passed),
                sanity_report_path=str(sanity_report_path),
                artifacts=artifacts,
            )
            model_results.append(model_result)

            if not passed:
                failed_models.append(model_result)

            print(
                "LEAN_SANITY_REAL_MODEL "
                f"model_id={profile['model_id']} "
                f"equity_tracking_error_pct={float(sanity_metrics['equity_tracking_error_pct']):.6f} "
                f"turnover_diff={float(sanity_metrics['turnover_diff']):.6f} "
                f"cost_diff={float(sanity_metrics['cost_diff']):.6f} "
                f"passed={passed} "
                f"report={sanity_report_path}",
            )
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    report_payload = _build_phase4_lean_sanity_real_report_payload(
        manifest=manifest,
        source_best_models_report=str(best_models_report),
        source_best_models_run_mode=source_run_mode,
        resolved_start_date=str(resolved_start_date),
        resolved_end_date=str(resolved_end_date),
        start_index=int(start_idx),
        end_index=int(end_idx),
        max_steps=max_steps,
        threshold_ratio=float(threshold_ratio),
        threshold_pct=float(threshold_pct),
        lean_runtime=runtime_state,
        models=model_results,
        passed=bool(not failed_models),
    )

    report_path = run_dir / "lean_sanity_real_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    write_experiment_run_metadata(
        PROJECT_ROOT,
        phase="phase4",
        run_id=run_id,
        payload={
            "workflow": "lean_sanity_real",
            "status": "completed" if not failed_models else "failed_gate",
            "dry_run": False,
            "run_mode": str(manifest.get("run_mode", "")),
            "run_dir": str(run_dir),
            "primary_legacy_root": str(run_dir),
            "primary_report_path": str(report_path),
            "manifest_path": str(manifest_path),
            "lineage_anchors": {
                "source_best_models_report": str(best_models_report),
                "failed_models_count": int(len(failed_models)),
            },
        },
    )
    write_experiment_phase_index(
        PROJECT_ROOT,
        phase="phase4",
        payload={
            "current_stage": "lean_sanity",
            "lean_sanity_run_dir": str(run_dir),
            "lean_sanity_report_path": str(report_path),
            "manifest_path": str(manifest_path),
        },
    )

    print(
        "LEAN_SANITY_REAL "
        f"models={len(model_results)} "
        f"failed={len(failed_models)} "
        f"threshold_pct={threshold_pct:.6f} "
        f"report={report_path}",
    )

    if failed_models:
        failed_repr = ", ".join(
            f"{item['model_id']}:{item['equity_tracking_error_pct']:.4f}%"
            for item in failed_models
        )
        raise RuntimeError(
            "LEAN sanity REAL gate failed: "
            f"{failed_repr} (threshold={threshold_pct:.4f}%).",
        )
