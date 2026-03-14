from __future__ import annotations

"""Canonical Phase 4 REAL four-track orchestration implementation."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.canonical_layers import (
    sync_promoted_artifact_metadata,
    write_experiment_phase_index,
    write_experiment_run_metadata,
)
from src.pipeline.phase4.facade import (
    _assert_real_lean_runtime_available,
    _assert_real_stage_no_proxy_backend,
    _build_phase4_final_lock_payload,
    _build_phase4_four_track_blind_artifacts,
    _build_phase4_four_track_real_rank_rows,
    _build_phase4_four_track_real_report_payload,
    _build_phase4_four_track_real_tracking_error_row,
    _build_phase4_four_track_real_tracks_payload,
    _build_phase4_ranked_leaderboard_payload,
    _compute_lean_track_metrics,
)
from src.pipeline.phase4.paths import (
    canonicalize_model_ids as _phase4_canonicalize_model_ids,
    enforce_phase4_single_run_lock as _phase4_enforce_single_run_lock,
    find_existing_phase4_final_lock as _phase4_find_existing_final_lock,
    resolve_artifact_path as _phase4_resolve_artifact_path,
    resolve_friction_report_path as _phase4_resolve_friction_report_path,
)
from src.pipeline.phase4.profile_loading import (
    _load_final_backtest_model_profiles,
    _resolve_best_models_report_path,
)
from src.pipeline.phase4.reporting import sanitize_track_token as _phase4_sanitize_track_token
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
    _resolve_run_mode,
    _set_seed,
)
from src.pipeline.phase4.selection_helpers import extract_locked_friction_candidate
from src.pipeline.phase4.trial_runners import _run_single_final_backtest_track


PHASE4_REAL_BLIND_START_DATE = "2024-01-01"
PHASE4_REAL_BLIND_END_DATE = "2026-02-20"


def _resolve_friction_report_path(input_cfg: dict[str, Any]) -> Path:
    return _phase4_resolve_friction_report_path(PROJECT_ROOT, input_cfg)


def _canonicalize_model_ids(model_ids: list[Any]) -> list[str]:
    return _phase4_canonicalize_model_ids(model_ids)


def _enforce_phase4_single_run_lock(
    *,
    reports_root: Path,
    start_date: str,
    end_date: str,
    model_ids: list[str],
    current_git_sha: str,
    current_data_version: str,
    rerun_reason: str,
) -> None:
    _phase4_enforce_single_run_lock(
        reports_root=reports_root,
        start_date=start_date,
        end_date=end_date,
        model_ids=model_ids,
        current_git_sha=current_git_sha,
        current_data_version=current_data_version,
        rerun_reason=rerun_reason,
    )


def _find_existing_phase4_final_lock(
    *,
    reports_root: Path,
    start_date: str,
    end_date: str,
    model_ids: list[str],
) -> tuple[Path, dict[str, Any]] | None:
    return _phase4_find_existing_final_lock(
        reports_root=reports_root,
        start_date=start_date,
        end_date=end_date,
        model_ids=model_ids,
    )


def _resolve_artifact_path(raw_path: Any, *, base_dir: Path, label: str) -> Path:
    return _phase4_resolve_artifact_path(raw_path, base_dir=base_dir, label=label)


def _sanitize_track_token(value: str) -> str:
    return _phase4_sanitize_track_token(value)


def run_phase4_four_track_lean_final_real(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.envs import StockEnv

    if dry_run:
        raise ValueError("phase4_four_track_lean_final_real forbids --dry-run; run REAL only.")

    runtime_mode = _resolve_run_mode(config, dry_run=bool(dry_run))
    if runtime_mode != "REAL":
        raise ValueError(
            "phase4_four_track_lean_final_real requires run_mode=REAL and env.use_tiny_data=false.",
        )

    seed = int(config.get("seed", 20260304))
    _set_seed(seed)

    input_cfg = dict(config.get("input", {}))
    env_cfg = dict(config.get("env", {}))
    lean_cfg = dict(config.get("lean", {}))
    run_cfg = dict(config.get("run", {}))
    phase_cfg = dict(config.get("four_track_final_real", {}))

    blind_start = _parse_calendar_date(
        phase_cfg.get("blind_start_date", PHASE4_REAL_BLIND_START_DATE),
        field_name="four_track_final_real.blind_start_date",
    )
    blind_end = _parse_calendar_date(
        phase_cfg.get("blind_end_date", PHASE4_REAL_BLIND_END_DATE),
        field_name="four_track_final_real.blind_end_date",
    )
    expected_start = _parse_calendar_date(
        PHASE4_REAL_BLIND_START_DATE,
        field_name="phase4_fixed_blind_start",
    )
    expected_end = _parse_calendar_date(
        PHASE4_REAL_BLIND_END_DATE,
        field_name="phase4_fixed_blind_end",
    )
    if blind_start != expected_start or blind_end != expected_end:
        raise ValueError(
            "phase4_four_track_lean_final_real requires fixed blind window "
            f"{PHASE4_REAL_BLIND_START_DATE}~{PHASE4_REAL_BLIND_END_DATE}.",
        )

    max_steps_raw = phase_cfg.get("max_steps")
    max_steps = None if max_steps_raw is None else int(max_steps_raw)
    if max_steps is not None and max_steps <= 0:
        raise ValueError(
            f"four_track_final_real.max_steps must be positive when set, got {max_steps}.",
        )

    warning_raw = float(
        phase_cfg.get(
            "tracking_error_warning_pct",
            phase_cfg.get("max_tracking_error_pct", 10.0),
        ),
    )
    warning_threshold_pct = warning_raw * 100.0 if warning_raw <= 1.0 else warning_raw
    veto_raw = float(phase_cfg.get("tracking_error_veto_pct", 25.0))
    veto_threshold_pct = veto_raw * 100.0 if veto_raw <= 1.0 else veto_raw
    if warning_threshold_pct <= 0.0 or veto_threshold_pct <= 0.0:
        raise ValueError(
            "four_track_final_real tracking_error thresholds must be > 0; "
            f"warning={warning_threshold_pct} veto={veto_threshold_pct}.",
        )
    if veto_threshold_pct < warning_threshold_pct:
        raise ValueError(
            "four_track_final_real veto threshold must be >= warning threshold; "
            f"warning={warning_threshold_pct} veto={veto_threshold_pct}.",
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
            "phase4_four_track_lean_final_real requires exactly 4 selected models "
            f"(Top-2 diffusion + Top-2 non-diffusion), got {len(selected_models)}.",
        )
    source_manifest = best_models_payload.get("manifest", {})
    source_run_mode = str(source_manifest.get("run_mode", "")).strip().upper()
    if source_run_mode != "REAL":
        raise ValueError(
            "phase4_four_track_lean_final_real requires best_models_report manifest.run_mode=REAL; "
            f"got {source_run_mode or '<missing>'}.",
        )
    group_counts = {"diffusion": 0, "non_diffusion": 0}
    for item in selected_models:
        group = str(item.get("group", "")).strip().lower()
        if group in group_counts:
            group_counts[group] += 1
    if group_counts["diffusion"] != 2 or group_counts["non_diffusion"] != 2:
        raise RuntimeError(
            "phase4_four_track_lean_final_real requires Top-2 diffusion + Top-2 non-diffusion; "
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
            "phase4_four_track_lean_final_real requires 4 model profiles from best_models_report; "
            f"got {len(profiles)}.",
        )
    model_ids = _canonicalize_model_ids([profile["model_id"] for profile in profiles])

    friction_report_path = _resolve_friction_report_path(input_cfg)
    with friction_report_path.open("r", encoding="utf-8") as fp:
        friction_payload = json.load(fp) or {}
    friction_manifest = friction_payload.get("manifest", {})
    if not isinstance(friction_manifest, dict):
        friction_manifest = {}
    friction_run_mode = str(friction_manifest.get("run_mode", "")).strip().upper()
    if friction_run_mode != "REAL":
        raise ValueError(
            "phase4_four_track_lean_final_real requires friction report manifest.run_mode=REAL; "
            f"got {friction_run_mode or '<missing>'}.",
        )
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

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="phase4_four_track_lean_final_real_",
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
            start_date=blind_start,
            end_date=blind_end,
        )
        resolved_start_date = pd.Timestamp(calendar[start_idx]).date()
        resolved_end_date = pd.Timestamp(calendar[end_idx]).date()
    finally:
        probe_env.close()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_root = Path(run_cfg.get("output_dir", "runs/reports"))
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    data_version = str(run_cfg.get("data_version", "sp100_adj_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_four_track_lean_final_real",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=False,
        start_date=resolved_start_date,
        end_date=resolved_end_date,
        run_mode="REAL",
    )

    runtime_state = _assert_real_lean_runtime_available(
        lean_cfg=lean_cfg,
        stage_name="phase4_four_track_lean_final_real",
    )
    _assert_real_stage_no_proxy_backend(
        stage_name="phase4_four_track_lean_final_real",
        execution_mode=str(runtime_state.get("execution_mode", "")),
    )

    _enforce_phase4_single_run_lock(
        reports_root=output_root,
        start_date=str(expected_start.date()),
        end_date=str(expected_end.date()),
        model_ids=model_ids,
        current_git_sha=str(manifest.get("git_sha", "unknown")),
        current_data_version=str(manifest.get("data_version", data_version)),
        rerun_reason=str(phase_cfg.get("rerun_reason", "")),
    )

    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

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
                tracking_threshold_pct=float(warning_threshold_pct),
                track_dir=track_dir,
                manifest=manifest,
                lean_cfg=lean_cfg,
                lean_runtime_state=runtime_state,
                use_true_lean=True,
            )
            results.append(result)
            track_profiles[result.track_id] = dict(profile)
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    trading_days_per_year = float(phase_cfg.get("trading_days_per_year", 252.0))
    risk_free_rate = float(phase_cfg.get("risk_free_rate", 0.0))
    lean_metrics_by_track: dict[str, dict[str, float]] = {}
    tracking_error_rows: list[dict[str, Any]] = []
    warning_tracks: list[str] = []
    veto_tracks: list[str] = []

    for item in results:
        with item.report_path.open("r", encoding="utf-8") as fp:
            track_payload = json.load(fp) or {}
        artifacts = dict(track_payload.get("artifacts", {}))
        lean_ledger_path = _resolve_artifact_path(
            artifacts.get("lean_ledger"),
            base_dir=item.report_path.parent,
            label="lean_ledger",
        )
        lean_metrics = _compute_lean_track_metrics(
            lean_ledger_path=lean_ledger_path,
            trading_days_per_year=trading_days_per_year,
            risk_free_rate=risk_free_rate,
            min_trade_notional=min_trade_notional,
        )
        lean_metrics_by_track[item.track_id] = lean_metrics

        tracking_error_pct = float(item.tracking_error_pct)
        if tracking_error_pct > veto_threshold_pct:
            flag = "veto"
            veto_tracks.append(item.track_id)
        elif tracking_error_pct > warning_threshold_pct:
            flag = "warning"
            warning_tracks.append(item.track_id)
        else:
            flag = "ok"

        tracking_error_rows.append(
            _build_phase4_four_track_real_tracking_error_row(
                item,
                flag=flag,
            ),
        )

        print(
            "FOUR_TRACK_REAL_TRIAL "
            f"track={item.track_id} "
            f"model={item.model_id} "
            f"variant={item.variant} "
            f"algorithm={item.algorithm} "
            f"lean_sharpe={lean_metrics['sharpe']:.6f} "
            f"lean_total_return={lean_metrics['total_return']:.6f} "
            f"tracking_error_pct={tracking_error_pct:.6f} "
            f"flag={flag} "
            f"report={item.report_path}",
        )

    if veto_tracks:
        veto_list = ", ".join(veto_tracks)
        raise RuntimeError(
            "Phase 5.8.3 tracking veto triggered (tracking_error_pct > veto_threshold): "
            f"{veto_list} (warning={warning_threshold_pct:.2f} veto={veto_threshold_pct:.2f}).",
        )

    tracking_error_flags = {row["track_id"]: row["flag"] for row in tracking_error_rows}

    lean_rank_rows = _build_phase4_four_track_real_rank_rows(
        results,
        lean_metrics_by_track=lean_metrics_by_track,
    )

    lean_rank_rows.sort(
        key=lambda row: (
            float(row["lean_sharpe"]),
            float(row["lean_total_return"]),
            -float(row["lean_max_drawdown"]),
            -float(row["execution_failure_rate"]),
        ),
        reverse=True,
    )
    best_track_id = lean_rank_rows[0]["track_id"]
    best_track = next(item for item in results if item.track_id == best_track_id)
    periods_cfg = phase_cfg.get("periods", [5, 20, 60, "YTD", "ALL"])
    periods = list(periods_cfg) if isinstance(periods_cfg, (list, tuple)) else [periods_cfg]
    artifact_payload = _build_phase4_four_track_blind_artifacts(
        run_dir=run_dir,
        best_track_report_path=best_track.report_path,
        periods=periods,
    )

    tracks_payload = _build_phase4_four_track_real_tracks_payload(
        results,
        track_profiles=track_profiles,
        lean_metrics_by_track=lean_metrics_by_track,
    )

    leaderboard_payload = _build_phase4_ranked_leaderboard_payload(lean_rank_rows)

    tracking_error_diagnostics = tracking_error_rows

    blind_report = _build_phase4_four_track_real_report_payload(
        manifest=manifest,
        source_best_models_report=str(best_models_report),
        source_best_models_run_mode=source_run_mode,
        source_friction_report=str(friction_report_path),
        source_friction_run_mode=friction_run_mode,
        requested_start_date=str(expected_start.date()),
        requested_end_date=str(expected_end.date()),
        resolved_start_date=str(resolved_start_date),
        resolved_end_date=str(resolved_end_date),
        start_index=int(start_idx),
        end_index=int(end_idx),
        max_steps=max_steps,
        warning_threshold_pct=float(warning_threshold_pct),
        veto_threshold_pct=float(veto_threshold_pct),
        model_ids=model_ids,
        git_sha=str(manifest.get("git_sha", "unknown")),
        k_live=int(k_live),
        band_weight=float(band_weight),
        band_notional=float(band_notional),
        min_weight=float(min_weight),
        min_trade_notional=float(min_trade_notional),
        locked_execution_params=locked_candidate,
        lean_runtime=runtime_state,
        tracks=tracks_payload,
        leaderboard=leaderboard_payload,
        tracking_error_diagnostics=tracking_error_diagnostics,
        best_track_id=str(best_track_id),
        tracking_error_flag=str(tracking_error_flags.get(best_track_id, "unknown")),
        period_comparison=artifact_payload.get("period_comparison", []),
        artifacts=artifact_payload["artifacts"],
        source_lean_ledger=str(artifact_payload["source_lean_ledger"]),
        source_local_ledger=str(artifact_payload["source_local_ledger"]),
    )

    track_report_path = run_dir / "track_report.json"
    with track_report_path.open("w", encoding="utf-8") as fp:
        json.dump(blind_report, fp, ensure_ascii=True, indent=2)

    legacy_report_path = run_dir / "four_track_final_backtest_report.json"
    with legacy_report_path.open("w", encoding="utf-8") as fp:
        json.dump(blind_report, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    print(
        "FOUR_TRACK_REAL_DONE "
        f"tracks={len(results)} "
        f"best_track={best_track.track_id} "
        f"best_model={best_track.model_id} "
        f"best_lean_sharpe={leaderboard_payload[0]['lean_sharpe']:.6f} "
        f"best_lean_total_return={leaderboard_payload[0]['lean_total_return']:.6f} "
        f"warnings={len(warning_tracks)} "
        f"report={track_report_path}",
    )

    final_lock_payload = _build_phase4_final_lock_payload(
        run_id=run_id,
        run_dir=str(run_dir),
        track_report_path=str(track_report_path),
        start_date=str(expected_start.date()),
        end_date=str(expected_end.date()),
        model_ids=model_ids,
        git_sha=str(manifest.get("git_sha", "unknown")),
        data_version=str(manifest.get("data_version", data_version)),
        k_live=int(k_live),
        band_weight=float(band_weight),
        band_notional=float(band_notional),
        min_weight=float(min_weight),
        min_trade_notional=float(min_trade_notional),
        rerun_reason=str(phase_cfg.get("rerun_reason", "")),
    )
    final_lock_path = run_dir / "FINAL_LOCK.json"
    with final_lock_path.open("w", encoding="utf-8") as fp:
        json.dump(final_lock_payload, fp, ensure_ascii=True, indent=2)
    sync_promoted_artifact_metadata(
        PROJECT_ROOT,
        category="phase4_locked",
        canonical_role="phase4_locked_current",
        canonical_report_path=str(track_report_path),
        legacy_payload_root=str(run_dir),
        payload_summary={
            "manifest_run_id": dict(blind_report.get("manifest", {})).get("run_id"),
            "manifest_model_signature": dict(blind_report.get("manifest", {})).get("model_signature"),
            "manifest_run_mode": dict(blind_report.get("manifest", {})).get("run_mode", blind_report.get("run_mode")),
            "model_ids_count": len(blind_report.get("model_ids", []) or []),
            "best_track_id": dict(blind_report.get("best_track", {})).get("track_id"),
            "best_model_id": dict(blind_report.get("best_track", {})).get("model_id"),
        },
        source_lineage={
            "source_best_models_report": blind_report.get("source_best_models_report"),
            "source_friction_report": blind_report.get("source_friction_report"),
            "final_lock_path": str(final_lock_path),
        },
        notes=[
            "Canonical metadata now lives under artifacts/promoted/phase4_locked/current/.",
            "The locked report bundle remains under runs/reports/ for compatibility.",
        ],
        extra_metadata={
            "canonical_lock_path": str(final_lock_path),
        },
    )
    write_experiment_phase_index(
        PROJECT_ROOT,
        phase="phase4",
        payload={
            "current_stage": "locked_final",
            "locked_report_path": str(track_report_path),
            "final_lock_path": str(final_lock_path),
            "run_dir": str(run_dir),
        },
    )
    write_experiment_run_metadata(
        PROJECT_ROOT,
        phase="phase4",
        run_id=run_id,
        payload={
            "workflow": "four_track_lean_final_real",
            "status": "completed",
            "dry_run": False,
            "run_mode": str(manifest.get("run_mode", "")),
            "run_dir": str(run_dir),
            "primary_legacy_root": str(run_dir),
            "primary_report_path": str(track_report_path),
            "manifest_path": str(manifest_path),
            "promoted_artifact_path": str(track_report_path),
            "lineage_anchors": {
                "source_best_models_report": str(best_models_report),
                "source_friction_report": str(friction_report_path),
                "final_lock_path": str(final_lock_path),
                "best_track_id": str(best_track.track_id),
                "best_model_id": str(best_track.model_id),
            },
        },
    )
