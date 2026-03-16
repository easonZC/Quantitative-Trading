from __future__ import annotations

"""Canonical Phase 4 paper-trading workflow and feature-local helpers."""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.canonical_layers import (
    sync_promoted_artifact_metadata,
    write_experiment_phase_index,
    write_experiment_run_metadata,
)
from src.pipeline.phase4.paths import (
    resolve_four_track_report_path,
    resolve_friction_report_path,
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
from src.pipeline.phase4.selection_helpers import extract_locked_friction_candidate


def validate_phase_b_price_table(price_cfg: dict[str, Any]) -> dict[str, str]:
    price_mode_train = str(price_cfg.get("price_mode_train", "adjusted")).strip().lower()
    price_mode_bt = str(price_cfg.get("price_mode_bt", "raw")).strip().lower()
    price_mode_exec = str(price_cfg.get("price_mode_exec", "raw")).strip().lower()
    price_regime = str(price_cfg.get("price_regime", "phase_b")).strip().lower()
    lean_norm_mode = str(
        price_cfg.get("lean_data_normalization_mode", price_mode_exec),
    ).strip().lower()

    if price_mode_bt != "raw":
        raise ValueError(
            "Phase 4.4 requires price_mode_bt=raw; "
            f"got price_mode_bt={price_mode_bt!r}",
        )
    if price_mode_exec != "raw":
        raise ValueError(
            "Phase 4.4 requires price_mode_exec=raw; "
            f"got price_mode_exec={price_mode_exec!r}",
        )

    return {
        "price_regime": price_regime,
        "price_mode_train": price_mode_train,
        "price_mode_bt": price_mode_bt,
        "price_mode_exec": price_mode_exec,
        "lean_data_normalization_mode": lean_norm_mode,
    }


def resolve_phase_b_execution_mode(mode: Any) -> str:
    normalized = str(mode if mode is not None else "PSEUDO_MOC_FRACTIONAL").strip().upper()
    if normalized in {"INTRADAY", "INTRADAY_1545_MOC"}:
        return "INTRADAY"
    if normalized in {"PSEUDO_MOC_FRACTIONAL", "PSEUDO_MOC_LIMIT_FRACTIONAL"}:
        return "PSEUDO_MOC_FRACTIONAL"
    raise ValueError(
        "Phase 4.4 execution_mode must be INTRADAY or PSEUDO_MOC_FRACTIONAL; "
        f"got {mode!r}",
    )


def extract_phase_b_paper_profile(report_payload: dict[str, Any]) -> dict[str, Any]:
    tracks_raw = report_payload.get("tracks", [])
    if not isinstance(tracks_raw, list) or not tracks_raw:
        raise ValueError("Four-track report does not contain tracks.")

    best_track = report_payload.get("best_track")
    best_track_id = None
    if isinstance(best_track, dict):
        best_track_id = best_track.get("track_id")

    if not best_track_id:
        leaderboard = report_payload.get("leaderboard", [])
        if isinstance(leaderboard, list) and leaderboard and isinstance(leaderboard[0], dict):
            best_track_id = leaderboard[0].get("track_id")

    selected_track = None
    if best_track_id:
        for track in tracks_raw:
            if str(track.get("track_id", "")) == str(best_track_id):
                selected_track = track
                break
    if selected_track is None:
        selected_track = tracks_raw[0]

    required = ("model_id", "variant", "algorithm")
    missing = [field for field in required if field not in selected_track]
    if missing:
        raise ValueError(
            "Selected track is missing required profile fields: "
            f"{', '.join(missing)}",
        )

    return {
        "track_id": str(selected_track.get("track_id", "track_01")),
        "model_id": str(selected_track["model_id"]),
        "variant": str(selected_track["variant"]),
        "algorithm": str(selected_track["algorithm"]),
        "seed": int(selected_track.get("seed", 20260303)),
        "logit_scale": float(selected_track.get("logit_scale", 5.0)),
        "cash_scale": float(selected_track.get("cash_scale", 1.0)),
        "profile_topk": (
            None if selected_track.get("profile_topk") is None else int(selected_track["profile_topk"])
        ),
        "best_model_path": (
            None if selected_track.get("best_model_path") in (None, "") else str(selected_track["best_model_path"])
        ),
        "source_checkpoint_path": (
            None
            if selected_track.get("source_checkpoint_path") in (None, "")
            else str(selected_track["source_checkpoint_path"])
        ),
        "track_report_path": (
            None if selected_track.get("track_report_path") in (None, "") else str(selected_track["track_report_path"])
        ),
    }


def _hydrate_phase_b_profile_paths(
    profile: dict[str, Any],
    *,
    report_base_dir: Path,
) -> dict[str, Any]:
    hydrated = dict(profile)
    if hydrated.get("best_model_path") not in (None, ""):
        return hydrated

    track_report_raw = hydrated.get("track_report_path")
    if track_report_raw in (None, ""):
        raise ValueError(
            "Selected Phase-B track is missing best_model_path and track_report_path; "
            "cannot load model checkpoint.",
        )

    track_report_path = Path(str(track_report_raw))
    if not track_report_path.is_absolute():
        track_report_path = report_base_dir / track_report_path
    if not track_report_path.exists():
        raise FileNotFoundError(f"Phase-B track report does not exist: {track_report_path}")

    with track_report_path.open("r", encoding="utf-8") as fp:
        track_payload = json.load(fp) or {}
    track_profile = track_payload.get("profile", {})
    if not isinstance(track_profile, dict):
        track_profile = {}

    for field in ("best_model_path", "source_checkpoint_path"):
        if hydrated.get(field) in (None, "") and track_profile.get(field) not in (None, ""):
            hydrated[field] = str(track_profile[field])

    return hydrated


def build_phase4_paper_lean_runtime_payload(
    *,
    lean_root: str,
    launcher_config: str,
    launcher_config_exists: bool,
    launcher_dll: str,
    launcher_dll_exists: bool,
    dotnet_available: bool,
    execution_mode: str,
    exec_mode: str,
) -> dict[str, Any]:
    return {
        "lean_root": str(lean_root),
        "launcher_config": str(launcher_config),
        "launcher_config_exists": bool(launcher_config_exists),
        "launcher_dll": str(launcher_dll),
        "launcher_dll_exists": bool(launcher_dll_exists),
        "dotnet_available": bool(dotnet_available),
        "execution_mode": str(execution_mode),
        "exec_mode": str(exec_mode),
    }


def build_phase4_paper_report_payload(
    *,
    manifest: dict[str, Any],
    dry_run: bool,
    phase_b_price_table: dict[str, Any],
    source_four_track_report: str,
    source_friction_report: str,
    selected_profile: dict[str, Any],
    locked_execution_params: dict[str, Any],
    paper_window: dict[str, Any],
    tracking_threshold_pct: float,
    paper_metrics: dict[str, Any],
    track_report_path: str,
    lean_runtime: dict[str, Any],
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "phase_b_price_table": dict(phase_b_price_table),
        "source_four_track_report": str(source_four_track_report),
        "source_friction_report": str(source_friction_report),
        "selected_profile": dict(selected_profile),
        "locked_execution_params": dict(locked_execution_params),
        "paper_window": dict(paper_window),
        "tracking_threshold_pct": float(tracking_threshold_pct),
        "paper_metrics": dict(paper_metrics),
        "track_report_path": str(track_report_path),
        "lean_runtime": dict(lean_runtime),
    }


def build_phase4_paper_instructions(
    *,
    execution_mode: str,
    lean_exec_mode: str,
    model_id: str,
    k_live: int,
) -> str:
    return (
        "Phase B paper-trading package generated.\n"
        "price_mode_bt=raw, price_mode_exec=raw, DataNormalizationMode=Raw.\n"
        f"execution_mode={execution_mode} (LEAN exec_mode={lean_exec_mode}).\n"
        f"Use the selected profile {model_id} and keep locked K_live={k_live}.\n"
        "Replay paper_track/weights_bridge.csv in LEAN Algorithm.Python for pseudo-MOC fractional paper runs.\n"
    )


def _resolve_four_track_report_path(input_cfg: dict[str, Any]) -> Path:
    return resolve_four_track_report_path(PROJECT_ROOT, input_cfg)


def _resolve_friction_report_path(input_cfg: dict[str, Any]) -> Path:
    return resolve_friction_report_path(PROJECT_ROOT, input_cfg)


def run_phase_b_paper_trading(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.envs import StockEnv
    from src.pipeline.phase4.trial_runners import _run_single_final_backtest_track

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)

    input_cfg = dict(config.get("input", {}))
    paper_cfg = dict(config.get("paper", {}))
    env_cfg = dict(config.get("env", {}))
    price_cfg = dict(config.get("price", {}))
    lean_cfg = dict(config.get("lean", {}))
    run_cfg = dict(config.get("run", {}))

    phase_b_price_table = validate_phase_b_price_table(price_cfg)
    env_cfg["execution_mode"] = resolve_phase_b_execution_mode(
        env_cfg.get("execution_mode", "PSEUDO_MOC_FRACTIONAL"),
    )

    if dry_run and bool(paper_cfg.get("dry_run_use_tiny_data", True)):
        env_cfg["use_tiny_data"] = True
        env_cfg["tiny_start_date"] = str(
            paper_cfg.get("dry_run_tiny_start_date", env_cfg.get("tiny_start_date", "2023-01-03")),
        )
        env_cfg["tiny_days"] = int(paper_cfg.get("dry_run_tiny_days", env_cfg.get("tiny_days", 320)))

    start_key = "dry_run_start_date" if dry_run else "start_date"
    end_key = "dry_run_end_date" if dry_run else "end_date"
    start_date = _parse_calendar_date(
        paper_cfg.get(start_key, paper_cfg.get("start_date", "2025-01-02")),
        field_name=f"paper.{start_key}",
    )
    end_date = _parse_calendar_date(
        paper_cfg.get(end_key, paper_cfg.get("end_date", "2026-02-20")),
        field_name=f"paper.{end_key}",
    )

    max_steps_key = "dry_run_max_steps" if dry_run else "max_steps"
    max_steps_raw = paper_cfg.get(max_steps_key, paper_cfg.get("max_steps"))
    max_steps = None if max_steps_raw is None else int(max_steps_raw)

    threshold_raw = float(paper_cfg.get("max_tracking_error_pct", 10.0))
    tracking_threshold_pct = threshold_raw * 100.0 if threshold_raw <= 1.0 else threshold_raw

    four_track_report = _resolve_four_track_report_path(input_cfg)
    with four_track_report.open("r", encoding="utf-8") as fp:
        four_track_payload = json.load(fp) or {}
    profile = extract_phase_b_paper_profile(four_track_payload)
    profile = _hydrate_phase_b_profile_paths(profile, report_base_dir=four_track_report.parent)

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

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="phase_b_paper_",
    )
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)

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

    probe_env = StockEnv(**env_kwargs)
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
    run_dir = Path(run_cfg.get("output_dir", "runs/paper_trading")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    data_version = str(run_cfg.get("data_version", "sp100_phase_b_raw_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_phase_b_paper_trading",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
        start_date=resolved_start_date,
        end_date=resolved_end_date,
    )
    manifest.update(phase_b_price_table)

    paper_track_dir = run_dir / "paper_track"
    paper_track_dir.mkdir(parents=True, exist_ok=True)

    try:
        paper_result = _run_single_final_backtest_track(
            track_id="paper_track",
            profile=profile,
            env_kwargs=env_kwargs,
            fee_schedule=fee_schedule,
            start_idx=start_idx,
            end_idx=end_idx,
            max_steps=max_steps,
            tracking_threshold_pct=float(tracking_threshold_pct),
            track_dir=paper_track_dir,
            manifest=manifest,
        )
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    lean_root = Path(lean_cfg.get("root_dir", "Lean"))
    if not lean_root.is_absolute():
        lean_root = PROJECT_ROOT / lean_root
    launcher_config = lean_root / "Launcher" / "config.json"
    launcher_dll = lean_root / "Launcher" / "bin" / "Release" / "QuantConnect.Lean.Launcher.dll"
    lean_exec_mode = (
        "PSEUDO_MOC_LIMIT_FRACTIONAL"
        if str(env_cfg["execution_mode"]).upper().startswith("PSEUDO_MOC")
        else "INTRADAY"
    )
    runtime_state = build_phase4_paper_lean_runtime_payload(
        lean_root=str(lean_root),
        launcher_config=str(launcher_config),
        launcher_config_exists=bool(launcher_config.exists()),
        launcher_dll=str(launcher_dll),
        launcher_dll_exists=bool(launcher_dll.exists()),
        dotnet_available=bool(shutil.which("dotnet")),
        execution_mode=str(env_cfg["execution_mode"]),
        exec_mode=lean_exec_mode,
    )

    locked_execution_params = {
        "k_live": k_live,
        "band_weight": band_weight,
        "band_notional": band_notional,
        "min_weight": min_weight,
        "min_trade_notional": min_trade_notional,
    }
    paper_window = {
        "requested_start_date": str(start_date.date()),
        "requested_end_date": str(end_date.date()),
        "resolved_start_date": str(resolved_start_date),
        "resolved_end_date": str(resolved_end_date),
        "start_index": int(start_idx),
        "end_index": int(end_idx),
        "n_calendar_days": int(end_idx - start_idx + 1),
        "forced_max_steps": None if max_steps is None else int(max_steps),
    }
    paper_metrics = {
        "n_days": int(paper_result.n_days),
        "total_return": float(paper_result.total_return),
        "cagr": float(paper_result.cagr),
        "annualized_volatility": float(paper_result.annualized_volatility),
        "sharpe": float(paper_result.sharpe),
        "max_drawdown": float(paper_result.max_drawdown),
        "avg_turnover_ratio": float(paper_result.avg_turnover_ratio),
        "avg_orders_per_day": float(paper_result.avg_orders_per_day),
        "execution_failure_rate": float(paper_result.execution_failure_rate),
        "attempted_orders": int(paper_result.attempted_orders),
        "failed_orders": int(paper_result.failed_orders),
        "tracking_error_pct": float(paper_result.tracking_error_pct),
        "tracking_passed": bool(paper_result.tracking_passed),
    }
    report_payload = build_phase4_paper_report_payload(
        manifest=manifest,
        dry_run=bool(dry_run),
        phase_b_price_table=phase_b_price_table,
        source_four_track_report=str(four_track_report),
        source_friction_report=str(friction_report_path),
        selected_profile=profile,
        locked_execution_params=locked_execution_params,
        paper_window=paper_window,
        tracking_threshold_pct=float(tracking_threshold_pct),
        paper_metrics=paper_metrics,
        track_report_path=str(paper_result.report_path),
        lean_runtime=runtime_state,
    )

    report_path = run_dir / "phase_b_paper_trading_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    instructions_path = run_dir / "paper_trading_instructions.txt"
    instructions_path.write_text(
        build_phase4_paper_instructions(
            execution_mode=str(env_cfg["execution_mode"]),
            lean_exec_mode=str(runtime_state["exec_mode"]),
            model_id=str(profile["model_id"]),
            k_live=int(k_live),
        ),
        encoding="utf-8",
    )

    print(
        "PHASE_B_PAPER "
        f"model={profile['model_id']} "
        f"exec_mode={runtime_state['exec_mode']} "
        f"price_mode_bt={phase_b_price_table['price_mode_bt']} "
        f"price_mode_exec={phase_b_price_table['price_mode_exec']} "
        f"n_days={paper_result.n_days} "
        f"sharpe={paper_result.sharpe:.6f} "
        f"total_return={paper_result.total_return:.6f} "
        f"tracking_error_pct={paper_result.tracking_error_pct:.6f} "
        f"report={report_path}",
    )
    if not dry_run:
        sync_promoted_artifact_metadata(
            PROJECT_ROOT,
            category="phase4_paper",
            canonical_role="phase4_paper_current",
            canonical_report_path=str(report_path),
            legacy_payload_root=str(run_dir),
            payload_summary={
                "manifest_run_id": dict(report_payload.get("manifest", {})).get("run_id"),
                "manifest_model_signature": dict(report_payload.get("manifest", {})).get("model_signature"),
                "manifest_run_mode": dict(report_payload.get("manifest", {})).get("run_mode"),
                "selected_track_id": dict(report_payload.get("selected_profile", {})).get("track_id"),
                "selected_model_id": dict(report_payload.get("selected_profile", {})).get("model_id"),
            },
            source_lineage={
                "source_four_track_report": report_payload.get("source_four_track_report"),
                "source_friction_report": report_payload.get("source_friction_report"),
                "paper_track_report": report_payload.get("track_report_path"),
            },
            notes=[
                "Canonical metadata now lives under artifacts/promoted/phase4_paper/current/.",
                "The paper bundle remains under runs/paper_trading/ for compatibility.",
            ],
        )
        write_experiment_phase_index(
            PROJECT_ROOT,
            phase="phase4",
            payload={
                "current_stage": "paper",
                "paper_report_path": str(report_path),
                "run_dir": str(run_dir),
                "source_four_track_report": str(four_track_report),
            },
        )
        write_experiment_run_metadata(
            PROJECT_ROOT,
            phase="phase4",
            run_id=run_id,
            payload={
                "workflow": "phase_b_paper_trading",
                "status": "completed",
                "dry_run": bool(dry_run),
                "run_mode": str(dict(report_payload.get("manifest", {})).get("run_mode", report_payload.get("run_mode", ""))),
                "run_dir": str(run_dir),
                "primary_legacy_root": str(run_dir),
                "primary_report_path": str(report_path),
                "manifest_path": str(run_dir / "run_manifest.json"),
                "promoted_artifact_path": str(report_path),
                "lineage_anchors": {
                    "source_four_track_report": str(four_track_report),
                    "source_friction_report": str(friction_report_path),
                    "paper_track_report": str(report_payload.get("track_report_path", "")),
                },
            },
        )
