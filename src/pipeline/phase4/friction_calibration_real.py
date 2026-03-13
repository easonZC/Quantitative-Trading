from __future__ import annotations

"""Canonical Phase 4 REAL friction calibration orchestration implementation."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.canonical_layers import write_experiment_phase_index, write_experiment_run_metadata
from src.pipeline.phase4.facade import (
    _build_phase4_friction_real_per_trial_results,
    _build_phase4_friction_real_report_payload,
)
from src.pipeline.phase4.friction_real_helpers import (
    MODEL_ALIGNMENT_CONFIG_PATH,
    _build_report_runtime_metadata,
    _load_friction_grid_config,
    _load_model_alignment_registry,
    _resolve_phase4_friction_real_folds,
    _with_report_identity,
)
from src.pipeline.phase4.profile_loading import (
    _load_calibration_model_profiles,
    _resolve_best_models_report_path,
)
from src.pipeline.phase4.result_types import FrictionCalibrationResult
from src.pipeline.phase4.runtime_helpers import (
    PROJECT_ROOT,
    _append_local_deps,
    _build_env_kwargs,
    _build_fee_schedule_from_env_cfg,
    _build_run_manifest,
    _resolve_dataset_paths,
    _resolve_eval_window_indices,
    _resolve_run_mode,
    _set_seed,
)
from src.pipeline.phase4.selection_helpers import (
    build_friction_candidates,
    select_friction_best_candidate,
)
from src.pipeline.phase4.trial_runners import _run_single_friction_trial


def run_phase4_friction_calibration_real(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.envs import StockEnv

    if dry_run:
        raise ValueError("phase4_friction_calibration_real forbids --dry-run; run REAL only.")

    runtime_mode = _resolve_run_mode(config, dry_run=bool(dry_run))
    if runtime_mode != "REAL":
        raise ValueError("phase4_friction_calibration_real requires run_mode=REAL and env.use_tiny_data=false.")

    seed = int(config.get("seed", 20260304))
    _set_seed(seed)

    env_cfg = dict(config.get("env", {}))
    input_cfg = dict(config.get("input", {}))
    calibration_cfg = dict(config.get("friction_calibration_real", {}))
    run_cfg = dict(config.get("run", {}))

    folds_path, fold_windows_raw = _resolve_phase4_friction_real_folds(calibration_cfg)
    (
        friction_grid_path,
        k_live_values,
        rebalance_bands,
        min_weight_values,
        min_trade_notional_values,
    ) = _load_friction_grid_config(calibration_cfg)
    candidates = build_friction_candidates(
        k_live_values=k_live_values,
        rebalance_bands=rebalance_bands,
        min_weight_values=min_weight_values,
        min_trade_notional_values=min_trade_notional_values,
    )
    if not candidates:
        raise ValueError("No friction candidates were generated from conf/exec/friction_grid.yaml.")

    report_path = _resolve_best_models_report_path(input_cfg)
    best_models_report = report_path
    if not report_path.exists():
        raise FileNotFoundError(f"best_models report not found: {report_path}")

    with report_path.open("r", encoding="utf-8") as fp:
        best_models_payload = json.load(fp) or {}
    source_manifest = best_models_payload.get("manifest", {})
    source_run_mode = str(source_manifest.get("run_mode", "")).strip().upper()
    if source_run_mode != "REAL":
        raise ValueError(
            "phase4_friction_calibration_real requires best_models_report manifest.run_mode=REAL; "
            f"got {source_run_mode or '<missing>'}.",
        )
    selected_models = best_models_payload.get("selected_models", [])
    if not isinstance(selected_models, list) or len(selected_models) != 4:
        raise RuntimeError(
            "phase4_friction_calibration_real requires exactly 4 selected models from best_models_report; "
            f"got {len(selected_models) if isinstance(selected_models, list) else '<invalid>'}.",
        )

    profiles = _load_calibration_model_profiles(
        report_path,
        dry_run=False,
        max_models=4,
    )
    if len(profiles) != 4:
        raise RuntimeError(
            "phase4_friction_calibration_real requires 4 calibration model profiles; "
            f"got {len(profiles)}.",
        )

    max_steps_raw = calibration_cfg.get("max_steps")
    max_steps = None if max_steps_raw is None else int(max_steps_raw)
    if max_steps is not None and max_steps <= 0:
        raise ValueError(
            f"phase4_friction_calibration_real.max_steps must be positive when set, got {max_steps}.",
        )

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="phase4_friction_calibration_real_",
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
        fold_windows: list[dict[str, Any]] = []
        for fold in fold_windows_raw:
            start_idx, end_idx = _resolve_eval_window_indices(
                calendar=calendar,
                start_date=pd.Timestamp(fold["val_start_ts"]),
                end_date=pd.Timestamp(fold["val_end_ts"]),
            )
            resolved_start = pd.Timestamp(calendar[start_idx]).date()
            resolved_end = pd.Timestamp(calendar[end_idx]).date()
            if pd.Timestamp(resolved_end) >= pd.Timestamp("2024-01-01"):
                raise ValueError(
                    "phase4_friction_calibration_real resolved fold into 2024+ interval; "
                    "strictly forbidden for calibration. "
                    f"fold={fold['fold_id']}, resolved_end={resolved_end}",
                )
            fold_windows.append(
                {
                    "fold_id": str(fold["fold_id"]),
                    "val_start": str(resolved_start),
                    "val_end": str(resolved_end),
                    "start_index": int(start_idx),
                    "end_index": int(end_idx),
                    "n_calendar_days": int(end_idx - start_idx + 1),
                },
            )
    finally:
        probe_env.close()

    results: list[FrictionCalibrationResult] = []
    try:
        for candidate in candidates:
            for fold in fold_windows:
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
                        start_idx=int(fold["start_index"]),
                        end_idx=int(fold["end_index"]),
                        max_steps=max_steps,
                        fold_id=str(fold["fold_id"]),
                    )
                    results.append(trial)
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    objective_cfg = dict(calibration_cfg.get("objective", {}))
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

    start_date = min(pd.Timestamp(item["val_start"]).date() for item in fold_windows)
    end_date = max(pd.Timestamp(item["val_end"]).date() for item in fold_windows)
    data_version = str(run_cfg.get("data_version", "sp100_adj_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_friction_calibration_real",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=False,
        start_date=start_date,
        end_date=end_date,
        run_mode="REAL",
    )
    alignment_registry = _load_model_alignment_registry()

    per_trial_payload = _build_phase4_friction_real_per_trial_results(
        results,
        row_decorator=lambda row, item: _with_report_identity(
            row,
            manifest=manifest,
            algorithm=item.algorithm,
            variant=item.variant,
            alignment_registry=alignment_registry,
        ),
    )

    report_payload = _build_phase4_friction_real_report_payload(
        manifest=manifest,
        report_runtime=_build_report_runtime_metadata(manifest=manifest),
        alignment_registry_path=str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH)),
        source_best_models_report=str(report_path),
        source_best_models_run_mode=source_run_mode,
        cv_folds_path=folds_path,
        friction_grid_path=friction_grid_path,
        validation_folds=fold_windows,
        order_weight=order_weight,
        failure_weight=failure_weight,
        candidate_grid_size=int(len(candidates)),
        model_profiles=profiles,
        best_candidate=best_candidate,
        aggregate_results=aggregate_results,
        per_trial_results=per_trial_payload,
    )

    report_file = run_dir / "friction_report.json"
    with report_file.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    legacy_report_file = run_dir / "friction_calibration_report.json"
    with legacy_report_file.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    pd.DataFrame(aggregate_results).to_csv(run_dir / "friction_aggregate.csv", index=False)
    pd.DataFrame(per_trial_payload).to_csv(run_dir / "friction_per_trial.csv", index=False)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    write_experiment_run_metadata(
        PROJECT_ROOT,
        phase="phase4",
        run_id=run_id,
        payload={
            "workflow": "friction_calibration_real",
            "status": "completed",
            "dry_run": False,
            "run_mode": str(manifest.get("run_mode", "")),
            "run_dir": str(run_dir),
            "primary_legacy_root": str(run_dir),
            "primary_report_path": str(report_file),
            "manifest_path": str(manifest_path),
            "lineage_anchors": {
                "source_best_models_report": str(best_models_report),
                "best_candidate": {
                    "k_live": int(best_candidate["k_live"]),
                    "band_weight": float(best_candidate["band_weight"]),
                    "band_notional": float(best_candidate["band_notional"]),
                },
            },
        },
    )
    write_experiment_phase_index(
        PROJECT_ROOT,
        phase="phase4",
        payload={
            "current_stage": "friction_calibration",
            "friction_run_dir": str(run_dir),
            "friction_report_path": str(report_file),
            "manifest_path": str(manifest_path),
        },
    )

    print(
        "FRICTION_CALIBRATION_REAL "
        f"models={len(profiles)} "
        f"folds={len(fold_windows)} "
        f"candidates={len(candidates)} "
        f"best_k_live={int(best_candidate['k_live'])} "
        f"best_band_weight={float(best_candidate['band_weight']):.6f} "
        f"best_band_notional={float(best_candidate['band_notional']):.2f} "
        f"best_min_weight={float(best_candidate.get('min_weight', 0.0)):.6f} "
        f"best_min_trade_notional={float(best_candidate.get('min_trade_notional', 0.0)):.2f} "
        f"score={float(best_candidate['score']):.6f} "
        f"report={report_file}",
    )
