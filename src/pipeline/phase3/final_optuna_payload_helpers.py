from __future__ import annotations

"""Final Optuna registry/deploy payload helpers."""

import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.pipeline.phase3.final_optuna_state_helpers import (
    _finalist_trial_spec_path,
    _finalist_trial_state_path,
    _finalist_trial_summary_path,
)
from src.pipeline.phase3.types import FinalistCandidate


def _build_final_optuna_trial_registry_record(
    *,
    finalist: FinalistCandidate,
    trial_dir: Path,
    spec_payload: dict[str, Any] | None,
    state_payload: dict[str, Any] | None,
    summary_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    state_dict = dict(state_payload) if isinstance(state_payload, dict) else {}
    summary_dict = dict(summary_payload) if isinstance(summary_payload, dict) else {}
    spec_dict = dict(spec_payload) if isinstance(spec_payload, dict) else {}
    spec_env = dict(spec_dict.get("env", {})) if isinstance(spec_dict.get("env"), dict) else {}
    spec_mapping = dict(spec_dict.get("mapping", {})) if isinstance(spec_dict.get("mapping"), dict) else {}
    return {
        "finalist_id": finalist.finalist_id,
        "baseline_variant": finalist.variant.signature,
        "algorithm": finalist.algorithm,
        "trial_id": int(state_dict.get("trial_id", spec_dict.get("trial_id", 0))),
        "status": str(state_dict.get("status", "pending")),
        "trial_dir": str(trial_dir),
        "trial_spec_path": str(_finalist_trial_spec_path(trial_dir)),
        "trial_state_path": str(_finalist_trial_state_path(trial_dir)),
        "trial_summary_path": str(_finalist_trial_summary_path(trial_dir)),
        "checkpoint_path": state_dict.get("checkpoint_path"),
        "last_error": state_dict.get("last_error"),
        "failure_type": state_dict.get("failure_type", summary_dict.get("failure_type")),
        "failure_stage": state_dict.get("failure_stage", summary_dict.get("failure_stage")),
        "failure_context": copy.deepcopy(
            dict(
                state_dict.get(
                    "failure_context",
                    summary_dict.get("failure_context", {}),
                )
                or {},
            ),
        ),
        "lookback": spec_env.get("lookback"),
        "logit_scale": spec_mapping.get("logit_scale"),
        "cash_scale": spec_mapping.get("cash_scale"),
        "topk": spec_mapping.get("topk"),
        "scale_source": spec_dict.get("scale_source", summary_dict.get("scale_source")),
        "default_scale_center": copy.deepcopy(
            dict(
                spec_dict.get(
                    "default_scale_center",
                    summary_dict.get("default_scale_center", {}),
                )
                or {},
            ),
        ),
        "temporal": copy.deepcopy(dict(spec_dict.get("temporal", {}))),
        "mixer": copy.deepcopy(dict(spec_dict.get("mixer", {}))),
        "mapping": copy.deepcopy(dict(spec_dict.get("mapping", {}))),
        "env": copy.deepcopy(dict(spec_dict.get("env", {}))),
        "rl": copy.deepcopy(dict(spec_dict.get("rl", {}))),
        "seed_runs": copy.deepcopy(dict(state_dict.get("seed_runs", {}))),
        "artifact_policy": copy.deepcopy(
            dict(
                state_dict.get(
                    "artifact_policy",
                    summary_dict.get("artifact_policy", {}),
                )
                or {},
            ),
        ),
        "metrics_agg": copy.deepcopy(dict(summary_dict.get("metrics_agg", {}))),
        "val_score": summary_dict.get("val_score"),
        "objective": copy.deepcopy(dict(summary_dict.get("objective", {})))
        if isinstance(summary_dict.get("objective"), dict)
        else {},
    }


def _build_final_optuna_trial_registry_payload(
    *,
    run_id: str,
    trial_parallel: dict[str, int],
    scale_source: str,
    default_scale_center: dict[str, Any],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "manifest_version": 1,
        "run_id": str(run_id),
        "stage_name": "Phase3 final_optuna_tuning",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "trial_parallel": {
            "sb3": int(trial_parallel["sb3"]),
            "diffusion": int(trial_parallel["diffusion"]),
        },
        "scale_source": str(scale_source),
        "default_scale_center": copy.deepcopy(dict(default_scale_center)),
        "records": copy.deepcopy(list(records)),
    }


def _merge_final_optuna_artifact_policy(
    *,
    base_policy: dict[str, Any] | None = None,
    mode: str,
    deploy_after_trial: bool,
    checkpoint_expected: bool,
    checkpoint_generated: bool,
) -> dict[str, Any]:
    payload = copy.deepcopy(dict(base_policy or {}))
    payload.update(
        {
            "mode": str(mode),
            "deploy_after_trial": bool(deploy_after_trial),
            "checkpoint_expected": bool(checkpoint_expected),
            "checkpoint_generated": bool(checkpoint_generated),
        },
    )
    return payload


def _build_final_optuna_screening_artifact_policy(
    *,
    base_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _merge_final_optuna_artifact_policy(
        base_policy=base_policy,
        mode="screening_only",
        deploy_after_trial=False,
        checkpoint_expected=False,
        checkpoint_generated=False,
    )


def _build_final_optuna_best_trial_deploy_artifact_policy(
    *,
    base_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _merge_final_optuna_artifact_policy(
        base_policy=base_policy,
        mode="best_trial_deploy",
        deploy_after_trial=False,
        checkpoint_expected=True,
        checkpoint_generated=True,
    )


def _build_final_optuna_resume_artifact_policy(
    *,
    base_policy: dict[str, Any] | None = None,
    checkpoint_path: Path | str | None,
) -> dict[str, Any]:
    existing_policy = dict(base_policy or {})
    checkpoint_exists = checkpoint_path is not None
    default_mode = "best_trial_deploy" if checkpoint_exists else "screening_only"
    return _merge_final_optuna_artifact_policy(
        base_policy=existing_policy,
        mode=str(existing_policy.get("mode", default_mode)),
        deploy_after_trial=bool(existing_policy.get("deploy_after_trial", False)),
        checkpoint_expected=bool(checkpoint_exists),
        checkpoint_generated=bool(checkpoint_exists),
    )


def _resolve_final_optuna_deploy_artifact_stale_reason(
    *,
    deploy_artifact: dict[str, Any],
    expected_start: str | None,
    expected_end: str,
    blind_start_date: str,
) -> str | None:
    existing_end = deploy_artifact.get("deploy_window_end_date", deploy_artifact.get("deploy_end_date"))
    existing_start = deploy_artifact.get("deploy_window_start_date", deploy_artifact.get("deploy_start_date"))
    existing_end_text = None if existing_end in {None, ""} else str(existing_end).strip()
    existing_start_text = None if existing_start in {None, ""} else str(existing_start).strip()
    if not existing_end_text:
        return "missing_deploy_window_end"
    try:
        if pd.Timestamp(existing_end_text) >= pd.Timestamp(blind_start_date):
            return "deploy_end_ge_blind_start"
    except Exception:
        return "invalid_deploy_window_end"
    if existing_end_text != expected_end:
        return "deploy_window_end_mismatch"
    if expected_start is not None and existing_start_text not in {None, expected_start}:
        return "deploy_window_start_mismatch"
    return None


def _build_final_optuna_stale_deploy_artifact_payload(
    *,
    deploy_artifact: dict[str, Any],
    stale_reason: str,
) -> dict[str, Any]:
    return {
        **copy.deepcopy(dict(deploy_artifact)),
        "status": "stale_full_calendar",
        "stale_reason": str(stale_reason),
        "stale_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _build_final_optuna_deploy_artifact_payload(
    *,
    checkpoint_path: Path,
    deploy_run_dir: Path,
    deploy_window_start: str | None,
    deploy_window_end: str,
    cv_folds_path: str | None,
    last_validation_fold_id: str | None,
) -> dict[str, Any]:
    return {
        "status": "done",
        "checkpoint_path": str(checkpoint_path),
        "run_dir": str(deploy_run_dir),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "deploy_window_start_date": deploy_window_start,
        "deploy_window_end_date": deploy_window_end,
        "deploy_window_source": {
            "cv_folds_path": cv_folds_path,
            "fold_id": last_validation_fold_id,
            "policy": "phase3_train_plus_val",
        },
    }
