from __future__ import annotations

"""Shared structural Phase 3 trial state and summary helpers."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.canonical_layers import _write_json_atomic
from src.pipeline.model_runtime_helpers import MatrixVariant, _normalize_algorithm_name
from src.pipeline.phase3.common_helpers import (
    _load_json_payload,
    _phase3_trial_state_path,
    _phase3_trial_summary_path,
)
from src.pipeline.phase3.types import Phase3TrialSummary


def _phase3_fold_summary_path(run_dir: Path, fold_id: str) -> Path:
    return run_dir / "folds" / f"{fold_id}_summary.json"


def _resolve_optional_existing_path(path_like: Any, *, base_dir: Path) -> Path | None:
    if path_like in {None, ""}:
        return None
    path = Path(str(path_like))
    if not path.is_absolute():
        path = base_dir / path
    if not path.exists():
        return None
    return path


def _phase3_trial_state_template(
    *,
    stage_name: str,
    trial_key: str,
    variant: MatrixVariant,
    algorithm: str,
    seed: int,
    structural_id: int,
    logit_scale: float,
    cash_scale: float,
    topk: int | None,
    validation_folds: list[dict[str, str]],
    run_dir: Path,
    trial_spec_path: Path | None,
    artifact_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_artifact_policy = dict(artifact_policy or {})
    deploy_after_trial = bool(resolved_artifact_policy.get("deploy_after_trial", True))
    normalized_algorithm = _normalize_algorithm_name(algorithm)
    folds_payload = {
        str(fold["fold_id"]): {
            "fold_id": str(fold["fold_id"]),
            "status": "pending",
            "summary_path": str(_phase3_fold_summary_path(run_dir, str(fold["fold_id"]))),
        }
        for fold in validation_folds
    }
    return {
        "manifest_version": 1,
        "stage_name": str(stage_name),
        "trial_key": str(trial_key),
        "variant": variant.signature,
        "algorithm": normalized_algorithm,
        "group_key": f"{variant.signature}::{normalized_algorithm}",
        "seed": int(seed),
        "structural_id": int(structural_id),
        "logit_scale": float(logit_scale),
        "cash_scale": float(cash_scale),
        "topk": None if topk is None else int(topk),
        "trial_dir": str(run_dir),
        "trial_spec_path": None if trial_spec_path is None else str(trial_spec_path),
        "trial_summary_path": str(_phase3_trial_summary_path(run_dir)),
        "checkpoint_path": None,
        "status": "pending",
        "status_semantic": "pending",
        "last_error": None,
        "failure_type": None,
        "failure_stage": None,
        "failure_context": None,
        "folds": folds_payload,
        "artifact_policy": {
            "mode": "deploy_after_trial" if deploy_after_trial else "screening_only",
            "deploy_after_trial": bool(deploy_after_trial),
            "checkpoint_expected": bool(deploy_after_trial),
            "checkpoint_generated": False,
        },
        "deploy": {
            "status": "pending" if deploy_after_trial else "skipped",
            "required": bool(deploy_after_trial),
            "checkpoint_path": None,
        },
        "progressive_schedule": {
            "disposition": None,
            "reason": None,
            "status_semantic": "pending",
            "group_key": f"{variant.signature}::{normalized_algorithm}",
            "stage_candidate": None,
            "retryable_failure": False,
        },
        "retry": {
            "max_auto_retries": 0,
            "retry_count": 0,
            "remaining_auto_retries": 0,
            "last_attempt_index": 0,
        },
        "oom_fallback": {
            "eligible": False,
            "scope": None,
            "applied": False,
            "fallback_level": 0,
            "max_auto_retries": 0,
            "original_config": None,
            "resolved_config": None,
            "levels": [],
            "history": [],
        },
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _ensure_phase3_trial_state(
    *,
    stage_name: str,
    trial_key: str,
    variant: MatrixVariant,
    algorithm: str,
    seed: int,
    structural_id: int,
    logit_scale: float,
    cash_scale: float,
    topk: int | None,
    validation_folds: list[dict[str, str]],
    run_dir: Path,
    trial_spec_path: Path | None,
    artifact_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = _phase3_trial_state_path(run_dir)
    template = _phase3_trial_state_template(
        stage_name=stage_name,
        trial_key=trial_key,
        variant=variant,
        algorithm=algorithm,
        seed=seed,
        structural_id=structural_id,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        topk=topk,
        validation_folds=validation_folds,
        run_dir=run_dir,
        trial_spec_path=trial_spec_path,
        artifact_policy=artifact_policy,
    )
    existing = _load_json_payload(path)
    if not isinstance(existing, dict):
        _write_json_atomic(path, template)
        return template

    merged = dict(template)
    merged.update(existing)
    merged_folds = dict(template["folds"])
    for fold_id, fold_payload in dict(existing.get("folds", {})).items():
        if fold_id in merged_folds and isinstance(fold_payload, dict):
            current = dict(merged_folds[fold_id])
            current.update(fold_payload)
            merged_folds[fold_id] = current
    merged["folds"] = merged_folds
    merged["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json_atomic(path, merged)
    return merged


def _update_phase3_trial_state(
    run_dir: Path,
    mutator: Callable[[dict[str, Any]], dict[str, Any] | None],
) -> dict[str, Any]:
    path = _phase3_trial_state_path(run_dir)
    existing = _load_json_payload(path)
    state = dict(existing) if isinstance(existing, dict) else {}
    updated = mutator(state)
    if updated is None:
        updated = state
    updated["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json_atomic(path, updated)
    return updated


def _load_phase3_trial_summary(run_dir: Path) -> Phase3TrialSummary | None:
    payload = _load_json_payload(_phase3_trial_summary_path(run_dir))
    if not isinstance(payload, dict):
        return None
    artifact_policy = dict(payload.get("artifact_policy", {}) or {})
    checkpoint_value = payload.get("checkpoint_path")
    checkpoint_expected = bool(
        artifact_policy.get(
            "checkpoint_expected",
            checkpoint_value not in {None, ""},
        ),
    )
    checkpoint_path = _resolve_optional_existing_path(checkpoint_value, base_dir=run_dir)
    if checkpoint_value not in {None, ""} and checkpoint_path is None and checkpoint_expected:
        return None
    if checkpoint_value in {None, ""} and checkpoint_expected:
        return None
    metrics_by_fold = list(payload.get("metrics_by_fold", []))
    metrics_agg = dict(payload.get("metrics_agg", {}))
    return (
        float(payload.get("val_sharpe", 0.0)),
        float(payload.get("total_return", 0.0)),
        checkpoint_path,
        metrics_by_fold,
        metrics_agg,
        float(payload.get("val_score", 0.0)),
    )


def _load_phase3_trial_state_lookup(
    *,
    planned_trials: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for item in planned_trials:
        trial_dir_raw = item.get("trial_dir")
        if trial_dir_raw in {None, ""}:
            continue
        state_payload = _load_json_payload(_phase3_trial_state_path(Path(str(trial_dir_raw))))
        if isinstance(state_payload, dict):
            lookup[str(item["trial_key"])] = dict(state_payload)
    return lookup
