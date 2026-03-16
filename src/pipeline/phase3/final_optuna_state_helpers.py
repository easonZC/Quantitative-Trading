from __future__ import annotations

"""Final Optuna trial path/state/summary helpers."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.canonical_layers import _write_json_atomic
from src.pipeline.phase3.common_helpers import (
    _load_json_payload,
    _normalize_phase3_trial_status,
    _serialize_optional_path,
    _to_optional_float,
)
from src.pipeline.phase3.trial_state_helpers import _resolve_optional_existing_path
from src.pipeline.phase3.types import FinalistCandidate


def _safe_slug(value: Any) -> str:
    raw = str(value).strip().lower()
    if not raw:
        return "item"
    normalized = "".join(char if char.isalnum() else "_" for char in raw)
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    normalized = normalized.strip("_")
    return normalized or "item"


def _finalist_run_dir(root_run_dir: Path, finalist: FinalistCandidate) -> Path:
    return root_run_dir / "finalists" / _safe_slug(finalist.finalist_id)


def _finalist_trial_dir(
    root_run_dir: Path,
    finalist: FinalistCandidate,
    trial_id: int,
) -> Path:
    return _finalist_run_dir(root_run_dir, finalist) / "trials" / f"trial_{int(trial_id):03d}"


def _finalist_trial_spec_path(trial_dir: Path) -> Path:
    return trial_dir / "trial_spec.json"


def _finalist_trial_state_path(trial_dir: Path) -> Path:
    return trial_dir / "trial_state.json"


def _finalist_trial_summary_path(trial_dir: Path) -> Path:
    return trial_dir / "trial_summary.json"


def _write_finalist_trial_spec_if_missing(
    *,
    trial_dir: Path,
    payload: dict[str, Any],
) -> Path:
    path = _finalist_trial_spec_path(trial_dir)
    existing = _load_json_payload(path)
    if not isinstance(existing, dict):
        _write_json_atomic(path, payload)
    return path


def _ensure_finalist_trial_state(
    *,
    finalist: FinalistCandidate,
    trial_id: int,
    trial_dir: Path,
    trial_spec_path: Path,
) -> dict[str, Any]:
    path = _finalist_trial_state_path(trial_dir)
    template = {
        "manifest_version": 1,
        "stage_name": "Phase3 final_optuna_tuning",
        "finalist_id": finalist.finalist_id,
        "group": finalist.group,
        "group_rank": int(finalist.rank),
        "variant": finalist.variant.signature,
        "algorithm": finalist.algorithm,
        "trial_id": int(trial_id),
        "trial_dir": str(trial_dir),
        "trial_spec_path": str(trial_spec_path),
        "trial_summary_path": str(_finalist_trial_summary_path(trial_dir)),
        "status": "pending",
        "checkpoint_path": None,
        "last_error": None,
        "failure_type": None,
        "failure_stage": None,
        "failure_context": None,
        "artifact_policy": {
            "mode": "screening_only",
            "deploy_after_trial": False,
            "checkpoint_expected": False,
            "checkpoint_generated": False,
        },
        "seed_runs": {},
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    existing = _load_json_payload(path)
    if not isinstance(existing, dict):
        _write_json_atomic(path, template)
        return template
    merged = dict(template)
    merged.update(existing)
    merged["seed_runs"] = dict(template["seed_runs"]) | dict(existing.get("seed_runs", {}))
    merged["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json_atomic(path, merged)
    return merged


def _update_finalist_trial_state(
    trial_dir: Path,
    mutator: Callable[[dict[str, Any]], dict[str, Any] | None],
) -> dict[str, Any]:
    path = _finalist_trial_state_path(trial_dir)
    existing = _load_json_payload(path)
    state = dict(existing) if isinstance(existing, dict) else {}
    updated = mutator(state)
    if updated is None:
        updated = state
    updated["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json_atomic(path, updated)
    return updated


def _normalize_final_optuna_trial_summary_payload(
    *,
    trial_dir: Path,
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    raw_status = payload.get("status")
    if raw_status not in {None, ""}:
        normalized_status = _normalize_phase3_trial_status(raw_status)
        if normalized_status != "done":
            return None
    artifact_policy = dict(payload.get("artifact_policy", {}) or {})
    checkpoint_value = payload.get("checkpoint_path")
    checkpoint_expected = bool(
        artifact_policy.get(
            "checkpoint_expected",
            checkpoint_value not in {None, ""},
        ),
    )
    checkpoint_path = _resolve_optional_existing_path(checkpoint_value, base_dir=trial_dir)
    if checkpoint_value not in {None, ""} and checkpoint_path is None and checkpoint_expected:
        return None
    if checkpoint_value in {None, ""} and checkpoint_expected:
        return None
    objective_payload = dict(payload.get("objective", {}) or {})
    resolved_score = _to_optional_float(payload.get("val_score"))
    if resolved_score is None:
        resolved_score = _to_optional_float(objective_payload.get("score"))
    if resolved_score is None and _to_optional_float(payload.get("val_sharpe")) is None:
        return None
    normalized = dict(payload)
    normalized["checkpoint_path"] = _serialize_optional_path(checkpoint_path)
    return normalized


def _load_finalist_trial_summary_payload(trial_dir: Path) -> dict[str, Any] | None:
    payload = _load_json_payload(_finalist_trial_summary_path(trial_dir))
    if not isinstance(payload, dict):
        return None
    return _normalize_final_optuna_trial_summary_payload(
        trial_dir=trial_dir,
        payload=payload,
    )
