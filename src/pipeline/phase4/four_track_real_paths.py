from __future__ import annotations

"""Focused path and locking helpers for Phase 4 REAL four-track orchestration."""

from pathlib import Path
from typing import Any

from src.pipeline.phase4.paths import (
    canonicalize_model_ids as _phase4_canonicalize_model_ids,
    enforce_phase4_single_run_lock as _phase4_enforce_single_run_lock,
    find_existing_phase4_final_lock as _phase4_find_existing_final_lock,
    resolve_artifact_path as _phase4_resolve_artifact_path,
    resolve_friction_report_path as _phase4_resolve_friction_report_path,
)
from src.pipeline.phase4.reporting import sanitize_track_token as _phase4_sanitize_track_token

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE4_REAL_BLIND_START_DATE = "2024-01-01"
PHASE4_REAL_BLIND_END_DATE = "2026-02-20"


def _resolve_friction_report_path(input_cfg: dict[str, Any]) -> Path:
    return _phase4_resolve_friction_report_path(PROJECT_ROOT, input_cfg)


def _canonicalize_model_ids(model_ids: list[Any]) -> list[str]:
    return _phase4_canonicalize_model_ids(model_ids)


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


def _resolve_artifact_path(raw_path: Any, *, base_dir: Path, label: str) -> Path:
    return _phase4_resolve_artifact_path(raw_path, base_dir=base_dir, label=label)


def _sanitize_track_token(value: str) -> str:
    return _phase4_sanitize_track_token(value)
