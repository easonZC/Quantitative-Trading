from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.artifact_resolver import resolve_phase4_locked_report_path, resolve_phase4_paper_report_path


def resolve_matrix_report_path(project_root: Path, promotion_cfg: dict[str, Any]) -> Path:
    report_path_cfg = promotion_cfg.get("matrix_report_path")
    if report_path_cfg:
        report_path = Path(report_path_cfg)
        if not report_path.is_absolute():
            report_path = project_root / report_path
        if report_path.is_dir():
            report_path = report_path / "matrix_report.json"
        if report_path.exists():
            return report_path
        raise FileNotFoundError(f"Matrix report does not exist: {report_path}")

    matrix_root = Path(promotion_cfg.get("matrix_root", "runs/matrix"))
    if not matrix_root.is_absolute():
        matrix_root = project_root / matrix_root
    candidates = sorted(matrix_root.glob("*/matrix_report.json"))
    if not candidates:
        raise FileNotFoundError(f"No matrix_report.json found under: {matrix_root}")
    return candidates[-1]


def resolve_auto_iteration_report_path(project_root: Path, final_cfg: dict[str, Any]) -> Path:
    report_cfg = final_cfg.get("auto_iteration_report_path")
    if report_cfg:
        report_path = Path(str(report_cfg))
        if not report_path.is_absolute():
            report_path = project_root / report_path
        if report_path.is_dir():
            report_path = report_path / "auto_iteration_report.json"
        if report_path.exists():
            return report_path
        raise FileNotFoundError(f"Auto-iteration report does not exist: {report_path}")

    if bool(final_cfg.get("use_pinned_default_scale", False)):
        raise FileNotFoundError(
            "Phase3 final_optuna_tuning requires explicit final_optuna.auto_iteration_report_path when "
            "use_pinned_default_scale=true; latest auto_iteration_root fallback is disabled.",
        )

    auto_root = Path(final_cfg.get("auto_iteration_root", "runs/auto_iteration"))
    if not auto_root.is_absolute():
        auto_root = project_root / auto_root
    candidates = sorted(auto_root.glob("*/auto_iteration_report.json"))
    if not candidates:
        raise FileNotFoundError(f"No auto_iteration_report.json found under: {auto_root}")
    return candidates[-1]


def resolve_friction_report_path(project_root: Path, input_cfg: dict[str, Any]) -> Path:
    report_cfg = input_cfg.get("friction_report")
    if report_cfg:
        report_path = Path(str(report_cfg))
        if not report_path.is_absolute():
            report_path = project_root / report_path
        if report_path.is_dir():
            preferred = report_path / "friction_report.json"
            legacy = report_path / "friction_calibration_report.json"
            report_path = preferred if preferred.exists() else legacy
        if not report_path.exists():
            raise FileNotFoundError(f"Friction calibration report does not exist: {report_path}")
        return report_path

    root_cfg = input_cfg.get("friction_root", "runs/friction_calibration")
    root = Path(str(root_cfg))
    if not root.is_absolute():
        root = project_root / root
    candidates = sorted(
        set(root.glob("*/friction_report.json")) | set(root.glob("*/friction_calibration_report.json")),
    )
    if not candidates:
        raise FileNotFoundError(f"No friction report found under: {root}")
    return candidates[-1]


def resolve_four_track_report_path(project_root: Path, input_cfg: dict[str, Any]) -> Path:
    return resolve_phase4_locked_report_path(
        project_root,
        explicit_report=input_cfg.get("four_track_report"),
        explicit_root=input_cfg.get("four_track_root"),
    )


def canonicalize_model_ids(model_ids: list[Any]) -> list[str]:
    return sorted({str(item).strip() for item in model_ids if str(item).strip()})


def find_existing_phase4_final_lock(
    *,
    reports_root: Path,
    start_date: str,
    end_date: str,
    model_ids: list[str],
) -> tuple[Path, dict[str, Any]] | None:
    if not reports_root.exists():
        return None

    expected_models = canonicalize_model_ids(model_ids)
    for lock_path in sorted(reports_root.glob("*/FINAL_LOCK.json")):
        try:
            with lock_path.open("r", encoding="utf-8") as fp:
                payload = json.load(fp) or {}
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue

        lock_window = payload.get("blind_window", {})
        if isinstance(lock_window, dict):
            lock_start = str(lock_window.get("start_date", "")).strip()
            lock_end = str(lock_window.get("end_date", "")).strip()
        else:
            lock_start = ""
            lock_end = ""

        lock_models_raw = payload.get("model_ids", [])
        if not isinstance(lock_models_raw, list):
            continue
        locked_models = canonicalize_model_ids(lock_models_raw)
        if lock_start == start_date and lock_end == end_date and locked_models == expected_models:
            return lock_path, payload
    return None


def enforce_phase4_single_run_lock(
    *,
    reports_root: Path,
    start_date: str,
    end_date: str,
    model_ids: list[str],
    current_git_sha: str,
    current_data_version: str,
    rerun_reason: str,
) -> None:
    existing = find_existing_phase4_final_lock(
        reports_root=reports_root,
        start_date=start_date,
        end_date=end_date,
        model_ids=model_ids,
    )
    if existing is None:
        return

    lock_path, lock_payload = existing
    reason = str(rerun_reason).strip()
    if not reason:
        raise RuntimeError(
            "Phase 5.8.3 FINAL_LOCK already exists for the same blind window and model_ids: "
            f"{lock_path}. Provide four_track_final_real.rerun_reason and change git_sha/data_version.",
        )

    lock_manifest = lock_payload.get("manifest", {})
    if not isinstance(lock_manifest, dict):
        lock_manifest = {}
    locked_git_sha = str(
        lock_payload.get("git_sha", lock_manifest.get("git_sha", "")),
    ).strip()
    locked_data_version = str(
        lock_payload.get("data_version", lock_manifest.get("data_version", "")),
    ).strip()
    git_unchanged = bool(locked_git_sha) and locked_git_sha == str(current_git_sha).strip()
    data_version_unchanged = bool(locked_data_version) and locked_data_version == str(current_data_version).strip()
    if git_unchanged and data_version_unchanged:
        raise RuntimeError(
            "Phase 5.8.3 rerun was requested, but git_sha/data_version are unchanged: "
            f"lock={lock_path} git_sha={locked_git_sha} data_version={locked_data_version}.",
        )


def resolve_phase_b_report_path(project_root: Path, input_cfg: dict[str, Any]) -> Path:
    return resolve_phase4_paper_report_path(
        project_root,
        explicit_report=input_cfg.get("phase_b_report"),
        explicit_root=input_cfg.get("phase_b_root"),
    )


def resolve_optional_lean_result_path(project_root: Path, input_cfg: dict[str, Any]) -> Path | None:
    lean_cfg = input_cfg.get("lean_result_json")
    if not lean_cfg:
        return None
    lean_path = Path(str(lean_cfg))
    if not lean_path.is_absolute():
        lean_path = project_root / lean_path
    if not lean_path.exists():
        raise FileNotFoundError(f"LEAN result JSON does not exist: {lean_path}")
    return lean_path


def resolve_artifact_path(raw_path: Any, *, base_dir: Path, label: str) -> Path:
    if raw_path is None:
        raise ValueError(f"Artifact path is missing for {label}.")
    artifact_path = Path(str(raw_path))
    if not artifact_path.is_absolute():
        artifact_path = base_dir / artifact_path
    if not artifact_path.exists():
        raise FileNotFoundError(f"Artifact for {label} does not exist: {artifact_path}")
    return artifact_path
