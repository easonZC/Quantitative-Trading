from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PHASE2_BASELINES_POINTER = "artifacts/promoted/phase2_baselines/current/pointer_manifest.json"
PHASE2_BASELINES_LEGACY_REPORT = "baseline_models/baseline_report.json"
PHASE3_WINNERS_POINTER = "artifacts/promoted/phase3_winners/current/pointer_manifest.json"
PHASE3_WINNERS_LEGACY_REPORT = "best_models/best_models_report.json"
PHASE4_LOCKED_POINTER = "artifacts/promoted/phase4_locked/current/pointer_manifest.json"
PHASE4_PAPER_POINTER = "artifacts/promoted/phase4_paper/current/pointer_manifest.json"
PHASE3_ACTIVE_STATE_CANONICAL = "runtime/state/phase3/baseline_report_active.json"
PHASE3_ACTIVE_STATE_POINTER = "runtime/state/phase3/baseline_report_active.pointer.json"
PHASE3_ACTIVE_STATE_LEGACY = "conf/exec/baseline_report_phase3_active.json"


def _resolve_project_path(project_root: Path, raw_path: Any) -> Path:
    path = Path(str(raw_path))
    if not path.is_absolute():
        path = project_root / path
    return path


def _load_pointer_payload(pointer_path: Path) -> dict[str, Any] | None:
    if not pointer_path.exists() or not pointer_path.is_file():
        return None
    try:
        with pointer_path.open("r", encoding="utf-8") as fp:
            payload = json.load(fp)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _resolve_pointer_report(pointer_path: Path, *, project_root: Path) -> Path | None:
    payload = _load_pointer_payload(pointer_path)
    if payload is None:
        return None
    report_raw = payload.get("canonical_report_path")
    if report_raw in (None, ""):
        return None
    report_path = _resolve_project_path(project_root, report_raw)
    if report_path.exists() and report_path.is_file():
        return report_path
    return None


def _resolve_pointer_runtime_state(pointer_path: Path, *, project_root: Path) -> Path | None:
    payload = _load_pointer_payload(pointer_path)
    if payload is None:
        return None
    for field_name in ("canonical_state_path", "future_canonical_state_path", "legacy_compatibility_path"):
        raw_path = payload.get(field_name)
        if raw_path in (None, ""):
            continue
        state_path = _resolve_project_path(project_root, raw_path)
        if state_path.exists() and state_path.is_file():
            return state_path
    return None


def _resolve_explicit_runtime_state_path(
    project_root: Path,
    raw_path: Any,
    *,
    expected_primary_name: str,
) -> Path:
    path = _resolve_project_path(project_root, raw_path)
    if path.name.endswith(".pointer.json"):
        resolved = _resolve_pointer_runtime_state(path, project_root=project_root)
        if resolved is not None:
            return resolved
        raise FileNotFoundError(f"Runtime-state pointer does not resolve to a readable state file: {path}")
    if path.is_dir():
        candidate = path / expected_primary_name
        if candidate.exists():
            return candidate
    if path.exists():
        return path
    raise FileNotFoundError(f"Runtime state does not exist: {path}")


def _resolve_explicit_report_path(
    project_root: Path,
    raw_path: Any,
    *,
    expected_primary_name: str,
    expected_legacy_name: str | None = None,
) -> Path:
    path = _resolve_project_path(project_root, raw_path)
    if path.name == "pointer_manifest.json":
        resolved = _resolve_pointer_report(path, project_root=project_root)
        if resolved is not None:
            return resolved
        raise FileNotFoundError(f"Pointer manifest does not resolve to a readable report: {path}")
    if path.is_dir():
        candidates = [path / expected_primary_name]
        if expected_legacy_name:
            candidates.append(path / expected_legacy_name)
        for candidate in candidates:
            if candidate.exists():
                return candidate
    if path.exists():
        return path
    raise FileNotFoundError(f"Report does not exist: {path}")


def resolve_phase3_active_baseline_report_path(project_root: Path, configured_path: Any | None) -> Path:
    if configured_path not in (
        None,
        "",
        PHASE3_ACTIVE_STATE_CANONICAL,
        PHASE3_ACTIVE_STATE_POINTER,
        PHASE3_ACTIVE_STATE_LEGACY,
    ):
        return _resolve_explicit_runtime_state_path(
            project_root,
            configured_path,
            expected_primary_name="baseline_report.json",
        )

    resolved = _resolve_pointer_runtime_state(
        project_root / PHASE3_ACTIVE_STATE_POINTER,
        project_root=project_root,
    )
    if resolved is not None:
        return resolved

    canonical_path = _resolve_project_path(project_root, PHASE3_ACTIVE_STATE_CANONICAL)
    if canonical_path.exists():
        return canonical_path

    legacy_path = _resolve_project_path(project_root, PHASE3_ACTIVE_STATE_LEGACY)
    if legacy_path.exists():
        return legacy_path

    promoted_baseline = _resolve_pointer_report(
        project_root / PHASE2_BASELINES_POINTER,
        project_root=project_root,
    )
    if promoted_baseline is not None:
        return promoted_baseline

    fallback_path = _resolve_project_path(project_root, PHASE2_BASELINES_LEGACY_REPORT)
    if fallback_path.exists():
        return fallback_path
    raise FileNotFoundError(
        "Baseline report does not exist in canonical runtime-state pointer, canonical runtime-state path, "
        "legacy active-state path, "
        f"or baseline fallback: {legacy_path}",
    )


def resolve_phase3_best_models_report_path(project_root: Path, configured_path: Any | None) -> Path:
    if configured_path not in (None, "", PHASE3_WINNERS_LEGACY_REPORT):
        return _resolve_explicit_report_path(
            project_root,
            configured_path,
            expected_primary_name="best_models_report.json",
        )

    resolved = _resolve_pointer_report(
        project_root / PHASE3_WINNERS_POINTER,
        project_root=project_root,
    )
    if resolved is not None:
        return resolved

    legacy_path = _resolve_project_path(project_root, PHASE3_WINNERS_LEGACY_REPORT)
    if legacy_path.exists():
        return legacy_path
    raise FileNotFoundError(f"best_models report not found: {legacy_path}")


def resolve_phase4_locked_report_path(
    project_root: Path,
    *,
    explicit_report: Any | None,
    explicit_root: Any | None,
) -> Path:
    if explicit_report not in (None, ""):
        return _resolve_explicit_report_path(
            project_root,
            explicit_report,
            expected_primary_name="track_report.json",
            expected_legacy_name="four_track_final_backtest_report.json",
        )

    if explicit_root in (None, "", "runs/reports"):
        resolved = _resolve_pointer_report(
            project_root / PHASE4_LOCKED_POINTER,
            project_root=project_root,
        )
        if resolved is not None:
            return resolved

    root = _resolve_project_path(project_root, explicit_root or "runs/reports")
    candidates = sorted(
        list(root.glob("*/track_report.json")) + list(root.glob("*/four_track_final_backtest_report.json")),
    )
    if not candidates:
        raise FileNotFoundError(f"No track_report.json found under: {root}")
    return candidates[-1]


def resolve_phase4_paper_report_path(
    project_root: Path,
    *,
    explicit_report: Any | None,
    explicit_root: Any | None,
) -> Path:
    if explicit_report not in (None, ""):
        return _resolve_explicit_report_path(
            project_root,
            explicit_report,
            expected_primary_name="phase_b_paper_trading_report.json",
        )

    if explicit_root in (None, "", "runs/paper_trading"):
        resolved = _resolve_pointer_report(
            project_root / PHASE4_PAPER_POINTER,
            project_root=project_root,
        )
        if resolved is not None:
            return resolved

    root = _resolve_project_path(project_root, explicit_root or "runs/paper_trading")
    candidates = sorted(root.glob("*/phase_b_paper_trading_report.json"))
    if not candidates:
        raise FileNotFoundError(f"No phase_b_paper_trading_report.json found under: {root}")
    return candidates[-1]
