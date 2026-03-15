from __future__ import annotations

"""Non-destructive control-plane consistency audit helpers."""

import hashlib
import json
from pathlib import Path
from typing import Any


PROMOTED_POINTERS_INDEX = "artifacts/promoted/CURRENT_POINTERS.json"
PROMOTED_CURRENT_INDEX = "artifacts/promoted/CURRENT_PROMOTED.json"
PHASE3_RUNTIME_INDEX = "runtime/state/phase3/CURRENT_POINTERS.json"
PHASE3_RUNTIME_ROLE = "phase3_active_baseline_state"
PHASE_CURRENT_FILES = {
    "phase2": "experiments/phase2/CURRENT.json",
    "phase3": "experiments/phase3/CURRENT.json",
    "phase4": "experiments/phase4/CURRENT.json",
}
REQUIRED_PROMOTED_ROLES = (
    "phase2_baselines_current",
    "phase3_winners_current",
    "phase4_locked_current",
    "phase4_paper_current",
    "phase4_production_current",
)
RETENTION_POLICY_PATH = "RUNS_RETENTION_POLICY.md"
RETENTION_LINEAGE_LABEL = "Current lineage bundles that are explicitly protected:"
RETENTION_ASSET_LABEL = "Current Phase 3 to Phase 4 promotion assets that must also be preserved:"
EXPLICIT_CONTROL_PLANE_ASSET_PATHS = (
    "best_models/phase3_2_deploy_window.json",
)


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as fp:
            payload = json.load(fp)
    except Exception:
        return None
    if isinstance(payload, (dict, list)):
        return payload
    return None


def _sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_non_strict(path: Path) -> Path:
    return path.resolve(strict=False)


def _is_under(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _rel(project_root: Path, path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(_resolve_non_strict(path).relative_to(_resolve_non_strict(project_root)))
    except ValueError:
        return str(path)


def _try_relocate_to_repo(project_root: Path, path: Path) -> Path | None:
    project_root_resolved = _resolve_non_strict(project_root)
    path_resolved = _resolve_non_strict(path)
    if _is_under(project_root_resolved, path_resolved):
        return path_resolved

    project_name = project_root_resolved.name
    parts = path_resolved.parts
    for idx, part in enumerate(parts):
        if part != project_name:
            continue
        candidate = project_root_resolved.joinpath(*parts[idx + 1 :])
        if candidate.exists():
            return candidate
    return None


def _resolve_path(project_root: Path, raw_path: Any) -> Path | None:
    if raw_path is None:
        return None
    value = str(raw_path).strip()
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        return project_root / path
    return _try_relocate_to_repo(project_root, path) or path


def _resolve_archivable_run_path(project_root: Path, raw_path: Any) -> Path | None:
    resolved = _resolve_path(project_root, raw_path)
    if resolved is None:
        return None
    if resolved.exists():
        return resolved

    relative = _rel(project_root, resolved)
    if relative is None:
        return resolved
    if not relative.startswith("runs/"):
        return resolved

    archived = project_root / "archive" / "legacy_runs" / relative
    if archived.exists():
        return archived
    return resolved


def _add_issue(
    issues: list[dict[str, str]],
    *,
    severity: str,
    code: str,
    message: str,
    reference: str | None = None,
) -> None:
    payload = {
        "severity": severity,
        "code": code,
        "message": message,
    }
    if reference:
        payload["reference"] = reference
    issues.append(payload)


def _expect_path_exists(
    project_root: Path,
    path: Path | None,
    *,
    issues: list[dict[str, str]],
    code: str,
    reference: str,
    label: str,
) -> bool:
    if path is None or not path.exists():
        _add_issue(
            issues,
            severity="error",
            code=code,
            reference=reference,
            message=f"{label} is missing.",
        )
        return False
    return True


def _compare_field(
    *,
    issues: list[dict[str, str]],
    reference: str,
    code: str,
    label: str,
    actual: Any,
    expected: Any,
) -> None:
    if actual != expected:
        _add_issue(
            issues,
            severity="error",
            code=code,
            reference=reference,
            message=f"{label} mismatch: expected {expected!r}, found {actual!r}.",
        )


def _extract_markdown_list(text: str, label: str) -> list[str]:
    items: list[str] = []
    in_section = False
    for line in text.splitlines():
        stripped = line.strip()
        if not in_section:
            if stripped == label:
                in_section = True
            continue
        if not stripped:
            if items:
                break
            continue
        if line.startswith("- "):
            items.append(line[2:].strip())
            continue
        if items:
            break
    return items


def _normalize_policy_path_text(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    while text.startswith("`") and text.endswith("`") and len(text) >= 2:
        text = text[1:-1].strip()
    if text.endswith("/"):
        text = text.rstrip("/")
    return text or None


def _load_required_json_object(
    *,
    project_root: Path,
    relative_path: str,
    issues: list[dict[str, str]],
    reference: str,
) -> dict[str, Any] | None:
    path = project_root / relative_path
    payload = _load_json(path)
    if not isinstance(payload, dict):
        _add_issue(
            issues,
            severity="error",
            code="unreadable_json",
            reference=reference,
            message=f"{relative_path} is missing or unreadable.",
        )
        return None
    return payload


def _audit_promoted_layer(project_root: Path, issues: list[dict[str, str]]) -> dict[str, Any]:
    pointers_index = _load_required_json_object(
        project_root=project_root,
        relative_path=PROMOTED_POINTERS_INDEX,
        issues=issues,
        reference=PROMOTED_POINTERS_INDEX,
    )
    current_index = _load_required_json_object(
        project_root=project_root,
        relative_path=PROMOTED_CURRENT_INDEX,
        issues=issues,
        reference=PROMOTED_CURRENT_INDEX,
    )

    role_state: dict[str, dict[str, Any]] = {}
    if pointers_index is None or current_index is None:
        return {
            "indexes": {},
            "roles": {},
        }

    if pointers_index != current_index:
        _add_issue(
            issues,
            severity="error",
            code="promoted_index_mismatch",
            reference=PROMOTED_CURRENT_INDEX,
            message="CURRENT_POINTERS.json and CURRENT_PROMOTED.json diverge.",
        )

    entries = current_index.get("entries", [])
    if not isinstance(entries, list):
        _add_issue(
            issues,
            severity="error",
            code="malformed_promoted_index",
            reference=PROMOTED_CURRENT_INDEX,
            message="Promoted current index entries are missing or not a list.",
        )
        entries = []

    seen_roles: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            _add_issue(
                issues,
                severity="error",
                code="malformed_promoted_index_entry",
                reference=PROMOTED_CURRENT_INDEX,
                message="Promoted index contains a non-object entry.",
            )
            continue
        role = str(entry.get("canonical_role", "")).strip()
        if not role:
            _add_issue(
                issues,
                severity="error",
                code="missing_promoted_role",
                reference=PROMOTED_CURRENT_INDEX,
                message="Promoted index entry is missing canonical_role.",
            )
            continue
        if role in seen_roles:
            _add_issue(
                issues,
                severity="error",
                code="duplicate_promoted_role",
                reference=role,
                message="Promoted index contains the same canonical role more than once.",
            )
            continue
        seen_roles.add(role)

        metadata_path = _resolve_path(project_root, entry.get("metadata_path"))
        pointer_path = _resolve_path(project_root, entry.get("pointer_manifest"))
        report_path = _resolve_path(project_root, entry.get("canonical_report_path"))
        legacy_root = _resolve_path(project_root, entry.get("legacy_payload_root"))

        paths_ok = all(
            (
                _expect_path_exists(
                    project_root,
                    metadata_path,
                    issues=issues,
                    code="missing_path",
                    reference=role,
                    label="metadata_path",
                ),
                _expect_path_exists(
                    project_root,
                    pointer_path,
                    issues=issues,
                    code="missing_path",
                    reference=role,
                    label="pointer_manifest",
                ),
                _expect_path_exists(
                    project_root,
                    report_path,
                    issues=issues,
                    code="missing_path",
                    reference=role,
                    label="canonical_report_path",
                ),
                _expect_path_exists(
                    project_root,
                    legacy_root,
                    issues=issues,
                    code="missing_path",
                    reference=role,
                    label="legacy_payload_root",
                ),
            ),
        )

        metadata = _load_json(metadata_path) if metadata_path is not None else None
        pointer = _load_json(pointer_path) if pointer_path is not None else None
        if not isinstance(metadata, dict):
            _add_issue(
                issues,
                severity="error",
                code="unreadable_json",
                reference=role,
                message="metadata.json is missing or unreadable.",
            )
            metadata = {}
        if not isinstance(pointer, dict):
            _add_issue(
                issues,
                severity="error",
                code="unreadable_json",
                reference=role,
                message="pointer_manifest.json is missing or unreadable.",
            )
            pointer = {}

        category = str(entry.get("category", ""))
        metadata_rel = _rel(project_root, metadata_path)
        pointer_rel = _rel(project_root, pointer_path)
        report_rel = _rel(project_root, report_path)
        legacy_rel = _rel(project_root, legacy_root)

        _compare_field(
            issues=issues,
            reference=role,
            code="promoted_field_mismatch",
            label="metadata canonical_role",
            actual=metadata.get("canonical_role"),
            expected=role,
        )
        _compare_field(
            issues=issues,
            reference=role,
            code="promoted_field_mismatch",
            label="metadata category",
            actual=metadata.get("category"),
            expected=category,
        )
        _compare_field(
            issues=issues,
            reference=role,
            code="promoted_field_mismatch",
            label="metadata canonical_report_path",
            actual=metadata.get("canonical_report_path"),
            expected=report_rel,
        )
        _compare_field(
            issues=issues,
            reference=role,
            code="promoted_field_mismatch",
            label="metadata legacy_payload_root",
            actual=metadata.get("legacy_payload_root"),
            expected=legacy_rel,
        )
        _compare_field(
            issues=issues,
            reference=role,
            code="promoted_field_mismatch",
            label="pointer canonical_role",
            actual=pointer.get("canonical_role"),
            expected=role,
        )
        _compare_field(
            issues=issues,
            reference=role,
            code="promoted_field_mismatch",
            label="pointer canonical_report_path",
            actual=pointer.get("canonical_report_path"),
            expected=report_rel,
        )
        _compare_field(
            issues=issues,
            reference=role,
            code="promoted_field_mismatch",
            label="pointer canonical_metadata_path",
            actual=pointer.get("canonical_metadata_path"),
            expected=metadata_rel,
        )
        _compare_field(
            issues=issues,
            reference=role,
            code="promoted_field_mismatch",
            label="pointer canonical_pointer_path",
            actual=pointer.get("canonical_pointer_path"),
            expected=pointer_rel,
        )
        _compare_field(
            issues=issues,
            reference=role,
            code="promoted_payload_mismatch",
            label="payload_summary",
            actual=pointer.get("payload_summary"),
            expected=metadata.get("payload_summary"),
        )
        _compare_field(
            issues=issues,
            reference=role,
            code="promoted_payload_mismatch",
            label="source_lineage",
            actual=pointer.get("source_lineage"),
            expected=metadata.get("source_lineage"),
        )

        actual_sha = _sha256_file(report_path) if report_path is not None else None
        if actual_sha is not None:
            _compare_field(
                issues=issues,
                reference=role,
                code="promoted_sha_mismatch",
                label="metadata canonical_report_sha256",
                actual=metadata.get("canonical_report_sha256"),
                expected=actual_sha,
            )
            _compare_field(
                issues=issues,
                reference=role,
                code="promoted_sha_mismatch",
                label="pointer canonical_report_sha256",
                actual=pointer.get("canonical_report_sha256"),
                expected=actual_sha,
            )

        role_state[role] = {
            "entry": dict(entry),
            "metadata": metadata,
            "pointer": pointer,
            "metadata_path": metadata_path,
            "pointer_path": pointer_path,
            "canonical_report_path": report_path,
            "legacy_payload_root": legacy_root,
            "paths_ok": paths_ok,
        }

    role_set = set(role_state)
    missing_roles = sorted(set(REQUIRED_PROMOTED_ROLES) - role_set)
    extra_roles = sorted(role_set - set(REQUIRED_PROMOTED_ROLES))
    for role in missing_roles:
        _add_issue(
            issues,
            severity="error",
            code="missing_promoted_role",
            reference=role,
            message="Required promoted role is missing from the promoted index.",
        )
    for role in extra_roles:
        _add_issue(
            issues,
            severity="warning",
            code="unexpected_promoted_role",
            reference=role,
            message="Promoted index contains an unexpected extra role.",
        )

    summary_roles = {
        role: {
            "category": state["entry"].get("category"),
            "report_path": _rel(project_root, state["canonical_report_path"]),
            "metadata_path": _rel(project_root, state["metadata_path"]),
            "pointer_path": _rel(project_root, state["pointer_path"]),
            "legacy_payload_root": _rel(project_root, state["legacy_payload_root"]),
        }
        for role, state in sorted(role_state.items())
    }
    return {
        "indexes": {
            "current_index_path": PROMOTED_CURRENT_INDEX,
            "pointer_index_path": PROMOTED_POINTERS_INDEX,
            "index_match": pointers_index == current_index,
        },
        "roles": summary_roles,
        "_state": role_state,
    }


def _audit_runtime_state(
    project_root: Path,
    issues: list[dict[str, str]],
    *,
    promoted_state: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    index_payload = _load_required_json_object(
        project_root=project_root,
        relative_path=PHASE3_RUNTIME_INDEX,
        issues=issues,
        reference=PHASE3_RUNTIME_INDEX,
    )
    if index_payload is None:
        return {}

    entries = index_payload.get("entries", [])
    if not isinstance(entries, list) or not entries:
        _add_issue(
            issues,
            severity="error",
            code="malformed_runtime_index",
            reference=PHASE3_RUNTIME_INDEX,
            message="Phase 3 runtime index entries are missing or empty.",
        )
        return {}

    matching_entries = [
        entry
        for entry in entries
        if isinstance(entry, dict) and str(entry.get("canonical_role")) == PHASE3_RUNTIME_ROLE
    ]
    if len(matching_entries) != 1:
        _add_issue(
            issues,
            severity="error",
            code="runtime_index_role_mismatch",
            reference=PHASE3_RUNTIME_INDEX,
            message="Phase 3 runtime index must contain exactly one active baseline entry.",
        )
        return {}

    entry = matching_entries[0]
    canonical_state_path = _resolve_path(project_root, entry.get("canonical_state_path"))
    pointer_path = _resolve_path(project_root, entry.get("pointer_manifest"))
    legacy_path = _resolve_path(project_root, entry.get("legacy_compatibility_path"))

    paths_ok = all(
        (
            _expect_path_exists(
                project_root,
                canonical_state_path,
                issues=issues,
                code="missing_path",
                reference=PHASE3_RUNTIME_ROLE,
                label="canonical_state_path",
            ),
            _expect_path_exists(
                project_root,
                pointer_path,
                issues=issues,
                code="missing_path",
                reference=PHASE3_RUNTIME_ROLE,
                label="pointer_manifest",
            ),
            _expect_path_exists(
                project_root,
                legacy_path,
                issues=issues,
                code="missing_path",
                reference=PHASE3_RUNTIME_ROLE,
                label="legacy_compatibility_path",
            ),
        ),
    )

    canonical_state = _load_json(canonical_state_path) if canonical_state_path is not None else None
    pointer = _load_json(pointer_path) if pointer_path is not None else None
    legacy_state = _load_json(legacy_path) if legacy_path is not None else None
    if not isinstance(canonical_state, dict):
        _add_issue(
            issues,
            severity="error",
            code="unreadable_json",
            reference=PHASE3_RUNTIME_ROLE,
            message="Canonical Phase 3 runtime state is missing or unreadable.",
        )
        canonical_state = {}
    if not isinstance(pointer, dict):
        _add_issue(
            issues,
            severity="error",
            code="unreadable_json",
            reference=PHASE3_RUNTIME_ROLE,
            message="Phase 3 runtime pointer manifest is missing or unreadable.",
        )
        pointer = {}
    if not isinstance(legacy_state, dict):
        _add_issue(
            issues,
            severity="error",
            code="unreadable_json",
            reference=PHASE3_RUNTIME_ROLE,
            message="Legacy compatibility Phase 3 baseline state is missing or unreadable.",
        )
        legacy_state = {}

    canonical_state_rel = _rel(project_root, canonical_state_path)
    pointer_rel = _rel(project_root, pointer_path)
    legacy_rel = _rel(project_root, legacy_path)

    _compare_field(
        issues=issues,
        reference=PHASE3_RUNTIME_ROLE,
        code="runtime_index_entry_mismatch",
        label="pointer canonical_role",
        actual=pointer.get("canonical_role"),
        expected=PHASE3_RUNTIME_ROLE,
    )
    _compare_field(
        issues=issues,
        reference=PHASE3_RUNTIME_ROLE,
        code="runtime_index_entry_mismatch",
        label="pointer canonical_state_path",
        actual=pointer.get("canonical_state_path"),
        expected=canonical_state_rel,
    )
    _compare_field(
        issues=issues,
        reference=PHASE3_RUNTIME_ROLE,
        code="runtime_index_entry_mismatch",
        label="pointer canonical_pointer_path",
        actual=pointer.get("canonical_pointer_path"),
        expected=pointer_rel,
    )
    _compare_field(
        issues=issues,
        reference=PHASE3_RUNTIME_ROLE,
        code="runtime_index_entry_mismatch",
        label="pointer legacy_compatibility_path",
        actual=pointer.get("legacy_compatibility_path"),
        expected=legacy_rel,
    )

    canonical_sha = _sha256_file(canonical_state_path) if canonical_state_path is not None else None
    legacy_sha = _sha256_file(legacy_path) if legacy_path is not None else None
    if canonical_sha is not None:
        _compare_field(
            issues=issues,
            reference=PHASE3_RUNTIME_ROLE,
            code="runtime_state_sha_mismatch",
            label="pointer canonical_state_sha256",
            actual=pointer.get("canonical_state_sha256"),
            expected=canonical_sha,
        )
    if legacy_sha is not None:
        _compare_field(
            issues=issues,
            reference=PHASE3_RUNTIME_ROLE,
            code="runtime_state_sha_mismatch",
            label="pointer legacy_compatibility_sha256",
            actual=pointer.get("legacy_compatibility_sha256"),
            expected=legacy_sha,
        )
    if canonical_state != legacy_state:
        _add_issue(
            issues,
            severity="error",
            code="runtime_state_copy_drift",
            reference=PHASE3_RUNTIME_ROLE,
            message="Canonical Phase 3 runtime state and legacy compatibility copy diverge.",
        )

    phase2_role = promoted_state.get("phase2_baselines_current")
    if phase2_role is not None:
        expected_baseline_report = _rel(project_root, phase2_role["canonical_report_path"])
        _compare_field(
            issues=issues,
            reference=PHASE3_RUNTIME_ROLE,
            code="runtime_lineage_mismatch",
            label="canonical state source_baseline_report",
            actual=canonical_state.get("source_baseline_report"),
            expected=expected_baseline_report,
        )
        _compare_field(
            issues=issues,
            reference=PHASE3_RUNTIME_ROLE,
            code="runtime_lineage_mismatch",
            label="pointer source_baseline_report",
            actual=dict(pointer.get("source_lineage", {})).get("source_baseline_report"),
            expected=expected_baseline_report,
        )

    payload_summary = dict(pointer.get("payload_summary", {}))
    manifest = dict(canonical_state.get("manifest", {}))
    _compare_field(
        issues=issues,
        reference=PHASE3_RUNTIME_ROLE,
        code="runtime_summary_mismatch",
        label="payload_summary manifest_run_id",
        actual=payload_summary.get("manifest_run_id"),
        expected=manifest.get("run_id"),
    )
    _compare_field(
        issues=issues,
        reference=PHASE3_RUNTIME_ROLE,
        code="runtime_summary_mismatch",
        label="payload_summary selected_models_count",
        actual=payload_summary.get("selected_models_count"),
        expected=len(canonical_state.get("selected_models", []) or []),
    )

    return {
        "canonical_state_path": canonical_state_rel,
        "pointer_path": pointer_rel,
        "legacy_compatibility_path": legacy_rel,
        "canonical_state_sha256": canonical_sha,
        "legacy_compatibility_sha256": legacy_sha,
        "paths_ok": paths_ok,
        "_state": {
            "entry": dict(entry),
            "canonical_state": canonical_state,
            "pointer": pointer,
            "legacy_state": legacy_state,
            "canonical_state_path": canonical_state_path,
            "pointer_path": pointer_path,
            "legacy_path": legacy_path,
        },
    }


def _audit_phase_current_indices(
    project_root: Path,
    issues: list[dict[str, str]],
    *,
    promoted_state: dict[str, dict[str, Any]],
    runtime_state: dict[str, Any],
) -> dict[str, Any]:
    summaries: dict[str, dict[str, Any]] = {}
    state: dict[str, dict[str, Any]] = {}

    for phase, relative_path in PHASE_CURRENT_FILES.items():
        payload = _load_required_json_object(
            project_root=project_root,
            relative_path=relative_path,
            issues=issues,
            reference=relative_path,
        )
        if payload is None:
            continue
        state[phase] = payload
        summaries[phase] = {
            "current_index_path": relative_path,
            "current_stage": payload.get("current_stage"),
        }

    phase2 = state.get("phase2")
    phase3 = state.get("phase3")
    phase4 = state.get("phase4")
    if phase2 is not None:
        source_run_dir = _resolve_path(project_root, phase2.get("source_run_dir"))
        promoted_report_path = _resolve_path(project_root, phase2.get("promoted_report_path"))
        active_runtime_path = _resolve_path(project_root, phase2.get("active_runtime_state_path"))
        _expect_path_exists(
            project_root,
            source_run_dir,
            issues=issues,
            code="experiment_missing_path",
            reference="experiments/phase2/CURRENT.json",
            label="phase2 source_run_dir",
        )
        _compare_field(
            issues=issues,
            reference="experiments/phase2/CURRENT.json",
            code="experiment_pointer_mismatch",
            label="phase2 promoted_report_path",
            actual=_rel(project_root, promoted_report_path),
            expected=_rel(project_root, promoted_state.get("phase2_baselines_current", {}).get("canonical_report_path")),
        )
        _compare_field(
            issues=issues,
            reference="experiments/phase2/CURRENT.json",
            code="experiment_pointer_mismatch",
            label="phase2 active_runtime_state_path",
            actual=_rel(project_root, active_runtime_path),
            expected=_rel(project_root, runtime_state.get("canonical_state_path")),
        )
        phase2_metadata = promoted_state.get("phase2_baselines_current", {}).get("metadata", {})
        expected_source_report = _resolve_path(
            project_root,
            dict(phase2_metadata.get("source_lineage", {})).get("source_matrix_report"),
        )
        if expected_source_report is not None:
            _compare_field(
                issues=issues,
                reference="experiments/phase2/CURRENT.json",
                code="experiment_pointer_mismatch",
                label="phase2 source_run_dir",
                actual=_rel(project_root, source_run_dir),
                expected=_rel(project_root, expected_source_report.parent),
            )
        summaries["phase2"].update(
            {
                "source_run_dir": _rel(project_root, source_run_dir),
                "promoted_report_path": _rel(project_root, promoted_report_path),
                "active_runtime_state_path": _rel(project_root, active_runtime_path),
            },
        )

    if phase3 is not None:
        final_optuna_report_path = _resolve_path(project_root, phase3.get("final_optuna_report_path"))
        best_models_report_path = _resolve_path(project_root, phase3.get("best_models_report_path"))
        best_models_dir = _resolve_path(project_root, phase3.get("best_models_dir"))
        _expect_path_exists(
            project_root,
            final_optuna_report_path,
            issues=issues,
            code="experiment_missing_path",
            reference="experiments/phase3/CURRENT.json",
            label="phase3 final_optuna_report_path",
        )
        _compare_field(
            issues=issues,
            reference="experiments/phase3/CURRENT.json",
            code="experiment_pointer_mismatch",
            label="phase3 final_optuna_report_path",
            actual=_rel(project_root, final_optuna_report_path),
            expected=_rel(
                project_root,
                _resolve_path(
                    project_root,
                    dict(promoted_state.get("phase3_winners_current", {}).get("metadata", {}).get("source_lineage", {})).get(
                        "source_final_optuna_report",
                    ),
                ),
            ),
        )
        _compare_field(
            issues=issues,
            reference="experiments/phase3/CURRENT.json",
            code="experiment_pointer_mismatch",
            label="phase3 best_models_report_path",
            actual=_rel(project_root, best_models_report_path),
            expected=_rel(project_root, promoted_state.get("phase3_winners_current", {}).get("canonical_report_path")),
        )
        _compare_field(
            issues=issues,
            reference="experiments/phase3/CURRENT.json",
            code="experiment_pointer_mismatch",
            label="phase3 best_models_dir",
            actual=_rel(project_root, best_models_dir),
            expected=_rel(project_root, promoted_state.get("phase3_winners_current", {}).get("legacy_payload_root")),
        )
        final_optuna_report = _load_json(final_optuna_report_path) if final_optuna_report_path is not None else None
        if isinstance(final_optuna_report, dict):
            auto_iteration_report = _resolve_archivable_run_path(
                project_root,
                final_optuna_report.get("source_auto_iteration_report"),
            )
            summaries["phase3"]["auto_iteration_report_path"] = _rel(project_root, auto_iteration_report)
        summaries["phase3"].update(
            {
                "final_optuna_report_path": _rel(project_root, final_optuna_report_path),
                "best_models_report_path": _rel(project_root, best_models_report_path),
                "best_models_dir": _rel(project_root, best_models_dir),
            },
        )

    if phase4 is not None:
        production_report_path = _resolve_path(project_root, phase4.get("production_report_path"))
        run_dir = _resolve_path(project_root, phase4.get("run_dir"))
        source_four_track_report = _resolve_path(project_root, phase4.get("source_four_track_report"))
        _expect_path_exists(
            project_root,
            production_report_path,
            issues=issues,
            code="experiment_missing_path",
            reference="experiments/phase4/CURRENT.json",
            label="phase4 production_report_path",
        )
        _expect_path_exists(
            project_root,
            run_dir,
            issues=issues,
            code="experiment_missing_path",
            reference="experiments/phase4/CURRENT.json",
            label="phase4 run_dir",
        )
        _compare_field(
            issues=issues,
            reference="experiments/phase4/CURRENT.json",
            code="experiment_pointer_mismatch",
            label="phase4 production_report_path",
            actual=_rel(project_root, production_report_path),
            expected=_rel(project_root, promoted_state.get("phase4_production_current", {}).get("canonical_report_path")),
        )
        _compare_field(
            issues=issues,
            reference="experiments/phase4/CURRENT.json",
            code="experiment_pointer_mismatch",
            label="phase4 run_dir",
            actual=_rel(project_root, run_dir),
            expected=_rel(project_root, production_report_path.parent if production_report_path is not None else None),
        )
        _compare_field(
            issues=issues,
            reference="experiments/phase4/CURRENT.json",
            code="experiment_pointer_mismatch",
            label="phase4 source_four_track_report",
            actual=_rel(project_root, source_four_track_report),
            expected=_rel(project_root, promoted_state.get("phase4_locked_current", {}).get("canonical_report_path")),
        )
        summaries["phase4"].update(
            {
                "production_report_path": _rel(project_root, production_report_path),
                "run_dir": _rel(project_root, run_dir),
                "source_four_track_report": _rel(project_root, source_four_track_report),
            },
        )

    return {
        "phases": summaries,
        "_state": state,
    }


def _audit_retention_policy(
    project_root: Path,
    issues: list[dict[str, str]],
    *,
    promoted_state: dict[str, dict[str, Any]],
    runtime_state: dict[str, Any],
    phase_state: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    policy_path = project_root / RETENTION_POLICY_PATH
    if not policy_path.exists():
        _add_issue(
            issues,
            severity="error",
            code="missing_path",
            reference=RETENTION_POLICY_PATH,
            message="RUNS_RETENTION_POLICY.md is missing.",
        )
        return {}

    policy_text = policy_path.read_text(encoding="utf-8")
    listed_lineage = _extract_markdown_list(policy_text, RETENTION_LINEAGE_LABEL)
    listed_assets = _extract_markdown_list(policy_text, RETENTION_ASSET_LABEL)
    listed_lineage_set = {
        normalized
        for item in listed_lineage
        if (normalized := _normalize_policy_path_text(item)) is not None
    }
    listed_asset_set = {
        normalized
        for item in listed_assets
        if (normalized := _normalize_policy_path_text(item)) is not None
    }

    required_lineage: set[str] = set()
    required_assets: set[str] = set()

    phase2 = phase_state.get("phase2", {})
    phase3 = phase_state.get("phase3", {})
    phase4 = phase_state.get("phase4", {})

    phase2_run_dir = _normalize_policy_path_text(
        _rel(project_root, _resolve_path(project_root, phase2.get("source_run_dir"))),
    )
    if phase2_run_dir:
        required_lineage.add(phase2_run_dir)

    phase3_final_optuna_report = _resolve_path(project_root, phase3.get("final_optuna_report_path"))
    if phase3_final_optuna_report is not None:
        required_lineage.add(_normalize_policy_path_text(_rel(project_root, phase3_final_optuna_report.parent)))
        required_assets.add(
            _normalize_policy_path_text(_rel(project_root, phase3_final_optuna_report.parent / "finalists")),
        )

        final_optuna_payload = _load_json(phase3_final_optuna_report)
        if isinstance(final_optuna_payload, dict):
            auto_iteration_report = _resolve_archivable_run_path(
                project_root,
                final_optuna_payload.get("source_auto_iteration_report"),
            )
            if auto_iteration_report is not None:
                required_lineage.add(_normalize_policy_path_text(_rel(project_root, auto_iteration_report.parent)))

    phase4_locked_report = promoted_state.get("phase4_locked_current", {}).get("canonical_report_path")
    if phase4_locked_report is not None:
        required_lineage.add(_normalize_policy_path_text(_rel(project_root, phase4_locked_report.parent)))
    phase4_paper_report = promoted_state.get("phase4_paper_current", {}).get("canonical_report_path")
    if phase4_paper_report is not None:
        required_lineage.add(_normalize_policy_path_text(_rel(project_root, phase4_paper_report.parent)))
    phase4_production_report = _resolve_path(project_root, phase4.get("production_report_path"))
    if phase4_production_report is not None:
        required_lineage.add(_normalize_policy_path_text(_rel(project_root, phase4_production_report.parent)))

    phase4_locked_metadata = promoted_state.get("phase4_locked_current", {}).get("metadata", {})
    friction_report = _resolve_path(
        project_root,
        dict(phase4_locked_metadata.get("source_lineage", {})).get("source_friction_report"),
    )
    if friction_report is not None:
        required_lineage.add(_normalize_policy_path_text(_rel(project_root, friction_report.parent)))

    phase3_promoted_report = promoted_state.get("phase3_winners_current", {}).get("canonical_report_path")
    if phase3_promoted_report is not None:
        required_assets.add(_normalize_policy_path_text(_rel(project_root, phase3_promoted_report)))
        best_models_report = _load_json(phase3_promoted_report)
        if isinstance(best_models_report, dict):
            for item in best_models_report.get("selected_models", []) or []:
                if not isinstance(item, dict):
                    continue
                best_model_path = _resolve_path(project_root, item.get("best_model_path"))
                if best_model_path is not None:
                    required_assets.add(_normalize_policy_path_text(_rel(project_root, best_model_path)))

    for relative_path in EXPLICIT_CONTROL_PLANE_ASSET_PATHS:
        explicit_path = project_root / relative_path
        if explicit_path.exists():
            required_assets.add(_normalize_policy_path_text(relative_path))

    required_lineage.discard(None)
    required_assets.discard(None)

    for relative_path in sorted(required_lineage):
        if relative_path not in listed_lineage_set:
            _add_issue(
                issues,
                severity="error",
                code="retention_policy_missing_required_path",
                reference=RETENTION_POLICY_PATH,
                message=f"Retention policy is missing required protected lineage path: {relative_path}.",
            )
    for relative_path in sorted(required_assets):
        if relative_path not in listed_asset_set:
            _add_issue(
                issues,
                severity="error",
                code="retention_policy_missing_required_path",
                reference=RETENTION_POLICY_PATH,
                message=f"Retention policy is missing required protected asset path: {relative_path}.",
            )

    for relative_path in sorted(listed_lineage_set | listed_asset_set):
        path = project_root / relative_path
        if not path.exists():
            _add_issue(
                issues,
                severity="error",
                code="retention_policy_missing_disk_path",
                reference=RETENTION_POLICY_PATH,
                message=f"Retention policy references a path that does not exist: {relative_path}.",
            )

    return {
        "policy_path": RETENTION_POLICY_PATH,
        "listed_lineage_paths": sorted(listed_lineage_set),
        "listed_asset_paths": sorted(listed_asset_set),
        "required_lineage_paths": sorted(required_lineage),
        "required_asset_paths": sorted(required_assets),
    }


def audit_control_plane(project_root: Path) -> dict[str, Any]:
    issues: list[dict[str, str]] = []

    promoted_summary = _audit_promoted_layer(project_root, issues)
    promoted_state = dict(promoted_summary.pop("_state", {}))
    runtime_summary = _audit_runtime_state(
        project_root,
        issues,
        promoted_state=promoted_state,
    )
    runtime_state = dict(runtime_summary.pop("_state", {}))
    phase_summary = _audit_phase_current_indices(
        project_root,
        issues,
        promoted_state=promoted_state,
        runtime_state=runtime_state,
    )
    phase_state = dict(phase_summary.pop("_state", {}))
    retention_summary = _audit_retention_policy(
        project_root,
        issues,
        promoted_state=promoted_state,
        runtime_state=runtime_state,
        phase_state=phase_state,
    )

    error_count = sum(1 for item in issues if item["severity"] == "error")
    warning_count = sum(1 for item in issues if item["severity"] == "warning")
    return {
        "project_root": str(project_root),
        "status": "ok" if error_count == 0 else "error",
        "error_count": error_count,
        "warning_count": warning_count,
        "issues": issues,
        "summary": {
            "promoted": promoted_summary,
            "runtime_state": runtime_summary,
            "phases": phase_summary["phases"],
            "retention_policy": retention_summary,
        },
    }


__all__ = [
    "PROMOTED_CURRENT_INDEX",
    "PROMOTED_POINTERS_INDEX",
    "PHASE3_RUNTIME_INDEX",
    "PHASE_CURRENT_FILES",
    "RETENTION_POLICY_PATH",
    "audit_control_plane",
]
