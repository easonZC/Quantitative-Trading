from __future__ import annotations

"""Audit helpers for canonical live-state git policy."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


TRACKED_LIVE_STATE_GLOBS: tuple[str, ...] = (
    "artifacts/promoted/CURRENT_POINTERS.json",
    "artifacts/promoted/CURRENT_PROMOTED.json",
    "artifacts/promoted/*/current/*.json",
    "runtime/state/phase3/*.json",
    "experiments/phase2/CURRENT.json",
    "experiments/phase3/CURRENT.json",
    "experiments/phase4/CURRENT.json",
    "conf/exec/baseline_report_phase3_active.json",
)
GENERATED_LIVE_STATE_GLOBS: tuple[str, ...] = (
    "experiments/phase2/runs/**/*.json",
    "experiments/phase3/runs/**/*.json",
    "experiments/phase4/runs/**/*.json",
)
EPHEMERAL_ABSOLUTE_TOKENS: tuple[str, ...] = (
    "/tmp/",
    "\\tmp\\",
    "pytest-of-root",
    "/var/folders/",
    "\\AppData\\Local\\Temp\\",
)
PATH_SUFFIXES: tuple[str, ...] = (
    ".json",
    ".pt",
    ".pth",
    ".parquet",
    ".csv",
    ".yaml",
    ".yml",
    ".txt",
)


@dataclass(frozen=True)
class LiveStateIssue:
    severity: str
    issue_code: str
    reference: str
    message: str


@dataclass(frozen=True)
class LiveStateFileAudit:
    path: str
    reference_count: int
    issues: list[LiveStateIssue]


@dataclass(frozen=True)
class LiveStateAuditReport:
    tracked_file_count: int
    generated_file_count: int
    warning_count: int
    error_count: int
    files: list[LiveStateFileAudit]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_non_strict(path: Path) -> Path:
    return path.resolve(strict=False)


def _is_under(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _looks_like_path(value: str) -> bool:
    text = value.strip()
    if not text:
        return False
    if "/" in text or "\\" in text:
        return True
    return text.lower().endswith(PATH_SUFFIXES)


def _iter_string_paths(payload: Any) -> list[str]:
    resolved: list[str] = []

    def _walk(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                _walk(item)
            return
        if isinstance(value, list):
            for item in value:
                _walk(item)
            return
        if isinstance(value, str) and _looks_like_path(value):
            resolved.append(value)

    _walk(payload)
    return resolved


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


def _collect_paths(project_root: Path, patterns: tuple[str, ...]) -> list[Path]:
    collected: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in sorted(project_root.glob(pattern)):
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            collected.append(path)
    return collected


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


def _classify_reference(project_root: Path, reference: str) -> LiveStateIssue | None:
    raw = reference.strip()
    if not raw or not _looks_like_path(raw):
        return None
    path = Path(raw)
    if not path.is_absolute():
        return None

    lowered = raw.replace("\\", "/").lower()
    for token in EPHEMERAL_ABSOLUTE_TOKENS:
        if token.replace("\\", "/").lower() in lowered:
            return LiveStateIssue(
                severity="error",
                issue_code="ephemeral_absolute_reference",
                reference=raw,
                message="Ephemeral absolute path leaked into repo-tracked live state.",
            )

    relocated = _try_relocate_to_repo(project_root, path)
    if relocated is None:
        return LiveStateIssue(
            severity="warning",
            issue_code="external_absolute_reference",
            reference=raw,
            message="Absolute path points outside the repo and is not relocatable to the current checkout.",
        )

    project_root_resolved = _resolve_non_strict(project_root)
    path_resolved = _resolve_non_strict(path)
    if _is_under(project_root_resolved, path_resolved):
        return LiveStateIssue(
            severity="warning",
            issue_code="repo_absolute_reference",
            reference=raw,
            message="Repo-tracked live state should prefer repo-relative paths over absolute checkout paths.",
        )

    return LiveStateIssue(
        severity="warning",
        issue_code="relocatable_absolute_reference",
        reference=raw,
        message="Absolute path is relocatable to the current checkout; prefer repo-relative storage.",
    )


def audit_live_state_policy(project_root: Path) -> LiveStateAuditReport:
    tracked_files = _collect_paths(project_root, TRACKED_LIVE_STATE_GLOBS)
    generated_files = _collect_paths(project_root, GENERATED_LIVE_STATE_GLOBS)

    file_audits: list[LiveStateFileAudit] = []
    warning_count = 0
    error_count = 0
    for path in tracked_files:
        payload = _load_json(path)
        issues: list[LiveStateIssue] = []
        if payload is None:
            issues.append(
                LiveStateIssue(
                    severity="error",
                    issue_code="unreadable_json",
                    reference=str(path),
                    message="Tracked live-state file is missing or unreadable.",
                ),
            )
        else:
            for reference in _iter_string_paths(payload):
                issue = _classify_reference(project_root, reference)
                if issue is None:
                    continue
                issues.append(issue)

        warning_count += sum(1 for issue in issues if issue.severity == "warning")
        error_count += sum(1 for issue in issues if issue.severity == "error")
        file_audits.append(
            LiveStateFileAudit(
                path=str(path.relative_to(project_root)),
                reference_count=0 if payload is None else len(_iter_string_paths(payload)),
                issues=issues,
            ),
        )

    return LiveStateAuditReport(
        tracked_file_count=len(tracked_files),
        generated_file_count=len(generated_files),
        warning_count=warning_count,
        error_count=error_count,
        files=file_audits,
    )


__all__ = [
    "GENERATED_LIVE_STATE_GLOBS",
    "TRACKED_LIVE_STATE_GLOBS",
    "LiveStateAuditReport",
    "LiveStateFileAudit",
    "LiveStateIssue",
    "audit_live_state_policy",
]
