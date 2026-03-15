from __future__ import annotations

"""Non-destructive audit helpers for the small-log surface contract."""

from pathlib import Path
import re
from typing import Any


CANONICAL_LOG_ROOTS = {
    "active": "runtime/logs/active",
    "maintenance": "runtime/logs/maintenance",
}
LEGACY_LOG_ROOTS = {
    "top_level_logs": "logs",
    "runs_logs": "runs/logs",
    "runs_launcher_logs": "runs/launcher_logs",
}
ACTIVE_CODE_ROOTS = (
    "src",
    "scripts/pipeline",
    "scripts/maintenance",
)
LEGACY_CODE_ROOTS = ("scripts/legacy",)
ALLOWLISTED_REFERENCE_FILES = {
    "src/runtime/log_surface_audit.py",
    "scripts/maintenance/audit_log_surface.py",
}
TEXT_SUFFIXES = {".py", ".sh"}
TOP_LEVEL_LOGS_PATTERN = re.compile(r"(?<!runtime/)(?<!runs/)(?<![A-Za-z0-9_.\-/])logs/")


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


def _iter_text_files(project_root: Path, relative_root: str) -> list[Path]:
    root = project_root / relative_root
    if not root.exists():
        return []

    paths: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part == "__pycache__" for part in path.parts):
            continue
        if path.suffix not in TEXT_SUFFIXES:
            continue
        paths.append(path)
    return sorted(paths)


def _relative_to_project(project_root: Path, path: Path) -> str:
    return str(path.relative_to(project_root))


def _legacy_patterns_for_line(line: str) -> list[str]:
    matches: list[str] = []
    if "runs/launcher_logs/" in line:
        matches.append("runs/launcher_logs/")
    if "runs/logs/" in line:
        matches.append("runs/logs/")
    if TOP_LEVEL_LOGS_PATTERN.search(line):
        matches.append("logs/")
    return matches


def _scan_surface_for_legacy_refs(
    project_root: Path,
    relative_roots: tuple[str, ...],
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for relative_root in relative_roots:
        for path in _iter_text_files(project_root, relative_root):
            relative_path = _relative_to_project(project_root, path)
            if relative_path in ALLOWLISTED_REFERENCE_FILES:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                text = path.read_text(encoding="utf-8", errors="ignore")
            for line_no, line in enumerate(text.splitlines(), start=1):
                for pattern in _legacy_patterns_for_line(line):
                    matches.append(
                        {
                            "path": relative_path,
                            "line": line_no,
                            "pattern": pattern,
                        },
                    )
    return matches


def _count_files(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(1 for path in root.rglob("*") if path.is_file())


def _sample_files(project_root: Path, root: Path, *, limit: int = 8) -> list[str]:
    if not root.exists():
        return []
    sample: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        sample.append(_relative_to_project(project_root, path))
        if len(sample) >= limit:
            break
    return sample


def audit_log_surface(project_root: Path) -> dict[str, Any]:
    issues: list[dict[str, str]] = []

    canonical_roots: dict[str, dict[str, Any]] = {}
    for role, relative_path in CANONICAL_LOG_ROOTS.items():
        root = project_root / relative_path
        canonical_roots[role] = {
            "path": relative_path,
            "exists": root.exists(),
            "file_count": _count_files(root),
        }
        if not root.exists():
            _add_issue(
                issues,
                severity="warning",
                code="missing_canonical_log_root",
                reference=relative_path,
                message=f"Canonical log root {relative_path} is missing.",
            )

    legacy_roots: dict[str, dict[str, Any]] = {}
    for role, relative_path in LEGACY_LOG_ROOTS.items():
        root = project_root / relative_path
        legacy_roots[role] = {
            "path": relative_path,
            "exists": root.exists(),
            "file_count": _count_files(root),
            "sample_files": _sample_files(project_root, root),
        }

    active_refs = _scan_surface_for_legacy_refs(project_root, ACTIVE_CODE_ROOTS)
    legacy_refs = _scan_surface_for_legacy_refs(project_root, LEGACY_CODE_ROOTS)

    for item in active_refs:
        _add_issue(
            issues,
            severity="error",
            code="active_surface_references_legacy_log_root",
            reference=f"{item['path']}:{item['line']}",
            message=f"Active code references legacy log root {item['pattern']}.",
        )

    error_count = sum(1 for item in issues if item["severity"] == "error")
    warning_count = sum(1 for item in issues if item["severity"] == "warning")

    return {
        "status": "error" if error_count else "warning" if warning_count else "ok",
        "error_count": error_count,
        "warning_count": warning_count,
        "issues": issues,
        "summary": {
            "canonical_roots": canonical_roots,
            "legacy_roots": legacy_roots,
            "active_surface_references": active_refs,
            "legacy_surface_references": legacy_refs,
            "allowlisted_reference_files": sorted(ALLOWLISTED_REFERENCE_FILES),
        },
    }
