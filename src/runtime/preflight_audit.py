from __future__ import annotations

"""Aggregate preflight audit helpers for active repo contracts."""

from pathlib import Path
from typing import Any, Callable

from src.runtime.control_plane_audit import audit_control_plane
from src.runtime.docs_contract_audit import audit_docs_contract
from src.runtime.legacy_surface_audit import audit_legacy_surface
from src.runtime.live_state_policy import audit_live_state_policy
from src.runtime.log_surface_audit import audit_log_surface


DEFAULT_AUDITS = (
    "control_plane",
    "live_state_policy",
    "log_surface",
    "legacy_surface",
    "docs_contract",
)


def _run_control_plane(project_root: Path) -> dict[str, Any]:
    return audit_control_plane(project_root)


def _run_live_state_policy(project_root: Path) -> dict[str, Any]:
    return audit_live_state_policy(project_root).to_dict()


def _run_log_surface(project_root: Path) -> dict[str, Any]:
    return audit_log_surface(project_root)


def _run_legacy_surface(project_root: Path) -> dict[str, Any]:
    return audit_legacy_surface(project_root)


def _run_docs_contract(project_root: Path) -> dict[str, Any]:
    return audit_docs_contract(project_root)


AUDIT_RUNNERS: dict[str, Callable[[Path], dict[str, Any]]] = {
    "control_plane": _run_control_plane,
    "live_state_policy": _run_live_state_policy,
    "log_surface": _run_log_surface,
    "legacy_surface": _run_legacy_surface,
    "docs_contract": _run_docs_contract,
}


def _coerce_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _derive_status(report: dict[str, Any]) -> str:
    explicit = str(report.get("status", "")).strip()
    if explicit:
        return explicit
    error_count = _coerce_int(report.get("error_count", 0))
    warning_count = _coerce_int(report.get("warning_count", 0))
    if error_count:
        return "error"
    if warning_count:
        return "warning"
    return "ok"


def _normalize_issue_payload(audit_name: str, report: dict[str, Any]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []

    if audit_name == "live_state_policy":
        for file_item in report.get("files", []):
            file_path = str(file_item.get("path", "")).strip()
            for issue in file_item.get("issues", []):
                normalized.append(
                    {
                        "audit": audit_name,
                        "severity": str(issue.get("severity", "warning")),
                        "code": str(issue.get("issue_code", "unknown_issue")),
                        "reference": str(issue.get("reference", file_path) or file_path),
                        "message": str(issue.get("message", "")),
                        "path": file_path,
                    },
                )
        return normalized

    for issue in report.get("issues", []):
        normalized.append(
            {
                "audit": audit_name,
                "severity": str(issue.get("severity", "warning")),
                "code": str(issue.get("code", "unknown_issue")),
                "reference": str(issue.get("reference", "")),
                "message": str(issue.get("message", "")),
                "path": str(issue.get("path", "")),
            },
        )
    return normalized


def audit_preflight(project_root: Path, *, selected_audits: tuple[str, ...] = DEFAULT_AUDITS) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    reports: dict[str, dict[str, Any]] = {}
    selected = tuple(selected_audits)

    for audit_name in selected:
        runner = AUDIT_RUNNERS.get(audit_name)
        if runner is None:
            issues.append(
                {
                    "audit": audit_name,
                    "severity": "error",
                    "code": "unknown_audit",
                    "reference": audit_name,
                    "message": f"Unknown preflight audit {audit_name!r}.",
                    "path": "",
                },
            )
            reports[audit_name] = {
                "status": "error",
                "error_count": 1,
                "warning_count": 0,
                "issues": [],
                "summary": {},
            }
            continue
        try:
            report = runner(project_root)
        except Exception as exc:  # pragma: no cover - exercised by tests via monkeypatch
            issues.append(
                {
                    "audit": audit_name,
                    "severity": "error",
                    "code": "audit_execution_failed",
                    "reference": audit_name,
                    "message": f"{type(exc).__name__}: {exc}",
                    "path": "",
                },
            )
            reports[audit_name] = {
                "status": "error",
                "error_count": 1,
                "warning_count": 0,
                "issues": [],
                "summary": {},
            }
            continue

        reports[audit_name] = report
        issues.extend(_normalize_issue_payload(audit_name, report))

    warning_count = sum(1 for item in issues if item["severity"] == "warning")
    error_count = sum(1 for item in issues if item["severity"] == "error")

    per_audit = {
        audit_name: {
            "status": _derive_status(reports[audit_name]),
            "error_count": _coerce_int(reports[audit_name].get("error_count", 0)),
            "warning_count": _coerce_int(reports[audit_name].get("warning_count", 0)),
        }
        for audit_name in selected
        if audit_name in reports
    }

    status = "error" if error_count else "warning" if warning_count else "ok"
    return {
        "status": status,
        "error_count": error_count,
        "warning_count": warning_count,
        "audit_count": len(selected),
        "selected_audits": list(selected),
        "issues": issues,
        "summary": {
            "per_audit": per_audit,
        },
        "reports": reports,
    }


__all__ = [
    "AUDIT_RUNNERS",
    "DEFAULT_AUDITS",
    "audit_preflight",
]
