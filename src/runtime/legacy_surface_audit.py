from __future__ import annotations

"""Non-destructive audit helpers for retired-path drift in active surfaces."""

from pathlib import Path
import re
from typing import Any


ROOT_DOC_FILES = (
    "README.md",
    "ARCHITECTURE.md",
    "ARTIFACTS.md",
    "PIPELINE.md",
    "RUNS_RETENTION_POLICY.md",
    "scripts/README.md",
    "src/pipeline/README.md",
)
DOC_ROOTS = ("docs",)
CODE_ROOTS = (
    "src",
    "conf",
    "scripts/pipeline",
    "scripts/maintenance",
)
DOC_TEXT_SUFFIXES = {".md"}
CODE_TEXT_SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".json"}
SKIP_PREFIXES = (
    "archive/",
    "docs/archive/",
    "scripts/legacy/",
)
ALLOWLISTED_REFERENCE_FILES = {
    "src/runtime/docs_contract_audit.py",
    "src/runtime/legacy_surface_audit.py",
    "scripts/maintenance/audit_legacy_surface.py",
}
COMPAT23_LABEL = "phase23"
SMOKE_COMPAT23_BASENAME = "smoke_" + COMPAT23_LABEL + "_run.py"
ALLOWED_COMPAT23_CODE_FILES = {
    "src/pipeline/__init__.py",
    "scripts/pipeline/" + SMOKE_COMPAT23_BASENAME,
}
COMPAT23_PATTERN = re.compile(
    rf"{COMPAT23_LABEL}_|(?<![A-Za-z0-9_]){COMPAT23_LABEL}(?![A-Za-z0-9_])|"
    rf"{re.escape(SMOKE_COMPAT23_BASENAME)}|run_smoke_{COMPAT23_LABEL}",
)

RETIRED_REFERENCE_RULES = (
    {
        "pattern": "repo_catalog/",
        "replacement": "docs/archive/repo_cleanup/RUNS_CATALOG.md",
        "code": "retired_repo_catalog_root",
    },
    {
        "pattern": "docs/Lean/",
        "replacement": "Lean/",
        "code": "retired_docs_lean_root",
    },
    {
        "pattern": "scripts/audit_runs_retention.py",
        "replacement": "scripts/maintenance/audit_runs_retention.py",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/check_phase2_progress.sh",
        "replacement": "scripts/legacy/check_phase2_progress.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/check_phase3_final_optuna_status.sh",
        "replacement": "scripts/legacy/check_phase3_final_optuna_status.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/monitor_best_models_real.sh",
        "replacement": "scripts/legacy/monitor_best_models_real.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/monitor_phase3_final_optuna.sh",
        "replacement": "scripts/legacy/monitor_phase3_final_optuna.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/watch_phase2_health.sh",
        "replacement": "scripts/legacy/watch_phase2_health.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/run_phase3_final_optuna.sh",
        "replacement": "scripts/legacy/run_phase3_final_optuna.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/run_real_pipeline.sh",
        "replacement": "scripts/legacy/run_real_pipeline.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/run_real_pipeline_when_gpu_ready.sh",
        "replacement": "scripts/legacy/run_real_pipeline_when_gpu_ready.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/" + SMOKE_COMPAT23_BASENAME,
        "replacement": "scripts/pipeline/" + SMOKE_COMPAT23_BASENAME,
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/smoke_phase2_matrix_run.py",
        "replacement": "scripts/pipeline/smoke_phase2_matrix_run.py",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/maintenance/check_phase2_progress.sh",
        "replacement": "scripts/legacy/check_phase2_progress.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/maintenance/check_phase3_final_optuna_status.sh",
        "replacement": "scripts/legacy/check_phase3_final_optuna_status.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/maintenance/monitor_best_models_real.sh",
        "replacement": "scripts/legacy/monitor_best_models_real.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/maintenance/monitor_phase3_final_optuna.sh",
        "replacement": "scripts/legacy/monitor_phase3_final_optuna.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/maintenance/watch_phase2_health.sh",
        "replacement": "scripts/legacy/watch_phase2_health.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/pipeline/run_phase3_final_optuna.sh",
        "replacement": "scripts/legacy/run_phase3_final_optuna.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/pipeline/run_real_pipeline.sh",
        "replacement": "scripts/legacy/run_real_pipeline.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "scripts/pipeline/run_real_pipeline_when_gpu_ready.sh",
        "replacement": "scripts/legacy/run_real_pipeline_when_gpu_ready.sh",
        "code": "retired_script_path",
    },
    {
        "pattern": "tests/test_" + COMPAT23_LABEL + "_report_payloads.py",
        "replacement": "tests/test_phase3_report_payloads.py",
        "code": "retired_test_path",
    },
    {
        "pattern": "tests/test_" + COMPAT23_LABEL + "_runtime_payloads.py",
        "replacement": "tests/test_phase3_runtime_payloads.py",
        "code": "retired_test_path",
    },
)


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


def _should_skip(relative_path: str) -> bool:
    if any(part == "__pycache__" for part in Path(relative_path).parts):
        return True
    return any(relative_path.startswith(prefix) for prefix in SKIP_PREFIXES)


def _iter_text_files(
    project_root: Path,
    *,
    roots: tuple[str, ...],
    suffixes: set[str],
    include_root_files: tuple[str, ...] = (),
) -> list[Path]:
    paths: list[Path] = []

    for relative_path in include_root_files:
        path = project_root / relative_path
        if not path.is_file():
            continue
        if path.suffix in suffixes and not _should_skip(relative_path):
            paths.append(path)

    for relative_root in roots:
        root = project_root / relative_root
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            relative_path = str(path.relative_to(project_root))
            if _should_skip(relative_path):
                continue
            if path.suffix not in suffixes:
                continue
            paths.append(path)

    deduped: dict[str, Path] = {}
    for path in paths:
        deduped[str(path.relative_to(project_root))] = path
    return [deduped[key] for key in sorted(deduped)]


def _relative_to_project(project_root: Path, path: Path) -> str:
    return str(path.relative_to(project_root))


def _scan_for_retired_references(
    project_root: Path,
    paths: list[Path],
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for path in paths:
        relative_path = _relative_to_project(project_root, path)
        if relative_path in ALLOWLISTED_REFERENCE_FILES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="ignore")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for rule in RETIRED_REFERENCE_RULES:
                if rule["pattern"] not in line:
                    continue
                matches.append(
                    {
                        "path": relative_path,
                        "line": line_no,
                        "pattern": rule["pattern"],
                        "replacement": rule["replacement"],
                        "code": rule["code"],
                    },
                )
    return matches


def _scan_code_for_legacy_script_refs(
    project_root: Path,
    paths: list[Path],
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for path in paths:
        relative_path = _relative_to_project(project_root, path)
        if relative_path in ALLOWLISTED_REFERENCE_FILES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="ignore")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if "scripts/legacy/" not in line:
                continue
            matches.append(
                {
                    "path": relative_path,
                    "line": line_no,
                    "pattern": "scripts/legacy/",
                },
            )
    return matches


def _scan_code_for_compat23_refs(
    project_root: Path,
    paths: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    unapproved: list[dict[str, Any]] = []
    allowed: list[dict[str, Any]] = []
    for path in paths:
        relative_path = _relative_to_project(project_root, path)
        if relative_path in ALLOWLISTED_REFERENCE_FILES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="ignore")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not COMPAT23_PATTERN.search(line):
                continue
            payload = {
                "path": relative_path,
                "line": line_no,
                "pattern": COMPAT23_LABEL,
            }
            if relative_path in ALLOWED_COMPAT23_CODE_FILES:
                allowed.append(payload)
            else:
                unapproved.append(payload)
    return unapproved, allowed


def audit_legacy_surface(project_root: Path) -> dict[str, Any]:
    issues: list[dict[str, str]] = []

    doc_paths = _iter_text_files(
        project_root,
        roots=DOC_ROOTS,
        suffixes=DOC_TEXT_SUFFIXES,
        include_root_files=ROOT_DOC_FILES,
    )
    code_paths = _iter_text_files(
        project_root,
        roots=CODE_ROOTS,
        suffixes=CODE_TEXT_SUFFIXES,
    )

    retired_doc_refs = _scan_for_retired_references(project_root, doc_paths)
    retired_code_refs = _scan_for_retired_references(project_root, code_paths)
    legacy_script_refs = _scan_code_for_legacy_script_refs(project_root, code_paths)
    unapproved_compat23_refs, allowed_compat23_refs = _scan_code_for_compat23_refs(
        project_root,
        code_paths,
    )

    for item in retired_doc_refs + retired_code_refs:
        _add_issue(
            issues,
            severity="error",
            code=item["code"],
            reference=f"{item['path']}:{item['line']}",
            message=(
                f"Active surface references retired path {item['pattern']}; "
                f"prefer {item['replacement']}."
            ),
        )

    for item in legacy_script_refs:
        _add_issue(
            issues,
            severity="error",
            code="active_code_references_legacy_script_surface",
            reference=f"{item['path']}:{item['line']}",
            message="Active code references scripts/legacy/; call canonical grouped implementations instead.",
        )

    for item in unapproved_compat23_refs:
        _add_issue(
            issues,
            severity="error",
            code="unapproved_compat23_reference",
            reference=f"{item['path']}:{item['line']}",
            message="phase23 is a legacy compatibility label and should not spread into new active code.",
        )

    error_count = sum(1 for item in issues if item["severity"] == "error")
    warning_count = sum(1 for item in issues if item["severity"] == "warning")

    return {
        "status": "error" if error_count else "warning" if warning_count else "ok",
        "error_count": error_count,
        "warning_count": warning_count,
        "issues": issues,
        "summary": {
            "scanned_files": {
                "docs": len(doc_paths),
                "code": len(code_paths),
            },
            "retired_reference_rules": list(RETIRED_REFERENCE_RULES),
            "retired_doc_references": retired_doc_refs,
            "retired_code_references": retired_code_refs,
            "legacy_script_references": legacy_script_refs,
            "unapproved_compat23_references": unapproved_compat23_refs,
            "allowed_compat23_reference_files": sorted(ALLOWED_COMPAT23_CODE_FILES),
            "allowed_compat23_references": allowed_compat23_refs,
            "allowlisted_reference_files": sorted(ALLOWLISTED_REFERENCE_FILES),
        },
    }
