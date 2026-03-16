from __future__ import annotations

from pathlib import Path

from src.runtime.legacy_surface_audit import audit_legacy_surface


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_legacy_surface_audit_accepts_current_split_and_ignores_archive_history(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir(parents=True, exist_ok=True)

    _write_text(project_root / "README.md", "# Repo\n")
    _write_text(project_root / "ARCHITECTURE.md", "- `phase23` is legacy compatibility only in docs.\n")
    _write_text(project_root / "scripts" / "README.md", "- `scripts/pipeline/smoke_phase23_run.py`\n")
    _write_text(project_root / "docs" / "CURRENT_CONTRACT.md", "- `scripts/legacy/`\n")
    _write_text(
        project_root / "src" / "pipeline" / "__init__.py",
        '_LEGACY_MODULE_ALIASES = {"src.pipeline.phase23_runtime_payloads": "src.pipeline.phase3.runtime_payloads"}\n',
    )
    _write_text(
        project_root / "scripts" / "pipeline" / "smoke_phase23_run.py",
        'LEGACY_SCRIPT_BASENAME = "smoke_phase23_run.py"\n',
    )
    _write_text(
        project_root / "scripts" / "maintenance" / "audit_log_surface.py",
        'LOG_DIR = "runtime/logs/active"\n',
    )
    _write_text(
        project_root / "docs" / "archive" / "status" / "history.md",
        "repo_catalog/runs_catalog.json\ndocs/Lean/\nscripts/run_real_pipeline.sh\n",
    )

    report = audit_legacy_surface(project_root)

    assert report["status"] == "ok"
    assert report["error_count"] == 0
    assert report["summary"]["allowed_compat23_reference_files"] == [
        "scripts/pipeline/smoke_phase23_run.py",
        "src/pipeline/__init__.py",
    ]
    assert report["summary"]["retired_doc_references"] == []
    assert report["summary"]["retired_code_references"] == []
    assert len(report["summary"]["allowed_compat23_references"]) == 2


def test_legacy_surface_audit_rejects_retired_paths_and_unapproved_legacy_refs(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir(parents=True, exist_ok=True)

    _write_text(project_root / "README.md", "See repo_catalog/runs_catalog.json.\n")
    _write_text(project_root / "docs" / "LEAN_GUIDE.md", "Old mirror lived under docs/Lean/.\n")
    _write_text(
        project_root / "scripts" / "pipeline" / "runner.sh",
        'bash "$ROOT_DIR/scripts/run_real_pipeline.sh"\n',
    )
    _write_text(
        project_root / "scripts" / "maintenance" / "helper.sh",
        'bash "$ROOT_DIR/scripts/legacy/run_real_pipeline.sh"\n',
    )
    _write_text(
        project_root / "src" / "feature.py",
        "from src.pipeline.phase23_runtime_payloads import helper\n",
    )

    report = audit_legacy_surface(project_root)

    issue_codes = {item["code"] for item in report["issues"]}

    assert report["status"] == "error"
    assert report["error_count"] == 5
    assert issue_codes == {
        "active_code_references_legacy_script_surface",
        "retired_docs_lean_root",
        "retired_repo_catalog_root",
        "retired_script_path",
        "unapproved_compat23_reference",
    }
