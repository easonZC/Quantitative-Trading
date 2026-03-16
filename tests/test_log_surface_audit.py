from __future__ import annotations

from pathlib import Path

from src.runtime.log_surface_audit import audit_log_surface


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_log_surface_audit_accepts_canonical_and_legacy_split(tmp_path: Path) -> None:
    project_root = tmp_path / "repo"
    _write_text(project_root / "runtime" / "logs" / "active" / "README.md", "# Active\n")
    _write_text(project_root / "runtime" / "logs" / "maintenance" / "audit.md", "audit\n")
    _write_text(
        project_root / "scripts" / "pipeline" / "runner.sh",
        'LOG_DIR="runtime/logs/active"\n',
    )
    _write_text(
        project_root / "scripts" / "legacy" / "watcher.sh",
        'LEGACY_LOG="logs/phase3_final_optuna.log"\n',
    )

    report = audit_log_surface(project_root)

    assert report["status"] == "ok"
    assert report["error_count"] == 0
    assert report["warning_count"] == 0
    assert report["summary"]["canonical_roots"]["active"]["exists"] is True
    assert report["summary"]["legacy_surface_references"] == [
        {
            "path": "scripts/legacy/watcher.sh",
            "line": 1,
            "pattern": "logs/",
        },
    ]


def test_log_surface_audit_rejects_active_code_using_legacy_log_root(tmp_path: Path) -> None:
    project_root = tmp_path / "repo"
    _write_text(project_root / "runtime" / "logs" / "active" / "README.md", "# Active\n")
    _write_text(project_root / "runtime" / "logs" / "maintenance" / "audit.md", "audit\n")
    _write_text(
        project_root / "scripts" / "maintenance" / "bad_helper.sh",
        'OUT_LOG="runs/logs/phase3_chain.log"\n',
    )

    report = audit_log_surface(project_root)

    assert report["status"] == "error"
    assert report["error_count"] == 1
    assert report["issues"][0]["code"] == "active_surface_references_legacy_log_root"
    assert report["issues"][0]["reference"] == "scripts/maintenance/bad_helper.sh:1"
