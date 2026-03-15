from __future__ import annotations

from pathlib import Path

import src.runtime.preflight_audit as preflight


def test_preflight_audit_aggregates_selected_reports_in_order(monkeypatch, tmp_path: Path) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir(parents=True, exist_ok=True)

    def _ok_runner(_: Path) -> dict[str, object]:
        return {
            "status": "ok",
            "error_count": 0,
            "warning_count": 0,
            "issues": [],
            "summary": {"marker": "ok"},
        }

    monkeypatch.setattr(
        preflight,
        "AUDIT_RUNNERS",
        {
            "control_plane": _ok_runner,
            "docs_contract": _ok_runner,
        },
    )

    report = preflight.audit_preflight(
        project_root,
        selected_audits=("control_plane", "docs_contract"),
    )

    assert report["status"] == "ok"
    assert report["error_count"] == 0
    assert report["warning_count"] == 0
    assert report["selected_audits"] == ["control_plane", "docs_contract"]
    assert list(report["summary"]["per_audit"]) == ["control_plane", "docs_contract"]


def test_preflight_audit_flattens_live_state_issues_and_execution_failures(
    monkeypatch,
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir(parents=True, exist_ok=True)

    def _live_state_runner(_: Path) -> dict[str, object]:
        return {
            "tracked_file_count": 1,
            "generated_file_count": 0,
            "warning_count": 1,
            "error_count": 0,
            "files": [
                {
                    "path": "runtime/state/phase3/example.json",
                    "issues": [
                        {
                            "severity": "warning",
                            "issue_code": "repo_absolute_reference",
                            "reference": "/root/autodl-tmp/Quantitative-Trading/runtime/state/phase3/example.json",
                            "message": "Prefer repo-relative paths.",
                        },
                    ],
                },
            ],
        }

    def _crash_runner(_: Path) -> dict[str, object]:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        preflight,
        "AUDIT_RUNNERS",
        {
            "live_state_policy": _live_state_runner,
            "legacy_surface": _crash_runner,
        },
    )

    report = preflight.audit_preflight(
        project_root,
        selected_audits=("live_state_policy", "legacy_surface"),
    )

    codes = {(item["audit"], item["code"], item["severity"]) for item in report["issues"]}

    assert report["status"] == "error"
    assert report["error_count"] == 1
    assert report["warning_count"] == 1
    assert codes == {
        ("live_state_policy", "repo_absolute_reference", "warning"),
        ("legacy_surface", "audit_execution_failed", "error"),
    }
