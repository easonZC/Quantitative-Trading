from __future__ import annotations

import json
from pathlib import Path

from src.runtime.live_state_policy import audit_live_state_policy


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def test_live_state_policy_accepts_repo_relative_references(tmp_path: Path) -> None:
    project_root = tmp_path / "repo"
    report_path = project_root / "runs" / "reports" / "20260314-000000" / "production_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("{}", encoding="utf-8")
    _write_json(
        project_root / "experiments" / "phase4" / "CURRENT.json",
        {
            "production_report_path": "runs/reports/20260314-000000/production_report.json",
            "run_dir": "runs/reports/20260314-000000",
        },
    )

    report = audit_live_state_policy(project_root)

    assert report.error_count == 0
    assert report.warning_count == 0
    assert report.files[0].issues == []


def test_live_state_policy_flags_ephemeral_absolute_references(tmp_path: Path) -> None:
    project_root = tmp_path / "repo"
    _write_json(
        project_root / "experiments" / "phase2" / "CURRENT.json",
        {
            "source_run_dir": "/tmp/pytest-of-root/pytest-999/test_case0/runs/matrix/20260314-000000",
            "promoted_report_path": "/tmp/pytest-of-root/pytest-999/test_case0/baseline_models/baseline_report.json",
        },
    )

    report = audit_live_state_policy(project_root)

    assert report.error_count == 2
    assert report.warning_count == 0
    assert {issue.issue_code for issue in report.files[0].issues} == {"ephemeral_absolute_reference"}


def test_live_state_policy_flags_relocatable_absolute_checkout_paths(tmp_path: Path) -> None:
    project_root = tmp_path / "Quantitative-Trading"
    report_path = project_root / "runs" / "final_optuna" / "20260314-000000" / "final_optuna_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("{}", encoding="utf-8")
    _write_json(
        project_root / "experiments" / "phase3" / "CURRENT.json",
        {
            "final_optuna_report_path": "/workspace/Quantitative-Trading/runs/final_optuna/20260314-000000/final_optuna_report.json",
        },
    )

    report = audit_live_state_policy(project_root)

    assert report.error_count == 0
    assert report.warning_count == 1
    assert report.files[0].issues[0].issue_code == "relocatable_absolute_reference"
