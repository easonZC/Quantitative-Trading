from __future__ import annotations

import json
from pathlib import Path

from src.runtime.json_path_audit import audit_json_absolute_paths


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def test_audit_json_absolute_paths_classifies_repo_and_external_paths(tmp_path: Path) -> None:
    project_root = tmp_path / "Quantitative-Trading"
    (project_root / "runs" / "matrix" / "20260305-084346").mkdir(parents=True, exist_ok=True)
    (project_root / "runs" / "matrix" / "20260305-084346" / "report.json").write_text("{}", encoding="utf-8")
    _write_json(
        project_root / "best_models" / "best_models_report.json",
        {
            "repo_abs": "/workspace/Quantitative-Trading/runs/matrix/20260305-084346/report.json",
            "external_abs": "/tmp/pytest-of-root/x/report.json",
        },
    )

    report = audit_json_absolute_paths(project_root, max_samples=10)

    assert report["repo_absolute_count"] == 1
    assert report["external_absolute_count"] == 1
    assert report["scope_summary"]["best_models"]["repo_absolute"] == 1
    assert report["scope_summary"]["best_models"]["external_absolute"] == 1
    sample_repo = next(item for item in report["samples"] if item["classification"] == "repo_absolute")
    assert sample_repo["normalized_path"] == "runs/matrix/20260305-084346/report.json"
