from __future__ import annotations

import json
from pathlib import Path

from src.runtime.run_retention import (
    audit_run_retention,
    collect_run_references,
    summarize_run_retention,
)


def test_collect_run_references_picks_up_current_indices_and_pointers(tmp_path: Path) -> None:
    project_root = tmp_path
    run_dir = project_root / "runs" / "matrix" / "20260314-000000"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "matrix_report.json").write_text("{}", encoding="utf-8")

    phase2_current = project_root / "experiments" / "phase2" / "CURRENT.json"
    phase2_current.parent.mkdir(parents=True, exist_ok=True)
    phase2_current.write_text(
        json.dumps({"source_run_dir": "runs/matrix/20260314-000000"}, ensure_ascii=True),
        encoding="utf-8",
    )

    refs = collect_run_references(project_root)

    assert run_dir in refs
    assert refs[run_dir] == ["experiments/phase2/CURRENT.json"]


def test_audit_run_retention_classifies_baseline_archive_and_disposable(tmp_path: Path) -> None:
    project_root = tmp_path

    baseline_dir = project_root / "runs" / "matrix" / "20260314-000000"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    (baseline_dir / "run_manifest.json").write_text("{}", encoding="utf-8")

    archive_dir = project_root / "runs" / "final_optuna" / "20260314-010101"
    archive_dir.mkdir(parents=True, exist_ok=True)
    (archive_dir / "run_manifest.json").write_text("{}", encoding="utf-8")
    (archive_dir / "best_models_report.json").write_text("{}", encoding="utf-8")

    disposable_dir = project_root / "runs" / "history" / "20260314-debug-probe"
    disposable_dir.mkdir(parents=True, exist_ok=True)
    (disposable_dir / "command.sh").write_text("echo test", encoding="utf-8")
    (disposable_dir / "nohup.out").write_text("debug", encoding="utf-8")

    phase3_current = project_root / "experiments" / "phase3" / "CURRENT.json"
    phase3_current.parent.mkdir(parents=True, exist_ok=True)
    phase3_current.write_text(
        json.dumps({"auto_iteration_run_dir": "runs/matrix/20260314-000000"}, ensure_ascii=True),
        encoding="utf-8",
    )

    records = audit_run_retention(project_root)
    by_path = {item.run_path: item for item in records}

    assert by_path["runs/matrix/20260314-000000"].category == "baseline"
    assert by_path["runs/final_optuna/20260314-010101"].category == "archive"
    assert by_path["runs/history/20260314-debug-probe"].category == "disposable"
    assert by_path["runs/history/20260314-debug-probe"].archive_target is not None

    summary = summarize_run_retention(records)
    assert summary["total_runs"] == 3
    assert summary["by_category"]["baseline"] == 1
    assert summary["by_category"]["archive"] == 1
    assert summary["by_category"]["disposable"] == 1


def test_audit_run_retention_handles_flat_layout_and_interrupted_runs(tmp_path: Path) -> None:
    project_root = tmp_path

    flat_run_dir = project_root / "runs" / "diag_tcn_cuda"
    (flat_run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (flat_run_dir / "checkpoints" / "model.pt").write_text("weights", encoding="utf-8")

    empty_run_dir = project_root / "runs" / "matrix" / "20260314-020202"
    empty_run_dir.mkdir(parents=True, exist_ok=True)

    launch_only_dir = project_root / "runs" / "history" / "20260314-070920-launch"
    launch_only_dir.mkdir(parents=True, exist_ok=True)
    (launch_only_dir / "pid.txt").write_text("1234", encoding="utf-8")
    (launch_only_dir / "stdout.log").write_text("booting", encoding="utf-8")

    tmp_run_a = project_root / "runs" / "tmp" / "phase3_efficiency_20260308"
    tmp_run_a.mkdir(parents=True, exist_ok=True)
    tmp_run_b = project_root / "runs" / "tmp" / "phase3_parallel_efficiency"
    tmp_run_b.mkdir(parents=True, exist_ok=True)

    records = audit_run_retention(project_root)
    by_path = {item.run_path: item for item in records}

    assert "runs/diag_tcn_cuda" in by_path
    assert "runs/diag_tcn_cuda/checkpoints" not in by_path
    assert by_path["runs/diag_tcn_cuda"].category == "disposable"
    assert by_path["runs/matrix/20260314-020202"].category == "disposable"
    assert "empty_directory" in by_path["runs/matrix/20260314-020202"].reason_flags
    assert by_path["runs/history/20260314-070920-launch"].category == "disposable"
    assert "launch_artifacts_only" in by_path["runs/history/20260314-070920-launch"].reason_flags
    assert "runs/tmp" not in by_path
    assert by_path["runs/tmp/phase3_efficiency_20260308"].category == "disposable"
    assert by_path["runs/tmp/phase3_parallel_efficiency"].category == "disposable"


def test_audit_run_retention_keeps_pinned_analysis_and_marks_disposable_roots(tmp_path: Path) -> None:
    project_root = tmp_path

    pinned_keep = project_root / "runs" / "analysis" / "paper_vs_truelean_20260312-185238"
    pinned_keep.mkdir(parents=True, exist_ok=True)
    (pinned_keep / "compare.json").write_text("{}", encoding="utf-8")

    disposable_root_child = project_root / "runs" / "history" / "20260314-plain-history"
    disposable_root_child.mkdir(parents=True, exist_ok=True)
    (disposable_root_child / "run_manifest.json").write_text("{}", encoding="utf-8")

    records = audit_run_retention(project_root)
    by_path = {item.run_path: item for item in records}

    assert by_path["runs/analysis/paper_vs_truelean_20260312-185238"].category == "baseline"
    assert "pinned_keep" in by_path["runs/analysis/paper_vs_truelean_20260312-185238"].reason_flags

    assert by_path["runs/history/20260314-plain-history"].category == "disposable"
    assert "disposable_root" in by_path["runs/history/20260314-plain-history"].reason_flags
