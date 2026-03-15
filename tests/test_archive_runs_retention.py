from __future__ import annotations

from pathlib import Path

from src.runtime.run_retention import (
    audit_archived_run_retention,
    summarize_archive_quick_delete_batch_execution_draft,
    summarize_archive_quick_delete_batches,
    summarize_archive_quick_delete_draft,
    summarize_archive_review_first_candidates,
    summarize_archived_run_retention,
)


def test_archive_retention_classifies_protected_keep_and_review_groups(tmp_path: Path) -> None:
    project_root = tmp_path

    protected_dir = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "auto_iteration"
        / "20260308-120421"
    )
    protected_dir.mkdir(parents=True, exist_ok=True)
    (protected_dir / "run_manifest.json").write_text("{}", encoding="utf-8")

    keep_dir = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "final_optuna"
        / "20260310-093924"
    )
    (keep_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (keep_dir / "checkpoints" / "winner.pth").write_text("weights", encoding="utf-8")

    review_first_dir = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "history"
        / "20260304-232908-phase2-real-monitor"
    )
    review_first_dir.mkdir(parents=True, exist_ok=True)
    (review_first_dir / "stdout.log").write_text("monitor", encoding="utf-8")

    review_after_export_dir = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "tmp"
        / "phase3_parallel_efficiency"
    )
    review_after_export_dir.mkdir(parents=True, exist_ok=True)
    (review_after_export_dir / "trial_summary.json").write_text("{}", encoding="utf-8")

    records = audit_archived_run_retention(project_root)
    by_path = {item.run_path: item for item in records}

    assert by_path["archive/legacy_runs/runs/auto_iteration/20260308-120421"].category == "protected"
    assert by_path["archive/legacy_runs/runs/final_optuna/20260310-093924"].category == "keep_for_now"
    assert by_path["archive/legacy_runs/runs/history/20260304-232908-phase2-real-monitor"].category == "review_first"
    assert by_path["archive/legacy_runs/runs/tmp/phase3_parallel_efficiency"].category == "review_after_export"

    summary = summarize_archived_run_retention(records)
    assert summary["total_runs"] == 4
    assert summary["by_category"]["protected"] == 1
    assert summary["by_category"]["keep_for_now"] == 1
    assert summary["by_category"]["review_first"] == 1
    assert summary["by_category"]["review_after_export"] == 1


def test_archive_retention_uses_safe_fallbacks_for_unknown_paths(tmp_path: Path) -> None:
    project_root = tmp_path

    artifact_bearing_unknown = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "custom_bucket"
        / "20260315-000000"
    )
    artifact_bearing_unknown.mkdir(parents=True, exist_ok=True)
    (artifact_bearing_unknown / "track_report.json").write_text("{}", encoding="utf-8")

    lightweight_unknown = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "custom_bucket"
        / "20260315-111111"
    )
    lightweight_unknown.mkdir(parents=True, exist_ok=True)
    (lightweight_unknown / "notes.txt").write_text("todo", encoding="utf-8")

    records = audit_archived_run_retention(project_root)
    by_path = {item.run_path: item for item in records}

    assert by_path["archive/legacy_runs/runs/custom_bucket/20260315-000000"].category == "keep_for_now"
    assert "fallback:artifact_bearing_archive" in by_path[
        "archive/legacy_runs/runs/custom_bucket/20260315-000000"
    ].reason_flags

    assert by_path["archive/legacy_runs/runs/custom_bucket/20260315-111111"].category == "review_first"
    assert "fallback:lightweight_unclassified_archive" in by_path[
        "archive/legacy_runs/runs/custom_bucket/20260315-111111"
    ].reason_flags


def test_archive_retention_path_overrides_beat_root_level_review_buckets(tmp_path: Path) -> None:
    project_root = tmp_path

    keep_override_dir = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "alignment_validate"
        / "20260306-001928"
    )
    keep_override_dir.mkdir(parents=True, exist_ok=True)
    (keep_override_dir / "alignment_validation_report.json").write_text("{}", encoding="utf-8")

    analysis_keep_dir = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "analysis"
        / "regime_diagnostic_20260312-191231"
    )
    analysis_keep_dir.mkdir(parents=True, exist_ok=True)
    (analysis_keep_dir / "summary.json").write_text("{}", encoding="utf-8")

    export_override_dir = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "history"
        / "ab_parallel_util_20260305-032052"
    )
    export_override_dir.mkdir(parents=True, exist_ok=True)
    (export_override_dir / "summary.json").write_text("{}", encoding="utf-8")
    (export_override_dir / "util_samples.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    records = audit_archived_run_retention(project_root)
    by_path = {item.run_path: item for item in records}

    keep_record = by_path["archive/legacy_runs/runs/alignment_validate/20260306-001928"]
    assert keep_record.category == "keep_for_now"
    assert "explicit_keep_for_now_path" in keep_record.reason_flags

    analysis_keep_record = by_path[
        "archive/legacy_runs/runs/analysis/regime_diagnostic_20260312-191231"
    ]
    assert analysis_keep_record.category == "keep_for_now"
    assert "explicit_keep_for_now_path" in analysis_keep_record.reason_flags

    export_record = by_path["archive/legacy_runs/runs/history/ab_parallel_util_20260305-032052"]
    assert export_record.category == "review_after_export"
    assert "explicit_review_after_export_path" in export_record.reason_flags


def test_archive_review_first_summary_splits_quick_and_manual_candidates(tmp_path: Path) -> None:
    project_root = tmp_path

    quick_review_dir = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "history"
        / "20260303-081910"
    )
    quick_review_dir.mkdir(parents=True, exist_ok=True)
    (quick_review_dir / "stdout.log").write_text("history", encoding="utf-8")

    manual_review_dir = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "alignment_validate"
        / "20260306-001929"
    )
    manual_review_dir.mkdir(parents=True, exist_ok=True)
    (manual_review_dir / "track_report.json").write_text("{}", encoding="utf-8")

    records = audit_archived_run_retention(project_root)
    summary = summarize_archive_review_first_candidates(records)

    assert summary["total_review_first"] == 2
    assert summary["quick_review_count"] == 1
    assert summary["manual_review_count"] == 1
    assert summary["review_first_by_root"]["history"] == 1
    assert summary["review_first_by_root"]["alignment_validate"] == 1
    assert summary["quick_review_by_root"]["history"] == 1
    assert summary["manual_review_by_root"]["alignment_validate"] == 1
    assert summary["quick_review_records"][0]["run_path"] == "archive/legacy_runs/runs/history/20260303-081910"
    assert summary["manual_review_records"][0]["run_path"] == "archive/legacy_runs/runs/alignment_validate/20260306-001929"


def test_archive_quick_delete_draft_excludes_manual_review_candidates(tmp_path: Path) -> None:
    project_root = tmp_path

    quick_review_dir = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "history"
        / "20260303-081910"
    )
    quick_review_dir.mkdir(parents=True, exist_ok=True)
    (quick_review_dir / "stdout.log").write_text("history", encoding="utf-8")

    manual_review_dir = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "alignment_validate"
        / "20260306-001929"
    )
    manual_review_dir.mkdir(parents=True, exist_ok=True)
    (manual_review_dir / "track_report.json").write_text("{}", encoding="utf-8")

    records = audit_archived_run_retention(project_root)
    summary = summarize_archive_quick_delete_draft(records)

    assert summary["candidate_count"] == 1
    assert summary["excluded_manual_review_count"] == 1
    assert summary["candidate_by_root"]["history"] == 1
    assert summary["candidates"][0]["run_path"] == "archive/legacy_runs/runs/history/20260303-081910"
    assert summary["excluded_manual_review_records"][0]["run_path"] == "archive/legacy_runs/runs/alignment_validate/20260306-001929"


def test_archive_quick_delete_batches_split_small_root_first_and_chunk_large_roots(tmp_path: Path) -> None:
    project_root = tmp_path

    for name in ("20260303-081907", "20260303-084302"):
        path = (
            project_root
            / "archive"
            / "legacy_runs"
            / "runs"
            / "loop_sessions"
            / name
        )
        path.mkdir(parents=True, exist_ok=True)
        (path / "stdout.log").write_text("loop", encoding="utf-8")

    for index in range(5):
        path = (
            project_root
            / "archive"
            / "legacy_runs"
            / "runs"
            / "history"
            / f"20260303-08{index:02d}"
        )
        path.mkdir(parents=True, exist_ok=True)
        (path / "stdout.log").write_text("history", encoding="utf-8")

    manual_review_dir = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "alignment_validate"
        / "20260306-001929"
    )
    manual_review_dir.mkdir(parents=True, exist_ok=True)
    (manual_review_dir / "track_report.json").write_text("{}", encoding="utf-8")

    records = audit_archived_run_retention(project_root)
    summary = summarize_archive_quick_delete_batches(records, max_candidates_per_batch=3)

    assert summary["candidate_count"] == 7
    assert summary["batch_count"] == 3
    assert summary["excluded_manual_review_count"] == 1
    assert summary["batches"][0]["batch_name"] == "batch_01_loop_sessions"
    assert summary["batches"][0]["candidate_count"] == 2
    assert summary["batches"][1]["batch_name"] == "batch_02_history_01"
    assert summary["batches"][1]["candidate_count"] == 3
    assert summary["batches"][2]["batch_name"] == "batch_03_history_02"
    assert summary["batches"][2]["candidate_count"] == 2


def test_archive_quick_delete_batch_execution_draft_selects_exact_batch(tmp_path: Path) -> None:
    project_root = tmp_path

    for name in ("20260303-081907", "20260303-084302"):
        path = (
            project_root
            / "archive"
            / "legacy_runs"
            / "runs"
            / "loop_sessions"
            / name
        )
        path.mkdir(parents=True, exist_ok=True)
        (path / "stdout.log").write_text("loop", encoding="utf-8")

    for name in ("20260303-081910", "20260303-082517", "20260303-084305"):
        history_path = (
            project_root
            / "archive"
            / "legacy_runs"
            / "runs"
            / "history"
            / name
        )
        history_path.mkdir(parents=True, exist_ok=True)
        (history_path / "stdout.log").write_text("history", encoding="utf-8")

    manual_review_dir = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "alignment_validate"
        / "20260306-001929"
    )
    manual_review_dir.mkdir(parents=True, exist_ok=True)
    (manual_review_dir / "track_report.json").write_text("{}", encoding="utf-8")

    records = audit_archived_run_retention(project_root)
    summary = summarize_archive_quick_delete_batch_execution_draft(
        records,
        batch_name="batch_01_loop_sessions",
        max_candidates_per_batch=25,
    )

    assert summary["batch_name"] == "batch_01_loop_sessions"
    assert summary["root"] == "loop_sessions"
    assert summary["candidate_count"] == 2
    assert summary["paths"] == [
        "archive/legacy_runs/runs/loop_sessions/20260303-081907",
        "archive/legacy_runs/runs/loop_sessions/20260303-084302",
    ]
    assert summary["excluded_manual_review_count"] == 1
