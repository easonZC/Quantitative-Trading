from __future__ import annotations

"""Non-destructive run retention audit helpers."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DEFAULT_REFERENCE_FILES: tuple[str, ...] = (
    "experiments/phase2/CURRENT.json",
    "experiments/phase3/CURRENT.json",
    "experiments/phase4/CURRENT.json",
    "artifacts/promoted/CURRENT_POINTERS.json",
    "runtime/state/phase3/CURRENT_POINTERS.json",
)
DEFAULT_REFERENCE_GLOBS: tuple[str, ...] = (
    "artifacts/promoted/*/current/*.json",
    "runtime/state/phase3/*.json",
)
DEFAULT_KEEP_RUN_PATHS: tuple[str, ...] = (
    "runs/analysis/delta_exec_phase_b_20260312-185138",
    "runs/analysis/paper_vs_truelean_20260312-185238",
    "runs/sensitivity/exec_tuning_grid_20260312-051335",
    "runs/sensitivity/force_exposure_20260312-045032",
    "runs/sensitivity/exec_limits_20260312-041403_lean",
)
DEFAULT_DISPOSABLE_ROOTS: tuple[str, ...] = (
    "runs/history",
    "runs/loop_sessions",
    "runs/alignment_validate",
)
DEFAULT_ARCHIVE_PROTECTED_PATHS: tuple[str, ...] = (
    "archive/legacy_runs/runs/auto_iteration/20260308-120421",
)
DEFAULT_ARCHIVE_KEEP_FOR_NOW_PATHS: tuple[str, ...] = (
    "archive/legacy_runs/runs/alignment_validate/20260306-001928",
    "archive/legacy_runs/runs/analysis/regime_diagnostic_20260312-191231",
)
DEFAULT_ARCHIVE_REVIEW_AFTER_EXPORT_PATHS: tuple[str, ...] = (
    "archive/legacy_runs/runs/history/ab_parallel_util_20260305-032052",
)
DEFAULT_ARCHIVE_REVIEW_FIRST_ROOTS: tuple[str, ...] = (
    "archive/legacy_runs/runs/alignment_validate",
    "archive/legacy_runs/runs/history",
    "archive/legacy_runs/runs/loop_sessions",
)
DEFAULT_ARCHIVE_REVIEW_AFTER_EXPORT_ROOTS: tuple[str, ...] = (
    "archive/legacy_runs/runs/analysis",
    "archive/legacy_runs/runs/diag_tcn_cuda",
    "archive/legacy_runs/runs/diag_tcn_patchtst",
    "archive/legacy_runs/runs/tmp",
)
DEFAULT_ARCHIVE_KEEP_FOR_NOW_ROOTS: tuple[str, ...] = (
    "archive/legacy_runs/runs/auto_iteration",
    "archive/legacy_runs/runs/final_optuna",
    "archive/legacy_runs/runs/friction_calibration",
    "archive/legacy_runs/runs/lean_sanity",
    "archive/legacy_runs/runs/matrix",
    "archive/legacy_runs/runs/paper_trading",
    "archive/legacy_runs/runs/reports",
    "archive/legacy_runs/runs/sensitivity",
)
RUN_CATEGORY_SKIP: tuple[str, ...] = ("cache", "logs", "launcher_logs")
DISPOSABLE_NAME_TOKENS: tuple[str, ...] = (
    "debug",
    "diag",
    "probe",
    "smoke",
    "tmp",
    "temp",
    "monitor",
)
LAUNCH_ARTIFACT_NAMES: tuple[str, ...] = (
    "command.sh",
    "nohup.out",
    "pid.txt",
    "stdout.log",
    "stderr.log",
)
RUN_ARTIFACT_DIR_NAMES: tuple[str, ...] = (
    "artifacts",
    "checkpoints",
    "metrics",
    "models",
    "payloads",
    "plots",
    "reports",
)


@dataclass(frozen=True)
class RunRetentionRecord:
    run_path: str
    category: str
    referenced_by: list[str]
    reason_flags: list[str]
    has_report: bool
    has_manifest: bool
    has_checkpoint: bool
    file_count: int
    archive_target: str | None


@dataclass(frozen=True)
class ArchivedRunRetentionRecord:
    run_path: str
    category: str
    reason_flags: list[str]
    recommended_action: str
    has_report: bool
    has_manifest: bool
    has_checkpoint: bool
    file_count: int


def _resolve_project_path(project_root: Path, raw_path: Any) -> Path:
    path = Path(str(raw_path))
    if not path.is_absolute():
        path = project_root / path
    return path


def _looks_like_path(value: str) -> bool:
    text = value.strip()
    if not text:
        return False
    if "/" in text or "\\" in text:
        return True
    return text.lower().endswith(
        (".json", ".pt", ".pth", ".parquet", ".csv", ".yaml", ".yml", ".txt"),
    )


def _iter_string_paths(payload: Any) -> list[str]:
    resolved: list[str] = []

    def _walk(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                _walk(item)
            return
        if isinstance(value, list):
            for item in value:
                _walk(item)
            return
        if isinstance(value, str) and _looks_like_path(value):
            resolved.append(value)

    _walk(payload)
    return resolved


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as fp:
            payload = json.load(fp)
    except Exception:
        return None
    if isinstance(payload, (dict, list)):
        return payload
    return None


def collect_run_references(
    project_root: Path,
    *,
    extra_reference_files: list[str] | None = None,
) -> dict[Path, list[str]]:
    reference_files: list[Path] = []
    for relative_path in DEFAULT_REFERENCE_FILES:
        path = project_root / relative_path
        if path.exists():
            reference_files.append(path)
    for pattern in DEFAULT_REFERENCE_GLOBS:
        reference_files.extend(sorted(project_root.glob(pattern)))
    if extra_reference_files:
        for relative_path in extra_reference_files:
            path = _resolve_project_path(project_root, relative_path)
            if path.exists():
                reference_files.append(path)

    refs: dict[Path, set[str]] = {}
    seen_sources: set[Path] = set()
    for source_path in reference_files:
        if source_path in seen_sources:
            continue
        seen_sources.add(source_path)
        payload = _load_json(source_path)
        if payload is None:
            continue
        source_label = str(source_path.relative_to(project_root))
        for raw_path in _iter_string_paths(payload):
            resolved_path = _resolve_project_path(project_root, raw_path)
            refs.setdefault(resolved_path, set()).add(source_label)

    return {path: sorted(labels) for path, labels in refs.items()}


def discover_run_dirs(project_root: Path, *, runs_root: str = "runs") -> list[Path]:
    root = _resolve_project_path(project_root, runs_root)
    if not root.exists() or not root.is_dir():
        return []

    discovered: list[Path] = []
    for candidate_dir in sorted(item for item in root.iterdir() if item.is_dir()):
        if candidate_dir.name in RUN_CATEGORY_SKIP:
            continue
        child_dirs = sorted(item for item in candidate_dir.iterdir() if item.is_dir())
        if not child_dirs:
            discovered.append(candidate_dir)
            continue
        if all(item.name in RUN_ARTIFACT_DIR_NAMES for item in child_dirs):
            discovered.append(candidate_dir)
            continue
        discovered.extend(child_dirs)
    return discovered


def _is_under(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _matches_any_relative_path(
    project_root: Path,
    run_dir: Path,
    relative_paths: tuple[str, ...] | list[str],
) -> bool:
    for raw_path in relative_paths:
        candidate = _resolve_project_path(project_root, raw_path)
        if run_dir == candidate or _is_under(candidate, run_dir):
            return True
    return False


def _summarize_files(run_dir: Path) -> tuple[list[Path], bool, bool, bool]:
    files = sorted(path for path in run_dir.rglob("*") if path.is_file())
    has_report = any(
        path.name in {"matrix_report.json", "run_manifest.json", "track_report.json"}
        or path.name.endswith("_report.json")
        for path in files
    )
    has_manifest = any(path.name in {"run_manifest.json", "trial_summary.json"} for path in files)
    has_checkpoint = any(path.suffix.lower() in {".pt", ".pth"} for path in files)
    return files, has_report, has_manifest, has_checkpoint


def classify_run_dir(
    project_root: Path,
    run_dir: Path,
    *,
    reference_map: dict[Path, list[str]],
    keep_run_paths: tuple[str, ...] | list[str] = DEFAULT_KEEP_RUN_PATHS,
    disposable_roots: tuple[str, ...] | list[str] = DEFAULT_DISPOSABLE_ROOTS,
) -> RunRetentionRecord:
    files, has_report, has_manifest, has_checkpoint = _summarize_files(run_dir)
    referenced_by: set[str] = set()
    for referenced_path, sources in reference_map.items():
        if referenced_path == run_dir or _is_under(run_dir, referenced_path):
            referenced_by.update(sources)

    reason_flags: list[str] = []
    path_text = str(run_dir.relative_to(project_root)).lower()
    is_pinned_keep = _matches_any_relative_path(project_root, run_dir, keep_run_paths)
    is_disposable_root = _matches_any_relative_path(project_root, run_dir, disposable_roots)
    for token in DISPOSABLE_NAME_TOKENS:
        if token in path_text:
            reason_flags.append(f"name_token:{token}")
    if is_pinned_keep:
        reason_flags.append("pinned_keep")
    if is_disposable_root:
        reason_flags.append("disposable_root")

    if files and all(path.name in LAUNCH_ARTIFACT_NAMES for path in files):
        reason_flags.append("launch_artifacts_only")
    if not files:
        reason_flags.append("empty_directory")
    if has_report:
        reason_flags.append("has_report")
    if has_manifest:
        reason_flags.append("has_manifest")
    if has_checkpoint:
        reason_flags.append("has_checkpoint")

    if referenced_by or is_pinned_keep:
        category = "baseline"
    elif (
        is_disposable_root
        or
        any(flag.startswith("name_token:") for flag in reason_flags)
        or "launch_artifacts_only" in reason_flags
        or "empty_directory" in reason_flags
    ):
        category = "disposable"
    else:
        category = "archive"

    archive_target = None
    if category in {"archive", "disposable"}:
        archive_target = str(project_root / "archive" / "legacy_runs" / run_dir.relative_to(project_root))

    return RunRetentionRecord(
        run_path=str(run_dir.relative_to(project_root)),
        category=category,
        referenced_by=sorted(referenced_by),
        reason_flags=reason_flags,
        has_report=bool(has_report),
        has_manifest=bool(has_manifest),
        has_checkpoint=bool(has_checkpoint),
        file_count=len(files),
        archive_target=archive_target,
    )


def audit_run_retention(
    project_root: Path,
    *,
    runs_root: str = "runs",
    extra_reference_files: list[str] | None = None,
    keep_run_paths: tuple[str, ...] | list[str] = DEFAULT_KEEP_RUN_PATHS,
    disposable_roots: tuple[str, ...] | list[str] = DEFAULT_DISPOSABLE_ROOTS,
) -> list[RunRetentionRecord]:
    reference_map = collect_run_references(
        project_root,
        extra_reference_files=extra_reference_files,
    )
    run_dirs = discover_run_dirs(project_root, runs_root=runs_root)
    return [
        classify_run_dir(
            project_root,
            run_dir,
            reference_map=reference_map,
            keep_run_paths=keep_run_paths,
            disposable_roots=disposable_roots,
        )
        for run_dir in run_dirs
    ]


def classify_archived_run_dir(
    project_root: Path,
    run_dir: Path,
    *,
    protected_paths: tuple[str, ...] | list[str] = DEFAULT_ARCHIVE_PROTECTED_PATHS,
    keep_for_now_paths: tuple[str, ...] | list[str] = DEFAULT_ARCHIVE_KEEP_FOR_NOW_PATHS,
    review_after_export_paths: tuple[str, ...] | list[str] = DEFAULT_ARCHIVE_REVIEW_AFTER_EXPORT_PATHS,
    review_first_roots: tuple[str, ...] | list[str] = DEFAULT_ARCHIVE_REVIEW_FIRST_ROOTS,
    review_after_export_roots: tuple[str, ...] | list[str] = DEFAULT_ARCHIVE_REVIEW_AFTER_EXPORT_ROOTS,
    keep_for_now_roots: tuple[str, ...] | list[str] = DEFAULT_ARCHIVE_KEEP_FOR_NOW_ROOTS,
) -> ArchivedRunRetentionRecord:
    files, has_report, has_manifest, has_checkpoint = _summarize_files(run_dir)
    reason_flags: list[str] = []

    if _matches_any_relative_path(project_root, run_dir, protected_paths):
        category = "protected"
        recommended_action = "keep"
        reason_flags.append("explicit_protected_path")
    elif _matches_any_relative_path(project_root, run_dir, keep_for_now_paths):
        category = "keep_for_now"
        recommended_action = "keep"
        reason_flags.append("explicit_keep_for_now_path")
    elif _matches_any_relative_path(project_root, run_dir, review_after_export_paths):
        category = "review_after_export"
        recommended_action = "export_summary_then_review"
        reason_flags.append("explicit_review_after_export_path")
    elif _matches_any_relative_path(project_root, run_dir, review_first_roots):
        category = "review_first"
        recommended_action = "review_delete_candidates_first"
        reason_flags.append("review_group:review_first")
    elif _matches_any_relative_path(project_root, run_dir, review_after_export_roots):
        category = "review_after_export"
        recommended_action = "export_summary_then_review"
        reason_flags.append("review_group:review_after_export")
    elif _matches_any_relative_path(project_root, run_dir, keep_for_now_roots):
        category = "keep_for_now"
        recommended_action = "keep"
        reason_flags.append("review_group:keep_for_now")
    elif has_checkpoint or has_report or has_manifest:
        category = "keep_for_now"
        recommended_action = "keep"
        reason_flags.append("fallback:artifact_bearing_archive")
    else:
        category = "review_first"
        recommended_action = "review_delete_candidates_first"
        reason_flags.append("fallback:lightweight_unclassified_archive")

    if not files:
        reason_flags.append("empty_directory")
    if has_report:
        reason_flags.append("has_report")
    if has_manifest:
        reason_flags.append("has_manifest")
    if has_checkpoint:
        reason_flags.append("has_checkpoint")

    return ArchivedRunRetentionRecord(
        run_path=str(run_dir.relative_to(project_root)),
        category=category,
        reason_flags=reason_flags,
        recommended_action=recommended_action,
        has_report=bool(has_report),
        has_manifest=bool(has_manifest),
        has_checkpoint=bool(has_checkpoint),
        file_count=len(files),
    )


def audit_archived_run_retention(
    project_root: Path,
    *,
    archive_runs_root: str = "archive/legacy_runs/runs",
    protected_paths: tuple[str, ...] | list[str] = DEFAULT_ARCHIVE_PROTECTED_PATHS,
    keep_for_now_paths: tuple[str, ...] | list[str] = DEFAULT_ARCHIVE_KEEP_FOR_NOW_PATHS,
    review_after_export_paths: tuple[str, ...] | list[str] = DEFAULT_ARCHIVE_REVIEW_AFTER_EXPORT_PATHS,
    review_first_roots: tuple[str, ...] | list[str] = DEFAULT_ARCHIVE_REVIEW_FIRST_ROOTS,
    review_after_export_roots: tuple[str, ...] | list[str] = DEFAULT_ARCHIVE_REVIEW_AFTER_EXPORT_ROOTS,
    keep_for_now_roots: tuple[str, ...] | list[str] = DEFAULT_ARCHIVE_KEEP_FOR_NOW_ROOTS,
) -> list[ArchivedRunRetentionRecord]:
    run_dirs = discover_run_dirs(project_root, runs_root=archive_runs_root)
    return [
        classify_archived_run_dir(
            project_root,
            run_dir,
            protected_paths=protected_paths,
            keep_for_now_paths=keep_for_now_paths,
            review_after_export_paths=review_after_export_paths,
            review_first_roots=review_first_roots,
            review_after_export_roots=review_after_export_roots,
            keep_for_now_roots=keep_for_now_roots,
        )
        for run_dir in run_dirs
    ]


def summarize_run_retention(records: list[RunRetentionRecord]) -> dict[str, Any]:
    by_category = {
        category: sum(1 for item in records if item.category == category)
        for category in ("baseline", "archive", "disposable")
    }
    return {
        "total_runs": len(records),
        "by_category": by_category,
        "records": [asdict(item) for item in records],
    }


def summarize_archived_run_retention(records: list[ArchivedRunRetentionRecord]) -> dict[str, Any]:
    by_category = {
        category: sum(1 for item in records if item.category == category)
        for category in ("protected", "keep_for_now", "review_after_export", "review_first")
    }
    return {
        "total_runs": len(records),
        "by_category": by_category,
        "records": [asdict(item) for item in records],
    }


def summarize_archive_review_first_candidates(
    records: list[ArchivedRunRetentionRecord],
) -> dict[str, Any]:
    review_first_records = [item for item in records if item.category == "review_first"]
    quick_review_records = [
        item
        for item in review_first_records
        if not (item.has_report or item.has_manifest or item.has_checkpoint)
    ]
    manual_review_records = [
        item
        for item in review_first_records
        if item.has_report or item.has_manifest or item.has_checkpoint
    ]

    def _root_bucket(run_path: str) -> str:
        parts = Path(run_path).parts
        if len(parts) >= 4:
            return parts[3]
        return parts[-1]

    def _bucket_counts(
        items: list[ArchivedRunRetentionRecord],
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in items:
            bucket = _root_bucket(item.run_path)
            counts[bucket] = counts.get(bucket, 0) + 1
        return counts

    return {
        "total_review_first": len(review_first_records),
        "quick_review_count": len(quick_review_records),
        "manual_review_count": len(manual_review_records),
        "quick_review_total_files": sum(item.file_count for item in quick_review_records),
        "manual_review_total_files": sum(item.file_count for item in manual_review_records),
        "review_first_by_root": _bucket_counts(review_first_records),
        "quick_review_by_root": _bucket_counts(quick_review_records),
        "manual_review_by_root": _bucket_counts(manual_review_records),
        "quick_review_records": [asdict(item) for item in quick_review_records],
        "manual_review_records": [asdict(item) for item in manual_review_records],
    }


def summarize_archive_quick_delete_draft(
    records: list[ArchivedRunRetentionRecord],
) -> dict[str, Any]:
    review_summary = summarize_archive_review_first_candidates(records)
    quick_review_records = list(review_summary["quick_review_records"])
    manual_review_records = list(review_summary["manual_review_records"])
    return {
        "candidate_count": len(quick_review_records),
        "candidate_total_files": sum(int(item["file_count"]) for item in quick_review_records),
        "candidate_by_root": dict(review_summary["quick_review_by_root"]),
        "excluded_manual_review_count": len(manual_review_records),
        "excluded_manual_review_records": manual_review_records,
        "candidates": quick_review_records,
    }


def summarize_archive_quick_delete_batches(
    records: list[ArchivedRunRetentionRecord],
    *,
    max_candidates_per_batch: int = 25,
) -> dict[str, Any]:
    if max_candidates_per_batch <= 0:
        raise ValueError("max_candidates_per_batch must be positive.")

    draft = summarize_archive_quick_delete_draft(records)
    candidates = [dict(item) for item in draft["candidates"]]

    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in candidates:
        root = Path(str(item["run_path"])).parts[3]
        grouped.setdefault(root, []).append(item)

    ordered_roots = sorted(
        grouped,
        key=lambda root: (len(grouped[root]), root),
    )

    batches: list[dict[str, Any]] = []
    batch_index = 1
    for root in ordered_roots:
        items = sorted(grouped[root], key=lambda item: str(item["run_path"]))
        for offset in range(0, len(items), max_candidates_per_batch):
            chunk = items[offset : offset + max_candidates_per_batch]
            batch_name = f"batch_{batch_index:02d}_{root}"
            if len(items) > max_candidates_per_batch:
                batch_name = f"{batch_name}_{offset // max_candidates_per_batch + 1:02d}"
            batches.append(
                {
                    "batch_name": batch_name,
                    "root": root,
                    "candidate_count": len(chunk),
                    "total_files": sum(int(item["file_count"]) for item in chunk),
                    "paths": [str(item["run_path"]) for item in chunk],
                }
            )
            batch_index += 1

    return {
        "max_candidates_per_batch": max_candidates_per_batch,
        "candidate_count": draft["candidate_count"],
        "excluded_manual_review_count": draft["excluded_manual_review_count"],
        "batch_count": len(batches),
        "batches": batches,
        "excluded_manual_review_records": draft["excluded_manual_review_records"],
    }


def summarize_archive_quick_delete_batch_execution_draft(
    records: list[ArchivedRunRetentionRecord],
    *,
    batch_name: str,
    max_candidates_per_batch: int = 25,
) -> dict[str, Any]:
    batches_summary = summarize_archive_quick_delete_batches(
        records,
        max_candidates_per_batch=max_candidates_per_batch,
    )
    selected_batch = next(
        (item for item in batches_summary["batches"] if item["batch_name"] == batch_name),
        None,
    )
    if selected_batch is None:
        raise ValueError(f"Unknown batch_name: {batch_name}")

    return {
        "batch_name": str(selected_batch["batch_name"]),
        "root": str(selected_batch["root"]),
        "candidate_count": int(selected_batch["candidate_count"]),
        "total_files": int(selected_batch["total_files"]),
        "paths": list(selected_batch["paths"]),
        "excluded_manual_review_count": int(batches_summary["excluded_manual_review_count"]),
        "excluded_manual_review_records": list(batches_summary["excluded_manual_review_records"]),
        "max_candidates_per_batch": int(batches_summary["max_candidates_per_batch"]),
    }


__all__ = [
    "ArchivedRunRetentionRecord",
    "DEFAULT_ARCHIVE_KEEP_FOR_NOW_ROOTS",
    "DEFAULT_ARCHIVE_PROTECTED_PATHS",
    "DEFAULT_ARCHIVE_REVIEW_AFTER_EXPORT_ROOTS",
    "DEFAULT_ARCHIVE_REVIEW_FIRST_ROOTS",
    "DEFAULT_DISPOSABLE_ROOTS",
    "DEFAULT_KEEP_RUN_PATHS",
    "RunRetentionRecord",
    "audit_archived_run_retention",
    "audit_run_retention",
    "classify_archived_run_dir",
    "classify_run_dir",
    "collect_run_references",
    "discover_run_dirs",
    "summarize_archive_quick_delete_batch_execution_draft",
    "summarize_archive_quick_delete_batches",
    "summarize_archive_quick_delete_draft",
    "summarize_archive_review_first_candidates",
    "summarize_archived_run_retention",
    "summarize_run_retention",
]
