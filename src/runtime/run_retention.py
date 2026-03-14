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


__all__ = [
    "DEFAULT_DISPOSABLE_ROOTS",
    "DEFAULT_KEEP_RUN_PATHS",
    "RunRetentionRecord",
    "audit_run_retention",
    "classify_run_dir",
    "collect_run_references",
    "discover_run_dirs",
    "summarize_run_retention",
]
