from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime.run_retention import audit_run_retention


def _move_path(source: Path, destination: Path) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(destination))
    return {
        "action": "moved",
        "source": str(source),
        "destination": str(destination),
    }


def _delete_path(source: Path) -> dict[str, Any]:
    if source.is_dir():
        shutil.rmtree(source)
    elif source.exists():
        source.unlink()
    return {
        "action": "deleted",
        "source": str(source),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply the runs retention policy to the current repo.")
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--runs-root", default="runs")
    parser.add_argument(
        "--mode",
        choices=("archive_all", "archive_only", "delete_disposable"),
        default="archive_all",
        help=(
            "archive_all moves archive+disposable candidates into archive/legacy_runs; "
            "archive_only moves only archive candidates; "
            "delete_disposable deletes disposable candidates and archives archive candidates."
        ),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually perform the moves/deletes. Without this flag the script is dry-run only.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON path for the action plan or applied results.",
    )
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    records = audit_run_retention(project_root, runs_root=args.runs_root)

    operations: list[dict[str, Any]] = []
    candidates = [item for item in records if item.category in {"archive", "disposable"}]
    for item in sorted(candidates, key=lambda record: record.run_path):
        source = project_root / item.run_path
        operation: dict[str, Any] = {
            "record": asdict(item),
            "status": "planned",
        }
        if not source.exists():
            operation["status"] = "missing_source"
            operations.append(operation)
            continue

        if item.category == "archive":
            destination = project_root / str(item.archive_target)
            if destination.exists():
                operation["status"] = "target_exists"
                operation["destination"] = str(destination)
                operations.append(operation)
                continue
            operation["destination"] = str(destination)
            if args.apply:
                operation.update(_move_path(source, destination))
                operation["status"] = "applied"
            operations.append(operation)
            continue

        if args.mode == "archive_only":
            operation["status"] = "skipped_disposable"
            operations.append(operation)
            continue

        if args.mode == "delete_disposable":
            if args.apply:
                operation.update(_delete_path(source))
                operation["status"] = "applied"
            operations.append(operation)
            continue

        destination = project_root / str(item.archive_target)
        if destination.exists():
            operation["status"] = "target_exists"
            operation["destination"] = str(destination)
            operations.append(operation)
            continue
        operation["destination"] = str(destination)
        if args.apply:
            operation.update(_move_path(source, destination))
            operation["status"] = "applied"
        operations.append(operation)

    summary = {
        "project_root": str(project_root),
        "mode": args.mode,
        "apply": bool(args.apply),
        "candidate_count": len(candidates),
        "applied_count": sum(1 for item in operations if item.get("status") == "applied"),
        "target_exists_count": sum(1 for item in operations if item.get("status") == "target_exists"),
        "missing_source_count": sum(1 for item in operations if item.get("status") == "missing_source"),
        "skipped_disposable_count": sum(1 for item in operations if item.get("status") == "skipped_disposable"),
        "operations": operations,
    }
    rendered = json.dumps(summary, ensure_ascii=True, indent=2)
    print(rendered, flush=True)

    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = project_root / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
