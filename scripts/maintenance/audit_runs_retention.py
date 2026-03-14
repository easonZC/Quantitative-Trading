from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _print_table(records: list[dict[str, object]]) -> None:
    print("category\trun_path\tfile_count\treferenced_by\treason_flags\tarchive_target", flush=True)
    for item in records:
        print(
            f"{item['category']}\t"
            f"{item['run_path']}\t"
            f"{item['file_count']}\t"
            f"{','.join(item['referenced_by'])}\t"
            f"{','.join(item['reason_flags'])}\t"
            f"{item['archive_target'] or ''}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Non-destructive runs retention audit.")
    parser.add_argument(
        "--project-root",
        default=str(PROJECT_ROOT),
        help="Project root to scan.",
    )
    parser.add_argument(
        "--runs-root",
        default="runs",
        help="Runs root relative to project root.",
    )
    parser.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Output format.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write the audit payload.",
    )
    args = parser.parse_args()

    from src.runtime.run_retention import audit_run_retention, summarize_run_retention

    project_root = Path(args.project_root).resolve()
    records = audit_run_retention(project_root, runs_root=args.runs_root)
    summary = summarize_run_retention(records)

    if args.format == "json":
        rendered = json.dumps(summary, ensure_ascii=True, indent=2)
        print(rendered, flush=True)
    else:
        print(
            "RUN_RETENTION_SUMMARY "
            f"total_runs={summary['total_runs']} "
            f"baseline={summary['by_category']['baseline']} "
            f"archive={summary['by_category']['archive']} "
            f"disposable={summary['by_category']['disposable']}",
            flush=True,
        )
        _print_table(summary["records"])
        rendered = json.dumps(summary, ensure_ascii=True, indent=2)

    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = project_root / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
