from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_records_from_audit_json(
    audit_path: Path,
) -> list["ArchivedRunRetentionRecord"]:
    from src.runtime.run_retention import ArchivedRunRetentionRecord

    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    raw_records = list(payload.get("records", []))
    records: list[ArchivedRunRetentionRecord] = []
    for item in raw_records:
        if not isinstance(item, dict):
            continue
        records.append(ArchivedRunRetentionRecord(**item))
    return records


def _render_markdown(
    summary: dict[str, Any],
    *,
    source_label: str,
) -> str:
    lines = [
        "# Archive Quick-Delete Batches",
        "",
        "Draft only. No deletion has been executed.",
        "",
        f"Source audit: `{source_label}`",
        "",
        "## Summary",
        "",
        f"- `candidate_count`: `{summary['candidate_count']}`",
        f"- `batch_count`: `{summary['batch_count']}`",
        f"- `max_candidates_per_batch`: `{summary['max_candidates_per_batch']}`",
        f"- `excluded_manual_review_count`: `{summary['excluded_manual_review_count']}`",
        "",
        "## Batch Plan",
        "",
    ]

    for batch in summary["batches"]:
        lines.append(
            f"- `{batch['batch_name']}`: "
            f"`root={batch['root']}` "
            f"`candidates={batch['candidate_count']}` "
            f"`files={batch['total_files']}`"
        )

    lines.extend(
        [
            "",
            "## Batch Details",
            "",
        ]
    )
    for batch in summary["batches"]:
        lines.append(
            f"### `{batch['batch_name']}` "
            f"(`root={batch['root']}`, `candidates={batch['candidate_count']}`, `files={batch['total_files']}`)"
        )
        lines.append("")
        for path in batch["paths"]:
            lines.append(f"- `{path}`")
        lines.append("")

    lines.extend(
        [
            "## Excluded Manual Review Candidates",
            "",
        ]
    )
    if not summary["excluded_manual_review_records"]:
        lines.append("- none")
    else:
        for item in summary["excluded_manual_review_records"]:
            flags = ", ".join(item["reason_flags"])
            lines.append(
                f"- `{item['run_path']}` "
                f"(`files={item['file_count']}`, `flags={flags}`)"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the archive quick-delete draft into smaller batch proposals.",
    )
    parser.add_argument(
        "--project-root",
        default=str(PROJECT_ROOT),
        help="Project root to scan.",
    )
    parser.add_argument(
        "--audit-json",
        default=None,
        help="Optional archived-run audit JSON path. If omitted, the audit is recomputed.",
    )
    parser.add_argument(
        "--archive-runs-root",
        default="archive/legacy_runs/runs",
        help="Archived runs root relative to project root when recomputing.",
    )
    parser.add_argument(
        "--max-candidates-per-batch",
        type=int,
        default=25,
        help="Maximum number of quick-delete candidates per batch.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write the rendered output.",
    )
    args = parser.parse_args()

    from src.runtime.run_retention import (
        audit_archived_run_retention,
        summarize_archive_quick_delete_batches,
    )

    project_root = Path(args.project_root).resolve()
    if args.audit_json:
        audit_path = Path(args.audit_json)
        if not audit_path.is_absolute():
            audit_path = project_root / audit_path
        records = _load_records_from_audit_json(audit_path)
        source_label = str(audit_path.relative_to(project_root))
    else:
        records = audit_archived_run_retention(
            project_root,
            archive_runs_root=args.archive_runs_root,
        )
        source_label = f"live audit from {args.archive_runs_root}"

    summary = summarize_archive_quick_delete_batches(
        records,
        max_candidates_per_batch=args.max_candidates_per_batch,
    )
    if args.format == "json":
        rendered = json.dumps(summary, ensure_ascii=True, indent=2)
    else:
        rendered = _render_markdown(summary, source_label=source_label)

    print(rendered, flush=True)

    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = project_root / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
