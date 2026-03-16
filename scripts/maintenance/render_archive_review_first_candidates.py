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
        "# Archive Review-First Candidates",
        "",
        f"Source audit: `{source_label}`",
        "",
        "## Summary",
        "",
        f"- `review_first`: `{summary['total_review_first']}`",
        f"- `quick_review`: `{summary['quick_review_count']}`",
        f"- `manual_review`: `{summary['manual_review_count']}`",
        f"- `quick_review_total_files`: `{summary['quick_review_total_files']}`",
        f"- `manual_review_total_files`: `{summary['manual_review_total_files']}`",
        "",
        "## By Root",
        "",
    ]

    for root, count in sorted(summary["review_first_by_root"].items()):
        lines.append(f"- `{root}`: `{count}`")

    lines.extend(
        [
            "",
            "## Quick Review Candidates",
            "",
            "These have no report, manifest, or checkpoint markers and are the best first-pass delete-review set.",
            "",
        ]
    )
    for root, count in sorted(summary["quick_review_by_root"].items()):
        lines.append(f"### `{root}` ({count})")
        lines.append("")
        for item in summary["quick_review_records"]:
            if Path(item["run_path"]).parts[3] != root:
                continue
            lines.append(f"- `{item['run_path']}` (`files={item['file_count']}`)")
        lines.append("")

    lines.extend(
        [
            "## Manual Review Candidates",
            "",
            "These still carry some artifact signal and should be reviewed individually before any deletion discussion.",
            "",
        ]
    )
    if not summary["manual_review_records"]:
        lines.append("- none")
    else:
        for item in summary["manual_review_records"]:
            flags = ", ".join(item["reason_flags"])
            lines.append(
                f"- `{item['run_path']}` "
                f"(`files={item['file_count']}`, `flags={flags}`)"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the archive review-first candidate subset into markdown or JSON.",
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
        summarize_archive_review_first_candidates,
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

    summary = summarize_archive_review_first_candidates(records)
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
