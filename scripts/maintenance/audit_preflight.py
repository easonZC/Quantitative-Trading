from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime.preflight_audit import DEFAULT_AUDITS, audit_preflight


def _print_human_report(report: dict[str, Any]) -> None:
    print(
        "status="
        f"{report['status']} "
        "audits="
        f"{report['audit_count']} "
        "errors="
        f"{report['error_count']} "
        "warnings="
        f"{report['warning_count']}",
        flush=True,
    )

    per_audit = dict(report.get("summary", {}).get("per_audit", {}))
    if per_audit:
        print("\naudits", flush=True)
        for audit_name in report.get("selected_audits", []):
            payload = dict(per_audit.get(audit_name, {}))
            print(
                f"  {audit_name}: "
                f"status={payload.get('status', 'unknown')} "
                f"errors={payload.get('error_count', 0)} "
                f"warnings={payload.get('warning_count', 0)}",
                flush=True,
            )

    if report["issues"]:
        print("\nissues", flush=True)
    for item in report["issues"]:
        reference = item.get("reference")
        prefix = f"[{item['severity']}] {item['audit']}/{item['code']}"
        if reference:
            prefix += f" ({reference})"
        print(f"  {prefix}: {item['message']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the maintained active-contract preflight audit bundle.",
    )
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument(
        "--audit",
        dest="audits",
        action="append",
        choices=sorted(DEFAULT_AUDITS),
        help="Limit execution to the named audit. May be passed multiple times.",
    )
    parser.add_argument("--json", action="store_true", help="Emit the full report as JSON.")
    parser.add_argument(
        "--fail-on-errors",
        action="store_true",
        help="Exit non-zero when any selected audit reports errors.",
    )
    args = parser.parse_args()

    selected = tuple(args.audits) if args.audits else DEFAULT_AUDITS
    report = audit_preflight(Path(args.project_root), selected_audits=selected)
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    else:
        _print_human_report(report)

    if args.fail_on_errors and int(report["error_count"]) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
