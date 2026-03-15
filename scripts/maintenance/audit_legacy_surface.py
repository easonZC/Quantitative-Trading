from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime.legacy_surface_audit import audit_legacy_surface


def _print_human_report(report: dict[str, Any]) -> None:
    print(
        "status="
        f"{report['status']} "
        "errors="
        f"{report['error_count']} "
        "warnings="
        f"{report['warning_count']}",
        flush=True,
    )

    scanned = dict(report.get("summary", {}).get("scanned_files", {}))
    if scanned:
        print(
            "\nscanned_files "
            f"docs={scanned.get('docs', 0)} "
            f"code={scanned.get('code', 0)}",
            flush=True,
        )

    allowed_compat23 = list(report.get("summary", {}).get("allowed_compat23_references", []))
    if allowed_compat23:
        print("\nallowed_compat23_references", flush=True)
        for item in allowed_compat23:
            print(f"  {item['path']}:{item['line']}", flush=True)

    if report["issues"]:
        print("\nissues", flush=True)
    for item in report["issues"]:
        reference = item.get("reference")
        prefix = f"[{item['severity']}] {item['code']}"
        if reference:
            prefix += f" ({reference})"
        print(f"  {prefix}: {item['message']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit active code/docs for retired-path drift and unauthorized legacy-surface references.",
    )
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--json", action="store_true", help="Emit the full report as JSON.")
    parser.add_argument(
        "--fail-on-errors",
        action="store_true",
        help="Exit non-zero when legacy-surface contract errors are detected.",
    )
    args = parser.parse_args()

    report = audit_legacy_surface(Path(args.project_root))
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    else:
        _print_human_report(report)

    if args.fail_on_errors and int(report["error_count"]) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
