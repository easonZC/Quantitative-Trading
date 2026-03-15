from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime.log_surface_audit import audit_log_surface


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

    summary = dict(report.get("summary", {}))
    canonical = dict(summary.get("canonical_roots", {}))
    if canonical:
        print("\ncanonical_roots", flush=True)
    for role, payload in canonical.items():
        print(
            f"  {role}: "
            f"path={payload.get('path')} "
            f"exists={payload.get('exists')} "
            f"files={payload.get('file_count')}",
            flush=True,
        )

    legacy = dict(summary.get("legacy_roots", {}))
    if legacy:
        print("\nlegacy_roots", flush=True)
    for role, payload in legacy.items():
        print(
            f"  {role}: "
            f"path={payload.get('path')} "
            f"exists={payload.get('exists')} "
            f"files={payload.get('file_count')}",
            flush=True,
        )

    active_refs = list(summary.get("active_surface_references", []))
    print(f"\nactive_surface_legacy_refs={len(active_refs)}", flush=True)
    for item in active_refs:
        print(f"  {item['path']}:{item['line']} -> {item['pattern']}", flush=True)

    legacy_refs = list(summary.get("legacy_surface_references", []))
    print(f"\nlegacy_surface_legacy_refs={len(legacy_refs)}", flush=True)
    for item in legacy_refs:
        print(f"  {item['path']}:{item['line']} -> {item['pattern']}", flush=True)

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
        description="Audit the canonical runtime log roots and detect active-code references to legacy log roots."
    )
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--json", action="store_true", help="Emit the full report as JSON.")
    parser.add_argument(
        "--fail-on-errors",
        action="store_true",
        help="Exit non-zero when active code references legacy log roots.",
    )
    args = parser.parse_args()

    report = audit_log_surface(Path(args.project_root))
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    else:
        _print_human_report(report)

    if args.fail_on_errors and int(report["error_count"]) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
