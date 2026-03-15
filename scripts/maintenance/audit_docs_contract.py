from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime.docs_contract_audit import audit_docs_contract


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
    readme_order = list(summary.get("readme_doc_order", []))
    docs_index_order = list(summary.get("docs_index_doc_order", []))
    phase_order = dict(summary.get("phase_order", {}))

    if readme_order:
        print("\nreadme_doc_order", flush=True)
        for item in readme_order:
            print(f"  {item}", flush=True)

    if docs_index_order:
        print("\ndocs_index_doc_order", flush=True)
        for item in docs_index_order:
            print(f"  {item}", flush=True)

    current_contract_keys = list(phase_order.get("current_contract_stage_keys", []))
    pipeline_keys = list(phase_order.get("pipeline_stage_keys", []))
    if current_contract_keys or pipeline_keys:
        print("\nphase_order", flush=True)
        print(f"  current_contract={current_contract_keys}", flush=True)
        print(f"  pipeline={pipeline_keys}", flush=True)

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
        description="Audit the active documentation contract for phase-order and surface-definition drift.",
    )
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--json", action="store_true", help="Emit the full report as JSON.")
    parser.add_argument(
        "--fail-on-errors",
        action="store_true",
        help="Exit non-zero when documentation contract errors are detected.",
    )
    args = parser.parse_args()

    report = audit_docs_contract(Path(args.project_root))
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    else:
        _print_human_report(report)

    if args.fail_on_errors and int(report["error_count"]) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
