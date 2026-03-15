from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime.control_plane_audit import audit_control_plane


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
    promoted = dict(summary.get("promoted", {}))
    promoted_roles = dict(promoted.get("roles", {}))
    if promoted_roles:
        print("\npromoted_roles", flush=True)
    for role, payload in promoted_roles.items():
        print(
            f"  {role}: "
            f"report={payload.get('report_path')} "
            f"metadata={payload.get('metadata_path')} "
            f"pointer={payload.get('pointer_path')}",
            flush=True,
        )

    runtime_state = dict(summary.get("runtime_state", {}))
    if runtime_state:
        print("\nruntime_state", flush=True)
        print(
            "  canonical_state="
            f"{runtime_state.get('canonical_state_path')} "
            "pointer="
            f"{runtime_state.get('pointer_path')} "
            "legacy_copy="
            f"{runtime_state.get('legacy_compatibility_path')}",
            flush=True,
        )

    phase_payloads = dict(summary.get("phases", {}))
    if phase_payloads:
        print("\nphases", flush=True)
    for phase, payload in phase_payloads.items():
        stage = payload.get("current_stage")
        print(f"  {phase}: current_stage={stage}", flush=True)

    retention = dict(summary.get("retention_policy", {}))
    policy_path = retention.get("policy_path")
    if policy_path:
        print(
            "\nretention_policy "
            f"path={policy_path} "
            f"required_lineage={len(retention.get('required_lineage_paths', []))} "
            f"required_assets={len(retention.get('required_asset_paths', []))}",
            flush=True,
        )

    if report["issues"]:
        print("\nissues", flush=True)
    for item in report["issues"]:
        reference = item.get("reference")
        prefix = f"[{item['severity']}] {item['code']}"
        if reference:
            prefix += f" ({reference})"
        print(f"  {prefix}: {item['message']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the canonical control-plane surfaces and protected lineage contract.")
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--json", action="store_true", help="Emit the full report as JSON.")
    parser.add_argument(
        "--fail-on-errors",
        action="store_true",
        help="Exit non-zero when control-plane contract errors are detected.",
    )
    args = parser.parse_args()

    report = audit_control_plane(Path(args.project_root))
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    else:
        _print_human_report(report)

    if args.fail_on_errors and int(report["error_count"]) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
