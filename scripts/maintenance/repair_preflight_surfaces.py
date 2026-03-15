from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime.preflight_repair import DEFAULT_REPAIR_STEPS, repair_preflight_surfaces


def _print_human_report(report: dict[str, Any]) -> None:
    print(
        "status="
        f"{report['status']} "
        "steps="
        f"{report['step_count']} "
        "sidecar_kind="
        f"{report['sidecar_kind']} "
        "run_audit="
        f"{report['run_audit']}",
        flush=True,
    )

    for item in report.get("steps", []):
        print(
            f"\n{item['step']} exit_code={item['exit_code']}",
            flush=True,
        )
        stdout = str(item.get("stdout", "")).strip()
        stderr = str(item.get("stderr", "")).strip()
        if stdout:
            print(stdout, flush=True)
        if stderr:
            print(stderr, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repair the maintained preflight metadata surfaces, then optionally re-run the aggregate preflight audit.",
    )
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument(
        "--sidecar-kind",
        choices=("all", "baseline", "best"),
        default="all",
        help="Which promoted model sidecars to materialize during repair.",
    )
    parser.add_argument(
        "--step",
        dest="steps",
        action="append",
        choices=sorted(DEFAULT_REPAIR_STEPS),
        help="Limit execution to the named repair step. May be passed multiple times.",
    )
    parser.add_argument(
        "--skip-audit",
        action="store_true",
        help="Do not run the final audit_preflight step.",
    )
    parser.add_argument("--json", action="store_true", help="Emit the full repair summary as JSON.")
    args = parser.parse_args()

    selected_steps = tuple(args.steps) if args.steps else None
    report = repair_preflight_surfaces(
        Path(args.project_root),
        sidecar_kind=args.sidecar_kind,
        run_audit=not args.skip_audit,
        selected_steps=selected_steps,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    else:
        _print_human_report(report)

    return 1 if report["status"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
