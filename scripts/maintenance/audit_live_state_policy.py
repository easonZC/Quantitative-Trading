from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime.live_state_policy import audit_live_state_policy


def _print_human_report(report: dict[str, object]) -> None:
    print(
        "tracked_file_count="
        f"{report['tracked_file_count']} "
        "generated_file_count="
        f"{report['generated_file_count']} "
        "warnings="
        f"{report['warning_count']} "
        "errors="
        f"{report['error_count']}",
        flush=True,
    )
    for item in report["files"]:
        issues = item["issues"]
        if not issues:
            continue
        print(f"\n{item['path']}", flush=True)
        for issue in issues:
            print(
                f"  [{issue['severity']}] {issue['issue_code']}: "
                f"{issue['reference']} :: {issue['message']}",
                flush=True,
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit repo-tracked live state against the git-noise policy.")
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--json", action="store_true", help="Emit the full report as JSON.")
    parser.add_argument(
        "--fail-on-errors",
        action="store_true",
        help="Exit non-zero when policy errors are detected.",
    )
    args = parser.parse_args()

    report = audit_live_state_policy(Path(args.project_root)).to_dict()
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    else:
        _print_human_report(report)

    if args.fail_on_errors and int(report["error_count"]) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
