from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime.json_path_audit import audit_json_absolute_paths


def _print_human(report: dict[str, Any], *, max_samples: int) -> None:
    print(
        "files_scanned="
        f"{report['files_scanned']} "
        "repo_absolute="
        f"{report['repo_absolute_count']} "
        "external_absolute="
        f"{report['external_absolute_count']}",
        flush=True,
    )
    print(
        "files_with_repo_absolute="
        f"{report['files_with_repo_absolute']} "
        "files_with_external_absolute="
        f"{report['files_with_external_absolute']}",
        flush=True,
    )

    print("\nscope_summary", flush=True)
    for scope, counts in sorted(dict(report.get("scope_summary", {})).items()):
        print(
            f"  {scope}: "
            f"repo_absolute={counts.get('repo_absolute', 0)} "
            f"external_absolute={counts.get('external_absolute', 0)}",
            flush=True,
        )

    samples = list(report.get("samples", []))[:max_samples]
    print(f"\nsamples_shown={len(samples)}", flush=True)
    for item in samples:
        suffix = ""
        if "normalized_path" in item:
            suffix = f" -> {item['normalized_path']}"
        print(
            f"  {item['file']} {item['json_path']} [{item['classification']}] {item['value']}{suffix}",
            flush=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit JSON files for embedded absolute paths and classify them as repo-local or external."
    )
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--json", action="store_true", help="Emit the full report as JSON.")
    parser.add_argument("--max-samples", type=int, default=60, help="Maximum sample rows to display in human output.")
    args = parser.parse_args()

    report = audit_json_absolute_paths(Path(args.project_root), max_samples=max(0, int(args.max_samples)))
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    else:
        _print_human(report, max_samples=max(0, int(args.max_samples)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
