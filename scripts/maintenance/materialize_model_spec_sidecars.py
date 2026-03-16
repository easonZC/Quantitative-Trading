from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.artifact_sidecars import materialize_promoted_model_spec_sidecars


def _print_human_report(report: dict[str, Any]) -> None:
    total_written = 0
    for section_name, payload in report.items():
        written = int(payload.get("written_count", 0))
        total_written += written
        print(
            f"{section_name} report={payload.get('report_path')} written={written}",
            flush=True,
        )
        for rel_path in list(payload.get("written_paths", [])):
            print(f"  {rel_path}", flush=True)
    print(f"\ntotal_written={total_written}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Materialize self-contained *.spec.json sidecars beside promoted baseline and best-model checkpoints."
    )
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument(
        "--kind",
        choices=("all", "baseline", "best"),
        default="all",
        help="Write sidecars for baseline_models, best_models, or both.",
    )
    parser.add_argument("--json", action="store_true", help="Emit the materialization summary as JSON.")
    args = parser.parse_args()

    report = materialize_promoted_model_spec_sidecars(
        Path(args.project_root),
        kind=args.kind,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    else:
        _print_human_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
