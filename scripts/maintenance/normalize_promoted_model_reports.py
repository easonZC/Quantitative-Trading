from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.artifact_sidecars import normalize_repo_payload_paths


REPORTS = (
    "baseline_models/baseline_report.json",
    "best_models/best_models_report.json",
)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def normalize_promoted_model_reports(project_root: Path) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for rel in REPORTS:
        path = project_root / rel
        if not path.exists():
            results.append({"path": rel, "exists": False, "rewritten": False})
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        normalized = normalize_repo_payload_paths(project_root, payload)
        rewritten = normalized != payload
        if rewritten:
            _write_json(path, normalized)
        results.append({"path": rel, "exists": True, "rewritten": rewritten})
    return {
        "reports": results,
        "rewritten_count": sum(1 for item in results if item.get("rewritten")),
    }


def _print_human(report: dict[str, Any]) -> None:
    for item in report["reports"]:
        print(
            f"{item['path']} exists={item['exists']} rewritten={item['rewritten']}",
            flush=True,
        )
    print(f"\nrewritten_count={report['rewritten_count']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Normalize promoted model report JSON payload paths to repo-relative form when possible."
    )
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--json", action="store_true", help="Emit report as JSON.")
    args = parser.parse_args()

    report = normalize_promoted_model_reports(Path(args.project_root))
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    else:
        _print_human(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
