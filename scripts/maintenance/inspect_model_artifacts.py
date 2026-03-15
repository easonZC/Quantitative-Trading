from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime.model_artifact_index import build_model_artifact_index


def _iter_sections(index: dict[str, Any], kind: str) -> list[tuple[str, dict[str, Any]]]:
    if kind == "baseline":
        return [("baseline_models", dict(index.get("baseline_models", {})))]
    if kind == "best":
        return [("best_models", dict(index.get("best_models", {})))]
    return [
        ("baseline_models", dict(index.get("baseline_models", {}))),
        ("best_models", dict(index.get("best_models", {}))),
    ]


def _matches_artifact_name(item: dict[str, Any], artifact_name: str | None) -> bool:
    if not artifact_name:
        return True
    return Path(str(item.get("artifact_path", ""))).name == artifact_name


def _print_human_report(index: dict[str, Any], *, kind: str, artifact_name: str | None) -> None:
    for section_name, payload in _iter_sections(index, kind):
        all_items = list(payload.get("selected_models", []))
        items = [item for item in all_items if _matches_artifact_name(item, artifact_name)]
        print(
            f"{section_name} "
            f"report={payload.get('report_path')} "
            f"selected={len(items)}/{len(all_items)} "
            f"detail={payload.get('architecture_source_type')}",
            flush=True,
        )
        for item in items:
            print(f"  {item.get('artifact_path')}", flush=True)
            print(
                "    "
                f"variant={item.get('variant')} "
                f"algorithm={item.get('algorithm')} "
                f"encoder={item.get('encoder')} "
                f"mixer={item.get('mixer')} "
                f"mapping={item.get('mapping')}",
                flush=True,
            )
            scales = (
                f"logit_scale={item.get('logit_scale')} "
                f"cash_scale={item.get('cash_scale')}"
            )
            extras = []
            if item.get("lookback") is not None:
                extras.append(f"lookback={item.get('lookback')}")
            if item.get("topk") is not None:
                extras.append(f"topk={item.get('topk')}")
            if item.get("trial_id") is not None:
                extras.append(f"trial_id={item.get('trial_id')}")
            if item.get("seed") is not None:
                extras.append(f"seed={item.get('seed')}")
            line = "    " + scales
            if extras:
                line += " " + " ".join(extras)
            print(line, flush=True)
            if item.get("spec_sidecar_path"):
                print(
                    "    "
                    f"spec_sidecar={item.get('spec_sidecar_path')} "
                    f"exists={item.get('spec_sidecar_exists')}",
                    flush=True,
                )
            print(f"    source_checkpoint={item.get('source_checkpoint_path')}", flush=True)
            detail_paths = dict(item.get("detail_paths", {}))
            for label in (
                "trial_spec_path",
                "trial_summary_path",
                "trial_state_path",
                "source_matrix_report_path",
                "source_run_manifest_path",
                "current_matrix_train_config_path",
                "current_matrix_model_config_path",
            ):
                detail = detail_paths.get(label)
                if not isinstance(detail, dict):
                    continue
                print(
                    "    "
                    f"{label}={detail.get('path')} exists={detail.get('exists')}",
                    flush=True,
                )
        print("", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect promoted baseline/best-model artifacts and report where their architecture detail lives."
    )
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument(
        "--kind",
        choices=("all", "baseline", "best"),
        default="all",
        help="Limit the report to baseline models, best models, or both.",
    )
    parser.add_argument(
        "--artifact-name",
        help="Optional basename filter, for example PatchTST_Attn_EntmaxHard_sac_final.pth.",
    )
    parser.add_argument("--json", action="store_true", help="Emit the full index as JSON.")
    args = parser.parse_args()

    index = build_model_artifact_index(Path(args.project_root))
    if args.json:
        if args.kind != "all" or args.artifact_name:
            filtered: dict[str, Any] = {}
            for section_name, payload in _iter_sections(index, args.kind):
                items = [
                    item
                    for item in list(payload.get("selected_models", []))
                    if _matches_artifact_name(item, args.artifact_name)
                ]
                cloned = dict(payload)
                cloned["selected_models"] = items
                cloned["selected_count_filtered"] = len(items)
                filtered[section_name] = cloned
            print(json.dumps(filtered, ensure_ascii=True, indent=2), flush=True)
        else:
            print(json.dumps(index, ensure_ascii=True, indent=2), flush=True)
        return 0

    _print_human_report(index, kind=args.kind, artifact_name=args.artifact_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
