from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _resolve_path(project_root: Path, raw_path: Any) -> Path | None:
    if raw_path is None:
        return None
    value = str(raw_path).strip()
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rel(project_root: Path, path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def _add_issue(
    issues: list[dict[str, str]],
    *,
    severity: str,
    code: str,
    message: str,
    reference: str | None = None,
) -> None:
    payload = {
        "severity": severity,
        "code": code,
        "message": message,
    }
    if reference:
        payload["reference"] = reference
    issues.append(payload)


def _verify_promoted_role(
    *,
    project_root: Path,
    by_role: dict[str, dict[str, Any]],
    role: str,
    issues: list[dict[str, str]],
) -> dict[str, Any] | None:
    entry = by_role.get(role)
    if entry is None:
        _add_issue(
            issues,
            severity="error",
            code="missing_role",
            reference=role,
            message="Role is missing from artifacts/promoted/CURRENT_PROMOTED.json.",
        )
        return None

    metadata_path = _resolve_path(project_root, entry.get("metadata_path"))
    pointer_path = _resolve_path(project_root, entry.get("pointer_manifest"))
    canonical_report_path = _resolve_path(project_root, entry.get("canonical_report_path"))

    for label, path in (
        ("metadata_path", metadata_path),
        ("pointer_manifest", pointer_path),
        ("canonical_report_path", canonical_report_path),
    ):
        if path is None or not path.exists():
            _add_issue(
                issues,
                severity="error",
                code="missing_path",
                reference=role,
                message=f"{label} does not exist.",
            )

    if metadata_path is None or pointer_path is None or canonical_report_path is None:
        return None
    if not metadata_path.exists() or not pointer_path.exists() or not canonical_report_path.exists():
        return None

    metadata = _load_json(metadata_path)
    pointer = _load_json(pointer_path)
    report_sha = _sha256_file(canonical_report_path)

    expected_sha_values = {
        "metadata": str(metadata.get("canonical_report_sha256", "")).strip(),
        "pointer": str(pointer.get("canonical_report_sha256", "")).strip(),
    }
    for source_name, expected_sha in expected_sha_values.items():
        if expected_sha and expected_sha != report_sha:
            _add_issue(
                issues,
                severity="error",
                code="sha_mismatch",
                reference=role,
                message=f"{source_name} canonical_report_sha256 does not match the actual report file.",
            )

    return {
        "role": role,
        "entry": entry,
        "metadata": metadata,
        "pointer": pointer,
        "metadata_path": metadata_path,
        "pointer_path": pointer_path,
        "canonical_report_path": canonical_report_path,
        "canonical_report_sha256": report_sha,
    }


def audit_phase4_promotion_chain(project_root: Path) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    promoted_index_path = project_root / "artifacts" / "promoted" / "CURRENT_PROMOTED.json"
    promoted_index = _load_json(promoted_index_path)
    entries = list(promoted_index.get("entries", []))
    by_role = {str(entry.get("canonical_role")): dict(entry) for entry in entries}

    phase3 = _verify_promoted_role(
        project_root=project_root,
        by_role=by_role,
        role="phase3_winners_current",
        issues=issues,
    )
    locked = _verify_promoted_role(
        project_root=project_root,
        by_role=by_role,
        role="phase4_locked_current",
        issues=issues,
    )
    paper = _verify_promoted_role(
        project_root=project_root,
        by_role=by_role,
        role="phase4_paper_current",
        issues=issues,
    )
    production = _verify_promoted_role(
        project_root=project_root,
        by_role=by_role,
        role="phase4_production_current",
        issues=issues,
    )

    summary: dict[str, Any] = {
        "promoted_index_path": str(promoted_index_path),
        "promoted_index_updated_at_utc": promoted_index.get("updated_at_utc"),
        "roles": {},
    }

    for item in (phase3, locked, paper, production):
        if item is None:
            continue
        summary["roles"][item["role"]] = {
            "report_path": _rel(project_root, item["canonical_report_path"]),
            "report_sha256": item["canonical_report_sha256"],
            "metadata_path": _rel(project_root, item["metadata_path"]),
            "pointer_path": _rel(project_root, item["pointer_path"]),
            "payload_summary": item["metadata"].get("payload_summary"),
        }

    phase3_report_path = phase3["canonical_report_path"] if phase3 else None
    locked_report_path = locked["canonical_report_path"] if locked else None
    paper_report_path = paper["canonical_report_path"] if paper else None
    production_report_path = production["canonical_report_path"] if production else None

    if locked is not None and phase3_report_path is not None:
        locked_lineage = dict(locked["metadata"].get("source_lineage", {}))
        source_best_models = _resolve_path(project_root, locked_lineage.get("source_best_models_report"))
        source_friction_report = _resolve_path(project_root, locked_lineage.get("source_friction_report"))
        final_lock_path = _resolve_path(project_root, locked_lineage.get("final_lock_path"))
        if source_best_models != phase3_report_path:
            _add_issue(
                issues,
                severity="error",
                code="lineage_mismatch",
                reference="phase4_locked_current",
                message="Locked metadata does not point back to the active Phase 3 promoted report.",
            )
        if source_friction_report is None or not source_friction_report.exists():
            _add_issue(
                issues,
                severity="error",
                code="missing_lineage_path",
                reference="phase4_locked_current",
                message="Locked metadata source_friction_report is missing.",
            )
        if final_lock_path is None or not final_lock_path.exists():
            _add_issue(
                issues,
                severity="error",
                code="missing_lineage_path",
                reference="phase4_locked_current",
                message="Locked metadata final_lock_path is missing.",
            )

    if paper is not None and locked_report_path is not None:
        paper_lineage = dict(paper["metadata"].get("source_lineage", {}))
        source_four_track = _resolve_path(project_root, paper_lineage.get("source_four_track_report"))
        source_friction = _resolve_path(project_root, paper_lineage.get("source_friction_report"))
        paper_track_report = _resolve_path(project_root, paper_lineage.get("paper_track_report"))
        if source_four_track != locked_report_path:
            _add_issue(
                issues,
                severity="error",
                code="lineage_mismatch",
                reference="phase4_paper_current",
                message="Paper metadata does not point back to the active locked four-track report.",
            )
        if source_friction is None or not source_friction.exists():
            _add_issue(
                issues,
                severity="error",
                code="missing_lineage_path",
                reference="phase4_paper_current",
                message="Paper metadata source_friction_report is missing.",
            )
        if paper_track_report is None or not paper_track_report.exists():
            _add_issue(
                issues,
                severity="error",
                code="missing_lineage_path",
                reference="phase4_paper_current",
                message="Paper metadata paper_track_report is missing.",
            )

    if production is not None and locked_report_path is not None:
        production_lineage = dict(production["metadata"].get("source_lineage", {}))
        source_four_track = _resolve_path(project_root, production_lineage.get("source_four_track_report"))
        source_lean_ledger = _resolve_path(project_root, production_lineage.get("source_lean_ledger"))
        if source_four_track != locked_report_path:
            _add_issue(
                issues,
                severity="error",
                code="lineage_mismatch",
                reference="phase4_production_current",
                message="Production metadata does not point back to the active locked four-track report.",
            )
        if source_lean_ledger is None or not source_lean_ledger.exists():
            _add_issue(
                issues,
                severity="error",
                code="missing_lineage_path",
                reference="phase4_production_current",
                message="Production metadata source_lean_ledger is missing.",
            )

    if locked_report_path is not None and locked_report_path.exists():
        locked_report = _load_json(locked_report_path)
        best_track = dict(locked_report.get("best_track", {}))
        tracking_error_pct = best_track.get("tracking_error_pct")
        if isinstance(tracking_error_pct, (int, float)) and float(tracking_error_pct) > 10.0:
            _add_issue(
                issues,
                severity="warning",
                code="tracking_error_warning",
                reference=_rel(project_root, locked_report_path),
                message=(
                    "Locked winner tracking_error_pct exceeds the documented warning threshold: "
                    f"{float(tracking_error_pct):.6f}%."
                ),
            )
        source_lean_ledger = _resolve_path(project_root, locked_report.get("source_lean_ledger"))
        if source_lean_ledger is not None and source_lean_ledger.is_absolute():
            _add_issue(
                issues,
                severity="warning",
                code="absolute_path_contract",
                reference=_rel(project_root, locked_report_path),
                message="Locked report stores absolute source_lean_ledger path, which weakens bundle portability.",
            )

        summary["locked_report_observations"] = {
            "best_track": best_track,
            "winner_reason": locked_report.get("winner_reason"),
        }

    if production_report_path is not None and production_report_path.exists():
        production_report = _load_json(production_report_path)
        summary_metrics = dict(production_report.get("summary_metrics", {}))
        benchmark_source = production_report.get("benchmark_source")
        source_four_track = _resolve_path(project_root, production_report.get("source_four_track_report"))
        source_lean_ledger = _resolve_path(project_root, production_report.get("source_lean_ledger"))

        if source_four_track != locked_report_path:
            _add_issue(
                issues,
                severity="error",
                code="report_lineage_mismatch",
                reference=_rel(project_root, production_report_path),
                message="Production report source_four_track_report does not match the active locked report.",
            )
        if source_lean_ledger is None or not source_lean_ledger.exists():
            _add_issue(
                issues,
                severity="error",
                code="missing_lineage_path",
                reference=_rel(project_root, production_report_path),
                message="Production report source_lean_ledger is missing.",
            )
        for label, path in (
            ("source_four_track_report", source_four_track),
            ("source_lean_ledger", source_lean_ledger),
        ):
            if path is not None and path.is_absolute():
                _add_issue(
                    issues,
                    severity="warning",
                    code="absolute_path_contract",
                    reference=_rel(project_root, production_report_path),
                    message=f"Production report stores absolute {label}, which weakens bundle portability.",
                )

        total_return = summary_metrics.get("total_return")
        benchmark_total_return = summary_metrics.get("benchmark_total_return")
        excess_return = summary_metrics.get("excess_return")
        if isinstance(benchmark_source, str) and "strategy" in benchmark_source.lower():
            _add_issue(
                issues,
                severity="warning",
                code="benchmark_contract_suspicious",
                reference=_rel(project_root, production_report_path),
                message=f"benchmark_source is {benchmark_source!r}, which looks like a strategy mirror instead of an external benchmark.",
            )
        if (
            isinstance(total_return, (int, float))
            and isinstance(benchmark_total_return, (int, float))
            and isinstance(excess_return, (int, float))
            and abs(float(total_return) - float(benchmark_total_return)) < 1e-12
            and abs(float(excess_return)) < 1e-12
        ):
            _add_issue(
                issues,
                severity="warning",
                code="benchmark_return_equals_strategy",
                reference=_rel(project_root, production_report_path),
                message="benchmark_total_return equals total_return and excess_return is zero; verify benchmark plumbing.",
            )

        summary["production_report_observations"] = {
            "benchmark_source": benchmark_source,
            "summary_metrics": summary_metrics,
            "source_lean_execution_mode": production_report.get("source_lean_execution_mode"),
        }

    if paper_report_path is not None and paper_report_path.exists():
        paper_report = _load_json(paper_report_path)
        summary["paper_report_observations"] = {
            "source_four_track_report": paper_report.get("source_four_track_report"),
            "source_friction_report": paper_report.get("source_friction_report"),
            "selected_profile": paper_report.get("selected_profile"),
        }

    error_count = sum(1 for item in issues if item["severity"] == "error")
    warning_count = sum(1 for item in issues if item["severity"] == "warning")
    return {
        "project_root": str(project_root),
        "status": "ok" if error_count == 0 else "error",
        "error_count": error_count,
        "warning_count": warning_count,
        "issues": issues,
        "summary": summary,
    }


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
    roles = dict(summary.get("roles", {}))
    for role, payload in roles.items():
        print(
            f"\n{role}",
            flush=True,
        )
        print(f"  report_path={payload.get('report_path')}", flush=True)
        print(f"  metadata_path={payload.get('metadata_path')}", flush=True)
        print(f"  pointer_path={payload.get('pointer_path')}", flush=True)
        print(f"  report_sha256={payload.get('report_sha256')}", flush=True)
    if report["issues"]:
        print("\nissues", flush=True)
    for item in report["issues"]:
        reference = item.get("reference")
        prefix = f"[{item['severity']}] {item['code']}"
        if reference:
            prefix += f" ({reference})"
        print(f"  {prefix}: {item['message']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the active Phase 4 promoted artifact chain.")
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--json", action="store_true", help="Emit the full report as JSON.")
    parser.add_argument(
        "--fail-on-errors",
        action="store_true",
        help="Exit non-zero when contract errors are detected.",
    )
    args = parser.parse_args()

    report = audit_phase4_promotion_chain(Path(args.project_root))
    if args.json:
        print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    else:
        _print_human_report(report)

    if args.fail_on_errors and int(report["error_count"]) > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
