from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.canonical_layers import (
    sync_promoted_artifact_metadata,
    write_experiment_phase_index,
    write_phase3_active_baseline_state,
)
from src.pipeline.phase3.active_state_payloads import _build_phase3_active_baseline_payload


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def _latest_file(project_root: Path, pattern: str) -> Path:
    candidates = sorted(project_root.glob(pattern))
    if not candidates:
        raise FileNotFoundError(f"No files matched: {pattern}")
    return candidates[-1]


def _refresh_phase2(project_root: Path) -> dict[str, str]:
    baseline_report_path = project_root / "baseline_models" / "baseline_report.json"
    report = _load_json(baseline_report_path)
    active_payload = _build_phase3_active_baseline_payload(
        baseline_report=report,
        source_baseline_report=baseline_report_path,
    )
    active_state_paths = write_phase3_active_baseline_state(
        project_root,
        payload=active_payload,
        compatibility_legacy_copy=True,
    )
    sync_promoted_artifact_metadata(
        project_root,
        category="phase2_baselines",
        canonical_role="phase2_baselines_current",
        canonical_report_path=str(baseline_report_path),
        legacy_payload_root=str(baseline_report_path.parent),
        payload_summary={
            "generated_at_utc": report.get("generated_at_utc"),
            "manifest_run_id": dict(report.get("manifest", {})).get("run_id"),
            "manifest_model_signature": dict(report.get("manifest", {})).get("model_signature"),
            "manifest_run_mode": dict(report.get("manifest", {})).get("run_mode"),
            "selected_models_count": len(report.get("selected_models", []) or []),
        },
        source_lineage={
            "source_matrix_report": report.get("source_matrix_report"),
            "phase3_active_state_path": str(active_state_paths["canonical_state_path"]),
        },
        notes=[
            "Canonical metadata now lives under artifacts/promoted/phase2_baselines/current/.",
            "Payload checkpoints remain under baseline_models/ for compatibility.",
        ],
    )
    source_matrix_report = Path(str(report.get("source_matrix_report", baseline_report_path)))
    write_experiment_phase_index(
        project_root,
        phase="phase2",
        payload={
            "current_stage": "baseline_promotion",
            "source_run_dir": str(source_matrix_report.parent),
            "promoted_report_path": str(baseline_report_path),
            "active_runtime_state_path": str(active_state_paths["canonical_state_path"]),
        },
    )
    return {
        "baseline_report_path": str(baseline_report_path),
        "active_runtime_state_path": str(active_state_paths["canonical_state_path"]),
    }


def _refresh_phase3(project_root: Path) -> dict[str, str]:
    best_models_report_path = project_root / "best_models" / "best_models_report.json"
    report = _load_json(best_models_report_path)
    sync_promoted_artifact_metadata(
        project_root,
        category="phase3_winners",
        canonical_role="phase3_winners_current",
        canonical_report_path=str(best_models_report_path),
        legacy_payload_root=str(best_models_report_path.parent),
        payload_summary={
            "generated_at_utc": report.get("generated_at_utc"),
            "manifest_run_id": dict(report.get("manifest", {})).get("run_id"),
            "manifest_model_signature": dict(report.get("manifest", {})).get("model_signature"),
            "manifest_run_mode": dict(report.get("manifest", {})).get("run_mode"),
            "selected_models_count": len(report.get("selected_models", []) or []),
        },
        source_lineage={
            "source_final_optuna_report": report.get("source_final_optuna_report"),
            "trial_registry_path": report.get("trial_registry_path"),
        },
        notes=[
            "Canonical metadata now lives under artifacts/promoted/phase3_winners/current/.",
            "Promoted checkpoints remain under best_models/ for compatibility.",
        ],
    )
    write_experiment_phase_index(
        project_root,
        phase="phase3",
        payload={
            "current_stage": "final_optuna_promotion",
            "final_optuna_report_path": str(report.get("source_final_optuna_report", "")),
            "best_models_report_path": str(best_models_report_path),
            "best_models_dir": str(best_models_report_path.parent),
        },
    )
    return {
        "best_models_report_path": str(best_models_report_path),
    }


def _refresh_phase4_locked(project_root: Path) -> dict[str, str]:
    report_path = _latest_file(project_root, "runs/reports/*/track_report.json")
    report = _load_json(report_path)
    final_lock_path = report_path.parent / "FINAL_LOCK.json"
    sync_promoted_artifact_metadata(
        project_root,
        category="phase4_locked",
        canonical_role="phase4_locked_current",
        canonical_report_path=str(report_path),
        legacy_payload_root=str(report_path.parent),
        payload_summary={
            "manifest_run_id": dict(report.get("manifest", {})).get("run_id"),
            "manifest_model_signature": dict(report.get("manifest", {})).get("model_signature"),
            "manifest_run_mode": dict(report.get("manifest", {})).get("run_mode", report.get("run_mode")),
            "model_ids_count": len(report.get("model_ids", []) or []),
            "best_track_id": dict(report.get("best_track", {})).get("track_id"),
            "best_model_id": dict(report.get("best_track", {})).get("model_id"),
        },
        source_lineage={
            "source_best_models_report": report.get("source_best_models_report"),
            "source_friction_report": report.get("source_friction_report"),
            "final_lock_path": str(final_lock_path),
        },
        notes=[
            "Canonical metadata now lives under artifacts/promoted/phase4_locked/current/.",
            "The locked report bundle remains under runs/reports/ for compatibility.",
        ],
        extra_metadata={
            "canonical_lock_path": str(final_lock_path),
        },
    )
    return {
        "track_report_path": str(report_path),
        "final_lock_path": str(final_lock_path),
    }


def _refresh_phase4_paper(project_root: Path) -> dict[str, str]:
    report_path = _latest_file(project_root, "runs/paper_trading/*/phase_b_paper_trading_report.json")
    report = _load_json(report_path)
    sync_promoted_artifact_metadata(
        project_root,
        category="phase4_paper",
        canonical_role="phase4_paper_current",
        canonical_report_path=str(report_path),
        legacy_payload_root=str(report_path.parent),
        payload_summary={
            "manifest_run_id": dict(report.get("manifest", {})).get("run_id"),
            "manifest_model_signature": dict(report.get("manifest", {})).get("model_signature"),
            "manifest_run_mode": dict(report.get("manifest", {})).get("run_mode"),
            "selected_track_id": dict(report.get("selected_profile", {})).get("track_id"),
            "selected_model_id": dict(report.get("selected_profile", {})).get("model_id"),
        },
        source_lineage={
            "source_four_track_report": report.get("source_four_track_report"),
            "source_friction_report": report.get("source_friction_report"),
            "paper_track_report": report.get("track_report_path"),
        },
        notes=[
            "Canonical metadata now lives under artifacts/promoted/phase4_paper/current/.",
            "The paper bundle remains under runs/paper_trading/ for compatibility.",
        ],
    )
    return {
        "paper_report_path": str(report_path),
    }


def _refresh_phase4_production(project_root: Path) -> dict[str, str]:
    report_path = _latest_file(project_root, "runs/reports/*/production_report.json")
    report = _load_json(report_path)
    sync_promoted_artifact_metadata(
        project_root,
        category="phase4_production",
        canonical_role="phase4_production_current",
        canonical_report_path=str(report_path),
        legacy_payload_root=str(report_path.parent),
        payload_summary={
            "manifest_run_id": dict(report.get("manifest", {})).get("run_id"),
            "manifest_model_signature": dict(report.get("manifest", {})).get("model_signature"),
            "manifest_run_mode": dict(report.get("manifest", {})).get("run_mode", report.get("run_mode")),
        },
        source_lineage={
            "source_four_track_report": report.get("source_four_track_report"),
            "source_lean_ledger": report.get("source_lean_ledger"),
        },
        notes=[
            "Canonical metadata now lives under artifacts/promoted/phase4_production/current/.",
            "The production report bundle remains under runs/reports/ for compatibility.",
        ],
    )
    write_experiment_phase_index(
        project_root,
        phase="phase4",
        payload={
            "current_stage": "production",
            "production_report_path": str(report_path),
            "run_dir": str(report_path.parent),
            "source_four_track_report": str(report.get("source_four_track_report", "")),
        },
    )
    return {
        "production_report_path": str(report_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh repo-tracked canonical live state from current payload roots.")
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--json", action="store_true", help="Emit a machine-readable summary.")
    args = parser.parse_args()

    project_root = Path(args.project_root)
    summary = {
        "phase2": _refresh_phase2(project_root),
        "phase3": _refresh_phase3(project_root),
        "phase4_locked": _refresh_phase4_locked(project_root),
        "phase4_paper": _refresh_phase4_paper(project_root),
        "phase4_production": _refresh_phase4_production(project_root),
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)
    else:
        for section, payload in summary.items():
            print(f"{section}: {json.dumps(payload, ensure_ascii=True)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
