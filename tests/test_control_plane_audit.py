from __future__ import annotations

import json
from pathlib import Path

from src.canonical_layers import (
    sync_promoted_artifact_metadata,
    write_experiment_phase_index,
    write_phase3_active_baseline_state,
)
from src.runtime.control_plane_audit import audit_control_plane


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_runs_retention_policy(
    project_root: Path,
    *,
    lineage_paths: list[str],
    asset_paths: list[str],
) -> None:
    lines = [
        "# Runs Retention Policy",
        "",
        RETENTION_LINEAGE_LABEL,
        "",
    ]
    lines.extend(f"- {path}" for path in lineage_paths)
    lines.extend(
        [
            "",
            RETENTION_ASSET_LABEL,
            "",
        ],
    )
    lines.extend(f"- {path}" for path in asset_paths)
    lines.append("")
    _write_text(project_root / "RUNS_RETENTION_POLICY.md", "\n".join(lines))


RETENTION_LINEAGE_LABEL = "Current lineage bundles that are explicitly protected:"
RETENTION_ASSET_LABEL = "Current Phase 3 to Phase 4 promotion assets that must also be preserved:"


def _build_control_plane_fixture(tmp_path: Path) -> Path:
    project_root = tmp_path / "repo"
    project_root.mkdir(parents=True, exist_ok=True)

    matrix_report = project_root / "runs" / "matrix" / "20260305-084346" / "matrix_report.json"
    _write_json(matrix_report, {"matrix": "ok"})

    archive_auto_iteration_report = (
        project_root
        / "archive"
        / "legacy_runs"
        / "runs"
        / "auto_iteration"
        / "20260308-120421"
        / "auto_iteration_report.json"
    )
    _write_json(archive_auto_iteration_report, {"auto_iteration": "archived"})

    final_optuna_report = (
        project_root / "runs" / "final_optuna" / "20260311-040209" / "final_optuna_report.json"
    )
    _write_json(
        final_optuna_report,
        {
            "source_auto_iteration_report": "runs/auto_iteration/20260308-120421/auto_iteration_report.json",
            "trial_registry_path": "runs/final_optuna/20260311-040209/trial_registry.json",
        },
    )
    _write_json(
        final_optuna_report.parent / "trial_registry.json",
        {"trials": []},
    )
    _write_text(
        final_optuna_report.parent / "finalists" / "candidate_a" / "checkpoint.pt",
        "weights",
    )

    baseline_report = project_root / "baseline_models" / "baseline_report.json"
    _write_json(
        baseline_report,
        {
            "manifest": {"run_id": "20260305-115302"},
            "source_matrix_report": "runs/matrix/20260305-084346/matrix_report.json",
            "selected_models": [
                {
                    "baseline_checkpoint_path": "baseline_models/Model_A_base.pth",
                },
            ],
        },
    )
    _write_text(project_root / "baseline_models" / "Model_A_base.pth", "baseline")

    best_models_report = project_root / "best_models" / "best_models_report.json"
    _write_json(
        best_models_report,
        {
            "manifest": {"run_id": "20260311-040209"},
            "source_final_optuna_report": "runs/final_optuna/20260311-040209/final_optuna_report.json",
            "trial_registry_path": "runs/final_optuna/20260311-040209/trial_registry.json",
            "selected_models": [
                {
                    "finalist_id": "candidate_a",
                    "best_model_path": "best_models/Model_A_final.pth",
                    "source_checkpoint_path": "runs/final_optuna/20260311-040209/finalists/candidate_a/checkpoint.pt",
                },
            ],
        },
    )
    _write_text(project_root / "best_models" / "Model_A_final.pth", "winner")
    _write_json(project_root / "best_models" / "phase3_2_deploy_window.json", {"window": "deploy"})

    friction_report = (
        project_root
        / "runs"
        / "friction_calibration"
        / "20260312-021636"
        / "friction_report.json"
    )
    _write_json(friction_report, {"friction": "ok"})

    locked_report = project_root / "runs" / "reports" / "20260312-025222" / "track_report.json"
    _write_json(locked_report, {"best_track": {"track_id": "track_01"}})
    _write_json(locked_report.parent / "FINAL_LOCK.json", {"status": "locked"})

    production_report = (
        project_root / "runs" / "reports" / "20260312-033116" / "production_report.json"
    )
    _write_json(production_report, {"production": "ok"})

    paper_report = (
        project_root
        / "runs"
        / "paper_trading"
        / "20260312-182330"
        / "phase_b_paper_trading_report.json"
    )
    _write_json(paper_report, {"paper": "ok"})
    _write_json(paper_report.parent / "paper_track" / "track_report.json", {"track": "ok"})

    sync_promoted_artifact_metadata(
        project_root,
        category="phase2_baselines",
        canonical_role="phase2_baselines_current",
        canonical_report_path="baseline_models/baseline_report.json",
        legacy_payload_root="baseline_models",
        payload_summary={
            "manifest_run_id": "20260305-115302",
            "manifest_model_signature": "phase3_extract_baseline_models",
            "manifest_run_mode": "REAL",
            "selected_models_count": 1,
        },
        source_lineage={
            "source_matrix_report": "runs/matrix/20260305-084346/matrix_report.json",
            "phase3_active_state_path": "runtime/state/phase3/baseline_report_active.json",
        },
        notes=["phase2"],
    )
    sync_promoted_artifact_metadata(
        project_root,
        category="phase3_winners",
        canonical_role="phase3_winners_current",
        canonical_report_path="best_models/best_models_report.json",
        legacy_payload_root="best_models",
        payload_summary={
            "manifest_run_id": "20260311-040209",
            "manifest_model_signature": "phase3_final_optuna_tuning",
            "manifest_run_mode": "REAL",
            "selected_models_count": 1,
        },
        source_lineage={
            "source_final_optuna_report": "runs/final_optuna/20260311-040209/final_optuna_report.json",
            "trial_registry_path": "runs/final_optuna/20260311-040209/trial_registry.json",
        },
        notes=["phase3"],
    )
    sync_promoted_artifact_metadata(
        project_root,
        category="phase4_locked",
        canonical_role="phase4_locked_current",
        canonical_report_path="runs/reports/20260312-025222/track_report.json",
        legacy_payload_root="runs/reports/20260312-025222",
        payload_summary={
            "manifest_run_id": "20260312-025222",
            "manifest_model_signature": "phase4_four_track_lean_final_real",
            "manifest_run_mode": "REAL",
        },
        source_lineage={
            "source_best_models_report": "best_models/best_models_report.json",
            "source_friction_report": "runs/friction_calibration/20260312-021636/friction_report.json",
            "final_lock_path": "runs/reports/20260312-025222/FINAL_LOCK.json",
        },
        notes=["phase4 locked"],
    )
    sync_promoted_artifact_metadata(
        project_root,
        category="phase4_paper",
        canonical_role="phase4_paper_current",
        canonical_report_path="runs/paper_trading/20260312-182330/phase_b_paper_trading_report.json",
        legacy_payload_root="runs/paper_trading/20260312-182330",
        payload_summary={
            "manifest_run_id": "20260312-182330",
            "manifest_model_signature": "phase4_phase_b_paper_trading",
            "manifest_run_mode": "REAL",
        },
        source_lineage={
            "source_four_track_report": "runs/reports/20260312-025222/track_report.json",
            "source_friction_report": "runs/friction_calibration/20260312-021636/friction_report.json",
            "paper_track_report": "runs/paper_trading/20260312-182330/paper_track/track_report.json",
        },
        notes=["phase4 paper"],
    )
    sync_promoted_artifact_metadata(
        project_root,
        category="phase4_production",
        canonical_role="phase4_production_current",
        canonical_report_path="runs/reports/20260312-033116/production_report.json",
        legacy_payload_root="runs/reports/20260312-033116",
        payload_summary={
            "manifest_run_id": "20260312-033116",
            "manifest_model_signature": "phase4_production_report_real",
            "manifest_run_mode": "REAL",
        },
        source_lineage={
            "source_four_track_report": "runs/reports/20260312-025222/track_report.json",
            "source_lean_ledger": "runs/reports/20260312-025222/track_01/ledger/lean_ledger.parquet",
        },
        notes=["phase4 production"],
    )

    write_phase3_active_baseline_state(
        project_root,
        payload={
            "generated_at_utc": "2026-03-14T00:00:00+00:00",
            "manifest": {
                "run_id": "20260305-115302",
                "model_signature": "phase3_extract_baseline_models",
            },
            "source_baseline_report": "baseline_models/baseline_report.json",
            "selected_models": [
                {
                    "variant": "Model-A",
                    "baseline_checkpoint_path": "baseline_models/Model_A_base.pth",
                },
            ],
        },
    )

    write_experiment_phase_index(
        project_root,
        phase="phase2",
        payload={
            "current_stage": "baseline_promotion",
            "source_run_dir": "runs/matrix/20260305-084346",
            "promoted_report_path": "baseline_models/baseline_report.json",
            "active_runtime_state_path": "runtime/state/phase3/baseline_report_active.json",
        },
    )
    write_experiment_phase_index(
        project_root,
        phase="phase3",
        payload={
            "current_stage": "final_optuna_promotion",
            "final_optuna_report_path": "runs/final_optuna/20260311-040209/final_optuna_report.json",
            "best_models_report_path": "best_models/best_models_report.json",
            "best_models_dir": "best_models",
        },
    )
    write_experiment_phase_index(
        project_root,
        phase="phase4",
        payload={
            "current_stage": "production",
            "production_report_path": "runs/reports/20260312-033116/production_report.json",
            "run_dir": "runs/reports/20260312-033116",
            "source_four_track_report": "runs/reports/20260312-025222/track_report.json",
        },
    )

    _write_runs_retention_policy(
        project_root,
        lineage_paths=[
            "runs/matrix/20260305-084346",
            "runs/final_optuna/20260311-040209",
            "runs/friction_calibration/20260312-021636",
            "runs/reports/20260312-025222",
            "runs/reports/20260312-033116",
            "runs/paper_trading/20260312-182330",
            "archive/legacy_runs/runs/auto_iteration/20260308-120421",
        ],
        asset_paths=[
            "best_models/best_models_report.json",
            "best_models/phase3_2_deploy_window.json",
            "best_models/Model_A_final.pth",
            "runs/final_optuna/20260311-040209/finalists",
        ],
    )
    return project_root


def test_control_plane_audit_accepts_consistent_control_plane(tmp_path: Path) -> None:
    project_root = _build_control_plane_fixture(tmp_path)

    report = audit_control_plane(project_root)

    assert report["status"] == "ok"
    assert report["error_count"] == 0
    assert report["warning_count"] == 0
    assert report["summary"]["promoted"]["indexes"]["index_match"] is True
    assert report["summary"]["runtime_state"]["canonical_state_path"] == (
        "runtime/state/phase3/baseline_report_active.json"
    )
    assert report["summary"]["retention_policy"]["required_lineage_paths"] == [
        "archive/legacy_runs/runs/auto_iteration/20260308-120421",
        "runs/final_optuna/20260311-040209",
        "runs/friction_calibration/20260312-021636",
        "runs/matrix/20260305-084346",
        "runs/paper_trading/20260312-182330",
        "runs/reports/20260312-025222",
        "runs/reports/20260312-033116",
    ]


def test_control_plane_audit_flags_phase_pointer_drift(tmp_path: Path) -> None:
    project_root = _build_control_plane_fixture(tmp_path)
    phase3_current = project_root / "experiments" / "phase3" / "CURRENT.json"
    payload = json.loads(phase3_current.read_text(encoding="utf-8"))
    payload["best_models_report_path"] = "best_models/wrong_report.json"
    phase3_current.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")

    report = audit_control_plane(project_root)

    assert report["status"] == "error"
    assert report["error_count"] > 0
    assert {
        issue["code"]
        for issue in report["issues"]
    } >= {"experiment_pointer_mismatch"}


def test_control_plane_audit_flags_retention_policy_drift(tmp_path: Path) -> None:
    project_root = _build_control_plane_fixture(tmp_path)
    _write_runs_retention_policy(
        project_root,
        lineage_paths=[
            "runs/matrix/20260305-084346",
            "runs/final_optuna/20260311-040209",
            "runs/friction_calibration/20260312-021636",
            "runs/reports/20260312-025222",
            "runs/reports/20260312-033116",
            "archive/legacy_runs/runs/auto_iteration/20260308-120421",
        ],
        asset_paths=[
            "best_models/best_models_report.json",
            "best_models/phase3_2_deploy_window.json",
            "best_models/Model_A_final.pth",
            "runs/final_optuna/20260311-040209/finalists",
        ],
    )

    report = audit_control_plane(project_root)

    assert report["status"] == "error"
    assert report["error_count"] > 0
    assert any(
        issue["code"] == "retention_policy_missing_required_path"
        and "runs/paper_trading/20260312-182330" in issue["message"]
        for issue in report["issues"]
    )
