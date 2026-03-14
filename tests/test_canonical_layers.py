from __future__ import annotations

import json
from pathlib import Path

from src.canonical_layers import (
    sync_promoted_artifact_metadata,
    write_experiment_phase_index,
    write_phase3_active_baseline_state,
)


def test_sync_promoted_artifact_metadata_uses_external_execution_root(tmp_path: Path) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir(parents=True, exist_ok=True)

    external_root = tmp_path / "work"
    report_path = external_root / "reports" / "20260314-000000" / "production_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("{}", encoding="utf-8")

    result = sync_promoted_artifact_metadata(
        project_root,
        category="phase4_production",
        canonical_role="phase4_production_current",
        canonical_report_path=str(report_path),
        legacy_payload_root=str(report_path.parent),
        payload_summary={"manifest_run_id": "20260314-000000"},
        source_lineage={"source_four_track_report": str(external_root / "track_report.json")},
        notes=["external execution root"],
    )

    assert result["metadata_path"] == external_root / "artifacts" / "promoted" / "phase4_production" / "current" / "metadata.json"
    assert not (project_root / "artifacts" / "promoted" / "CURRENT_POINTERS.json").exists()


def test_write_experiment_phase_index_uses_external_execution_root(tmp_path: Path) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir(parents=True, exist_ok=True)

    external_root = tmp_path / "work"
    report_path = external_root / "reports" / "20260314-000000" / "production_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("{}", encoding="utf-8")

    index_path = write_experiment_phase_index(
        project_root,
        phase="phase4",
        payload={
            "current_stage": "production",
            "production_report_path": str(report_path),
            "run_dir": str(report_path.parent),
        },
    )

    assert index_path == external_root / "experiments" / "phase4" / "CURRENT.json"
    assert not (project_root / "experiments" / "phase4" / "CURRENT.json").exists()


def test_write_phase3_active_baseline_state_uses_external_execution_root(tmp_path: Path) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir(parents=True, exist_ok=True)

    external_root = tmp_path / "work"
    baseline_report = external_root / "baseline_models" / "baseline_report.json"
    baseline_report.parent.mkdir(parents=True, exist_ok=True)
    baseline_report.write_text("{}", encoding="utf-8")

    payload = {
        "generated_at_utc": "2026-03-14T00:00:00+00:00",
        "manifest": {"run_id": "phase2_run"},
        "selected_models": [{"variant": "TCN-DeepSets-EntmaxHard"}],
        "source_baseline_report": str(baseline_report),
    }

    paths = write_phase3_active_baseline_state(project_root, payload=payload)

    assert paths["canonical_state_path"] == external_root / "runtime" / "state" / "phase3" / "baseline_report_active.json"
    assert paths["legacy_compatibility_path"] == external_root / "conf" / "exec" / "baseline_report_phase3_active.json"
    pointer_payload = json.loads(
        (external_root / "runtime" / "state" / "phase3" / "baseline_report_active.pointer.json").read_text(
            encoding="utf-8",
        ),
    )
    assert pointer_payload["source_lineage"]["source_baseline_report"] == "baseline_models/baseline_report.json"


def test_write_experiment_phase_index_normalizes_relocatable_checkout_paths(tmp_path: Path) -> None:
    project_root = tmp_path / "Quantitative-Trading"
    report_path = project_root / "runs" / "reports" / "20260314-000000" / "production_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("{}", encoding="utf-8")

    index_path = write_experiment_phase_index(
        project_root,
        phase="phase4",
        payload={
            "current_stage": "production",
            "production_report_path": "/workspace/Quantitative-Trading/runs/reports/20260314-000000/production_report.json",
            "run_dir": "/workspace/Quantitative-Trading/runs/reports/20260314-000000",
        },
    )

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    assert payload["production_report_path"] == "runs/reports/20260314-000000/production_report.json"
    assert payload["run_dir"] == "runs/reports/20260314-000000"


def test_write_phase3_active_baseline_state_normalizes_relocatable_checkout_paths(tmp_path: Path) -> None:
    project_root = tmp_path / "Quantitative-Trading"
    baseline_report = project_root / "baseline_models" / "baseline_report.json"
    checkpoint_path = project_root / "baseline_models" / "TCN_None_EntmaxOnly_SAC_base.pth"
    baseline_report.parent.mkdir(parents=True, exist_ok=True)
    baseline_report.write_text("{}", encoding="utf-8")
    checkpoint_path.write_text("ckpt", encoding="utf-8")

    payload = {
        "generated_at_utc": "2026-03-14T00:00:00+00:00",
        "manifest": {"run_id": "phase2_run"},
        "selected_models": [
            {
                "variant": "TCN-None-EntmaxOnly",
                "baseline_checkpoint_path": "/workspace/Quantitative-Trading/baseline_models/TCN_None_EntmaxOnly_SAC_base.pth",
            },
        ],
        "source_baseline_report": "/workspace/Quantitative-Trading/baseline_models/baseline_report.json",
    }

    paths = write_phase3_active_baseline_state(project_root, payload=payload)
    written_payload = json.loads(paths["canonical_state_path"].read_text(encoding="utf-8"))

    assert paths["canonical_state_path"] == project_root / "runtime" / "state" / "phase3" / "baseline_report_active.json"
    assert written_payload["source_baseline_report"] == "baseline_models/baseline_report.json"
    assert written_payload["selected_models"][0]["baseline_checkpoint_path"] == "baseline_models/TCN_None_EntmaxOnly_SAC_base.pth"
