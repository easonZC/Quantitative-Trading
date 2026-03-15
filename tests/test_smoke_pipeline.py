from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _load_smoke_module():
    project_root = Path(__file__).resolve().parents[1]
    module_path = project_root / "scripts" / "pipeline" / "smoke_phase23_run.py"
    spec = importlib.util.spec_from_file_location("smoke_phase23_run", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def test_legacy_smoke_phase23_script_runs_canonical_phase2_validation(tmp_path, monkeypatch) -> None:
    smoke = _load_smoke_module()

    work_root = tmp_path / "work_root"
    single_trial_dir = work_root / "runs" / "phase2_single_trial_smoke"
    matrix_run_dir = work_root / "runs" / "phase2_matrix_smoke" / "20260314-000000"
    baseline_run_dir = tmp_path / "baseline_run"

    (single_trial_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (matrix_run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (baseline_run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    single_trial_checkpoint = single_trial_dir / "checkpoints" / "trial.pt"
    single_trial_checkpoint.write_text("ckpt", encoding="utf-8")
    matrix_checkpoint = matrix_run_dir / "checkpoints" / "trial.pt"
    matrix_checkpoint.write_text("ckpt", encoding="utf-8")
    (single_trial_dir / "timing.jsonl").write_text("{}", encoding="utf-8")
    (matrix_run_dir / "timing.jsonl").write_text("{}", encoding="utf-8")
    (baseline_run_dir / "timing.jsonl").write_text("{}", encoding="utf-8")
    (baseline_run_dir / "checkpoints" / "baseline.pt").write_text("ckpt", encoding="utf-8")

    manifest_payload = {
        "run_id": "20260314-000000",
        "seed": 20260314,
        "git_sha": "abc",
        "git_hash": "abc",
        "data_version": "tiny_synth_v1_smoke",
        "config_hash": "cfg",
        "model_signature": "matrix_3x3x2_sac",
        "fee_schedule_id": "smoke_fee_schedule",
        "run_mode": "SMOKE",
        "dry_run": True,
        "lookback": 8,
        "trading_days_per_year": 252,
        "start_date": "2024-01-02",
        "end_date": "2024-02-26",
    }
    best_overall = {
        "variant": "TCN-None-EntmaxHard",
        "seed": 20260314,
        "logit_scale": 5.0,
        "cash_scale": 1.0,
        "val_sharpe": 1.2,
        "total_return": 0.03,
        "metrics_by_fold": [
            {
                "fold_id": "fold_1",
                "val_sharpe": 1.2,
                "total_return": 0.03,
                "turnover": 0.1,
                "cash_ratio": 0.4,
                "avg_net_stock_exposure": 0.6,
                "avg_gross_stock_exposure": 0.6,
            },
        ],
        "metrics_agg": {
            "n_folds": 1,
            "val_sharpe_mean": 1.2,
            "total_return_mean": 0.03,
            "turnover_mean": 0.1,
            "cash_ratio_mean": 0.4,
            "avg_net_stock_exposure": 0.6,
            "avg_gross_stock_exposure": 0.6,
        },
        "checkpoint_path": str(matrix_checkpoint),
    }
    leaderboard_row = {
        **best_overall,
        "deploy_trained": True,
        "algo_key": "sac",
        "encoder_key": "tcn",
        "mixer_key": "none",
        "alignment_tier": "high",
        "impl_mode": "official-faithful",
        "impl_mode_version": "20260305_sb3_sac_v1",
        "alignment": {},
        "data_mode": "rollout_dataset",
        "eval_protocol_id": "v1",
        "git_sha": "abc",
        "config_hash": "cfg",
        "algo_semantics_id": "sac_sb3_v1",
        "val_score": 1.2,
    }
    report_payload = {
        "manifest": manifest_payload,
        "dry_run": True,
        "report_runtime": {
            "data_mode": "rollout_dataset",
            "eval_protocol_id": "v1",
            "seed": 20260314,
            "git_sha": "abc",
            "config_hash": "cfg",
        },
        "alignment_registry_path": "conf/model_alignment.yaml",
        "n_variants": 1,
        "n_trials": 1,
        "n_trials_total": 1,
        "n_trials_pilot": 0,
        "n_trials_matrix_stage": 1,
        "cv_folds_path": None,
        "validation_folds": [],
        "trial_grid": {"planned_trials": 1},
        "phase2_structure": {"mode": "full_grid", "reduction": None},
        "phase2_search_profile": {"name": "default"},
        "checkpoint_metric": "val_sharpe",
        "best_overall": best_overall,
        "leaderboard": [leaderboard_row],
    }
    baseline_report_payload = {
        key: value
        for key, value in report_payload.items()
        if key not in {"report_runtime", "alignment_registry_path"}
    }

    _write_json(matrix_run_dir / "run_manifest.json", manifest_payload)
    _write_json(matrix_run_dir / "matrix_report.json", report_payload)
    _write_json(baseline_run_dir / "run_manifest.json", manifest_payload)
    _write_json(baseline_run_dir / "matrix_report.json", baseline_report_payload)
    _write_json(
        work_root / "experiments" / "phase2" / "CURRENT.json",
        {
            "schema_version": 1,
            "phase": "phase2",
            "updated_at_utc": "2026-03-14T00:00:00+00:00",
            "current_stage": "matrix_screening",
            "matrix_run_dir": str(matrix_run_dir),
            "matrix_report_path": str(matrix_run_dir / "matrix_report.json"),
            "manifest_path": str(matrix_run_dir / "run_manifest.json"),
        },
    )
    _write_json(
        work_root / "experiments" / "phase2" / "runs" / "20260314-000000" / "metadata.json",
        {
            "schema_version": 1,
            "phase": "phase2",
            "run_id": "20260314-000000",
            "updated_at_utc": "2026-03-14T00:00:00+00:00",
            "workflow": "matrix_screening",
            "status": "completed",
            "run_dir": str(matrix_run_dir),
            "primary_report_path": str(matrix_run_dir / "matrix_report.json"),
            "manifest_path": str(matrix_run_dir / "run_manifest.json"),
        },
    )

    fake_artifacts = smoke.SmokeRunArtifacts(
        work_root=work_root,
        single_trial_dir=single_trial_dir,
        single_trial_checkpoint_path=single_trial_checkpoint,
        matrix_run_dir=matrix_run_dir,
        matrix_report_path=matrix_run_dir / "matrix_report.json",
        manifest_path=matrix_run_dir / "run_manifest.json",
        runtime_payload_path=work_root / "experiments" / "phase2" / "CURRENT.json",
        run_metadata_path=work_root / "experiments" / "phase2" / "runs" / "20260314-000000" / "metadata.json",
        checkpoint_paths=(matrix_checkpoint,),
    )

    monkeypatch.setattr(smoke, "_execute_phase2_matrix_smoke_run", lambda work_root: fake_artifacts)
    monkeypatch.setattr(
        smoke,
        "_run_retention_audit_script",
        lambda work_root: {
            "total_runs": 2,
            "by_category": {"baseline": 1, "archive": 0, "disposable": 1},
            "records": [
                {
                    "run_path": "runs/phase2_matrix_smoke/20260314-000000",
                    "category": "baseline",
                    "reason_flags": ["name_token:smoke", "has_report", "has_manifest", "has_checkpoint"],
                    "referenced_by": ["experiments/phase2/CURRENT.json"],
                },
                {
                    "run_path": "runs/phase2_single_trial_smoke",
                    "category": "disposable",
                    "reason_flags": ["name_token:smoke", "has_checkpoint"],
                    "referenced_by": [],
                },
            ],
        },
    )

    result = smoke.run_phase2_matrix_smoke_validation(
        work_root=work_root,
        baseline_run_dir=baseline_run_dir,
    )

    assert result["status"] == "ok"
    assert result["canonical_flow_name"] == "phase2_matrix_smoke_validation"
    assert result["legacy_entrypoint_name"] == "run_smoke_phase23"
    assert result["artifact_check"]["artifact_layout_unchanged"] is True
    assert result["retention_check"]["matrix_run_category"] == "baseline"
    assert result["baseline_check"]["artifact_structure_match"] is True


def test_run_smoke_phase23_wrapper_delegates_to_canonical(monkeypatch) -> None:
    smoke = _load_smoke_module()
    captured: dict[str, object] = {}

    def _fake_canonical(*, work_root: Path, baseline_run_dir: Path | None = None) -> dict[str, str]:
        captured["work_root"] = work_root
        captured["baseline_run_dir"] = baseline_run_dir
        return {"status": "delegated"}

    monkeypatch.setattr(smoke, "run_phase2_matrix_smoke_validation", _fake_canonical)

    result = smoke.run_smoke_phase23(
        work_root=Path("/tmp/smoke-work"),
        baseline_run_dir=Path("/tmp/baseline-run"),
    )

    assert captured == {
        "work_root": Path("/tmp/smoke-work"),
        "baseline_run_dir": Path("/tmp/baseline-run"),
    }
    assert result == {"status": "delegated"}
