from __future__ import annotations

import json
from pathlib import Path

from src.runtime.model_artifact_index import build_model_artifact_index


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_build_model_artifact_index_resolves_best_model_trial_specs(tmp_path: Path) -> None:
    project_root = tmp_path / "Quantitative-Trading"
    _write_json(
        project_root / "artifacts" / "promoted" / "phase3_winners" / "current" / "pointer_manifest.json",
        {"canonical_report_path": "best_models/best_models_report.json"},
    )
    _write_json(
        project_root / "best_models" / "best_models_report.json",
        {
            "source_final_optuna_report": "runs/final_optuna/20260311-040209/final_optuna_report.json",
            "trial_registry_path": "runs/final_optuna/20260311-040209/trial_registry.json",
            "selected_models": [
                {
                    "best_model_path": "best_models/Model_A_final.pth",
                    "variant": "PatchTST-Attn-EntmaxHard",
                    "encoder": "PatchTST",
                    "mixer": "Attn",
                    "mapping": "EntmaxHard",
                    "algorithm": "diffusion_ql",
                    "lookback": 12,
                    "topk": 15,
                    "logit_scale": 2.0,
                    "cash_scale": 1.0,
                    "seed": 20270437,
                    "trial_id": 1,
                    "rl_overrides": {"learning_rate": 0.001},
                    "source_checkpoint_path": (
                        "/workspace/Quantitative-Trading/runs/final_optuna/20260311-040209/"
                        "finalists/f_a/trials/trial_001/best_trial_deploy/checkpoints/model.pt"
                    ),
                },
            ],
        },
    )
    _write_text(project_root / "best_models" / "Model_A_final.pth", "winner")
    _write_json(project_root / "runs" / "final_optuna" / "20260311-040209" / "final_optuna_report.json", {"ok": True})
    _write_json(project_root / "runs" / "final_optuna" / "20260311-040209" / "trial_registry.json", {"trials": []})
    _write_text(
        project_root
        / "runs"
        / "final_optuna"
        / "20260311-040209"
        / "finalists"
        / "f_a"
        / "trials"
        / "trial_001"
        / "best_trial_deploy"
        / "checkpoints"
        / "model.pt",
        "checkpoint",
    )
    _write_json(
        project_root
        / "runs"
        / "final_optuna"
        / "20260311-040209"
        / "finalists"
        / "f_a"
        / "trials"
        / "trial_001"
        / "trial_spec.json",
        {"temporal": {"d_model": 128}},
    )
    _write_json(
        project_root
        / "runs"
        / "final_optuna"
        / "20260311-040209"
        / "finalists"
        / "f_a"
        / "trials"
        / "trial_001"
        / "trial_summary.json",
        {"summary": True},
    )
    _write_json(
        project_root
        / "runs"
        / "final_optuna"
        / "20260311-040209"
        / "finalists"
        / "f_a"
        / "trials"
        / "trial_001"
        / "trial_state.json",
        {"state": True},
    )

    index = build_model_artifact_index(project_root)

    selected = index["best_models"]["selected_models"]
    assert len(selected) == 1
    item = selected[0]
    assert item["artifact_path"] == "best_models/Model_A_final.pth"
    assert item["source_checkpoint_path"] == (
        "runs/final_optuna/20260311-040209/finalists/f_a/trials/trial_001/best_trial_deploy/checkpoints/model.pt"
    )
    assert item["architecture_source_type"] == "per_trial_spec"
    assert item["detail_paths"]["trial_spec_path"]["path"] == (
        "runs/final_optuna/20260311-040209/finalists/f_a/trials/trial_001/trial_spec.json"
    )
    assert item["detail_paths"]["trial_spec_path"]["exists"] is True


def test_build_model_artifact_index_reports_baseline_detail_sources(tmp_path: Path) -> None:
    project_root = tmp_path / "Quantitative-Trading"
    _write_json(
        project_root / "artifacts" / "promoted" / "phase2_baselines" / "current" / "pointer_manifest.json",
        {"canonical_report_path": "baseline_models/baseline_report.json"},
    )
    _write_json(
        project_root / "baseline_models" / "baseline_report.json",
        {
            "source_matrix_report": "runs/matrix/20260305-084346/matrix_report.json",
            "selected_models": [
                {
                    "variant": "TCN-None-EntmaxOnly",
                    "seed": 20260306,
                    "logit_scale": 1.0,
                    "cash_scale": 1.0,
                    "source_checkpoint_path": (
                        "/workspace/Quantitative-Trading/runs/matrix/20260305-084346/"
                        "checkpoints/TCN-None-EntmaxOnly_seed20260306_ls1_cs1.pt"
                    ),
                    "baseline_checkpoint_path": (
                        "/workspace/Quantitative-Trading/baseline_models/TCN_None_EntmaxOnly_SAC_base.pth"
                    ),
                },
            ],
        },
    )
    _write_text(project_root / "baseline_models" / "TCN_None_EntmaxOnly_SAC_base.pth", "baseline")
    _write_json(project_root / "runs" / "matrix" / "20260305-084346" / "matrix_report.json", {"ok": True})
    _write_json(project_root / "runs" / "matrix" / "20260305-084346" / "run_manifest.json", {"run_id": "20260305-084346"})
    _write_text(
        project_root
        / "runs"
        / "matrix"
        / "20260305-084346"
        / "checkpoints"
        / "TCN-None-EntmaxOnly_seed20260306_ls1_cs1.pt",
        "checkpoint",
    )
    _write_text(project_root / "conf" / "train" / "matrix_18_sac_real.yaml", "runner: matrix_18_sac\n")
    _write_text(project_root / "conf" / "model" / "matrix_core.yaml", "model: {}\n")

    index = build_model_artifact_index(project_root)

    selected = index["baseline_models"]["selected_models"]
    assert len(selected) == 1
    item = selected[0]
    assert item["artifact_path"] == "baseline_models/TCN_None_EntmaxOnly_SAC_base.pth"
    assert item["encoder"] == "TCN"
    assert item["mixer"] == "None"
    assert item["mapping"] == "EntmaxOnly"
    assert item["architecture_source_type"] == "variant_plus_matrix_defaults"
    assert item["detail_paths"]["source_run_manifest_path"]["path"] == "runs/matrix/20260305-084346/run_manifest.json"
    assert item["detail_paths"]["current_matrix_train_config_path"]["exists"] is True
