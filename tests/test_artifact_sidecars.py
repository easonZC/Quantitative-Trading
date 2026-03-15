from __future__ import annotations

import json
from pathlib import Path

from src.artifact_sidecars import (
    materialize_baseline_model_spec_sidecars,
    materialize_best_model_spec_sidecars,
    normalize_repo_payload_paths,
)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_materialize_baseline_model_spec_sidecars_writes_reconstructed_specs(tmp_path: Path) -> None:
    project_root = tmp_path / "Quantitative-Trading"
    baseline_report_path = project_root / "baseline_models" / "baseline_report.json"
    _write_json(
        baseline_report_path,
        {
            "manifest": {"run_id": "20260305-115302", "run_mode": "REAL"},
            "source_matrix_report": "runs/matrix/20260305-084346/matrix_report.json",
            "selected_models": [
                {
                    "group_key": "TCN-None-EntmaxOnly",
                    "group_rank": 1,
                    "variant": "TCN-None-EntmaxOnly",
                    "seed": 20260306,
                    "logit_scale": 1.0,
                    "cash_scale": 1.0,
                    "val_sharpe": 0.12,
                    "total_return": 0.34,
                    "source_checkpoint_path": (
                        "/workspace/Quantitative-Trading/runs/matrix/20260305-084346/"
                        "checkpoints/TCN-None-EntmaxOnly_seed20260306_ls1_cs1.pt"
                    ),
                    "baseline_checkpoint_path": "baseline_models/TCN_None_EntmaxOnly_SAC_base.pth",
                },
            ],
        },
    )
    _write_text(project_root / "baseline_models" / "TCN_None_EntmaxOnly_SAC_base.pth", "baseline")
    _write_json(project_root / "runs" / "matrix" / "20260305-084346" / "matrix_report.json", {"ok": True})
    _write_json(
        project_root / "runs" / "matrix" / "20260305-084346" / "run_manifest.json",
        {
            "run_id": "20260305-084346",
            "model_signature": "matrix_3x3x2_sac",
            "run_mode": "REAL",
            "lookback": 8,
        },
    )
    _write_text(
        project_root
        / "runs"
        / "matrix"
        / "20260305-084346"
        / "checkpoints"
        / "TCN-None-EntmaxOnly_seed20260306_ls1_cs1.pt",
        "checkpoint",
    )
    _write_text(
        project_root / "conf" / "train" / "matrix_18_sac_real.yaml",
        "\n".join(
            [
                "includes:",
                "  - conf/model/matrix_core.yaml",
                "env:",
                "  topk: 15",
                "  simplex_mode: sparsemax",
                "rl:",
                "  n_envs: 1",
                "  sac:",
                "    learning_rate: 0.0003",
                "",
            ],
        ),
    )
    _write_text(
        project_root / "conf" / "model" / "matrix_core.yaml",
        "\n".join(
            [
                "model:",
                "  tcn:",
                "    channels: [16, 16, 16, 16]",
                "    kernel_size: 2",
                "    dropout: 0.2",
                "",
            ],
        ),
    )

    report = materialize_baseline_model_spec_sidecars(
        project_root,
        baseline_report_path=baseline_report_path,
    )

    assert report["written_count"] == 1
    sidecar_path = project_root / "baseline_models" / "TCN_None_EntmaxOnly_SAC_base.spec.json"
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert payload["artifact_kind"] == "baseline_model"
    assert payload["spec_source_type"] == "reconstructed_from_matrix_defaults"
    assert payload["promotion_record"]["variant"] == "TCN-None-EntmaxOnly"
    assert payload["promotion_record"]["source_checkpoint_path"] == (
        "runs/matrix/20260305-084346/checkpoints/TCN-None-EntmaxOnly_seed20260306_ls1_cs1.pt"
    )
    assert payload["model_spec"]["encoder"]["family"] == "TCN"
    assert payload["model_spec"]["mapping"]["topk"] == 15
    assert payload["normalized_model_spec"]["encoder"]["family"] == "TCN"
    assert payload["lineage"]["source_run_manifest_path"]["path"] == "runs/matrix/20260305-084346/run_manifest.json"


def test_materialize_best_model_spec_sidecars_writes_trial_spec_snapshot(tmp_path: Path) -> None:
    project_root = tmp_path / "Quantitative-Trading"
    best_models_report_path = project_root / "best_models" / "best_models_report.json"
    _write_json(
        best_models_report_path,
        {
            "manifest": {"run_id": "20260311-040209", "run_mode": "REAL"},
            "source_final_optuna_report": "runs/final_optuna/20260311-040209/final_optuna_report.json",
            "trial_registry_path": "runs/final_optuna/20260311-040209/trial_registry.json",
            "selected_models": [
                {
                    "group": "diffusion",
                    "group_rank": 1,
                    "variant": "PatchTST-Attn-EntmaxHard",
                    "encoder": "PatchTST",
                    "mixer": "Attn",
                    "mapping": "EntmaxHard",
                    "algorithm": "diffusion_ql",
                    "lookback": 12,
                    "topk": 15,
                    "logit_scale": 2.0,
                    "cash_scale": 1.0,
                    "trial_id": 1,
                    "seed": 20270437,
                    "rl_overrides": {"learning_rate": 0.001},
                    "best_model_path": "best_models/Model_A_final.pth",
                    "source_checkpoint_path": (
                        "runs/final_optuna/20260311-040209/finalists/f_a/trials/trial_001/"
                        "best_trial_deploy/checkpoints/model.pt"
                    ),
                },
            ],
        },
    )
    _write_text(project_root / "best_models" / "Model_A_final.pth", "winner")
    _write_json(project_root / "runs" / "final_optuna" / "20260311-040209" / "final_optuna_report.json", {"ok": True})
    _write_json(
        project_root / "runs" / "final_optuna" / "20260311-040209" / "run_manifest.json",
        {
            "run_id": "20260311-040209",
            "model_signature": "phase3_final_optuna_tuning",
            "run_mode": "REAL",
            "lookback": 8,
        },
    )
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
        {
            "algorithm": "diffusion_ql",
            "temporal": {"patch_len": 4, "d_model": 128},
            "mixer": {"n_heads": 4},
            "mapping": {"logit_scale": 2.0, "cash_scale": 1.0, "topk": 15},
        },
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
        {"val_sharpe": 1.23},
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
        {"state": "ok"},
    )

    report = materialize_best_model_spec_sidecars(
        project_root,
        best_models_report_path=best_models_report_path,
    )

    assert report["written_count"] == 1
    sidecar_path = project_root / "best_models" / "Model_A_final.spec.json"
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert payload["artifact_kind"] == "best_model"
    assert payload["spec_source_type"] == "copied_from_final_optuna_trial_spec"
    assert payload["promotion_record"]["encoder"] == "PatchTST"
    assert payload["promotion_record"]["source_checkpoint_path"] == (
        "runs/final_optuna/20260311-040209/finalists/f_a/trials/trial_001/best_trial_deploy/checkpoints/model.pt"
    )
    assert payload["model_spec"]["temporal"]["d_model"] == 128
    assert payload["normalized_model_spec"]["encoder"]["family"] == "PatchTST"
    assert payload["normalized_model_spec"]["encoder"]["config"]["d_model"] == 128
    assert payload["normalized_model_spec"]["mixer"]["config"]["n_heads"] == 4
    assert payload["lineage"]["source_trial_spec_path"]["path"].endswith("trial_spec.json")


def test_normalize_repo_payload_paths_relocates_project_absolute_paths(tmp_path: Path) -> None:
    project_root = tmp_path / "Quantitative-Trading"
    matrix_report = project_root / "runs" / "matrix" / "20260305-084346" / "matrix_report.json"
    matrix_report.parent.mkdir(parents=True, exist_ok=True)
    matrix_report.write_text("{}", encoding="utf-8")
    checkpoint = project_root / "runs" / "matrix" / "20260305-084346" / "checkpoints" / "a.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text("x", encoding="utf-8")

    payload = {
        "source_matrix_report": "/workspace/Quantitative-Trading/runs/matrix/20260305-084346/matrix_report.json",
        "items": [
            {
                "source_checkpoint_path": "/workspace/Quantitative-Trading/runs/matrix/20260305-084346/checkpoints/a.pt",
                "baseline_checkpoint_path": str(project_root / "baseline_models" / "A_base.pth"),
            },
        ],
    }

    normalized = normalize_repo_payload_paths(project_root, payload)

    assert normalized["source_matrix_report"] == "runs/matrix/20260305-084346/matrix_report.json"
    assert normalized["items"][0]["source_checkpoint_path"] == "runs/matrix/20260305-084346/checkpoints/a.pt"
    assert normalized["items"][0]["baseline_checkpoint_path"] == "baseline_models/A_base.pth"
