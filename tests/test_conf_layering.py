from pathlib import Path

import yaml

from src import train


def test_matrix_config_loads_layered_conf_sections() -> None:
    config = train._load_config("conf/train/matrix_18_sac.yaml")

    env_cfg = dict(config.get("env", {}))
    model_cfg = dict(config.get("model", {}))
    run_cfg = dict(config.get("run", {}))

    assert env_cfg["use_tiny_data"] is True
    assert env_cfg["execution_mode"] == "EOD"
    assert env_cfg["topk"] == 2
    assert model_cfg["tcn"]["kernel_size"] == 2
    assert model_cfg["patchtst"]["patch_len"] == 4
    assert run_cfg["fee_schedule_id"] == "Moomoo_US_2025_08"
    assert run_cfg["data_version"] == "tiny_synth_v1"


def test_active_configs_prefer_canonical_state_and_pointer_paths() -> None:
    structural_cfg = train._load_config("conf/train/structural_auto_iteration_real.yaml")
    assert structural_cfg["auto_iteration"]["baseline_report_path"] == (
        "runtime/state/phase3/baseline_report_active.pointer.json"
    )

    for path in (
        "conf/train/phase4_lean_sanity_real.yaml",
        "conf/train/phase4_friction_calibration_real.yaml",
        "conf/train/phase4_four_track_lean_final_real.yaml",
    ):
        cfg = train._load_config(path)
        assert cfg["input"]["best_models_report"] == (
            "artifacts/promoted/phase3_winners/current/pointer_manifest.json"
        )


def test_legacy_train_special_configs_are_thin_wrappers() -> None:
    expected_wrappers = {
        "conf/train/final_optuna_deploy_only_real.yaml": [
            "conf/release/phase3/final_optuna_deploy_only_real.yaml",
        ],
        "conf/train/final_optuna_deploy_only_window_real.yaml": [
            "conf/release/phase3/final_optuna_deploy_only_window_real.yaml",
        ],
        "conf/train/phase4_lean_sanity_real_calib_compare.yaml": [
            "conf/experimental/phase4/phase4_lean_sanity_real_calib_compare.yaml",
        ],
        "conf/train/structural_auto_iteration_real_resume_diffusion_20260308_120421.yaml": [
            "archive/conf/recovery/phase3/structural_auto_iteration_real_resume_diffusion_20260308_120421.yaml",
        ],
        "conf/train/structural_auto_iteration_real_resume_diffusion_repair_20260310_20260308_120421.yaml": [
            "archive/conf/recovery/phase3/structural_auto_iteration_real_resume_diffusion_repair_20260310_20260308_120421.yaml",
        ],
        "conf/train/structural_auto_iteration_real_sb3_first.yaml": [
            "archive/conf/recovery/phase3/structural_auto_iteration_real_sb3_first.yaml",
        ],
    }

    for path, includes in expected_wrappers.items():
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        assert payload == {"includes": includes}


def test_relocated_special_and_recovery_configs_still_load() -> None:
    release_cfg = train._load_config("conf/release/phase3/final_optuna_deploy_only_real.yaml")
    assert release_cfg["final_optuna"]["deploy_only"] is True
    assert release_cfg["run"]["resume_dir"] == "runs/final_optuna/20260311-040209"

    experimental_cfg = train._load_config(
        "conf/experimental/phase4/phase4_lean_sanity_real_calib_compare.yaml",
    )
    assert experimental_cfg["input"]["best_models_report"] == (
        "artifacts/experimental/phase4/lean_sanity_real_calib_compare/best_models_report_topk8.json"
    )

    recovery_cfg = train._load_config(
        "archive/conf/recovery/phase3/structural_auto_iteration_real_resume_diffusion_repair_20260310_20260308_120421.yaml",
    )
    assert recovery_cfg["run"]["resume_run_id"] == "20260308-120421"
    assert recovery_cfg["auto_iteration"]["diffusion_repair"]["enabled"] is True

    final_optuna_resume_cfg = train._load_config(
        "archive/conf/recovery/phase3/final_optuna_resume_20260311-040209.yaml",
    )
    assert final_optuna_resume_cfg["run"]["resume_run_id"] == "20260311-040209"

    stage1_resume_cfg = train._load_config(
        "archive/conf/recovery/phase3/structural_auto_iteration_real_stage1_resume_20260306.yaml",
    )
    assert stage1_resume_cfg["runner"] == "structural_auto_iteration"
    assert stage1_resume_cfg["auto_iteration"]["top_architectures"] == 3
