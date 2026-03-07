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
