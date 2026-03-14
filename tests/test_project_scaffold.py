from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


REQUIRED_DIRS = [
    "src",
    "src/envs",
    "src/models",
    "src/models/encoders",
    "src/models/mixers",
    "src/models/heads",
    "src/models/fusion",
    "src/rl_agents",
    "src/backtest",
    "conf",
    "conf/data",
    "conf/env",
    "conf/model",
    "conf/train",
    "conf/exec",
    "tests",
    "runs",
]


def test_required_scaffold_directories_exist() -> None:
    missing = [path for path in REQUIRED_DIRS if not (PROJECT_ROOT / path).is_dir()]
    assert not missing, f"Missing scaffold directories: {missing}"
