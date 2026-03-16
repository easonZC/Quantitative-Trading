from __future__ import annotations

from pathlib import Path

from src.pipeline.config_loading_helpers import _load_config
from src.pipeline.model_runtime_helpers import (
    MatrixVariant,
    _is_diffusion_algorithm,
    _normalize_algorithm_name,
    _parse_variant_signature,
)


def test_model_runtime_helpers_smoke() -> None:
    variant = MatrixVariant(temporal="TCN", mixer="DeepSets", execution_mapping="EntmaxHard")

    assert variant.signature == "TCN-DeepSets-EntmaxHard"
    assert _parse_variant_signature(variant.signature) == ("TCN", "DeepSets", "EntmaxHard")
    assert _normalize_algorithm_name("idql_project") == "idql_mid"
    assert _is_diffusion_algorithm("diffusion_q1") is True
    assert _is_diffusion_algorithm("ppo") is False


def test_config_loading_helpers_resolve_includes(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    child = tmp_path / "child.yaml"

    base.write_text(
        "\n".join(
            [
                "env:",
                "  lookback: 64",
                "  use_tiny_data: false",
            ],
        ),
        encoding="utf-8",
    )
    child.write_text(
        "\n".join(
            [
                "includes:",
                "  - base.yaml",
                "env:",
                "  lookback: 128",
                "run:",
                "  output_dir: runs/test",
            ],
        ),
        encoding="utf-8",
    )

    payload = _load_config(child)
    assert payload["env"]["lookback"] == 128
    assert payload["env"]["use_tiny_data"] is False
    assert payload["run"]["output_dir"] == "runs/test"
