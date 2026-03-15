from __future__ import annotations

from pathlib import Path

from src.pipeline.phase4.friction_real_helpers import (
    _load_friction_grid_config,
    _resolve_phase4_friction_real_folds,
    _with_report_identity,
)


def test_load_friction_grid_config_smoke(tmp_path: Path) -> None:
    grid_path = tmp_path / "friction_grid.yaml"
    grid_path.write_text(
        "\n".join(
            [
                "k_live_grid: [8, 10]",
                "rebalance_band_grid:",
                "  - band_weight: 0.005",
                "    band_notional: 25.0",
                "min_weight_grid: [0.0, 0.01]",
                "min_trade_notional_grid: [0.0, 50.0]",
            ],
        ),
        encoding="utf-8",
    )

    path, k_live_values, rebalance_bands, min_weight_values, min_trade_notional_values = (
        _load_friction_grid_config({"friction_grid_path": str(grid_path)})
    )

    assert path == str(grid_path)
    assert k_live_values == [8, 10]
    assert rebalance_bands[0]["band_notional"] == 25.0
    assert min_weight_values == [0.0, 0.01]
    assert min_trade_notional_values == [0.0, 50.0]


def test_resolve_phase4_friction_real_folds_smoke(tmp_path: Path) -> None:
    folds_path = tmp_path / "cv_folds.yaml"
    folds_path.write_text(
        "\n".join(
            [
                "folds:",
                "  - fold_id: fold_1",
                "    val_start: '2023-01-03'",
                "    val_end: '2023-06-30'",
            ],
        ),
        encoding="utf-8",
    )

    path, folds = _resolve_phase4_friction_real_folds({"cv_folds_path": str(folds_path)})
    assert path == str(folds_path)
    assert folds[0]["fold_id"] == "fold_1"
    assert folds[0]["val_end"] == "2023-06-30"


def test_with_report_identity_smoke() -> None:
    payload = _with_report_identity(
        {"row_id": "x"},
        manifest={"seed": 7, "git_sha": "abc", "config_hash": "cfg"},
        algorithm="ppo",
        variant="Mamba-Attn-EntmaxHard",
        alignment_registry={
            "encoders": {"mamba": {"alignment_tier": "high", "impl_mode": "official", "impl_mode_version": "v1"}},
            "mixers": {"attn": {"alignment_tier": "high", "impl_mode": "official", "impl_mode_version": "v1"}},
            "rl_agents": {"ppo": {"alignment_tier": "high", "impl_mode": "official", "impl_mode_version": "v1"}},
        },
    )

    assert payload["row_id"] == "x"
    assert payload["algo_key"] == "ppo"
    assert payload["seed"] == 7
    assert payload["algo_semantics_id"] == "ppo_sb3_v1"
