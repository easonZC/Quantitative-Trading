from __future__ import annotations

import pytest

from src.train import (
    extract_phase_b_paper_profile,
    resolve_phase_b_execution_mode,
    validate_phase_b_price_table,
)


def test_validate_phase_b_price_table_requires_raw_modes() -> None:
    with pytest.raises(ValueError):
        validate_phase_b_price_table(
            {
                "price_mode_train": "adjusted",
                "price_mode_bt": "adjusted",
                "price_mode_exec": "raw",
            },
        )

    with pytest.raises(ValueError):
        validate_phase_b_price_table(
            {
                "price_mode_train": "adjusted",
                "price_mode_bt": "raw",
                "price_mode_exec": "adjusted",
            },
        )

    table = validate_phase_b_price_table(
        {
            "price_mode_train": "adjusted",
            "price_mode_bt": "raw",
            "price_mode_exec": "raw",
            "lean_data_normalization_mode": "raw",
        },
    )
    assert table["price_mode_bt"] == "raw"
    assert table["price_mode_exec"] == "raw"


def test_extract_phase_b_paper_profile_prefers_best_track() -> None:
    payload = {
        "tracks": [
            {
                "track_id": "track_01",
                "model_id": "m1",
                "variant": "TCN-DeepSets-EntmaxHard",
                "algorithm": "sac",
                "seed": 1,
                "logit_scale": 5.0,
                "cash_scale": 1.0,
                "profile_topk": 15,
            },
            {
                "track_id": "track_02",
                "model_id": "m2",
                "variant": "Mamba-Attn-EntmaxHard",
                "algorithm": "ppo",
                "seed": 2,
                "logit_scale": 8.0,
                "cash_scale": 1.2,
                "profile_topk": 8,
            },
        ],
        "best_track": {
            "track_id": "track_02",
        },
    }

    profile = extract_phase_b_paper_profile(payload)
    assert profile["track_id"] == "track_02"
    assert profile["model_id"] == "m2"
    assert profile["algorithm"] == "ppo"
    assert profile["profile_topk"] == 8


def test_resolve_phase_b_execution_mode_accepts_intraday_and_pseudo() -> None:
    assert resolve_phase_b_execution_mode("INTRADAY_1545_MOC") == "INTRADAY"
    assert resolve_phase_b_execution_mode("PSEUDO_MOC_LIMIT_FRACTIONAL") == "PSEUDO_MOC_FRACTIONAL"
    with pytest.raises(ValueError):
        resolve_phase_b_execution_mode("EOD")
