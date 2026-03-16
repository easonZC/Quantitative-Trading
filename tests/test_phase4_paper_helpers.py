from __future__ import annotations

import json

import pytest

from src.pipeline.phase4.paper_trading import (
    _hydrate_phase_b_profile_paths,
    extract_phase_b_paper_profile,
    resolve_phase_b_execution_mode,
    validate_phase_b_price_table,
)


def test_validate_phase_b_price_table_smoke() -> None:
    table = validate_phase_b_price_table(
        {
            "price_mode_train": "adjusted",
            "price_mode_bt": "raw",
            "price_mode_exec": "raw",
            "lean_data_normalization_mode": "raw",
        },
    )

    assert table["price_mode_train"] == "adjusted"
    assert table["price_mode_bt"] == "raw"
    assert table["price_mode_exec"] == "raw"


def test_resolve_phase_b_execution_mode_smoke() -> None:
    assert resolve_phase_b_execution_mode("INTRADAY_1545_MOC") == "INTRADAY"
    assert resolve_phase_b_execution_mode("PSEUDO_MOC_LIMIT_FRACTIONAL") == "PSEUDO_MOC_FRACTIONAL"

    with pytest.raises(ValueError):
        resolve_phase_b_execution_mode("EOD")


def test_extract_phase_b_paper_profile_uses_leaderboard_when_best_track_missing() -> None:
    payload = {
        "tracks": [
            {
                "track_id": "track_01",
                "model_id": "m1",
                "variant": "TCN-DeepSets-EntmaxHard",
                "algorithm": "sac",
            },
            {
                "track_id": "track_02",
                "model_id": "m2",
                "variant": "Mamba-Attn-EntmaxHard",
                "algorithm": "ppo",
                "track_report_path": "reports/track_02.json",
            },
        ],
        "leaderboard": [{"track_id": "track_02"}],
    }

    profile = extract_phase_b_paper_profile(payload)
    assert profile["track_id"] == "track_02"
    assert profile["model_id"] == "m2"
    assert profile["track_report_path"] == "reports/track_02.json"


def test_hydrate_phase_b_profile_paths_fills_from_track_report(tmp_path) -> None:
    report_base_dir = tmp_path / "four_track"
    report_dir = report_base_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    track_report_path = report_dir / "track_02.json"
    track_report_path.write_text(
        json.dumps(
            {
                "profile": {
                    "best_model_path": "models/winner.zip",
                    "source_checkpoint_path": "checkpoints/winner.ckpt",
                },
            },
        ),
        encoding="utf-8",
    )

    hydrated = _hydrate_phase_b_profile_paths(
        {
            "model_id": "m2",
            "track_report_path": "reports/track_02.json",
        },
        report_base_dir=report_base_dir,
    )

    assert hydrated["best_model_path"] == "models/winner.zip"
    assert hydrated["source_checkpoint_path"] == "checkpoints/winner.ckpt"
