from __future__ import annotations

from src.train import _build_run_manifest


def test_build_run_manifest_includes_required_fields_for_smoke_mode() -> None:
    config = {
        "seed": 11,
        "env": {
            "use_tiny_data": True,
            "tiny_start_date": "2024-01-02",
            "tiny_days": 5,
            "lookback": 8,
        },
        "run": {"data_version": "tiny_synth_v1"},
    }
    manifest = _build_run_manifest(
        run_id="unit-smoke",
        seed=11,
        data_version="tiny_synth_v1",
        model_signature="unit_test",
        fee_schedule_id="unit_fee",
        config=config,
        dry_run=True,
    )

    assert manifest["run_mode"] == "SMOKE"
    assert manifest["dry_run"] is True
    assert manifest["start_date"] == "2024-01-02"
    assert manifest["end_date"] == "2024-01-08"
    assert manifest["lookback"] == 8
    assert manifest["trading_days_per_year"] == 252
    assert isinstance(manifest["git_sha"], str)


def test_build_run_manifest_includes_required_fields_for_real_mode() -> None:
    config = {
        "seed": 22,
        "env": {
            "use_tiny_data": False,
            "lookback": 20,
        },
        "backtest": {
            "test_start_date": "2024-01-01",
            "test_end_date": "2026-02-20",
        },
        "run": {
            "data_version": "sp100_adj_v1",
            "trading_days_per_year": 252,
        },
    }
    manifest = _build_run_manifest(
        run_id="unit-real",
        seed=22,
        data_version="sp100_adj_v1",
        model_signature="unit_test",
        fee_schedule_id="unit_fee",
        config=config,
        dry_run=False,
    )

    assert manifest["run_mode"] == "REAL"
    assert manifest["dry_run"] is False
    assert manifest["start_date"] == "2024-01-01"
    assert manifest["end_date"] == "2026-02-20"
    assert manifest["lookback"] == 20
    assert manifest["trading_days_per_year"] == 252
    assert isinstance(manifest["git_sha"], str)
