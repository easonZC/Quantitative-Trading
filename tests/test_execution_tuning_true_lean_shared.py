from __future__ import annotations

import pandas as pd
import pytest

import scripts.experiments.execution_tuning_true_lean_shared as shared


def test_all_settings_selector_returns_all_rows() -> None:
    local_df = pd.DataFrame(
        [
            {"setting_id": "baseline", "force_stock_exposure": None, "k_live": 8, "band_weight": 0.005},
            {"setting_id": "s1", "force_stock_exposure": 0.9, "k_live": 10, "band_weight": 0.0025},
        ],
    )

    settings, summary_extra = shared._all_settings_selector(local_df)

    assert [setting["setting_id"] for setting in settings] == ["baseline", "s1"]
    assert summary_extra == {}


def test_candidate_settings_selector_uses_candidate_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    local_df = pd.DataFrame(
        [
            {"setting_id": "baseline", "force_stock_exposure": None, "k_live": 8, "band_weight": 0.005},
            {"setting_id": "s2", "force_stock_exposure": 0.95, "k_live": 12, "band_weight": 0.0025},
        ],
    )
    monkeypatch.setattr(shared, "select_true_lean_candidates", lambda df: ["baseline", "s2"])

    settings, summary_extra = shared._candidate_settings_selector(local_df)

    assert [setting["setting_id"] for setting in settings] == ["baseline", "s2"]
    assert summary_extra == {"candidates": ["baseline", "s2"]}


def test_run_execution_tuning_true_lean_full_dispatches_expected_profile() -> None:
    captured: dict[str, object] = {}

    def _fake_run_execution_tuning_true_lean(**kwargs: object) -> None:
        captured.update(kwargs)

    original = shared._run_execution_tuning_true_lean
    try:
        shared._run_execution_tuning_true_lean = _fake_run_execution_tuning_true_lean
        shared.run_execution_tuning_true_lean_full()
    finally:
        shared._run_execution_tuning_true_lean = original

    assert captured["dataset_prefix"] == "execution_tuning_grid_full_"
    assert captured["stage_name"] == "execution_tuning_grid_full"
    assert captured["output_csv_name"] == "execution_tuning_true_lean_full.csv"
    assert captured["output_json_name"] == "execution_tuning_true_lean_full.json"
    assert captured["settings_selector"] is shared._all_settings_selector


def test_run_execution_tuning_true_lean_resume_dispatches_expected_profile() -> None:
    captured: dict[str, object] = {}

    def _fake_run_execution_tuning_true_lean(**kwargs: object) -> None:
        captured.update(kwargs)

    original = shared._run_execution_tuning_true_lean
    try:
        shared._run_execution_tuning_true_lean = _fake_run_execution_tuning_true_lean
        shared.run_execution_tuning_true_lean_resume()
    finally:
        shared._run_execution_tuning_true_lean = original

    assert captured["dataset_prefix"] == "execution_tuning_grid_resume_"
    assert captured["stage_name"] == "execution_tuning_grid_resume"
    assert captured["output_csv_name"] == "execution_tuning_true_lean.csv"
    assert captured["output_json_name"] == "execution_tuning_true_lean.json"
    assert captured["settings_selector"] is shared._candidate_settings_selector
