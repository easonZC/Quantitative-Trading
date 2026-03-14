from __future__ import annotations

from pathlib import Path

import pandas as pd

import src.train_impl as train_impl
from src.pipeline.phase4_runtime_helpers import (
    PROJECT_ROOT,
    _build_env_kwargs,
    _build_run_manifest,
    _resolve_eval_window_indices,
    _resolve_run_mode,
)


def test_resolve_run_mode_smoke() -> None:
    assert _resolve_run_mode({"env": {"use_tiny_data": True}}, dry_run=False) == "SMOKE"
    assert _resolve_run_mode({"run": {"run_mode": "REAL"}, "env": {"use_tiny_data": False}}, dry_run=False) == "REAL"


def test_build_run_manifest_smoke() -> None:
    payload = _build_run_manifest(
        run_id="20260313-000000",
        seed=1,
        data_version="sp100_adj_v1",
        model_signature="phase4_test",
        fee_schedule_id="fee_v1",
        config={"run": {"run_mode": "REAL"}, "env": {"use_tiny_data": False, "lookback": 8}},
        dry_run=False,
        start_date="2024-01-02",
        end_date="2024-01-31",
    )
    assert payload["run_id"] == "20260313-000000"
    assert payload["run_mode"] == "REAL"
    assert payload["start_date"] == "2024-01-02"
    assert payload["end_date"] == "2024-01-31"
    assert payload["lookback"] == 8


def test_build_env_kwargs_and_eval_window_smoke() -> None:
    env_kwargs = _build_env_kwargs(
        {"lookback": 8, "initial_cash": 1000.0, "enable_data_cache": "true"},
        {
            "ohlcv_dir": Path("/tmp/ohlcv"),
            "snapshot_path": Path("/tmp/snapshot.csv"),
            "exec_path": Path("/tmp/exec.csv"),
            "macro_path": Path("/tmp/macro.csv"),
            "constituents_path": Path("/tmp/constituents.csv"),
            "universe_path": Path("/tmp/universe.csv"),
        },
        fee_schedule={"mock": True},
        logit_scale=5.0,
        cash_scale=1.0,
        topk=8,
    )
    assert env_kwargs["lookback"] == 8
    assert env_kwargs["enable_data_cache"] is True
    assert env_kwargs["topk"] == 8

    calendar = pd.DatetimeIndex(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]))
    start_idx, end_idx = _resolve_eval_window_indices(
        calendar=calendar,
        start_date=pd.Timestamp("2024-01-02"),
        end_date=pd.Timestamp("2024-01-03"),
    )
    assert (start_idx, end_idx) == (0, 1)


def test_phase4_runtime_helpers_project_root_matches_repo_root() -> None:
    assert PROJECT_ROOT == train_impl.PROJECT_ROOT
