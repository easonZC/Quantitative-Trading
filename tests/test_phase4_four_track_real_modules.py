from __future__ import annotations

from pathlib import Path

import src.train_impl as train_impl
from src.pipeline.phase4_four_track_real_paths import (
    PHASE4_REAL_BLIND_END_DATE,
    PHASE4_REAL_BLIND_START_DATE,
    PROJECT_ROOT,
    _canonicalize_model_ids,
    _sanitize_track_token,
)
from src.pipeline.phase4_four_track_real_reporting import (
    _build_phase4_final_lock_payload,
)
from src.pipeline.phase4_result_types import FinalBacktestTrackResult, FrictionCandidate


def test_phase4_four_track_real_paths_smoke() -> None:
    model_ids = _canonicalize_model_ids(["b", "a", "a", ""])

    assert model_ids == ["a", "b"]
    assert _sanitize_track_token("Model A/B") == "Model_A_B"
    assert PHASE4_REAL_BLIND_START_DATE == "2024-01-01"
    assert PHASE4_REAL_BLIND_END_DATE == "2026-02-20"


def test_phase4_four_track_real_reporting_builds_lock_payload() -> None:
    payload = _build_phase4_final_lock_payload(
        run_id="20260312-000000",
        run_dir="runs/reports/20260312-000000",
        track_report_path="runs/reports/20260312-000000/track_report.json",
        start_date="2024-01-01",
        end_date="2026-02-20",
        model_ids=["a", "b", "c", "d"],
        git_sha="abc123",
        data_version="sp100_adj_v1",
        k_live=8,
        band_weight=0.005,
        band_notional=25.0,
        min_weight=0.0,
        min_trade_notional=0.0,
        rerun_reason="patch canonical imports",
    )

    assert payload["lock_type"] == "phase4_four_track_lean_final_real"
    assert payload["blind_window"]["start_date"] == "2024-01-01"
    assert payload["friction_params"]["k_live"] == 8


def test_phase4_result_types_construct() -> None:
    track = FinalBacktestTrackResult(
        track_id="track_01",
        model_id="m1",
        variant="PatchTST-None-EntmaxHard",
        algorithm="sac",
        seed=1,
        logit_scale=5.0,
        cash_scale=1.0,
        profile_topk=8,
        k_live=8,
        band_weight=0.005,
        band_notional=25.0,
        min_weight=0.0,
        min_trade_notional=0.0,
        n_days=10,
        total_return=0.1,
        cagr=0.1,
        annualized_volatility=0.2,
        sharpe=1.0,
        max_drawdown=0.1,
        avg_turnover_ratio=0.02,
        avg_orders_per_day=0.5,
        execution_failure_rate=0.0,
        attempted_orders=10,
        failed_orders=0,
        tracking_error_pct=1.0,
        tracking_passed=True,
        report_path=Path("/tmp/report.json"),
    )
    candidate = FrictionCandidate(
        k_live=8,
        band_weight=0.005,
        band_notional=25.0,
        min_weight=0.0,
        min_trade_notional=0.0,
    )

    assert track.model_id == "m1"
    assert candidate.k_live == 8


def test_phase4_four_track_paths_project_root_matches_repo_root() -> None:
    assert PROJECT_ROOT == train_impl.PROJECT_ROOT
