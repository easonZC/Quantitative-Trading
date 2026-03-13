from __future__ import annotations

"""Focused reporting helpers for Phase 4 REAL four-track orchestration."""

from pathlib import Path
from typing import Any

from src.pipeline.phase4.four_track_payloads import (
    build_phase4_final_lock_payload as _payload_build_phase4_final_lock_payload,
    build_phase4_four_track_real_rank_rows as _payload_build_phase4_four_track_real_rank_rows,
    build_phase4_four_track_real_report_payload as _payload_build_phase4_four_track_real_report_payload,
    build_phase4_four_track_real_tracking_error_row as _payload_build_phase4_four_track_real_tracking_error_row,
    build_phase4_four_track_real_tracks_payload as _payload_build_phase4_four_track_real_tracks_payload,
    build_phase4_ranked_leaderboard_payload as _payload_build_phase4_ranked_leaderboard_payload,
)
from src.pipeline.phase4.reporting import (
    build_phase4_four_track_blind_artifacts as _phase4_build_four_track_blind_artifacts,
    compute_lean_track_metrics as _phase4_compute_lean_track_metrics,
)


def _build_phase4_four_track_real_tracking_error_row(
    item: Any,
    *,
    flag: str,
) -> dict[str, Any]:
    return _payload_build_phase4_four_track_real_tracking_error_row(item, flag=flag)


def _build_phase4_four_track_real_rank_rows(
    results: list[Any],
    *,
    lean_metrics_by_track: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    return _payload_build_phase4_four_track_real_rank_rows(
        results,
        lean_metrics_by_track=lean_metrics_by_track,
    )


def _build_phase4_four_track_real_tracks_payload(
    results: list[Any],
    *,
    track_profiles: dict[str, dict[str, Any]],
    lean_metrics_by_track: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    return _payload_build_phase4_four_track_real_tracks_payload(
        results,
        track_profiles=track_profiles,
        lean_metrics_by_track=lean_metrics_by_track,
    )


def _build_phase4_ranked_leaderboard_payload(rank_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _payload_build_phase4_ranked_leaderboard_payload(rank_rows)


def _build_phase4_four_track_real_report_payload(
    **kwargs: Any,
) -> dict[str, Any]:
    return _payload_build_phase4_four_track_real_report_payload(**kwargs)


def _build_phase4_final_lock_payload(
    **kwargs: Any,
) -> dict[str, Any]:
    return _payload_build_phase4_final_lock_payload(**kwargs)


def _compute_lean_track_metrics(
    *,
    lean_ledger_path: Path,
    trading_days_per_year: float,
    risk_free_rate: float,
    min_trade_notional: float,
) -> dict[str, float]:
    return _phase4_compute_lean_track_metrics(
        lean_ledger_path=lean_ledger_path,
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
        min_trade_notional=min_trade_notional,
    )


def _build_phase4_four_track_blind_artifacts(
    *,
    run_dir: Path,
    best_track_report_path: Path,
    periods: list[Any],
) -> dict[str, Any]:
    return _phase4_build_four_track_blind_artifacts(
        run_dir=run_dir,
        best_track_report_path=best_track_report_path,
        periods=periods,
    )
