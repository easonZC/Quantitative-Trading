from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def build_phase4_four_track_track_payload(
    item: Any,
    *,
    profile: dict[str, Any],
) -> dict[str, Any]:
    return {
        "track_id": str(item.track_id),
        "model_id": str(item.model_id),
        "variant": str(item.variant),
        "algorithm": str(item.algorithm),
        "seed": int(item.seed),
        "logit_scale": float(item.logit_scale),
        "cash_scale": float(item.cash_scale),
        "profile_topk": None if item.profile_topk is None else int(item.profile_topk),
        "best_model_path": profile.get("best_model_path"),
        "source_checkpoint_path": profile.get("source_checkpoint_path"),
        "k_live": int(item.k_live),
        "band_weight": float(item.band_weight),
        "band_notional": float(item.band_notional),
        "min_weight": float(item.min_weight),
        "min_trade_notional": float(item.min_trade_notional),
        "n_days": int(item.n_days),
        "total_return": float(item.total_return),
        "cagr": float(item.cagr),
        "annualized_volatility": float(item.annualized_volatility),
        "sharpe": float(item.sharpe),
        "max_drawdown": float(item.max_drawdown),
        "avg_turnover_ratio": float(item.avg_turnover_ratio),
        "avg_orders_per_day": float(item.avg_orders_per_day),
        "execution_failure_rate": float(item.execution_failure_rate),
        "attempted_orders": int(item.attempted_orders),
        "failed_orders": int(item.failed_orders),
        "tracking_error_pct": float(item.tracking_error_pct),
        "tracking_passed": bool(item.tracking_passed),
        "track_report_path": str(item.report_path),
    }


def build_phase4_four_track_tracks_payload(
    results: list[Any],
    *,
    track_profiles: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        build_phase4_four_track_track_payload(
            item,
            profile=dict(track_profiles.get(item.track_id, {})),
        )
        for item in results
    ]


def build_phase4_four_track_leaderboard_payload(
    leaderboard: list[Any],
) -> list[dict[str, Any]]:
    return [
        {
            "rank": int(rank),
            "track_id": str(item.track_id),
            "model_id": str(item.model_id),
            "variant": str(item.variant),
            "algorithm": str(item.algorithm),
            "sharpe": float(item.sharpe),
            "total_return": float(item.total_return),
            "max_drawdown": float(item.max_drawdown),
            "tracking_error_pct": float(item.tracking_error_pct),
            "track_report_path": str(item.report_path),
        }
        for rank, item in enumerate(leaderboard, start=1)
    ]


def build_phase4_four_track_report_payload(
    *,
    manifest: dict[str, Any],
    dry_run: bool,
    source_best_models_report: str,
    source_friction_report: str,
    requested_start_date: str,
    requested_end_date: str,
    resolved_start_date: str,
    resolved_end_date: str,
    start_index: int,
    end_index: int,
    max_steps: int | None,
    locked_execution_params: dict[str, Any],
    tracking_threshold_pct: float,
    lean_runtime: dict[str, Any],
    tracks: list[dict[str, Any]],
    leaderboard: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "source_best_models_report": str(source_best_models_report),
        "source_friction_report": str(source_friction_report),
        "blind_window": {
            "requested_start_date": str(requested_start_date),
            "requested_end_date": str(requested_end_date),
            "resolved_start_date": str(resolved_start_date),
            "resolved_end_date": str(resolved_end_date),
            "start_index": int(start_index),
            "end_index": int(end_index),
            "n_calendar_days": int(end_index - start_index + 1),
            "forced_max_steps": None if max_steps is None else int(max_steps),
        },
        "locked_execution_params": dict(locked_execution_params),
        "tracking_threshold_pct": float(tracking_threshold_pct),
        "lean_runtime": dict(lean_runtime),
        "tracks": list(tracks),
        "leaderboard": list(leaderboard),
        "best_track": None if not leaderboard else dict(leaderboard[0]),
    }


def build_phase4_four_track_real_tracking_error_row(
    item: Any,
    *,
    flag: str,
) -> dict[str, Any]:
    return {
        "track_id": str(item.track_id),
        "model_id": str(item.model_id),
        "tracking_error_pct": float(item.tracking_error_pct),
        "flag": str(flag),
    }


def build_phase4_four_track_real_rank_row(
    item: Any,
    *,
    lean_metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "track_id": str(item.track_id),
        "model_id": str(item.model_id),
        "variant": str(item.variant),
        "algorithm": str(item.algorithm),
        "lean_total_return": float(lean_metrics.get("total_return", 0.0)),
        "lean_cagr": float(lean_metrics.get("cagr", 0.0)),
        "lean_sharpe": float(lean_metrics.get("sharpe", 0.0)),
        "lean_sortino": float(lean_metrics.get("sortino", 0.0)),
        "lean_max_drawdown": float(lean_metrics.get("max_drawdown", 0.0)),
        "lean_volatility": float(lean_metrics.get("volatility", 0.0)),
        "lean_turnover": float(lean_metrics.get("turnover", 0.0)),
        "lean_total_fees_dollar": float(lean_metrics.get("total_fees_dollar", 0.0)),
        "execution_failure_rate": float(item.execution_failure_rate),
        "tracking_error_pct": float(item.tracking_error_pct),
    }


def build_phase4_four_track_real_rank_rows(
    results: list[Any],
    *,
    lean_metrics_by_track: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        build_phase4_four_track_real_rank_row(
            item,
            lean_metrics=dict(lean_metrics_by_track.get(item.track_id, {})),
        )
        for item in results
    ]


def build_phase4_four_track_real_track_payload(
    item: Any,
    *,
    profile: dict[str, Any],
    lean_metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "track_id": str(item.track_id),
        "model_id": str(item.model_id),
        "variant": str(item.variant),
        "algorithm": str(item.algorithm),
        "seed": int(item.seed),
        "logit_scale": float(item.logit_scale),
        "cash_scale": float(item.cash_scale),
        "profile_topk": None if item.profile_topk is None else int(item.profile_topk),
        "best_model_path": profile.get("best_model_path"),
        "source_checkpoint_path": profile.get("source_checkpoint_path"),
        "k_live": int(item.k_live),
        "band_weight": float(item.band_weight),
        "band_notional": float(item.band_notional),
        "min_weight": float(item.min_weight),
        "min_trade_notional": float(item.min_trade_notional),
        "n_days": int(item.n_days),
        "total_return": float(item.total_return),
        "cagr": float(item.cagr),
        "annualized_volatility": float(item.annualized_volatility),
        "sharpe": float(item.sharpe),
        "sortino": None,
        "max_drawdown": float(item.max_drawdown),
        "avg_turnover_ratio": float(item.avg_turnover_ratio),
        "avg_orders_per_day": float(item.avg_orders_per_day),
        "execution_failure_rate": float(item.execution_failure_rate),
        "attempted_orders": int(item.attempted_orders),
        "failed_orders": int(item.failed_orders),
        "tracking_error_pct": float(item.tracking_error_pct),
        "tracking_passed": bool(item.tracking_passed),
        "lean_total_return": float(lean_metrics.get("total_return", 0.0)),
        "lean_cagr": float(lean_metrics.get("cagr", 0.0)),
        "lean_sharpe": float(lean_metrics.get("sharpe", 0.0)),
        "lean_sortino": float(lean_metrics.get("sortino", 0.0)),
        "lean_max_drawdown": float(lean_metrics.get("max_drawdown", 0.0)),
        "lean_volatility": float(lean_metrics.get("volatility", 0.0)),
        "lean_turnover": float(lean_metrics.get("turnover", 0.0)),
        "lean_total_fees_dollar": float(lean_metrics.get("total_fees_dollar", 0.0)),
        "track_report_path": str(item.report_path),
    }


def build_phase4_four_track_real_tracks_payload(
    results: list[Any],
    *,
    track_profiles: dict[str, dict[str, Any]],
    lean_metrics_by_track: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        build_phase4_four_track_real_track_payload(
            item,
            profile=dict(track_profiles.get(item.track_id, {})),
            lean_metrics=dict(lean_metrics_by_track.get(item.track_id, {})),
        )
        for item in results
    ]


def build_phase4_ranked_leaderboard_payload(
    ranked_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "rank": int(rank),
            **dict(row),
        }
        for rank, row in enumerate(ranked_rows, start=1)
    ]


def build_phase4_four_track_real_report_payload(
    *,
    manifest: dict[str, Any],
    source_best_models_report: str,
    source_best_models_run_mode: str,
    source_friction_report: str,
    source_friction_run_mode: str,
    requested_start_date: str,
    requested_end_date: str,
    resolved_start_date: str,
    resolved_end_date: str,
    start_index: int,
    end_index: int,
    max_steps: int | None,
    warning_threshold_pct: float,
    veto_threshold_pct: float,
    model_ids: list[str],
    git_sha: str,
    k_live: int,
    band_weight: float,
    band_notional: float,
    min_weight: float,
    min_trade_notional: float,
    locked_execution_params: dict[str, Any],
    lean_runtime: dict[str, Any],
    tracks: list[dict[str, Any]],
    leaderboard: list[dict[str, Any]],
    tracking_error_diagnostics: list[dict[str, Any]],
    best_track_id: str,
    tracking_error_flag: str,
    period_comparison: list[dict[str, Any]],
    artifacts: dict[str, Any],
    source_lean_ledger: str,
    source_local_ledger: str,
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "run_mode": "REAL",
        "dry_run": False,
        "source_best_models_report": str(source_best_models_report),
        "source_best_models_run_mode": str(source_best_models_run_mode),
        "source_friction_report": str(source_friction_report),
        "source_friction_run_mode": str(source_friction_run_mode),
        "blind_window": {
            "requested_start_date": str(requested_start_date),
            "requested_end_date": str(requested_end_date),
            "resolved_start_date": str(resolved_start_date),
            "resolved_end_date": str(resolved_end_date),
            "start_index": int(start_index),
            "end_index": int(end_index),
            "n_calendar_days": int(end_index - start_index + 1),
            "max_steps": None if max_steps is None else int(max_steps),
        },
        "tracking_threshold_pct": float(warning_threshold_pct),
        "tracking_error_thresholds": {
            "warning_pct": float(warning_threshold_pct),
            "veto_pct": float(veto_threshold_pct),
        },
        "model_ids": list(model_ids),
        "git_sha": str(git_sha),
        "friction_params": {
            "k_live": int(k_live),
            "band_weight": float(band_weight),
            "band_notional": float(band_notional),
            "min_weight": float(min_weight),
            "min_trade_notional": float(min_trade_notional),
        },
        "locked_execution_params": dict(locked_execution_params),
        "lean_runtime": dict(lean_runtime),
        "tracks": list(tracks),
        "lean_ranking": list(leaderboard),
        "leaderboard": list(leaderboard),
        "tracking_error_diagnostics": list(tracking_error_diagnostics),
        "best_track": None if not leaderboard else dict(leaderboard[0]),
        "winner_reason": (
            "Winner selected by LEAN performance ranking "
            "(primary: sharpe, then total_return, then max_drawdown). "
            f"tracking_error_flag={tracking_error_flag} "
            f"(warning>{warning_threshold_pct:.2f}%, veto>{veto_threshold_pct:.2f}%)."
        ),
        "period_comparison": list(period_comparison),
        "artifacts": dict(artifacts),
        "source_lean_ledger": str(source_lean_ledger),
        "source_local_ledger": str(source_local_ledger),
    }


def build_phase4_final_lock_payload(
    *,
    run_id: str,
    run_dir: str,
    track_report_path: str,
    start_date: str,
    end_date: str,
    model_ids: list[str],
    git_sha: str,
    data_version: str,
    k_live: int,
    band_weight: float,
    band_notional: float,
    min_weight: float,
    min_trade_notional: float,
    rerun_reason: str,
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    return {
        "lock_type": "phase4_four_track_lean_final_real",
        "created_at_utc": str(created_at_utc or datetime.now(timezone.utc).isoformat()),
        "run_id": str(run_id),
        "run_dir": str(run_dir),
        "track_report_path": str(track_report_path),
        "run_mode": "REAL",
        "blind_window": {
            "start_date": str(start_date),
            "end_date": str(end_date),
        },
        "model_ids": list(model_ids),
        "git_sha": str(git_sha),
        "data_version": str(data_version),
        "friction_params": {
            "k_live": int(k_live),
            "band_weight": float(band_weight),
            "band_notional": float(band_notional),
            "min_weight": float(min_weight),
            "min_trade_notional": float(min_trade_notional),
        },
        "rerun_reason": str(rerun_reason).strip(),
    }
