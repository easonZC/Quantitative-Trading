from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.pipeline.lean_bridge import (
    assert_real_lean_runtime_available as _bridge_assert_real_lean_runtime_available,
    assert_real_stage_no_proxy_backend as _bridge_assert_real_stage_no_proxy_backend,
    build_lean_runtime_state as _bridge_build_lean_runtime_state,
    build_lean_rows_from_result_payload as _bridge_build_lean_rows_from_result_payload,
    build_phase4_lean_launcher_config_payload as _bridge_build_phase4_lean_launcher_config_payload,
    build_phase4_weights_replay_algorithm_source as _bridge_build_phase4_weights_replay_algorithm_source,
    load_lean_order_events as _bridge_load_lean_order_events,
    load_lean_result_payload as _bridge_load_lean_result_payload,
    parse_lean_chart_series as _bridge_parse_lean_chart_series,
    parse_lean_point_timestamp as _bridge_parse_lean_point_timestamp,
    resolve_lean_data_dir as _bridge_resolve_lean_data_dir,
    resolve_lean_results_dir as _bridge_resolve_lean_results_dir,
    run_true_lean_launcher_backtest as _bridge_run_true_lean_launcher_backtest,
    summarize_lean_order_events as _bridge_summarize_lean_order_events,
)
from src.pipeline.phase4.four_track_payloads import (
    build_phase4_final_lock_payload as _payload_build_phase4_final_lock_payload,
    build_phase4_four_track_leaderboard_payload as _payload_build_phase4_four_track_leaderboard_payload,
    build_phase4_four_track_real_rank_rows as _payload_build_phase4_four_track_real_rank_rows,
    build_phase4_four_track_real_report_payload as _payload_build_phase4_four_track_real_report_payload,
    build_phase4_four_track_real_tracking_error_row as _payload_build_phase4_four_track_real_tracking_error_row,
    build_phase4_four_track_real_tracks_payload as _payload_build_phase4_four_track_real_tracks_payload,
    build_phase4_four_track_report_payload as _payload_build_phase4_four_track_report_payload,
    build_phase4_four_track_tracks_payload as _payload_build_phase4_four_track_tracks_payload,
    build_phase4_ranked_leaderboard_payload as _payload_build_phase4_ranked_leaderboard_payload,
)
from src.pipeline.phase4.friction_payloads import (
    build_phase4_friction_per_model_results as _payload_build_phase4_friction_per_model_results,
    build_phase4_friction_real_per_trial_results as _payload_build_phase4_friction_real_per_trial_results,
    build_phase4_friction_real_report_payload as _payload_build_phase4_friction_real_report_payload,
    build_phase4_friction_report_payload as _payload_build_phase4_friction_report_payload,
)
from src.pipeline.phase4.payloads import (
    build_phase4_paper_instructions as _payload_build_phase4_paper_instructions,
    build_phase4_paper_lean_runtime_payload as _payload_build_phase4_paper_lean_runtime_payload,
    build_phase4_paper_report_payload as _payload_build_phase4_paper_report_payload,
)
from src.pipeline.phase4.paths import (
    canonicalize_model_ids as _phase4_canonicalize_model_ids,
    enforce_phase4_single_run_lock as _phase4_enforce_single_run_lock,
    find_existing_phase4_final_lock as _phase4_find_existing_final_lock,
    resolve_artifact_path as _phase4_resolve_artifact_path,
    resolve_friction_report_path as _phase4_resolve_friction_report_path,
    resolve_optional_lean_result_path as _phase4_resolve_optional_lean_result_path,
    resolve_phase_b_report_path as _phase4_resolve_phase_b_report_path,
    resolve_four_track_report_path as _phase4_resolve_four_track_report_path,
)
from src.pipeline.phase4.production_payloads import (
    build_phase4_lean_chart_points_payload as _payload_build_phase4_lean_chart_points_payload,
    build_phase4_local_production_markdown_lines as _payload_build_phase4_local_production_markdown_lines,
    build_phase4_local_production_report_payload as _payload_build_phase4_local_production_report_payload,
    build_phase4_local_production_summary_metrics as _payload_build_phase4_local_production_summary_metrics,
    build_phase4_local_production_turnover_stats as _payload_build_phase4_local_production_turnover_stats,
    build_phase4_production_artifacts_payload as _payload_build_phase4_production_artifacts_payload,
    build_phase4_production_markdown_lines as _payload_build_phase4_production_markdown_lines,
    build_phase4_production_report_payload as _payload_build_phase4_production_report_payload,
    build_phase4_production_summary_metrics as _payload_build_phase4_production_summary_metrics,
    build_phase4_production_turnover_stats as _payload_build_phase4_production_turnover_stats,
)
from src.pipeline.phase4.reporting import (
    build_period_return_comparison as _phase4_build_period_return_comparison,
    build_phase4_four_track_blind_artifacts as _phase4_build_four_track_blind_artifacts,
    compute_lean_sanity_real_metrics as _phase4_compute_lean_sanity_real_metrics,
    compute_lean_track_metrics as _phase4_compute_lean_track_metrics,
    compute_max_drawdown as _phase4_compute_max_drawdown,
    prepare_ledger_frame as _phase4_prepare_ledger_frame,
    read_ledger_artifact as _phase4_read_ledger_artifact,
    sanitize_track_token as _phase4_sanitize_track_token,
    write_grouped_bar_chart_svg as _phase4_write_grouped_bar_chart_svg,
    write_line_chart_svg as _phase4_write_line_chart_svg,
    write_phase4_target_weights_csv as _phase4_write_target_weights_csv,
)
from src.pipeline.phase4.tracking_payloads import (
    build_phase4_lean_sanity_model_report_payload as _payload_build_phase4_lean_sanity_model_report_payload,
    build_phase4_lean_sanity_model_result_payload as _payload_build_phase4_lean_sanity_model_result_payload,
    build_phase4_lean_sanity_real_report_payload as _payload_build_phase4_lean_sanity_real_report_payload,
    build_phase4_local_lean_sanity_instructions as _payload_build_phase4_local_lean_sanity_instructions,
    build_phase4_local_lean_sanity_report_payload as _payload_build_phase4_local_lean_sanity_report_payload,
    build_phase4_proxy_lean_runtime_payload as _payload_build_phase4_proxy_lean_runtime_payload,
    build_phase4_track_report_payload as _payload_build_phase4_track_report_payload,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def _resolve_friction_report_path(input_cfg: dict[str, Any]) -> Path:
    return _phase4_resolve_friction_report_path(PROJECT_ROOT, input_cfg)


def _resolve_four_track_report_path(input_cfg: dict[str, Any]) -> Path:
    return _phase4_resolve_four_track_report_path(PROJECT_ROOT, input_cfg)


def _canonicalize_model_ids(model_ids: list[Any]) -> list[str]:
    return _phase4_canonicalize_model_ids(model_ids)


def _find_existing_phase4_final_lock(
    *,
    reports_root: Path,
    start_date: str,
    end_date: str,
    model_ids: list[str],
) -> tuple[Path, dict[str, Any]] | None:
    return _phase4_find_existing_final_lock(
        reports_root=reports_root,
        start_date=start_date,
        end_date=end_date,
        model_ids=model_ids,
    )


def _enforce_phase4_single_run_lock(
    *,
    reports_root: Path,
    start_date: str,
    end_date: str,
    model_ids: list[str],
    current_git_sha: str,
    current_data_version: str,
    rerun_reason: str,
) -> None:
    _phase4_enforce_single_run_lock(
        reports_root=reports_root,
        start_date=start_date,
        end_date=end_date,
        model_ids=model_ids,
        current_git_sha=current_git_sha,
        current_data_version=current_data_version,
        rerun_reason=rerun_reason,
    )


def _resolve_phase_b_report_path(input_cfg: dict[str, Any]) -> Path:
    return _phase4_resolve_phase_b_report_path(PROJECT_ROOT, input_cfg)


def _resolve_optional_lean_result_path(input_cfg: dict[str, Any]) -> Path | None:
    return _phase4_resolve_optional_lean_result_path(PROJECT_ROOT, input_cfg)


def _resolve_artifact_path(raw_path: Any, *, base_dir: Path, label: str) -> Path:
    return _phase4_resolve_artifact_path(raw_path, base_dir=base_dir, label=label)

def _build_phase4_paper_lean_runtime_payload(
    *,
    lean_root: str,
    launcher_config: str,
    launcher_config_exists: bool,
    launcher_dll: str,
    launcher_dll_exists: bool,
    dotnet_available: bool,
    execution_mode: str,
    exec_mode: str,
) -> dict[str, Any]:
    return _payload_build_phase4_paper_lean_runtime_payload(
        lean_root=lean_root,
        launcher_config=launcher_config,
        launcher_config_exists=launcher_config_exists,
        launcher_dll=launcher_dll,
        launcher_dll_exists=launcher_dll_exists,
        dotnet_available=dotnet_available,
        execution_mode=execution_mode,
        exec_mode=exec_mode,
    )


def _build_phase4_paper_report_payload(
    *,
    manifest: dict[str, Any],
    dry_run: bool,
    phase_b_price_table: dict[str, Any],
    source_four_track_report: str,
    source_friction_report: str,
    selected_profile: dict[str, Any],
    locked_execution_params: dict[str, Any],
    paper_window: dict[str, Any],
    tracking_threshold_pct: float,
    paper_metrics: dict[str, Any],
    track_report_path: str,
    lean_runtime: dict[str, Any],
) -> dict[str, Any]:
    return _payload_build_phase4_paper_report_payload(
        manifest=manifest,
        dry_run=dry_run,
        phase_b_price_table=phase_b_price_table,
        source_four_track_report=source_four_track_report,
        source_friction_report=source_friction_report,
        selected_profile=selected_profile,
        locked_execution_params=locked_execution_params,
        paper_window=paper_window,
        tracking_threshold_pct=tracking_threshold_pct,
        paper_metrics=paper_metrics,
        track_report_path=track_report_path,
        lean_runtime=lean_runtime,
    )


def _build_phase4_paper_instructions(
    *,
    execution_mode: str,
    lean_exec_mode: str,
    model_id: str,
    k_live: int,
) -> str:
    return _payload_build_phase4_paper_instructions(
        execution_mode=execution_mode,
        lean_exec_mode=lean_exec_mode,
        model_id=model_id,
        k_live=k_live,
    )


def _build_phase4_proxy_lean_runtime_payload(
    *,
    lean_root: str,
    launcher_config: str,
    launcher_config_exists: bool,
    launcher_dll: str,
    launcher_dll_exists: bool,
    dotnet_available: bool,
    execution_mode: str,
) -> dict[str, Any]:
    return _payload_build_phase4_proxy_lean_runtime_payload(
        lean_root=lean_root,
        launcher_config=launcher_config,
        launcher_config_exists=launcher_config_exists,
        launcher_dll=launcher_dll,
        launcher_dll_exists=launcher_dll_exists,
        dotnet_available=dotnet_available,
        execution_mode=execution_mode,
    )


def _build_phase4_track_report_payload(
    *,
    manifest: dict[str, Any],
    track_id: str,
    profile: dict[str, Any],
    checkpoint_path: str,
    env_kwargs: dict[str, Any],
    use_true_lean: bool,
    n_days: int,
    total_return: float,
    cagr: float,
    annualized_volatility: float,
    sharpe: float,
    max_drawdown: float,
    avg_turnover_ratio: float,
    avg_orders_per_day: float,
    execution_failure_rate: float,
    attempted_orders: int,
    failed_orders: int,
    tracking_threshold_pct: float,
    tracking_passed: bool,
    tracking_metrics: dict[str, Any],
    artifacts: dict[str, Any],
    lean_runtime_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _payload_build_phase4_track_report_payload(
        manifest=manifest,
        track_id=track_id,
        profile=profile,
        checkpoint_path=checkpoint_path,
        env_kwargs=env_kwargs,
        use_true_lean=use_true_lean,
        n_days=n_days,
        total_return=total_return,
        cagr=cagr,
        annualized_volatility=annualized_volatility,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        avg_turnover_ratio=avg_turnover_ratio,
        avg_orders_per_day=avg_orders_per_day,
        execution_failure_rate=execution_failure_rate,
        attempted_orders=attempted_orders,
        failed_orders=failed_orders,
        tracking_threshold_pct=tracking_threshold_pct,
        tracking_passed=tracking_passed,
        tracking_metrics=tracking_metrics,
        artifacts=artifacts,
        lean_runtime_state=lean_runtime_state,
    )


def _build_phase4_local_lean_sanity_report_payload(
    *,
    manifest: dict[str, Any],
    dry_run: bool,
    threshold_pct: float,
    passed: bool,
    metrics: dict[str, Any],
    artifacts: dict[str, Any],
    lean_runtime: dict[str, Any],
) -> dict[str, Any]:
    return _payload_build_phase4_local_lean_sanity_report_payload(
        manifest=manifest,
        dry_run=dry_run,
        threshold_pct=threshold_pct,
        passed=passed,
        metrics=metrics,
        artifacts=artifacts,
        lean_runtime=lean_runtime,
    )


def _build_phase4_local_lean_sanity_instructions(
    *,
    lean_root: str,
    launcher_config: str,
) -> str:
    return _payload_build_phase4_local_lean_sanity_instructions(
        lean_root=lean_root,
        launcher_config=launcher_config,
    )


def _build_phase4_lean_sanity_model_report_payload(
    *,
    manifest: dict[str, Any],
    model_id: str,
    best_model_path: str,
    source_checkpoint_path: str | None,
    git_sha: str,
    threshold_ratio: float,
    threshold_pct: float,
    sanity_metrics: dict[str, Any],
    legacy_max_abs_tracking_error_pct: float,
    passed: bool,
    artifacts: dict[str, Any],
    track_report_path: str,
) -> dict[str, Any]:
    return _payload_build_phase4_lean_sanity_model_report_payload(
        manifest=manifest,
        model_id=model_id,
        best_model_path=best_model_path,
        source_checkpoint_path=source_checkpoint_path,
        git_sha=git_sha,
        threshold_ratio=threshold_ratio,
        threshold_pct=threshold_pct,
        sanity_metrics=sanity_metrics,
        legacy_max_abs_tracking_error_pct=legacy_max_abs_tracking_error_pct,
        passed=passed,
        artifacts=artifacts,
        track_report_path=track_report_path,
    )


def _build_phase4_lean_sanity_model_result_payload(
    *,
    track_id: str,
    model_id: str,
    variant: str,
    algorithm: str,
    best_model_path: str,
    source_checkpoint_path: str | None,
    equity_tracking_error: float,
    equity_tracking_error_pct: float,
    turnover_diff: float,
    cost_diff: float,
    passed: bool,
    sanity_report_path: str,
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    return _payload_build_phase4_lean_sanity_model_result_payload(
        track_id=track_id,
        model_id=model_id,
        variant=variant,
        algorithm=algorithm,
        best_model_path=best_model_path,
        source_checkpoint_path=source_checkpoint_path,
        equity_tracking_error=equity_tracking_error,
        equity_tracking_error_pct=equity_tracking_error_pct,
        turnover_diff=turnover_diff,
        cost_diff=cost_diff,
        passed=passed,
        sanity_report_path=sanity_report_path,
        artifacts=artifacts,
    )


def _build_phase4_lean_sanity_real_report_payload(
    *,
    manifest: dict[str, Any],
    source_best_models_report: str,
    source_best_models_run_mode: str,
    resolved_start_date: str,
    resolved_end_date: str,
    start_index: int,
    end_index: int,
    max_steps: int | None,
    threshold_ratio: float,
    threshold_pct: float,
    lean_runtime: dict[str, Any],
    models: list[dict[str, Any]],
    passed: bool,
) -> dict[str, Any]:
    return _payload_build_phase4_lean_sanity_real_report_payload(
        manifest=manifest,
        source_best_models_report=source_best_models_report,
        source_best_models_run_mode=source_best_models_run_mode,
        resolved_start_date=resolved_start_date,
        resolved_end_date=resolved_end_date,
        start_index=start_index,
        end_index=end_index,
        max_steps=max_steps,
        threshold_ratio=threshold_ratio,
        threshold_pct=threshold_pct,
        lean_runtime=lean_runtime,
        models=models,
        passed=passed,
    )


def _parse_lean_point_timestamp(raw_x: Any) -> pd.Timestamp | None:
    return _bridge_parse_lean_point_timestamp(raw_x)


def parse_lean_chart_series(result_payload: dict[str, Any]) -> dict[str, pd.DataFrame]:
    return _bridge_parse_lean_chart_series(result_payload)


def build_period_return_comparison(
    curve_df: pd.DataFrame,
    *,
    periods: list[Any] | tuple[Any, ...],
) -> list[dict[str, Any]]:
    return _phase4_build_period_return_comparison(curve_df, periods=periods)


def _prepare_ledger_frame(ledger_df: pd.DataFrame) -> pd.DataFrame:
    return _phase4_prepare_ledger_frame(ledger_df)


def _read_ledger_artifact(path: Path) -> pd.DataFrame:
    return _phase4_read_ledger_artifact(path)


def _write_line_chart_svg(
    *,
    path: Path,
    title: str,
    x_labels: list[str],
    series_payload: list[tuple[str, np.ndarray, str]],
) -> None:
    _phase4_write_line_chart_svg(
        path=path,
        title=title,
        x_labels=x_labels,
        series_payload=series_payload,
    )


def _write_grouped_bar_chart_svg(
    *,
    path: Path,
    title: str,
    labels: list[str],
    strategy_values: np.ndarray,
    benchmark_values: np.ndarray,
) -> None:
    _phase4_write_grouped_bar_chart_svg(
        path=path,
        title=title,
        labels=labels,
        strategy_values=strategy_values,
        benchmark_values=benchmark_values,
    )


def _build_phase4_production_summary_metrics(
    *,
    n_days: int,
    initial_nav: float,
    final_nav: float,
    total_return: float,
    cagr: float,
    sharpe: float,
    max_drawdown: float,
    turnover: float,
    total_fees_dollar: float,
    benchmark_total_return: float,
) -> dict[str, Any]:
    return _payload_build_phase4_production_summary_metrics(
        n_days=n_days,
        initial_nav=initial_nav,
        final_nav=final_nav,
        total_return=total_return,
        cagr=cagr,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        turnover=turnover,
        total_fees_dollar=total_fees_dollar,
        benchmark_total_return=benchmark_total_return,
    )


def _build_phase4_local_production_summary_metrics(
    *,
    n_days: int,
    initial_nav: float,
    final_nav: float,
    total_return: float,
    benchmark_total_return: float,
    cagr: float,
    annualized_volatility: float,
    sharpe: float,
    max_drawdown: float,
) -> dict[str, Any]:
    return _payload_build_phase4_local_production_summary_metrics(
        n_days=n_days,
        initial_nav=initial_nav,
        final_nav=final_nav,
        total_return=total_return,
        benchmark_total_return=benchmark_total_return,
        cagr=cagr,
        annualized_volatility=annualized_volatility,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
    )


def _build_phase4_production_turnover_stats(
    *,
    trade_count: int,
    avg_cash_weight: float,
    costs_summary: dict[str, Any],
    benchmark_source: str,
) -> dict[str, Any]:
    return _payload_build_phase4_production_turnover_stats(
        trade_count=trade_count,
        avg_cash_weight=avg_cash_weight,
        costs_summary=costs_summary,
        benchmark_source=benchmark_source,
    )


def _build_phase4_local_production_turnover_stats(
    *,
    total_turnover_dollar: float,
    total_fees_dollar: float,
    avg_turnover_ratio: float,
    p95_turnover_ratio: float,
    avg_daily_fee_bps: float,
    friction_loss_pct_nav: float,
    execution_drag_dollar: float,
    execution_drag_pct: float,
) -> dict[str, Any]:
    return _payload_build_phase4_local_production_turnover_stats(
        total_turnover_dollar=total_turnover_dollar,
        total_fees_dollar=total_fees_dollar,
        avg_turnover_ratio=avg_turnover_ratio,
        p95_turnover_ratio=p95_turnover_ratio,
        avg_daily_fee_bps=avg_daily_fee_bps,
        friction_loss_pct_nav=friction_loss_pct_nav,
        execution_drag_dollar=execution_drag_dollar,
        execution_drag_pct=execution_drag_pct,
    )


def _build_phase4_production_artifacts_payload(
    *,
    equity_curve_csv: str,
    period_comparison_csv: str,
    turnover_summary_csv: str,
    equity_curve_svg: str,
    period_comparison_svg: str,
) -> dict[str, Any]:
    return _payload_build_phase4_production_artifacts_payload(
        equity_curve_csv=equity_curve_csv,
        period_comparison_csv=period_comparison_csv,
        turnover_summary_csv=turnover_summary_csv,
        equity_curve_svg=equity_curve_svg,
        period_comparison_svg=period_comparison_svg,
    )


def _build_phase4_lean_chart_points_payload(
    *,
    strategy_points: int,
    benchmark_points: int,
) -> dict[str, Any]:
    return _payload_build_phase4_lean_chart_points_payload(
        strategy_points=strategy_points,
        benchmark_points=benchmark_points,
    )


def _build_phase4_production_report_payload(
    *,
    manifest: dict[str, Any],
    source_four_track_report: str,
    source_lean_ledger: str,
    source_lean_result_json: str | None,
    benchmark_source: str,
    source_lean_execution_mode: str | None,
    summary_metrics: dict[str, Any],
    turnover_stats: dict[str, Any],
    period_comparison: list[dict[str, Any]],
    artifacts: dict[str, Any],
    lean_chart_points: dict[str, Any],
) -> dict[str, Any]:
    return _payload_build_phase4_production_report_payload(
        manifest=manifest,
        source_four_track_report=source_four_track_report,
        source_lean_ledger=source_lean_ledger,
        source_lean_result_json=source_lean_result_json,
        benchmark_source=benchmark_source,
        source_lean_execution_mode=source_lean_execution_mode,
        summary_metrics=summary_metrics,
        turnover_stats=turnover_stats,
        period_comparison=period_comparison,
        artifacts=artifacts,
        lean_chart_points=lean_chart_points,
    )


def _build_phase4_local_production_report_payload(
    *,
    manifest: dict[str, Any],
    dry_run: bool,
    source_phase_b_report: str,
    source_track_report: str,
    source_lean_ledger: str,
    source_local_ledger: str,
    source_lean_result_json: str | None,
    strategy_source: str,
    benchmark_mode: str,
    benchmark_source: str,
    summary_metrics: dict[str, Any],
    turnover_stats: dict[str, Any],
    period_comparison: list[dict[str, Any]],
    artifacts: dict[str, Any],
    phase_b_metrics: dict[str, Any],
    track_metrics: dict[str, Any],
    lean_chart_points: dict[str, Any],
) -> dict[str, Any]:
    return _payload_build_phase4_local_production_report_payload(
        manifest=manifest,
        dry_run=dry_run,
        source_phase_b_report=source_phase_b_report,
        source_track_report=source_track_report,
        source_lean_ledger=source_lean_ledger,
        source_local_ledger=source_local_ledger,
        source_lean_result_json=source_lean_result_json,
        strategy_source=strategy_source,
        benchmark_mode=benchmark_mode,
        benchmark_source=benchmark_source,
        summary_metrics=summary_metrics,
        turnover_stats=turnover_stats,
        period_comparison=period_comparison,
        artifacts=artifacts,
        phase_b_metrics=phase_b_metrics,
        track_metrics=track_metrics,
        lean_chart_points=lean_chart_points,
    )


def _build_phase4_production_markdown_lines(
    *,
    source_four_track_report: str,
    source_lean_ledger: str,
    source_lean_result_json: str | None,
    benchmark_source: str,
    summary_metrics: dict[str, Any],
    equity_curve_svg: str,
    period_svg: str,
    equity_curve_csv: str,
    turnover_csv: str,
) -> list[str]:
    return _payload_build_phase4_production_markdown_lines(
        source_four_track_report=source_four_track_report,
        source_lean_ledger=source_lean_ledger,
        source_lean_result_json=source_lean_result_json,
        benchmark_source=benchmark_source,
        summary_metrics=summary_metrics,
        equity_curve_svg=equity_curve_svg,
        period_svg=period_svg,
        equity_curve_csv=equity_curve_csv,
        turnover_csv=turnover_csv,
    )


def _build_phase4_local_production_markdown_lines(
    *,
    source_phase_b_report: str,
    source_track_report: str,
    strategy_source: str,
    benchmark_source: str,
    summary_metrics: dict[str, Any],
    turnover_stats: dict[str, Any],
    equity_curve_svg: str,
    period_svg: str,
    equity_curve_csv: str,
    turnover_csv: str,
) -> list[str]:
    return _payload_build_phase4_local_production_markdown_lines(
        source_phase_b_report=source_phase_b_report,
        source_track_report=source_track_report,
        strategy_source=strategy_source,
        benchmark_source=benchmark_source,
        summary_metrics=summary_metrics,
        turnover_stats=turnover_stats,
        equity_curve_svg=equity_curve_svg,
        period_svg=period_svg,
        equity_curve_csv=equity_curve_csv,
        turnover_csv=turnover_csv,
    )


def _build_phase4_friction_per_model_results(
    results: list[Any],
) -> list[dict[str, Any]]:
    return _payload_build_phase4_friction_per_model_results(results)


def _build_phase4_friction_report_payload(
    *,
    manifest: dict[str, Any],
    dry_run: bool,
    source_best_models_report: str,
    start_date: str,
    end_date: str,
    start_index: int,
    end_index: int,
    max_steps: int | None,
    order_weight: float,
    failure_weight: float,
    candidate_grid_size: int,
    model_profiles: list[dict[str, Any]],
    best_candidate: dict[str, Any],
    aggregate_results: list[dict[str, Any]],
    per_model_results: list[dict[str, Any]],
) -> dict[str, Any]:
    return _payload_build_phase4_friction_report_payload(
        manifest=manifest,
        dry_run=dry_run,
        source_best_models_report=source_best_models_report,
        start_date=start_date,
        end_date=end_date,
        start_index=start_index,
        end_index=end_index,
        max_steps=max_steps,
        order_weight=order_weight,
        failure_weight=failure_weight,
        candidate_grid_size=candidate_grid_size,
        model_profiles=model_profiles,
        best_candidate=best_candidate,
        aggregate_results=aggregate_results,
        per_model_results=per_model_results,
    )


def _build_phase4_friction_real_per_trial_results(
    results: list[Any],
    *,
    row_decorator: Callable[[dict[str, Any], Any], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    return _payload_build_phase4_friction_real_per_trial_results(
        results,
        row_decorator=row_decorator,
    )


def _build_phase4_friction_real_report_payload(
    *,
    manifest: dict[str, Any],
    report_runtime: dict[str, Any],
    alignment_registry_path: str,
    source_best_models_report: str,
    source_best_models_run_mode: str,
    cv_folds_path: str,
    friction_grid_path: str,
    validation_folds: list[dict[str, Any]],
    order_weight: float,
    failure_weight: float,
    candidate_grid_size: int,
    model_profiles: list[dict[str, Any]],
    best_candidate: dict[str, Any],
    aggregate_results: list[dict[str, Any]],
    per_trial_results: list[dict[str, Any]],
) -> dict[str, Any]:
    return _payload_build_phase4_friction_real_report_payload(
        manifest=manifest,
        report_runtime=report_runtime,
        alignment_registry_path=alignment_registry_path,
        source_best_models_report=source_best_models_report,
        source_best_models_run_mode=source_best_models_run_mode,
        cv_folds_path=cv_folds_path,
        friction_grid_path=friction_grid_path,
        validation_folds=validation_folds,
        order_weight=order_weight,
        failure_weight=failure_weight,
        candidate_grid_size=candidate_grid_size,
        model_profiles=model_profiles,
        best_candidate=best_candidate,
        aggregate_results=aggregate_results,
        per_trial_results=per_trial_results,
    )


def _build_phase4_four_track_tracks_payload(
    results: list[Any],
    *,
    track_profiles: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return _payload_build_phase4_four_track_tracks_payload(
        results,
        track_profiles=track_profiles,
    )


def _build_phase4_four_track_leaderboard_payload(
    leaderboard: list[Any],
) -> list[dict[str, Any]]:
    return _payload_build_phase4_four_track_leaderboard_payload(leaderboard)


def _build_phase4_four_track_report_payload(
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
    return _payload_build_phase4_four_track_report_payload(
        manifest=manifest,
        dry_run=dry_run,
        source_best_models_report=source_best_models_report,
        source_friction_report=source_friction_report,
        requested_start_date=requested_start_date,
        requested_end_date=requested_end_date,
        resolved_start_date=resolved_start_date,
        resolved_end_date=resolved_end_date,
        start_index=start_index,
        end_index=end_index,
        max_steps=max_steps,
        locked_execution_params=locked_execution_params,
        tracking_threshold_pct=tracking_threshold_pct,
        lean_runtime=lean_runtime,
        tracks=tracks,
        leaderboard=leaderboard,
    )


def _build_phase4_four_track_real_tracking_error_row(
    item: Any,
    *,
    flag: str,
) -> dict[str, Any]:
    return _payload_build_phase4_four_track_real_tracking_error_row(
        item,
        flag=flag,
    )


def _build_phase4_four_track_real_rank_rows(
    results: list[Any],
    *,
    lean_metrics_by_track: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return _payload_build_phase4_four_track_real_rank_rows(
        results,
        lean_metrics_by_track=lean_metrics_by_track,
    )


def _build_phase4_four_track_real_tracks_payload(
    results: list[Any],
    *,
    track_profiles: dict[str, dict[str, Any]],
    lean_metrics_by_track: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return _payload_build_phase4_four_track_real_tracks_payload(
        results,
        track_profiles=track_profiles,
        lean_metrics_by_track=lean_metrics_by_track,
    )


def _build_phase4_ranked_leaderboard_payload(
    ranked_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return _payload_build_phase4_ranked_leaderboard_payload(ranked_rows)


def _build_phase4_four_track_real_report_payload(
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
    return _payload_build_phase4_four_track_real_report_payload(
        manifest=manifest,
        source_best_models_report=source_best_models_report,
        source_best_models_run_mode=source_best_models_run_mode,
        source_friction_report=source_friction_report,
        source_friction_run_mode=source_friction_run_mode,
        requested_start_date=requested_start_date,
        requested_end_date=requested_end_date,
        resolved_start_date=resolved_start_date,
        resolved_end_date=resolved_end_date,
        start_index=start_index,
        end_index=end_index,
        max_steps=max_steps,
        warning_threshold_pct=warning_threshold_pct,
        veto_threshold_pct=veto_threshold_pct,
        model_ids=model_ids,
        git_sha=git_sha,
        k_live=k_live,
        band_weight=band_weight,
        band_notional=band_notional,
        min_weight=min_weight,
        min_trade_notional=min_trade_notional,
        locked_execution_params=locked_execution_params,
        lean_runtime=lean_runtime,
        tracks=tracks,
        leaderboard=leaderboard,
        tracking_error_diagnostics=tracking_error_diagnostics,
        best_track_id=best_track_id,
        tracking_error_flag=tracking_error_flag,
        period_comparison=period_comparison,
        artifacts=artifacts,
        source_lean_ledger=source_lean_ledger,
        source_local_ledger=source_local_ledger,
    )


def _build_phase4_final_lock_payload(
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
) -> dict[str, Any]:
    return _payload_build_phase4_final_lock_payload(
        run_id=run_id,
        run_dir=run_dir,
        track_report_path=track_report_path,
        start_date=start_date,
        end_date=end_date,
        model_ids=model_ids,
        git_sha=git_sha,
        data_version=data_version,
        k_live=k_live,
        band_weight=band_weight,
        band_notional=band_notional,
        min_weight=min_weight,
        min_trade_notional=min_trade_notional,
        rerun_reason=rerun_reason,
    )


def _compute_max_drawdown(nav_series: np.ndarray) -> float:
    return _phase4_compute_max_drawdown(nav_series)


def _sanitize_track_token(value: str) -> str:
    return _phase4_sanitize_track_token(value)


def _write_phase4_target_weights_csv(
    *,
    path: Path,
    local_steps: list[Any],
    tickers: list[str],
) -> None:
    _phase4_write_target_weights_csv(
        path=path,
        local_steps=local_steps,
        tickers=tickers,
    )


def _build_phase4_weights_replay_algorithm_source() -> str:
    return _bridge_build_phase4_weights_replay_algorithm_source()


def _resolve_lean_results_dir(
    *,
    runtime_state: dict[str, Any],
    track_dir: Path,
) -> Path:
    return _bridge_resolve_lean_results_dir(
        project_root=PROJECT_ROOT,
        runtime_state=runtime_state,
        track_dir=track_dir,
    )


def _resolve_lean_data_dir(
    *,
    runtime_state: dict[str, Any],
    lean_cfg: dict[str, Any],
) -> Path:
    return _bridge_resolve_lean_data_dir(
        project_root=PROJECT_ROOT,
        runtime_state=runtime_state,
        lean_cfg=lean_cfg,
    )


def _build_phase4_lean_launcher_config_payload(
    *,
    algorithm_id: str,
    algorithm_path: Path,
    data_dir: Path,
    results_dir: Path,
    weights_path: Path,
    tickers: list[str],
    start_date: str,
    end_date: str,
    initial_cash: float,
    benchmark: str,
    python_venv: str | None,
) -> dict[str, Any]:
    return _bridge_build_phase4_lean_launcher_config_payload(
        project_root=PROJECT_ROOT,
        algorithm_id=algorithm_id,
        algorithm_path=algorithm_path,
        data_dir=data_dir,
        results_dir=results_dir,
        weights_path=weights_path,
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        initial_cash=initial_cash,
        benchmark=benchmark,
        python_venv=python_venv,
    )


def _load_lean_result_payload(
    *,
    results_dir: Path,
    algorithm_id: str,
) -> tuple[Path, dict[str, Any]]:
    return _bridge_load_lean_result_payload(
        results_dir=results_dir,
        algorithm_id=algorithm_id,
    )


def _load_lean_order_events(
    *,
    results_dir: Path,
    algorithm_id: str,
) -> list[dict[str, Any]]:
    return _bridge_load_lean_order_events(
        results_dir=results_dir,
        algorithm_id=algorithm_id,
    )


def _summarize_lean_order_events(
    order_events: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    return _bridge_summarize_lean_order_events(order_events)


def _build_lean_rows_from_result_payload(
    *,
    local_steps: list[Any],
    result_payload: dict[str, Any],
    initial_cash: float,
    order_event_summary: dict[str, dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    return _bridge_build_lean_rows_from_result_payload(
        local_steps=local_steps,
        result_payload=result_payload,
        initial_cash=initial_cash,
        order_event_summary=order_event_summary,
    )


def _run_true_lean_launcher_backtest(
    *,
    track_id: str,
    track_dir: Path,
    runtime_state: dict[str, Any],
    lean_cfg: dict[str, Any],
    local_steps: list[Any],
    tickers: list[str],
    initial_cash: float,
) -> tuple[list[dict[str, Any]], Path]:
    return _bridge_run_true_lean_launcher_backtest(
        project_root=PROJECT_ROOT,
        track_id=track_id,
        track_dir=track_dir,
        runtime_state=runtime_state,
        lean_cfg=lean_cfg,
        local_steps=local_steps,
        tickers=tickers,
        initial_cash=initial_cash,
    )

def _build_lean_runtime_state(
    lean_cfg: dict[str, Any],
    *,
    execution_mode: str,
) -> dict[str, Any]:
    return _bridge_build_lean_runtime_state(
        project_root=PROJECT_ROOT,
        lean_cfg=lean_cfg,
        execution_mode=execution_mode,
    )


def _assert_real_lean_runtime_available(
    *,
    lean_cfg: dict[str, Any],
    stage_name: str,
) -> dict[str, Any]:
    return _bridge_assert_real_lean_runtime_available(
        project_root=PROJECT_ROOT,
        lean_cfg=lean_cfg,
        stage_name=stage_name,
    )


def _assert_real_stage_no_proxy_backend(
    *,
    stage_name: str,
    execution_mode: str,
) -> None:
    _bridge_assert_real_stage_no_proxy_backend(
        stage_name=stage_name,
        execution_mode=execution_mode,
    )


def _compute_lean_sanity_real_metrics(
    *,
    local_ledger: pd.DataFrame,
    lean_ledger: pd.DataFrame,
) -> dict[str, float]:
    return _phase4_compute_lean_sanity_real_metrics(
        local_ledger=local_ledger,
        lean_ledger=lean_ledger,
    )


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
    periods: list[Any] | tuple[Any, ...],
) -> dict[str, Any]:
    return _phase4_build_four_track_blind_artifacts(
        run_dir=run_dir,
        best_track_report_path=best_track_report_path,
        periods=periods,
    )
