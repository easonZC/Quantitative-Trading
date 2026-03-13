from __future__ import annotations

"""Phase 3 runtime/report payload builders."""

from pathlib import Path
from typing import Any

from src.pipeline.phase3.active_state_payloads import (
    _build_phase3_active_baseline_payload as _build_phase3_active_baseline_payload_impl,
)
from src.pipeline.phase3.scale_payloads import (
    _build_phase3_pinned_scale_summary as _build_phase3_pinned_scale_summary_impl,
    _build_phase3_scale_probe_summary as _build_phase3_scale_probe_summary_impl,
)
from src.pipeline.phase3.structural_payloads import (
    _build_phase3_stage1_structural_specs_payload as _build_phase3_stage1_structural_specs_payload_impl,
)
from src.pipeline.phase3.trial_registry_payloads import (
    _build_phase3_leaderboard_rows as _build_phase3_leaderboard_rows_impl,
    _build_phase3_trial_registry_payload as _build_phase3_trial_registry_payload_impl,
)


def _build_phase3_active_baseline_payload(
    *,
    baseline_report: dict[str, Any],
    source_baseline_report: Path,
) -> dict[str, Any]:
    return _build_phase3_active_baseline_payload_impl(
        baseline_report=baseline_report,
        source_baseline_report=source_baseline_report,
    )


def _build_phase3_stage1_structural_specs_payload(
    *,
    run_id: str,
    selected_baselines: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    search_cfg: dict[str, Any],
    env_cfg: dict[str, Any],
    scale_source: str,
    default_logit_scale: float | None,
    default_cash_scale: float | None,
    dry_run: bool,
    seed: int,
) -> dict[str, Any]:
    return _build_phase3_stage1_structural_specs_payload_impl(
        run_id=run_id,
        selected_baselines=selected_baselines,
        model_cfg=model_cfg,
        search_cfg=search_cfg,
        env_cfg=env_cfg,
        scale_source=scale_source,
        default_logit_scale=default_logit_scale,
        default_cash_scale=default_cash_scale,
        dry_run=dry_run,
        seed=seed,
    )


def _build_phase3_trial_registry_payload(
    *,
    run_id: str,
    stage_name: str,
    trial_parallel: dict[str, int],
    planned_trials: list[dict[str, Any]],
    scale_source: str | None = None,
    default_logit_scale: float | None = None,
    default_cash_scale: float | None = None,
    diffusion_schedule_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _build_phase3_trial_registry_payload_impl(
        run_id=run_id,
        stage_name=stage_name,
        trial_parallel=trial_parallel,
        planned_trials=planned_trials,
        scale_source=scale_source,
        default_logit_scale=default_logit_scale,
        default_cash_scale=default_cash_scale,
        diffusion_schedule_state=diffusion_schedule_state,
    )


def _build_phase3_leaderboard_rows(
    *,
    report_trials: list[dict[str, Any]],
    runtime_mode: str,
    stage1_hard_filters: Any,
    real_hard_filters: Any,
) -> list[dict[str, Any]]:
    return _build_phase3_leaderboard_rows_impl(
        report_trials=report_trials,
        runtime_mode=runtime_mode,
        stage1_hard_filters=stage1_hard_filters,
        real_hard_filters=real_hard_filters,
    )


def _build_phase3_pinned_scale_summary(
    *,
    logit_scale: float,
    cash_scale: float,
    stage_name: str,
) -> dict[str, Any]:
    return _build_phase3_pinned_scale_summary_impl(
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        stage_name=stage_name,
    )


def _build_phase3_scale_probe_summary(
    *,
    scale_probe_results: list[Any],
    winner_method: str,
    std_penalty: float,
) -> dict[str, Any]:
    return _build_phase3_scale_probe_summary_impl(
        scale_probe_results=scale_probe_results,
        winner_method=winner_method,
        std_penalty=std_penalty,
    )
