from __future__ import annotations

"""Phase 2/3 trial-registry and leaderboard payload builders."""

import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.pipeline.model_runtime_helpers import (
    _is_diffusion_algorithm,
    _normalize_algorithm_name,
)
from src.pipeline.phase3.common_helpers import (
    _as_list,
    _load_json_payload,
    _phase3_trial_spec_path,
    _phase3_trial_state_path,
    _phase3_trial_summary_path,
    _resolve_first_numeric,
    _serialize_optional_path,
    _to_optional_int,
    _to_optional_str,
)
from src.pipeline.phase3.promotion_helpers import (
    _passes_promotion_hard_filters,
    _phase3_default_scale_center_payload,
    _resolve_phase3_trial_status_semantic,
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
    diffusion_schedule = dict(diffusion_schedule_state or {})
    schedule_disposition_by_trial_key = {
        str(key): str(value)
        for key, value in dict(diffusion_schedule.get("trial_schedule_disposition_by_key", {})).items()
        if str(key).strip()
    }
    schedule_reason_by_trial_key = {
        str(key): str(value)
        for key, value in dict(diffusion_schedule.get("trial_schedule_reason_by_key", {})).items()
        if str(key).strip()
    }
    retryable_failed_trial_keys = {
        str(key)
        for key in _as_list(diffusion_schedule.get("retryable_failed_trial_keys", []))
        if str(key).strip()
    }
    records: list[dict[str, Any]] = []
    status_summary: dict[str, int] = {}
    status_summary_by_algorithm_group: dict[str, dict[str, int]] = {
        "sb3": {},
        "diffusion": {},
    }
    for item in planned_trials:
        trial_dir = Path(str(item["trial_dir"]))
        state = _load_json_payload(_phase3_trial_state_path(trial_dir))
        state_payload = dict(state) if isinstance(state, dict) else {}
        trial_key = str(item["trial_key"])
        algorithm_group = str(item["algorithm_group"])
        schedule_disposition = schedule_disposition_by_trial_key.get(
            trial_key,
            _to_optional_str(dict(state_payload.get("progressive_schedule", {}) or {}).get("disposition")),
        )
        retryable_failure = bool(
            trial_key in retryable_failed_trial_keys
            or dict(state_payload.get("progressive_schedule", {}) or {}).get("retryable_failure", False)
        )
        status_semantic = str(
            state_payload.get(
                "status_semantic",
                _resolve_phase3_trial_status_semantic(
                    status=state_payload.get("status", "pending"),
                    algorithm_group=algorithm_group,
                    schedule_disposition=schedule_disposition,
                    retryable_failure=retryable_failure,
                ),
            ),
        )
        record = {
            "trial_key": trial_key,
            "baseline_variant": str(item["variant"]),
            "algorithm": str(item["algorithm"]),
            "algorithm_group": algorithm_group,
            "seed": int(item["seed"]),
            "structural_id": int(item["structural_id"]),
            "logit_scale": float(item["logit_scale"]),
            "cash_scale": float(item["cash_scale"]),
            "topk": item["topk"],
            "scale_source": str(item.get("scale_source", scale_source or "unknown")),
            "default_scale_center": copy.deepcopy(
                item.get(
                    "default_scale_center",
                    _phase3_default_scale_center_payload(
                        logit_scale=default_logit_scale,
                        cash_scale=default_cash_scale,
                    ),
                ),
            ),
            "temporal": copy.deepcopy(dict(item["temporal"])),
            "mixer": copy.deepcopy(dict(item["mixer"])),
            "mapping": copy.deepcopy(dict(item["mapping"])),
            "env": copy.deepcopy(dict(item["env"])),
            "trial_dir": str(trial_dir),
            "trial_spec_path": str(_phase3_trial_spec_path(trial_dir)),
            "trial_state_path": str(_phase3_trial_state_path(trial_dir)),
            "trial_summary_path": str(_phase3_trial_summary_path(trial_dir)),
            "checkpoint_path": state_payload.get("checkpoint_path"),
            "deploy_status": dict(state_payload.get("deploy", {}) or {}).get("status"),
            "checkpoint_expected": bool(
                dict(state_payload.get("artifact_policy", {}) or {}).get("checkpoint_expected", True)
            ),
            "checkpoint_generated": bool(
                dict(state_payload.get("artifact_policy", {}) or {}).get("checkpoint_generated", False)
            ),
            "artifact_policy": copy.deepcopy(dict(state_payload.get("artifact_policy", {}) or {})),
            "group_key": state_payload.get(
                "group_key",
                f"{item['variant']}::{_normalize_algorithm_name(str(item['algorithm']))}",
            ),
            "status": str(state_payload.get("status", "pending")),
            "status_semantic": status_semantic,
            "last_error": state_payload.get("last_error"),
            "failure_type": state_payload.get("failure_type"),
            "failure_stage": state_payload.get("failure_stage"),
            "failure_context": copy.deepcopy(dict(state_payload.get("failure_context", {}) or {})),
            "retry": copy.deepcopy(dict(state_payload.get("retry", {}) or {})),
            "repair": copy.deepcopy(dict(state_payload.get("repair", {}) or {})),
            "oom_fallback": copy.deepcopy(dict(state_payload.get("oom_fallback", {}) or {})),
            "progressive_schedule": {
                **copy.deepcopy(dict(state_payload.get("progressive_schedule", {}) or {})),
                "disposition": schedule_disposition,
                "reason": schedule_reason_by_trial_key.get(
                    trial_key,
                    _to_optional_str(dict(state_payload.get("progressive_schedule", {}) or {}).get("reason")),
                ),
                "retryable_failure": bool(retryable_failure),
                "status_semantic": status_semantic,
            },
            "folds": copy.deepcopy(dict(state_payload.get("folds", {}))),
        }
        records.append(record)
        status_summary[status_semantic] = int(status_summary.get(status_semantic, 0) + 1)
        group_summary = status_summary_by_algorithm_group.setdefault(algorithm_group, {})
        group_summary[status_semantic] = int(group_summary.get(status_semantic, 0) + 1)
    return {
        "manifest_version": 1,
        "run_id": str(run_id),
        "stage_name": str(stage_name),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "trial_parallel": {
            "sb3": int(trial_parallel["sb3"]),
            "diffusion": int(trial_parallel["diffusion"]),
        },
        "scale_source": None if scale_source is None else str(scale_source),
        "default_scale_center": _phase3_default_scale_center_payload(
            logit_scale=default_logit_scale,
            cash_scale=default_cash_scale,
        ),
        "status_summary": status_summary,
        "status_summary_by_algorithm_group": status_summary_by_algorithm_group,
        "records": records,
    }


def _build_phase3_leaderboard_rows(
    *,
    report_trials: list[dict[str, Any]],
    runtime_mode: str,
    stage1_hard_filters: Any,
    real_hard_filters: Any,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    group_counts: dict[str, int] = {"diffusion": 0, "non_diffusion": 0}

    for overall_rank, item in enumerate(report_trials, start=1):
        algorithm = str(item["algorithm"])
        group = "diffusion" if _is_diffusion_algorithm(algorithm) else "non_diffusion"
        group_counts[group] = int(group_counts.get(group, 0)) + 1
        metrics_agg = dict(item.get("metrics_agg", {}))
        total_return = float(item.get("total_return", metrics_agg.get("total_return_mean", 0.0)))
        passed_stage1, stage1_reason = _passes_promotion_hard_filters(
            identifier=(
                f"{item.get('variant', '')}/{algorithm}/"
                f"seed{int(item.get('seed', 0))}/sid{int(item.get('structural_id', 0))}"
            ),
            runtime_mode=runtime_mode,
            hard_filters=stage1_hard_filters,
            total_return=total_return,
            metrics_agg=metrics_agg,
            payload=item,
        )
        passed_real, real_reason = _passes_promotion_hard_filters(
            identifier=(
                f"{item.get('variant', '')}/{algorithm}/"
                f"seed{int(item.get('seed', 0))}/sid{int(item.get('structural_id', 0))}"
            ),
            runtime_mode=runtime_mode,
            hard_filters=real_hard_filters,
            total_return=total_return,
            metrics_agg=metrics_agg,
            payload=item,
        )
        rows.append(
            {
                "overall_rank": overall_rank,
                "group_rank": group_counts[group],
                "group": group,
                "variant": str(item["variant"]),
                "algorithm": algorithm,
                "seed": int(item["seed"]),
                "structural_id": int(item["structural_id"]),
                "val_score": float(item.get("val_score", float("inf"))),
                "val_sharpe": float(item.get("val_sharpe", 0.0)),
                "total_return": total_return,
                "max_drawdown_mean": _resolve_first_numeric(
                    metrics_agg.get("max_drawdown_mean"),
                    metrics_agg.get("max_drawdown"),
                ),
                "turnover_mean": _resolve_first_numeric(
                    metrics_agg.get("turnover_mean"),
                    metrics_agg.get("turnover"),
                    metrics_agg.get("avg_turnover_ratio"),
                    metrics_agg.get("mean_turnover_ratio"),
                ),
                "n_folds": _to_optional_int(metrics_agg.get("n_folds")),
                "logit_scale": float(item.get("logit_scale", 5.0)),
                "cash_scale": float(item.get("cash_scale", 1.0)),
                "topk": _to_optional_int(item.get("topk")),
                "encoder_key": str(item.get("encoder_key", "")),
                "mixer_key": str(item.get("mixer_key", "")),
                "algo_key": str(item.get("algo_key", "")),
                "alignment_tier": str(item.get("alignment_tier", "")),
                "passes_stage1_hard_filters": bool(passed_stage1),
                "passes_real_hard_filters": bool(passed_real),
                "stage1_rejection_reason": stage1_reason,
                "real_rejection_reason": real_reason,
                "checkpoint_path": _serialize_optional_path(item.get("checkpoint_path")),
            },
        )
    return rows
