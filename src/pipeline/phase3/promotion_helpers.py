from __future__ import annotations

"""Phase 2/3 promotion and leaderboard-oriented helpers."""

from typing import Any

from src.pipeline.config_loading_helpers import _load_config
from src.pipeline.model_runtime_helpers import (
    _normalize_algorithm_name,
    _parse_variant_signature,
)
from src.pipeline.phase3.common_helpers import (
    _as_list,
    _normalize_phase3_trial_status,
    _resolve_first_numeric,
)


def _resolve_phase3_trial_status_semantic(
    *,
    status: Any,
    algorithm_group: str,
    schedule_disposition: str | None = None,
    retryable_failure: bool = False,
) -> str:
    normalized_status = _normalize_phase3_trial_status(status)
    if str(algorithm_group) != "diffusion":
        return normalized_status
    if normalized_status == "failed" and bool(retryable_failure):
        return "failed_retryable"
    if normalized_status in {"done", "failed", "pruned", "running"}:
        return normalized_status
    if schedule_disposition == "scheduled":
        return "pending_scheduled"
    if schedule_disposition == "unscheduled":
        return "pending_unscheduled"
    if schedule_disposition == "dropped":
        return "dropped_by_progressive_schedule"
    return normalized_status


def _phase3_default_scale_center_payload(
    *,
    logit_scale: float | None,
    cash_scale: float | None,
) -> dict[str, float | None]:
    return {
        "logit_scale": None if logit_scale is None else float(logit_scale),
        "cash_scale": None if cash_scale is None else float(cash_scale),
    }


def _resolve_phase3_active_baseline_selection_defaults() -> tuple[int, bool]:
    try:
        active_cfg = _load_config("conf/train/structural_auto_iteration_real.yaml")
        auto_cfg = dict(active_cfg.get("auto_iteration", {}))
        top_architectures = max(1, int(auto_cfg.get("top_architectures", 3)))
        enforce_family_coverage = bool(auto_cfg.get("enforce_temporal_family_coverage", True))
        return top_architectures, enforce_family_coverage
    except Exception:
        return 3, True


def _select_baselines_with_temporal_family_coverage(
    baseline_ranked: list[dict[str, Any]],
    *,
    top_architectures: int,
) -> list[dict[str, Any]]:
    if not baseline_ranked:
        raise ValueError("baseline_ranked cannot be empty.")

    max_pick = max(1, min(int(top_architectures), len(baseline_ranked)))
    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()
    family_to_idx: dict[str, int] = {}

    for idx, item in enumerate(baseline_ranked):
        variant_name = str(item.get("variant", ""))
        temporal, _, _ = _parse_variant_signature(variant_name)
        if temporal in family_to_idx:
            continue
        family_to_idx[temporal] = idx

    required_families = sorted(family_to_idx.keys())
    if max_pick < len(required_families):
        raise ValueError(
            "auto_iteration.top_architectures is smaller than the number of temporal families; "
            f"need >= {len(required_families)} to ensure family coverage, got {max_pick}.",
        )

    for temporal in required_families:
        idx = int(family_to_idx[temporal])
        selected.append(baseline_ranked[idx])
        selected_ids.add(idx)

    for idx, item in enumerate(baseline_ranked):
        if len(selected) >= max_pick:
            break
        if idx in selected_ids:
            continue
        selected.append(item)

    return selected[:max_pick]


def _passes_promotion_hard_filters(
    *,
    identifier: str,
    runtime_mode: str,
    hard_filters: Any,
    total_return: Any,
    metrics_agg: dict[str, Any] | None,
    payload: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    if not hard_filters.applies_to(runtime_mode):
        return True, None

    normalized_metrics = dict(metrics_agg or {})
    normalized_payload = dict(payload or {})
    resolved_total_return = _resolve_first_numeric(
        normalized_metrics.get("total_return_mean"),
        normalized_payload.get("total_return"),
        total_return,
    )
    resolved_max_drawdown = _resolve_first_numeric(
        normalized_metrics.get("max_drawdown_mean"),
        normalized_metrics.get("max_drawdown"),
        normalized_payload.get("max_drawdown"),
        normalized_payload.get("mdd"),
    )
    resolved_turnover = _resolve_first_numeric(
        normalized_metrics.get("turnover_mean"),
        normalized_metrics.get("turnover"),
        normalized_metrics.get("avg_turnover_ratio"),
        normalized_metrics.get("mean_turnover_ratio"),
        normalized_payload.get("turnover"),
        normalized_payload.get("avg_turnover_ratio"),
        normalized_payload.get("mean_turnover_ratio"),
    )

    violations: list[str] = []
    if resolved_total_return is None:
        violations.append("missing total_return")
    elif resolved_total_return < hard_filters.min_total_return:
        violations.append(
            f"total_return={resolved_total_return:.6f} < min_total_return={hard_filters.min_total_return:.6f}",
        )

    if resolved_max_drawdown is None:
        violations.append("missing max_drawdown")
    elif resolved_max_drawdown > hard_filters.max_drawdown_limit:
        violations.append(
            f"max_drawdown={resolved_max_drawdown:.6f} > max_drawdown_limit={hard_filters.max_drawdown_limit:.6f}",
        )

    if resolved_turnover is None:
        violations.append("missing turnover")
    elif resolved_turnover > hard_filters.max_turnover_limit:
        violations.append(
            f"turnover={resolved_turnover:.6f} > max_turnover_limit={hard_filters.max_turnover_limit:.6f}",
        )

    if not violations:
        return True, None
    return False, f"{identifier}: {'; '.join(violations)}"


def _parse_rl_candidate_group(
    raw_group: Any,
    *,
    group_name: str,
) -> list[dict[str, str]]:
    entries = _as_list(raw_group)
    if not entries:
        raise ValueError(f"RL candidate group is empty: {group_name}")

    parsed: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw_entry in entries:
        if isinstance(raw_entry, dict):
            key_raw = raw_entry.get("key")
            status_raw = raw_entry.get("status", "implemented")
        else:
            key_raw = raw_entry
            status_raw = "implemented"
        if key_raw is None:
            raise ValueError(f"RL candidate entry missing key in group: {group_name}")

        key = _normalize_algorithm_name(str(key_raw))
        status = str(status_raw).strip().lower()
        if not key:
            raise ValueError(f"RL candidate key must be non-empty in group: {group_name}")
        if not status:
            raise ValueError(f"RL candidate status must be non-empty in group: {group_name}")
        if key in seen:
            continue
        seen.add(key)
        parsed.append({"key": key, "status": status})

    if not parsed:
        raise ValueError(f"No valid RL candidates parsed for group: {group_name}")
    return parsed


def _load_phase3_rl_candidates(auto_cfg: dict[str, Any]) -> dict[str, Any]:
    candidate_config_path = str(auto_cfg.get("rl_candidates_path", "conf/exec/rl_candidates.yaml"))
    candidate_cfg = _load_config(candidate_config_path)

    diffusion_candidates = _parse_rl_candidate_group(
        candidate_cfg.get("diffusion_candidates"),
        group_name="diffusion_candidates",
    )
    non_diffusion_candidates = _parse_rl_candidate_group(
        candidate_cfg.get("non_diffusion_candidates"),
        group_name="non_diffusion_candidates",
    )

    enabled_statuses_raw = candidate_cfg.get("enabled_statuses", ["implemented"])
    enabled_statuses = {
        str(item).strip().lower()
        for item in _as_list(enabled_statuses_raw)
        if str(item).strip()
    }
    if not enabled_statuses:
        raise ValueError("RL candidate config must define at least one enabled_statuses item.")

    enabled_diffusion = [
        item["key"] for item in diffusion_candidates if item["status"] in enabled_statuses
    ]
    enabled_non_diffusion = [
        item["key"] for item in non_diffusion_candidates if item["status"] in enabled_statuses
    ]
    enabled_algorithms = enabled_diffusion + enabled_non_diffusion
    if not enabled_algorithms:
        raise RuntimeError(
            "No Phase3 algorithms enabled by conf/exec/rl_candidates.yaml (check enabled_statuses).",
        )

    return {
        "config_path": candidate_config_path,
        "enabled_statuses": sorted(enabled_statuses),
        "diffusion_candidates": diffusion_candidates,
        "non_diffusion_candidates": non_diffusion_candidates,
        "enabled_diffusion": enabled_diffusion,
        "enabled_non_diffusion": enabled_non_diffusion,
        "enabled_algorithms": enabled_algorithms,
    }
