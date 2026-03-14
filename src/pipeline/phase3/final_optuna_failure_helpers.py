from __future__ import annotations

"""Final Optuna failure classification and payload helpers."""

import copy
import sys
from pathlib import Path
from typing import Any

from src.pipeline.model_runtime_helpers import _normalize_algorithm_name
from src.pipeline.phase3.common_helpers import (
    _load_json_payload,
    _normalize_phase3_trial_status,
    _phase3_trial_state_path,
    _to_optional_str,
)
from src.pipeline.phase3.promotion_helpers import _phase3_default_scale_center_payload
from src.pipeline.phase3.types import FinalistCandidate


def _iter_exception_chain(exc: BaseException | None) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    cursor = exc
    while cursor is not None and id(cursor) not in seen:
        seen.add(id(cursor))
        chain.append(cursor)
        cursor = cursor.__cause__ if cursor.__cause__ is not None else cursor.__context__
    return chain


def _classify_phase3_failure(
    *,
    exc: BaseException | None = None,
    error_text: str | None = None,
    phase3_fold_pruned_type: type[BaseException] | None = None,
) -> dict[str, Any]:
    exception_class = type(exc).__name__ if exc is not None else "RuntimeError"
    exception_message = str(exc) if exc is not None else str(error_text or "")
    failure_type = "exception"
    for item in _iter_exception_chain(exc):
        message = str(item)
        message_lower = message.lower()
        if "cuda out of memory" in message_lower or "cuda error: out of memory" in message_lower:
            return {
                "failure_type": "cuda_oom",
                "exception_class": type(item).__name__,
                "exception_message": message,
            }
        if "cuda" in message_lower and "invalid configuration argument" in message_lower:
            return {
                "failure_type": "cuda_invalid_config",
                "exception_class": type(item).__name__,
                "exception_message": message,
            }
        if phase3_fold_pruned_type is not None and isinstance(item, phase3_fold_pruned_type):
            return {
                "failure_type": "phase3_fold_pruned",
                "exception_class": type(item).__name__,
                "exception_message": message,
            }
    message_lower = exception_message.lower()
    if "cuda out of memory" in message_lower or "cuda error: out of memory" in message_lower:
        failure_type = "cuda_oom"
    elif "cuda" in message_lower and "invalid configuration argument" in message_lower:
        failure_type = "cuda_invalid_config"
    elif "phase3_fold_pruned" in message_lower:
        failure_type = "phase3_fold_pruned"
    return {
        "failure_type": failure_type,
        "exception_class": str(exception_class),
        "exception_message": str(exception_message),
    }


def _phase3_fold_sort_key(fold_id: Any) -> tuple[int, str]:
    text = str(fold_id)
    digits = "".join(ch for ch in text if ch.isdigit())
    if digits:
        return int(digits), text
    return sys.maxsize, text


def _summarize_phase3_fold_progress(
    *,
    state_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    folds_payload = (
        copy.deepcopy(dict(state_payload.get("folds", {})))
        if isinstance(state_payload, dict)
        else {}
    )
    counts = {
        "pending": 0,
        "running": 0,
        "done": 0,
        "failed": 0,
        "pruned": 0,
        "skipped": 0,
    }
    current_fold_id: str | None = None
    current_fold_status: str | None = None
    completed_fold_ids: list[str] = []
    last_seen_fold_id: str | None = None
    last_seen_fold_status: str | None = None
    for fold_id, fold_payload_raw in sorted(folds_payload.items(), key=lambda item: _phase3_fold_sort_key(item[0])):
        fold_payload = dict(fold_payload_raw) if isinstance(fold_payload_raw, dict) else {}
        fold_status = _normalize_phase3_trial_status(fold_payload.get("status"))
        counts.setdefault(fold_status, 0)
        counts[fold_status] = int(counts.get(fold_status, 0)) + 1
        if fold_status == "done":
            completed_fold_ids.append(str(fold_id))
        if fold_status == "running":
            current_fold_id = str(fold_id)
            current_fold_status = str(fold_status)
        elif fold_status in {"done", "failed", "pruned", "skipped"}:
            last_seen_fold_id = str(fold_id)
            last_seen_fold_status = str(fold_status)
    if current_fold_id is None:
        current_fold_id = last_seen_fold_id
        current_fold_status = last_seen_fold_status
    return {
        "total_folds": int(len(folds_payload)),
        "counts": counts,
        "completed_fold_ids": completed_fold_ids,
        "current_fold_id": current_fold_id,
        "current_fold_status": current_fold_status,
    }


def _phase3_final_optuna_resource_config(
    *,
    algorithm: str,
    trial_rl_cfg: dict[str, Any],
) -> dict[str, Any]:
    normalized_algorithm = _normalize_algorithm_name(algorithm)
    algo_cfg = dict(trial_rl_cfg.get(normalized_algorithm, {}))
    payload: dict[str, Any] = {
        "algorithm": str(normalized_algorithm),
    }
    resource_keys = (
        "batch_size",
        "epochs",
        "hidden_dim",
        "diffusion_steps",
        "buffer_size",
        "learning_starts",
        "n_steps",
        "train_freq",
        "gradient_steps",
        "utd_ratio",
    )
    for key in resource_keys:
        value = algo_cfg.get(key)
        if value is None:
            continue
        if isinstance(value, (bool, int, float, str)):
            payload[str(key)] = value
        else:
            payload[str(key)] = str(value)
    return payload


def _phase3_final_optuna_terminal_reason_label(failure_type: Any) -> str:
    normalized = str(failure_type).strip().lower()
    if normalized == "cuda_oom":
        return "oom"
    return "runtime_error"


def _phase3_build_final_optuna_failure_record(
    *,
    finalist: FinalistCandidate,
    run_id: str,
    trial_id: int,
    optuna_trial_number: int,
    trial_dir: Path,
    logit_scale: float,
    cash_scale: float,
    topk: int | None,
    lookback: int,
    rl_override: dict[str, Any],
    temporal_override: dict[str, Any],
    mixer_override: dict[str, Any],
    trial_rl_cfg: dict[str, Any],
    scale_source: str | None = None,
    default_logit_scale: float | None = None,
    default_cash_scale: float | None = None,
    exc: BaseException,
    seed_index: int | None = None,
    run_seed: int | None = None,
    run_structural_id: int | None = None,
    seed_dir: Path | None = None,
    phase3_fold_pruned_type: type[BaseException] | None = None,
) -> dict[str, Any]:
    failure_payload = _classify_phase3_failure(
        exc=exc,
        phase3_fold_pruned_type=phase3_fold_pruned_type,
    )
    seed_state_payload = (
        _load_json_payload(_phase3_trial_state_path(seed_dir))
        if seed_dir is not None
        else None
    )
    seed_state = dict(seed_state_payload) if isinstance(seed_state_payload, dict) else {}
    fold_progress = _summarize_phase3_fold_progress(state_payload=seed_state)
    resource_config = _phase3_final_optuna_resource_config(
        algorithm=finalist.algorithm,
        trial_rl_cfg=trial_rl_cfg,
    )
    failure_stage = _to_optional_str(seed_state.get("failure_stage")) or "final_optuna_objective"
    seed_progress = {
        "seed_index": None if seed_index is None else int(seed_index),
        "seed": None if run_seed is None else int(run_seed),
        "structural_id": None if run_structural_id is None else int(run_structural_id),
        "trial_dir": None if seed_dir is None else str(seed_dir),
        "trial_status": _normalize_phase3_trial_status(seed_state.get("status")),
        "fold_progress": fold_progress,
    }
    failure_context = {
        "stage": str(failure_stage),
        "group": str(finalist.group),
        "finalist_id": str(finalist.finalist_id),
        "algorithm": str(finalist.algorithm),
        "variant": str(finalist.variant.signature),
        "trial_id": int(trial_id),
        "optuna_trial_number": int(optuna_trial_number),
        "exception_class": str(failure_payload["exception_class"]),
        "exception_message": str(failure_payload["exception_message"]),
        "seed_progress": seed_progress,
        "resource_config": copy.deepcopy(resource_config),
    }
    nested_failure_context = copy.deepcopy(dict(seed_state.get("failure_context", {}) or {}))
    if nested_failure_context:
        failure_context["seed_failure_context"] = nested_failure_context
    terminal_reason = _phase3_final_optuna_terminal_reason_label(
        failure_payload["failure_type"],
    )
    return {
        "manifest_version": 1,
        "stage_name": "Phase3 final_optuna_tuning",
        "run_id": str(run_id),
        "finalist_id": str(finalist.finalist_id),
        "group": str(finalist.group),
        "group_rank": int(finalist.rank),
        "trial_id": int(trial_id),
        "optuna_trial_number": int(optuna_trial_number),
        "variant": str(finalist.variant.signature),
        "algorithm": str(finalist.algorithm),
        "logit_scale": float(logit_scale),
        "cash_scale": float(cash_scale),
        "topk": None if topk is None else int(topk),
        "lookback": int(lookback),
        "sharpe": None,
        "turnover": None,
        "max_drawdown": None,
        "avg_cash_weight": None,
        "avg_net_stock_exposure": None,
        "avg_gross_stock_exposure": None,
        "avg_invested_ratio": None,
        "scale_source": None if scale_source is None else str(scale_source),
        "default_scale_center": _phase3_default_scale_center_payload(
            logit_scale=default_logit_scale,
            cash_scale=default_cash_scale,
        ),
        "rl_overrides": copy.deepcopy(dict(rl_override)),
        "temporal_override": copy.deepcopy(dict(temporal_override)),
        "mixer_override": copy.deepcopy(dict(mixer_override)),
        "status": "failed",
        "failure_type": str(failure_payload["failure_type"]),
        "terminal_reason": str(terminal_reason),
        "failure_stage": str(failure_stage),
        "last_error": f"{failure_payload['exception_class']}: {failure_payload['exception_message']}",
        "failure_context": failure_context,
        "resource_config": resource_config,
        "seed_progress": seed_progress,
    }
