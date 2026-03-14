from __future__ import annotations

"""Shared kwargs builders used by Phase 2/3 orchestration and executors."""

from typing import Any

from src.pipeline.phase4.runtime_helpers import _resolve_bool_flag


def _resolve_optional_positive_int(
    raw: Any,
    *,
    stage_name: str,
    field_name: str,
) -> int | None:
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{stage_name} field '{field_name}' expects integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{stage_name} field '{field_name}' expects >= 1, got {value}")
    return value


def _build_training_env_kwargs(
    *,
    env_kwargs: dict[str, Any],
    rl_cfg: dict[str, Any],
    stage_name: str,
) -> tuple[dict[str, Any], bool, int | None]:
    training_kwargs = dict(env_kwargs)
    training_kwargs["rich_info"] = _resolve_bool_flag(
        rl_cfg.get("rich_info", False),
        stage_name=stage_name,
        field_name="rich_info",
        default=False,
    )
    training_kwargs["emit_step_info"] = _resolve_bool_flag(
        rl_cfg.get("train_emit_step_info", True),
        stage_name=stage_name,
        field_name="train_emit_step_info",
        default=True,
    )
    random_reset_start = _resolve_bool_flag(
        rl_cfg.get("random_reset_start", False),
        stage_name=stage_name,
        field_name="random_reset_start",
        default=False,
    )
    min_episode_steps = _resolve_optional_positive_int(
        rl_cfg.get("min_episode_steps"),
        stage_name=stage_name,
        field_name="min_episode_steps",
    )
    if random_reset_start:
        training_kwargs["random_reset_start"] = True
        if min_episode_steps is not None:
            training_kwargs["min_episode_steps"] = int(min_episode_steps)
    return training_kwargs, random_reset_start, min_episode_steps


__all__ = [
    "_build_training_env_kwargs",
    "_resolve_optional_positive_int",
]
