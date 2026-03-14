from __future__ import annotations

"""Shared Phase 2 runtime helpers with low dependency surface."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.pipeline.common.kwargs_builders import _build_training_env_kwargs
from src.pipeline.model_runtime_helpers import MatrixVariant
from src.pipeline.phase4.runtime_helpers import (
    _build_env_kwargs,
    _build_fee_schedule_from_env_cfg,
)


@dataclass(frozen=True)
class Phase2TrialKwargsBundle:
    topk: int | None
    env_kwargs: dict[str, Any]
    train_env_base_kwargs: dict[str, Any]
    random_reset_start: bool
    min_episode_steps: int | None


def _resolve_execution_topk(
    execution_mapping: str,
    env_cfg: dict[str, Any],
) -> int | None:
    if execution_mapping == "EntmaxOnly":
        return None
    if execution_mapping == "EntmaxHard":
        topk = env_cfg.get("topk")
        if topk is None:
            return 15
        return int(topk)
    raise ValueError(f"Unsupported execution_mapping: {execution_mapping}")


def _build_phase2_trial_kwargs_bundle(
    *,
    variant: MatrixVariant,
    logit_scale: float,
    cash_scale: float,
    env_cfg: dict[str, Any],
    rl_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    stage_name: str = "matrix_18_sac",
) -> Phase2TrialKwargsBundle:
    topk = _resolve_execution_topk(variant.execution_mapping, env_cfg)
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)
    env_kwargs = _build_env_kwargs(
        env_cfg=env_cfg,
        tiny_paths=tiny_paths,
        fee_schedule=fee_schedule,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        topk=topk,
    )
    train_env_base_kwargs, random_reset_start, min_episode_steps = _build_training_env_kwargs(
        env_kwargs=env_kwargs,
        rl_cfg=rl_cfg,
        stage_name=stage_name,
    )
    return Phase2TrialKwargsBundle(
        topk=topk,
        env_kwargs=dict(env_kwargs),
        train_env_base_kwargs=dict(train_env_base_kwargs),
        random_reset_start=bool(random_reset_start),
        min_episode_steps=None if min_episode_steps is None else int(min_episode_steps),
    )


__all__ = [
    "Phase2TrialKwargsBundle",
    "_build_phase2_trial_kwargs_bundle",
    "_resolve_execution_topk",
]
