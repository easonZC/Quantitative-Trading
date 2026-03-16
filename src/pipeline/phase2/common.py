from __future__ import annotations

"""Shared Phase 2 matrix data types and low-risk helper builders."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.pipeline.model_runtime_helpers import MatrixVariant
from src.pipeline.phase2.runtime_helpers import Phase2TrialKwargsBundle


PHASE2_TEMPORAL_BACKBONES: tuple[str, ...] = ("TCN", "Mamba", "PatchTST")
PHASE2_CROSS_ASSET_MIXERS: tuple[str, ...] = ("None", "Attn", "DeepSets")
PHASE2_EXECUTION_MAPPINGS: tuple[str, ...] = ("EntmaxOnly", "EntmaxHard")


@dataclass
class MatrixTrialResult:
    variant: MatrixVariant
    seed: int
    logit_scale: float
    cash_scale: float
    val_sharpe: float
    total_return: float
    checkpoint_path: Path
    metrics_by_fold: list[dict[str, Any]] = field(default_factory=list)
    metrics_agg: dict[str, Any] = field(default_factory=dict)
    val_score: float = 0.0
    deploy_trained: bool = True


@dataclass(frozen=True)
class MatrixTrialTask:
    trial_index: int
    trial_total: int
    variant: MatrixVariant
    seed: int
    logit_scale: float
    cash_scale: float
    stage: str | None = None
    trial_kwargs: Phase2TrialKwargsBundle | None = None


def build_matrix_variants() -> list[MatrixVariant]:
    return [
        MatrixVariant(temporal=temporal, mixer=mixer, execution_mapping=execution_mapping)
        for temporal in PHASE2_TEMPORAL_BACKBONES
        for mixer in PHASE2_CROSS_ASSET_MIXERS
        for execution_mapping in PHASE2_EXECUTION_MAPPINGS
    ]


def build_matrix_trial_grid(
    variants: list[MatrixVariant],
    *,
    seeds: list[int],
    logit_scales: list[float],
    cash_scales: list[float],
) -> list[tuple[MatrixVariant, int, float, float]]:
    return [
        (variant, int(seed), float(logit_scale), float(cash_scale))
        for variant in variants
        for seed in seeds
        for logit_scale in logit_scales
        for cash_scale in cash_scales
    ]


__all__ = [
    "MatrixTrialResult",
    "MatrixTrialTask",
    "build_matrix_trial_grid",
    "build_matrix_variants",
]
