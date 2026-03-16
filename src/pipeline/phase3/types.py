from __future__ import annotations

"""Shared Phase 3 result types and constants."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.pipeline.model_runtime_helpers import MatrixVariant

STRUCTURAL_ALGORITHM_OFFSETS: dict[str, int] = {
    "sac": 1,
    "ppo": 2,
    "diffusion_ql": 3,
    "dtql": 4,
    "idql": 5,
    "diffusion_bc_proxy": 6,
    "idql_mid": 7,
}

PHASE3_FINAL_OPTUNA_MIN_PRUNE_FOLDS = 2
PHASE3_FINAL_OPTUNA_HARD_FILTER_OBJECTIVE_PENALTY = 1_000_000.0
PHASE3_FINAL_OPTUNA_STUDY_NAMESPACE = "static_search_space_v2"
PHASE3_FINAL_OPTUNA_LEGACY_STUDY_NAMESPACE = "dynamic_search_space_v1"


@dataclass
class AutoIterationTrialResult:
    variant: MatrixVariant
    algorithm: str
    seed: int
    structural_id: int
    logit_scale: float
    cash_scale: float
    topk: int | None
    val_sharpe: float
    total_return: float
    model_overrides: dict[str, Any]
    checkpoint_path: Path | None
    metrics_by_fold: list[dict[str, Any]] = field(default_factory=list)
    metrics_agg: dict[str, Any] = field(default_factory=dict)
    val_score: float = 0.0


@dataclass
class FinalistCandidate:
    group: str
    rank: int
    variant: MatrixVariant
    algorithm: str
    seed: int
    structural_id: int
    logit_scale: float
    cash_scale: float
    topk: int | None
    val_sharpe: float
    total_return: float
    model_overrides: dict[str, Any]
    checkpoint_path: Path | None
    metrics_by_fold: list[dict[str, Any]] = field(default_factory=list)
    metrics_agg: dict[str, Any] = field(default_factory=dict)
    val_score: float = 0.0

    @property
    def finalist_id(self) -> str:
        return f"{self.group}_r{self.rank}_{self.variant.signature}_{self.algorithm}"


@dataclass
class FinalOptunaTrialResult:
    finalist: FinalistCandidate
    trial_id: int
    seed: int
    logit_scale: float
    cash_scale: float
    topk: int | None
    lookback: int
    band_weight: float
    band_notional: float
    min_trade_notional: float
    min_weight: float
    rl_overrides: dict[str, Any]
    temporal_override: dict[str, Any]
    mixer_override: dict[str, Any]
    val_sharpe: float
    total_return: float
    checkpoint_path: Path | None
    metrics_by_fold: list[dict[str, Any]] = field(default_factory=list)
    metrics_agg: dict[str, Any] = field(default_factory=dict)
    val_score: float = 0.0


Phase3TrialSummary = tuple[
    float,
    float,
    Path | None,
    list[dict[str, Any]],
    dict[str, Any],
    float,
]
