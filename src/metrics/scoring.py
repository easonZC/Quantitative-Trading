from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


DEFAULT_SCORE_WEIGHTS: dict[str, float] = {
    "sharpe": 1.0,
    "cagr": 1.0,
    "max_drawdown": 1.0,
    "turnover": 1.0,
}

SCORING_FORMULA = "rank(sharpe) + rank(cagr) + rank(-max_drawdown) + rank(-turnover)"
RANKING_DIRECTION = "descending_metric_rank"


def _extract_metric(
    rows: Sequence[Mapping[str, Any]],
    *,
    aliases: tuple[str, ...],
) -> np.ndarray:
    values: list[float] = []
    for row in rows:
        resolved = float("nan")
        for key in aliases:
            if key not in row:
                continue
            try:
                resolved = float(row[key])
                break
            except (TypeError, ValueError):
                continue
        values.append(resolved)
    return np.asarray(values, dtype=np.float64)


def _rank(values: np.ndarray, *, higher_is_better: bool) -> np.ndarray:
    if values.size == 0:
        return np.asarray([], dtype=np.float64)

    ordered_values = -values if higher_is_better else values
    ordered_values = np.where(np.isfinite(ordered_values), ordered_values, np.inf)
    order = np.argsort(ordered_values, kind="mergesort")
    sorted_values = ordered_values[order]

    ranks_sorted = np.arange(1, values.size + 1, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and np.isclose(sorted_values[end], sorted_values[start], atol=1e-12, rtol=0.0):
            end += 1
        if end - start > 1:
            ranks_sorted[start:end] = float(np.mean(ranks_sorted[start:end]))
        start = end

    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def _assert_descending_rank_direction() -> None:
    probe = np.asarray([1.0, 2.0, 3.0], dtype=np.float64)
    ranked = _rank(probe, higher_is_better=True)
    if not (ranked[2] < ranked[1] < ranked[0]):
        raise RuntimeError(
            "Ranking direction invariant failed: expected larger metric to receive smaller rank.",
        )


_assert_descending_rank_direction()


def compute_rank_val_scores(
    rows: Sequence[Mapping[str, Any]],
    *,
    weights: Mapping[str, float] | None = None,
) -> list[float]:
    if not rows:
        return []

    merged_weights = dict(DEFAULT_SCORE_WEIGHTS)
    if weights is not None:
        for key in DEFAULT_SCORE_WEIGHTS:
            if key in weights:
                merged_weights[key] = float(weights[key])

    sharpe_values = _extract_metric(rows, aliases=("sharpe", "val_sharpe"))
    cagr_values = _extract_metric(rows, aliases=("cagr", "total_return"))
    max_drawdown_values = _extract_metric(rows, aliases=("max_drawdown", "mdd"))
    turnover_values = _extract_metric(rows, aliases=("turnover", "avg_turnover_ratio", "mean_turnover_ratio"))

    sharpe_rank = _rank(sharpe_values, higher_is_better=True)
    cagr_rank = _rank(cagr_values, higher_is_better=True)
    max_drawdown_rank = _rank(max_drawdown_values, higher_is_better=False)
    turnover_rank = _rank(turnover_values, higher_is_better=False)

    scores = (
        merged_weights["sharpe"] * sharpe_rank
        + merged_weights["cagr"] * cagr_rank
        + merged_weights["max_drawdown"] * max_drawdown_rank
        + merged_weights["turnover"] * turnover_rank
    )
    return [float(value) for value in scores]


def apply_rank_val_score(
    rows: Sequence[Mapping[str, Any]],
    *,
    score_key: str = "val_score",
    weights: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    scores = compute_rank_val_scores(rows, weights=weights)
    enriched: list[dict[str, Any]] = []
    for row, score in zip(rows, scores):
        payload = dict(row)
        payload[score_key] = float(score)
        enriched.append(payload)
    return enriched


SCORING_METRICS = {
    "val_score": compute_rank_val_scores,
}
