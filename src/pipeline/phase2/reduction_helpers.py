from __future__ import annotations

"""Phase 2 matrix reduction helpers."""

from typing import Any

import numpy as np

from src.pipeline.phase2.common import MatrixTrialResult


def _summarize_logit_pilot_results(
    pilot_results: list[MatrixTrialResult],
) -> list[dict[str, Any]]:
    if not pilot_results:
        return []

    grouped: dict[float, list[MatrixTrialResult]] = {}
    for item in pilot_results:
        grouped.setdefault(float(item.logit_scale), []).append(item)

    summary: list[dict[str, Any]] = []
    for logit_scale in sorted(grouped):
        bucket = grouped[logit_scale]
        sharpe_values = [float(entry.val_sharpe) for entry in bucket]
        return_values = [float(entry.total_return) for entry in bucket]
        summary.append(
            {
                "logit_scale": float(logit_scale),
                "n_trials": len(bucket),
                "n_unique_seeds": len({int(entry.seed) for entry in bucket}),
                "val_sharpe_mean": float(np.mean(sharpe_values)),
                "val_sharpe_std": float(np.std(sharpe_values)),
                "total_return_mean": float(np.mean(return_values)),
                "total_return_std": float(np.std(return_values)),
            },
        )
    return summary


def _select_best_logit_scale_from_summary(
    logit_summary: list[dict[str, Any]],
) -> float:
    if not logit_summary:
        raise ValueError("logit_summary cannot be empty.")
    best = max(
        logit_summary,
        key=lambda item: (
            float(item["val_sharpe_mean"]),
            float(item["total_return_mean"]),
            -float(item["logit_scale"]),
        ),
    )
    return float(best["logit_scale"])


__all__ = [
    "_select_best_logit_scale_from_summary",
    "_summarize_logit_pilot_results",
]
