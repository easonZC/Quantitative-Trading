from __future__ import annotations

"""Phase 2/3 scale-summary payload builders."""

import copy
from typing import Any

import numpy as np

from src.pipeline.phase3.common_helpers import _to_optional_float


def _build_phase3_pinned_scale_summary(
    *,
    logit_scale: float,
    cash_scale: float,
    stage_name: str,
) -> dict[str, Any]:
    selection_rule = "phase30_pinned_default_scale"
    winner = {
        "logit_scale": float(logit_scale),
        "cash_scale": float(cash_scale),
        "selection_rule": selection_rule,
        "scale_source": "pinned_phase30",
        "stage_name": str(stage_name),
    }
    return {
        "enabled": False,
        "disabled": True,
        "disabled_reason": "pinned_phase30_default_scale",
        "stage_name": str(stage_name),
        "scale_source": "pinned_phase30",
        "winner_method": "pinned_phase30",
        "std_penalty": 0.0,
        "n_trials": 0,
        "default_scale_selection_rule": selection_rule,
        "winner": copy.deepcopy(winner),
        "default_scale": copy.deepcopy(winner),
        "scale_probe_winner_by_baseline": {},
        "scale_probe_cross_baseline_summary": [],
        "table": [],
    }


def _build_phase3_scale_probe_summary(
    *,
    scale_probe_results: list[Any],
    winner_method: str,
    std_penalty: float,
) -> dict[str, Any]:
    selection_rule = "cross_baseline_metric_min desc -> cross_baseline_metric_mean desc"
    payload: dict[str, Any] = {
        "enabled": bool(scale_probe_results),
        "winner_method": winner_method,
        "std_penalty": float(std_penalty),
        "n_trials": len(scale_probe_results),
        "default_scale_selection_rule": selection_rule,
        "winner": None,
        "default_scale": None,
        "scale_probe_winner_by_baseline": {},
        "scale_probe_cross_baseline_summary": [],
        "table": [],
    }
    if not scale_probe_results:
        return payload

    def _trial_fold_sharpe_median(item: Any) -> float:
        fold_sharpes: list[float] = []
        for fold_payload in list(item.metrics_by_fold):
            if not isinstance(fold_payload, dict):
                continue
            fold_val = _to_optional_float(fold_payload.get("val_sharpe"))
            if fold_val is None:
                continue
            fold_sharpes.append(float(fold_val))
        if fold_sharpes:
            fold_arr = np.asarray(fold_sharpes, dtype=np.float64)
            return float(np.median(fold_arr))
        return float(item.val_sharpe)

    by_baseline_scale: dict[str, dict[tuple[float, float], list[float]]] = {}
    all_scales: set[tuple[float, float]] = set()
    for item in scale_probe_results:
        baseline_key = str(item.variant.signature)
        scale_key = (float(item.logit_scale), float(item.cash_scale))
        by_baseline_scale.setdefault(baseline_key, {}).setdefault(scale_key, []).append(
            _trial_fold_sharpe_median(item),
        )
        all_scales.add(scale_key)

    baseline_winner_payload: dict[str, dict[str, Any]] = {}
    for baseline_key in sorted(by_baseline_scale):
        candidate_rows: list[dict[str, Any]] = []
        for (logit_scale, cash_scale), samples in by_baseline_scale[baseline_key].items():
            sample_arr = np.asarray(samples, dtype=np.float64)
            baseline_metric = float(np.median(sample_arr))
            candidate_rows.append(
                {
                    "logit_scale": float(logit_scale),
                    "cash_scale": float(cash_scale),
                    "baseline_metric_name": "median_fold_val_sharpe",
                    "baseline_metric": baseline_metric,
                    "baseline_metric_mean": float(sample_arr.mean()),
                    "baseline_metric_samples": [float(v) for v in sample_arr.tolist()],
                    "n_trials": int(sample_arr.size),
                    "probe_metric_name": "median_fold_val_sharpe",
                    "probe_metric": baseline_metric,
                },
            )
        candidate_rows.sort(
            key=lambda row: (
                -float(row["baseline_metric"]),
                -float(row["baseline_metric_mean"]),
                float(row["logit_scale"]),
                float(row["cash_scale"]),
            ),
        )
        if candidate_rows:
            baseline_winner_payload[baseline_key] = dict(candidate_rows[0])
    payload["scale_probe_winner_by_baseline"] = baseline_winner_payload

    cross_rows: list[dict[str, Any]] = []
    for (logit_scale, cash_scale) in sorted(all_scales):
        baseline_metric_by_baseline: dict[str, float] = {}
        for baseline_key in sorted(by_baseline_scale):
            samples = by_baseline_scale[baseline_key].get((float(logit_scale), float(cash_scale)))
            if not samples:
                continue
            sample_arr = np.asarray(samples, dtype=np.float64)
            baseline_metric_by_baseline[baseline_key] = float(np.median(sample_arr))
        if not baseline_metric_by_baseline:
            continue
        baseline_metric_list = [
            float(baseline_metric_by_baseline[baseline_key])
            for baseline_key in sorted(baseline_metric_by_baseline)
        ]
        baseline_arr = np.asarray(baseline_metric_list, dtype=np.float64)
        cross_rows.append(
            {
                "logit_scale": float(logit_scale),
                "cash_scale": float(cash_scale),
                "baseline_metric_name": "median_fold_val_sharpe",
                "baseline_metric_list": [float(v) for v in baseline_metric_list],
                "baseline_metric_by_baseline": {
                    baseline_key: float(value)
                    for baseline_key, value in baseline_metric_by_baseline.items()
                },
                "cross_baseline_metric_min": float(baseline_arr.min()),
                "cross_baseline_metric_mean": float(baseline_arr.mean()),
                "n_baselines": int(baseline_arr.size),
                "winner_objective": -float(baseline_arr.min()),
                "selection_rule": selection_rule,
            },
        )

    cross_rows.sort(
        key=lambda row: (
            -float(row["cross_baseline_metric_min"]),
            -float(row["cross_baseline_metric_mean"]),
            -int(row["n_baselines"]),
            float(row["logit_scale"]),
            float(row["cash_scale"]),
        ),
    )
    payload["scale_probe_cross_baseline_summary"] = cross_rows
    payload["table"] = cross_rows

    default_scale: dict[str, Any] | None = None
    if cross_rows:
        default_scale = dict(cross_rows[0])
        default_scale["selection_rule"] = selection_rule
    payload["default_scale"] = default_scale
    payload["winner"] = None if default_scale is None else dict(default_scale)
    return payload
