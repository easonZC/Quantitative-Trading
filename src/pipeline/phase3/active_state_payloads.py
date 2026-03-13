from __future__ import annotations

"""Phase 2/3 active-state payload builders."""

import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.pipeline.phase3.promotion_helpers import (
    _resolve_phase3_active_baseline_selection_defaults,
    _select_baselines_with_temporal_family_coverage,
)


def _build_phase3_active_baseline_payload(
    *,
    baseline_report: dict[str, Any],
    source_baseline_report: Path,
) -> dict[str, Any]:
    baseline_models = list(baseline_report.get("selected_models", []))
    if not baseline_models:
        raise RuntimeError("Baseline report has no selected_models for active Phase3 runtime state.")

    baseline_ranked = sorted(
        baseline_models,
        key=lambda x: float(x.get("val_sharpe", float("-inf"))),
        reverse=True,
    )
    top_architectures, enforce_family_coverage = _resolve_phase3_active_baseline_selection_defaults()
    if enforce_family_coverage:
        selected_baselines = _select_baselines_with_temporal_family_coverage(
            baseline_ranked,
            top_architectures=top_architectures,
        )
    else:
        selected_baselines = baseline_ranked[:top_architectures]
    return {
        "manifest": copy.deepcopy(dict(baseline_report.get("manifest", {}))),
        "source_baseline_report": str(source_baseline_report),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rule": {
            "rule_name": "phase3_active_top_architectures_with_temporal_family_coverage",
            "top_architectures": int(top_architectures),
            "enforce_temporal_family_coverage": bool(enforce_family_coverage),
            "selected_variants": [str(item.get("variant", "")) for item in selected_baselines],
        },
        "selected_models": copy.deepcopy(selected_baselines),
    }
