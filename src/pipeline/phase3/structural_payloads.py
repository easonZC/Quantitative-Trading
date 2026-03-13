from __future__ import annotations

"""Phase 3 structural manifest payload builders."""

import copy
from datetime import datetime, timezone
from typing import Any

from src.pipeline.model_runtime_helpers import MatrixVariant, _parse_variant_signature
from src.pipeline.phase3.common_helpers import _as_list
from src.pipeline.phase3.promotion_helpers import _phase3_default_scale_center_payload
from src.pipeline.phase3.structural_helpers import (
    _phase3_repair_patchtst_trial_config,
    build_structural_trial_specs,
)


def _build_phase3_stage1_structural_specs_payload(
    *,
    run_id: str,
    selected_baselines: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    search_cfg: dict[str, Any],
    env_cfg: dict[str, Any],
    scale_source: str,
    default_logit_scale: float | None,
    default_cash_scale: float | None,
    dry_run: bool,
    seed: int,
) -> dict[str, Any]:
    stage1_env_cfg = dict(search_cfg.get("env", {}))
    lookback_choices = [
        int(v)
        for v in _as_list(stage1_env_cfg.get("lookback", [8, 12, 16]))
    ]
    if not lookback_choices:
        lookback_choices = [int(env_cfg.get("lookback", 8))]

    specs_by_baseline: list[dict[str, Any]] = []
    flat_specs: list[dict[str, Any]] = []
    for baseline_idx, baseline in enumerate(selected_baselines, start=1):
        variant_name = str(baseline["variant"])
        temporal, mixer, execution_mapping = _parse_variant_signature(variant_name)
        variant = MatrixVariant(
            temporal=temporal,
            mixer=mixer,
            execution_mapping=execution_mapping,
        )

        trial_specs = build_structural_trial_specs(
            variant,
            model_cfg=model_cfg,
            search_cfg=search_cfg,
            dry_run=dry_run,
            seed=seed + baseline_idx,
        )
        baseline_payload = {
            "baseline_index": int(baseline_idx),
            "variant": variant.signature,
            "baseline_variant": variant.signature,
            "baseline_temporal_family": variant.temporal,
            "baseline_mixer_family": variant.mixer,
            "baseline_execution_mapping": variant.execution_mapping,
            "baseline": copy.deepcopy(baseline),
            "selected_specs": [],
        }
        for structural_id, trial_spec in enumerate(trial_specs, start=1):
            mapping = dict(trial_spec.get("mapping", {}))
            if default_logit_scale is not None and default_cash_scale is not None:
                mapping["logit_scale"] = float(default_logit_scale)
                mapping["cash_scale"] = float(default_cash_scale)
                if variant.execution_mapping == "EntmaxHard":
                    mapping["topk"] = 15
            lookback = int(lookback_choices[(structural_id - 1) % len(lookback_choices)])
            temporal_payload = copy.deepcopy(dict(trial_spec["temporal"]))
            if variant.temporal == "PatchTST":
                temporal_payload, _ = _phase3_repair_patchtst_trial_config(
                    lookback=lookback,
                    temporal_cfg=temporal_payload,
                    search_cfg=search_cfg,
                )
            spec_payload = {
                "baseline_index": int(baseline_idx),
                "variant": variant.signature,
                "baseline_variant": variant.signature,
                "baseline_temporal_family": variant.temporal,
                "baseline_mixer_family": variant.mixer,
                "baseline_execution_mapping": variant.execution_mapping,
                "structural_id": int(structural_id),
                "scale_source": str(scale_source),
                "default_scale_center": _phase3_default_scale_center_payload(
                    logit_scale=default_logit_scale,
                    cash_scale=default_cash_scale,
                ),
                "temporal": temporal_payload,
                "mixer": copy.deepcopy(dict(trial_spec["mixer"])),
                "mapping": copy.deepcopy(mapping),
                "env": {"lookback": int(lookback)},
            }
            baseline_payload["selected_specs"].append(copy.deepcopy(spec_payload))
            flat_specs.append(copy.deepcopy(spec_payload))
        specs_by_baseline.append(baseline_payload)

    return {
        "manifest_version": 1,
        "stage_name": "Phase3 structural_auto_iteration",
        "run_id": str(run_id),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_baselines": copy.deepcopy(selected_baselines),
        "scale_source": str(scale_source),
        "default_scale": {
            "logit_scale": None if default_logit_scale is None else float(default_logit_scale),
            "cash_scale": None if default_cash_scale is None else float(default_cash_scale),
        },
        "lookback_choices": lookback_choices,
        "specs_by_baseline": specs_by_baseline,
        "flat_specs": flat_specs,
        "n_specs_total": int(len(flat_specs)),
    }
