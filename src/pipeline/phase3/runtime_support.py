from __future__ import annotations

"""Compatibility re-export layer for older Phase 2/3 runtime helper imports."""

from src.pipeline.phase3.common_helpers import (
    _as_list,
    _load_json_payload,
    _normalize_phase3_trial_status,
    _phase3_trial_spec_path,
    _phase3_trial_state_path,
    _phase3_trial_summary_path,
    _resolve_first_numeric,
    _serialize_optional_path,
    _to_optional_float,
    _to_optional_int,
    _to_optional_str,
)
from src.pipeline.phase3.promotion_helpers import (
    _passes_promotion_hard_filters,
    _phase3_default_scale_center_payload,
    _resolve_phase3_active_baseline_selection_defaults,
    _resolve_phase3_trial_status_semantic,
    _select_baselines_with_temporal_family_coverage,
)
from src.pipeline.phase3.structural_helpers import (
    _build_mapping_trial_space,
    _build_mixer_trial_space,
    _build_temporal_trial_space,
    _infer_temporal_output_dim,
    _phase3_patchtst_patch_token_count,
    _phase3_patchtst_stride,
    _phase3_repair_patchtst_trial_config,
    _phase3_validate_patchtst_trial_config,
    build_structural_trial_specs,
)
