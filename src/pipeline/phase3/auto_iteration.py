from __future__ import annotations

"""Canonical Phase 3 structural auto-iteration orchestration implementation."""

import copy
import itertools
import json
from pathlib import Path
from typing import Any

from src.artifact_resolver import resolve_phase3_active_baseline_report_path
from src import train_impl as _legacy
from src.canonical_layers import write_experiment_phase_index, write_experiment_run_metadata
from src.metrics.scoring import RANKING_DIRECTION
from src.pipeline.config_loading_helpers import MODEL_ALIGNMENT_CONFIG_PATH
from src.pipeline.model_runtime_helpers import (
    MatrixVariant,
    _is_diffusion_algorithm,
    _normalize_algorithm_name,
    _parse_variant_signature,
)
from src.pipeline.phase3.common_helpers import (
    _as_list,
    _assert_real_k_train_locked_to_15,
    _load_json_payload,
    _phase3_trial_spec_path,
    _phase3_trial_state_path,
    _resolve_validation_folds as _phase3_common_resolve_validation_folds,
    _serialize_optional_path,
    _to_optional_float,
    _to_optional_int,
    _to_optional_str,
)
from src.pipeline.phase3.config_builders import _build_phase3_trial_runtime_configs
from src.pipeline.phase3.promotion_helpers import (
    _load_phase3_rl_candidates,
    _phase3_default_scale_center_payload,
    _select_baselines_with_temporal_family_coverage,
)
from src.pipeline.phase3.report_payloads import (
    build_phase3_auto_iteration_best_overall_payload as _build_phase3_auto_iteration_best_overall_payload,
    build_phase3_auto_iteration_champion_row_payload as _build_phase3_auto_iteration_champion_row_payload,
    build_phase3_auto_iteration_report_payload as _build_phase3_auto_iteration_report_payload,
    build_phase3_auto_iteration_trial_row_payload as _build_phase3_auto_iteration_trial_row_payload,
    build_phase3_champion_report_payload as _build_phase3_champion_report_payload,
)
from src.pipeline.phase3.scale_payloads import (
    _build_phase3_pinned_scale_summary,
    _build_phase3_scale_probe_summary,
)
from src.pipeline.phase3.structural_helpers import _phase3_format_patchtst_validation_message
from src.pipeline.phase3.trial_state_helpers import (
    _ensure_phase3_trial_state,
    _load_phase3_trial_state_lookup,
    _load_phase3_trial_summary,
    _update_phase3_trial_state,
)
from src.pipeline.phase3.types import (
    AutoIterationTrialResult,
    Phase3TrialSummary,
    STRUCTURAL_ALGORITHM_OFFSETS,
)
from src.pipeline.phase4.runtime_helpers import (
    _build_run_manifest,
    _resolve_bool_flag,
    _resolve_dataset_paths,
    _set_seed,
)

# Transitional dependency aliases: orchestration is canonical here, shared
# types/constants now live in dedicated modules, while many helpers still live
# in `src.train_impl` and can migrate independently later.
PROJECT_ROOT = _legacy.PROJECT_ROOT
_apply_phase3_diffusion_rl_repair_overrides = _legacy._apply_phase3_diffusion_rl_repair_overrides
_apply_phase3_diffusion_schedule_state_to_trial_states = _legacy._apply_phase3_diffusion_schedule_state_to_trial_states
_apply_phase3_stage1_diffusion_guard = _legacy._apply_phase3_stage1_diffusion_guard
_apply_soft_scores_to_auto_iteration_trials = _legacy._apply_soft_scores_to_auto_iteration_trials
_apply_structural_overrides = _legacy._apply_structural_overrides
_assert_execution_constraints_for_real_promotion = _legacy._assert_execution_constraints_for_real_promotion
_assert_phase3_friction_search_disabled = _legacy._assert_phase3_friction_search_disabled
_build_mixer_trial_space = _legacy._build_mixer_trial_space
_build_phase3_diffusion_progressive_schedule_state = _legacy._build_phase3_diffusion_progressive_schedule_state
_build_phase3_diffusion_progressive_schedule_state_from_snapshot = _legacy._build_phase3_diffusion_progressive_schedule_state_from_snapshot
_build_phase3_trial_key = _legacy._build_phase3_trial_key
_build_report_runtime_metadata = _legacy._build_report_runtime_metadata
_build_temporal_trial_space = _legacy._build_temporal_trial_space
_enforce_phase3_alignment_gate = _legacy._enforce_phase3_alignment_gate
_execute_phase3_algorithm_group_calls = _legacy._execute_phase3_algorithm_group_calls
_hard_filter_rule_payload = _legacy._hard_filter_rule_payload
_infer_temporal_output_dim = _legacy._infer_temporal_output_dim
_load_model_alignment_registry = _legacy._load_model_alignment_registry
_load_or_create_phase3_stage1_structural_specs = _legacy._load_or_create_phase3_stage1_structural_specs
_load_phase3_existing_diffusion_schedule_snapshot = _legacy._load_phase3_existing_diffusion_schedule_snapshot
_load_promotion_hard_filters = _legacy._load_promotion_hard_filters
_log_phase3_pinned_scale = _legacy._log_phase3_pinned_scale
_phase3_repair_patchtst_trial_config = _legacy._phase3_repair_patchtst_trial_config
_phase3_soft_score_payload = _legacy._phase3_soft_score_payload
_phase3_trial_dir = _legacy._phase3_trial_dir
_phase3_trial_sort_key = _legacy._phase3_trial_sort_key
_prepare_phase3_diffusion_repair_resume = _legacy._prepare_phase3_diffusion_repair_resume
_resolve_phase3_diffusion_gpu_dispatch = _legacy._resolve_phase3_diffusion_gpu_dispatch
_resolve_phase3_diffusion_progressive_spec_schedule = _legacy._resolve_phase3_diffusion_progressive_spec_schedule
_resolve_phase3_diffusion_repair_config = _legacy._resolve_phase3_diffusion_repair_config
_resolve_phase3_diffusion_repair_override = _legacy._resolve_phase3_diffusion_repair_override
_resolve_phase3_diffusion_resume_action = _legacy._resolve_phase3_diffusion_resume_action
_resolve_phase3_mode_flags = _legacy._resolve_phase3_mode_flags
_resolve_phase3_pinned_default_scale = _legacy._resolve_phase3_pinned_default_scale
_resolve_phase3_run_dir = _legacy._resolve_phase3_run_dir
_resolve_phase3_scale_probe_config = _legacy._resolve_phase3_scale_probe_config
_resolve_phase3_stage1_diffusion_guard = _legacy._resolve_phase3_stage1_diffusion_guard
_resolve_phase3_stage1_hard_filters = _legacy._resolve_phase3_stage1_hard_filters
_resolve_phase3_top2_rule = _legacy._resolve_phase3_top2_rule
_resolve_phase3_trial_artifact_policy = _legacy._resolve_phase3_trial_artifact_policy
_resolve_phase3_trial_parallel = _legacy._resolve_phase3_trial_parallel
_resolve_soft_score_weights = _legacy._resolve_soft_score_weights
_validate_diffusion_algorithm_mode = _legacy._validate_diffusion_algorithm_mode
_with_report_identity = _legacy._with_report_identity
_write_json_atomic = _legacy._write_json_atomic
_write_phase3_leaderboard_artifacts = _legacy._write_phase3_leaderboard_artifacts
_write_phase3_trial_registry = _legacy._write_phase3_trial_registry
select_structural_champions = _legacy.select_structural_champions


def _resolve_validation_folds(
    stage_cfg: dict[str, Any],
    *,
    runtime_mode: str,
    stage_name: str,
) -> tuple[str | None, list[dict[str, str]]]:
    return _phase3_common_resolve_validation_folds(
        stage_cfg,
        runtime_mode=runtime_mode,
        stage_name=stage_name,
        project_root=PROJECT_ROOT,
    )


def _resolve_baseline_report_path(auto_cfg: dict[str, Any]) -> Path:
    return resolve_phase3_active_baseline_report_path(
        PROJECT_ROOT,
        auto_cfg.get("baseline_report_path"),
    )


def run_structural_auto_iteration(config: dict[str, Any], *, dry_run: bool) -> None:
    seed = int(config.get("seed", 20260303))
    _set_seed(seed)

    env_cfg = dict(config.get("env", {}))
    model_cfg = dict(config.get("model", {}))
    rl_cfg = dict(config.get("rl", {}))
    search_cfg = dict(config.get("search", {}))
    auto_cfg = dict(config.get("auto_iteration", {}))
    run_cfg = dict(config.get("run", {}))
    pinned_scale_cfg = _resolve_phase3_pinned_default_scale(
        stage_cfg=auto_cfg,
        stage_name="Phase3 structural_auto_iteration",
    )
    if (
        bool(pinned_scale_cfg["disable_phase31_scale_probe"])
        and not bool(pinned_scale_cfg["use_pinned_default_scale"])
    ):
        raise RuntimeError(
            "Phase3 structural_auto_iteration requires use_pinned_default_scale=true when "
            "disable_phase31_scale_probe=true.",
        )

    baseline_report_path = _resolve_baseline_report_path(auto_cfg)
    with baseline_report_path.open("r", encoding="utf-8") as fp:
        baseline_report = json.load(fp)
    baseline_models = list(baseline_report.get("selected_models", []))
    if not baseline_models:
        raise RuntimeError(f"Baseline report has no selected models: {baseline_report_path}")

    baseline_ranked = sorted(
        baseline_models,
        key=lambda x: float(x.get("val_sharpe", float("-inf"))),
        reverse=True,
    )
    top_architectures = int(auto_cfg.get("top_architectures", len(baseline_ranked)))
    top_architectures = max(1, min(top_architectures, len(baseline_ranked)))
    enforce_family_coverage = _resolve_bool_flag(
        auto_cfg.get("enforce_temporal_family_coverage", True),
        stage_name="structural_auto_iteration",
        field_name="auto_iteration.enforce_temporal_family_coverage",
        default=True,
    )
    if enforce_family_coverage:
        selected_baselines = _select_baselines_with_temporal_family_coverage(
            baseline_ranked,
            top_architectures=top_architectures,
        )
    else:
        selected_baselines = baseline_ranked[:top_architectures]
    selected_temporal_families = sorted(
        {
            _parse_variant_signature(str(item.get("variant", "")))[0]
            for item in selected_baselines
        },
    )
    print(
        "AUTO_BASELINE_POOL "
        f"requested_top_architectures={top_architectures} "
        f"selected={len(selected_baselines)} "
        f"enforce_temporal_family_coverage={int(enforce_family_coverage)} "
        f"temporal_families={selected_temporal_families}",
        flush=True,
    )

    rl_candidates = _load_phase3_rl_candidates(auto_cfg)
    algorithm_names = list(rl_candidates["enabled_algorithms"])
    alignment_registry = _load_model_alignment_registry()

    run_mode, real_mode_enabled = _resolve_phase3_mode_flags(config, dry_run=dry_run)
    runtime_mode = "REAL" if real_mode_enabled else "SMOKE"
    print(
        "PHASE3_MODE "
        f"stage=structural_auto_iteration "
        f"dry_run={int(bool(dry_run))} "
        f"run_mode={run_mode} "
        f"real_mode_enabled={int(real_mode_enabled)}",
        flush=True,
    )
    if bool(pinned_scale_cfg["use_pinned_default_scale"]):
        _log_phase3_pinned_scale(
            stage_label="Phase 3-1",
            logit_scale=float(pinned_scale_cfg["logit_scale"]),
            cash_scale=float(pinned_scale_cfg["cash_scale"]),
            scale_probe_disabled=bool(pinned_scale_cfg["disable_phase31_scale_probe"]),
        )
        print(
            "AUTO_PHASE3_PINNED_SCALE "
            f"stage=Phase3-1 "
            f"scale_source={pinned_scale_cfg['scale_source']} "
            f"logit_scale={float(pinned_scale_cfg['logit_scale']):.4f} "
            f"cash_scale={float(pinned_scale_cfg['cash_scale']):.4f} "
            f"scale_probe_disabled={int(bool(pinned_scale_cfg['disable_phase31_scale_probe']))}",
            flush=True,
        )
    _assert_real_k_train_locked_to_15(
        stage_name="Phase3 structural_auto_iteration",
        runtime_mode=run_mode,
        env_cfg=env_cfg,
        search_cfg=search_cfg,
        require_search_topk=True,
    )
    _assert_phase3_friction_search_disabled(
        stage_name="Phase3 structural_auto_iteration",
        search_cfg=search_cfg,
    )
    hard_filters_real = _load_promotion_hard_filters(auto_cfg)
    hard_filters_stage1 = _resolve_phase3_stage1_hard_filters(
        auto_cfg=auto_cfg,
        base_hard_filters=hard_filters_real,
    )
    stage1_diffusion_guard_cfg = _resolve_phase3_stage1_diffusion_guard(
        auto_cfg=auto_cfg,
    )
    stage1_rl_cfg, stage1_diffusion_guard_changes = _apply_phase3_stage1_diffusion_guard(
        rl_cfg=rl_cfg,
        guard_cfg=stage1_diffusion_guard_cfg,
    )
    promotion_rules_path, score_weights = _resolve_soft_score_weights(auto_cfg)
    _assert_execution_constraints_for_real_promotion(
        stage_name="Phase3 structural_auto_iteration",
        runtime_mode=run_mode,
        min_trade_notional=env_cfg.get("min_trade_notional", 0.0),
        min_weight=env_cfg.get("min_weight", 0.0),
        band_weight=env_cfg.get("band_weight", 0.0),
        band_notional=env_cfg.get("band_notional", 0.0),
        hard_filters=hard_filters_real,
    )
    print(
        "AUTO_FILTER_POLICY "
        f"stage1_filters=min_total_return:{hard_filters_stage1.min_total_return:.6f},"
        f"max_drawdown:{hard_filters_stage1.max_drawdown_limit:.6f},"
        f"max_turnover:{hard_filters_stage1.max_turnover_limit:.6f} "
        f"real_filters=min_total_return:{hard_filters_real.min_total_return:.6f},"
        f"max_drawdown:{hard_filters_real.max_drawdown_limit:.6f},"
        f"max_turnover:{hard_filters_real.max_turnover_limit:.6f}",
        flush=True,
    )
    print(
        "AUTO_STAGE1_DIFFUSION_GUARD "
        f"enabled={int(bool(stage1_diffusion_guard_cfg.get('enabled', True)))} "
        f"max_batch_size={int(stage1_diffusion_guard_cfg.get('max_batch_size', 4))} "
        f"max_hidden_dim={int(stage1_diffusion_guard_cfg.get('max_hidden_dim', 64))} "
        f"max_diffusion_steps={int(stage1_diffusion_guard_cfg.get('max_diffusion_steps', 4))} "
        f"max_epochs={int(stage1_diffusion_guard_cfg.get('max_epochs', 32))} "
        f"max_dry_run_epochs={int(stage1_diffusion_guard_cfg.get('max_dry_run_epochs', 4))} "
        f"max_utd_ratio={int(stage1_diffusion_guard_cfg.get('max_utd_ratio', 1))}",
        flush=True,
    )
    if stage1_diffusion_guard_changes:
        print(
            "AUTO_STAGE1_DIFFUSION_GUARD_APPLIED "
            f"changes={';'.join(stage1_diffusion_guard_changes)}",
            flush=True,
        )
    else:
        print("AUTO_STAGE1_DIFFUSION_GUARD_APPLIED changes=<none>", flush=True)
    validation_runtime_mode = "REAL" if (run_mode == "REAL" or dry_run) else "SMOKE"
    cv_folds_path, validation_folds = _resolve_validation_folds(
        auto_cfg,
        runtime_mode=validation_runtime_mode,
        stage_name="Phase3 structural_auto_iteration",
    )
    if dry_run and validation_folds:
        validation_folds = validation_folds[:1]
    if dry_run:
        print(
            "AUTO_DRY_RUN_FASTPATH "
            f"validation_folds={len(validation_folds)}",
            flush=True,
        )
    print(
        "AUTO_SOFT_SCORE_DIRECTION "
        f"ranking_direction={RANKING_DIRECTION}",
        flush=True,
    )
    deduped_algorithms: list[str] = []
    seen_algorithms: set[str] = set()
    for name in algorithm_names:
        normalized = _normalize_algorithm_name(name)
        if normalized in seen_algorithms:
            continue
        _enforce_phase3_alignment_gate(
            algorithm=normalized,
            stage_name="Phase3 structural_auto_iteration",
            alignment_registry=alignment_registry,
            allow_smoke_tier=not real_mode_enabled,
            allow_banned_tier=bool(dry_run),
        )
        if _is_diffusion_algorithm(normalized):
            normalized = _validate_diffusion_algorithm_mode(
                algorithm=normalized,
                runtime_mode=runtime_mode,
            )
        elif normalized not in {"sac", "ppo"}:
            raise ValueError(f"Unsupported algorithm for structural auto-iteration: {normalized}")
        seen_algorithms.add(normalized)
        deduped_algorithms.append(normalized)
    algorithm_names = deduped_algorithms
    if not algorithm_names:
        raise RuntimeError("No algorithms configured for structural auto-iteration.")

    trial_parallel = _resolve_phase3_trial_parallel(
        stage_cfg=auto_cfg,
        stage_name="Phase3 structural_auto_iteration",
    )
    diffusion_schedule_cfg = _resolve_phase3_diffusion_progressive_spec_schedule(auto_cfg)
    diffusion_gpu_dispatch_cfg = _resolve_phase3_diffusion_gpu_dispatch(
        auto_cfg=auto_cfg,
        trial_parallel=trial_parallel,
        stage_name="Phase3 structural_auto_iteration",
    )
    print(
        "AUTO_TRIAL_PARALLEL "
        f"sb3={int(trial_parallel['sb3'])} "
        f"diffusion={int(trial_parallel['diffusion'])}",
        flush=True,
    )
    print(
        "AUTO_DIFFUSION_SPEC_SCHEDULE "
        f"enabled={int(bool(diffusion_schedule_cfg['enabled']))} "
        f"max_structural_specs={int(diffusion_schedule_cfg['max_structural_specs'])} "
        f"stage2_top_fraction={float(diffusion_schedule_cfg['stage2_top_fraction']):.4f} "
        f"stage3_top_k={int(diffusion_schedule_cfg['stage3_top_k'])}",
        flush=True,
    )
    print(
        "AUTO_DIFFUSION_GPU_DISPATCH_CONFIG "
        f"enabled={int(bool(diffusion_gpu_dispatch_cfg['enabled']))} "
        f"gpu_ids={','.join(str(gpu_id) for gpu_id in diffusion_gpu_dispatch_cfg['gpu_ids']) or 'none'} "
        f"isolate_process_per_trial={int(bool(diffusion_gpu_dispatch_cfg['isolate_process_per_trial']))} "
        f"effective_parallel_workers={int(diffusion_gpu_dispatch_cfg['effective_parallel_workers'])}",
        flush=True,
    )
    run_id, run_dir, resumed_run = _resolve_phase3_run_dir(
        run_cfg=run_cfg,
        default_output_dir="runs/auto_iteration",
        expected_model_signature="phase3_structural_auto_iteration",
    )
    print(
        "AUTO_RUN_DIR "
        f"run_id={run_id} "
        f"run_dir={run_dir} "
        f"resumed={int(bool(resumed_run))}",
        flush=True,
    )
    diffusion_repair_cfg = _resolve_phase3_diffusion_repair_config(auto_cfg)
    frozen_diffusion_schedule_snapshot = None
    if bool(diffusion_repair_cfg["enabled"]) and bool(diffusion_repair_cfg["freeze_existing_schedule_selection"]):
        frozen_diffusion_schedule_snapshot = _load_phase3_existing_diffusion_schedule_snapshot(run_dir=run_dir)
    print(
        "AUTO_DIFFUSION_REPAIR_CONFIG "
        f"enabled={int(bool(diffusion_repair_cfg['enabled']))} "
        f"freeze_existing_schedule_selection={int(bool(diffusion_repair_cfg['freeze_existing_schedule_selection']))} "
        f"reuse_existing_offline_datasets={int(bool(diffusion_repair_cfg['reuse_existing_offline_datasets']))} "
        f"trial_overrides={len(_as_list(diffusion_repair_cfg.get('trial_overrides', [])))} "
        f"frozen_snapshot_loaded={int(bool(frozen_diffusion_schedule_snapshot))}",
        flush=True,
    )
    phase3_artifact_policy = _resolve_phase3_trial_artifact_policy(auto_cfg)
    print(
        "AUTO_TRIAL_ARTIFACT_POLICY "
        f"mode={phase3_artifact_policy['mode']} "
        f"deploy_after_trial={int(bool(phase3_artifact_policy['deploy_after_trial']))} "
        f"checkpoint_expected={int(bool(phase3_artifact_policy['checkpoint_expected']))}",
        flush=True,
    )

    data_version = str(run_cfg.get("data_version", "tiny_synth_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase3_structural_auto_iteration",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
        run_mode=run_mode,
    )
    manifest["resumed"] = bool(resumed_run)
    manifest["diffusion_progressive_spec_schedule_config"] = copy.deepcopy(diffusion_schedule_cfg)
    manifest["diffusion_gpu_dispatch_config"] = copy.deepcopy(diffusion_gpu_dispatch_cfg)
    manifest["trial_artifact_policy"] = copy.deepcopy(phase3_artifact_policy)
    manifest["phase3_scale_handoff"] = {
        "scale_source": str(pinned_scale_cfg["scale_source"]),
        "default_scale_center": _phase3_default_scale_center_payload(
            logit_scale=pinned_scale_cfg["logit_scale"],
            cash_scale=pinned_scale_cfg["cash_scale"],
        ),
        "use_pinned_default_scale": bool(pinned_scale_cfg["use_pinned_default_scale"]),
        "disable_phase31_scale_probe": bool(pinned_scale_cfg["disable_phase31_scale_probe"]),
    }

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="structural_auto_iteration_",
    )

    results: list[AutoIterationTrialResult] = []
    scale_probe_results: list[AutoIterationTrialResult] = []
    scale_probe_summary: dict[str, Any] | None = None
    diffusion_schedule_state: dict[str, Any] | None = None
    scale_probe_cfg = _resolve_phase3_scale_probe_config(
        auto_cfg=auto_cfg,
        search_cfg=search_cfg,
        dry_run=dry_run,
    )
    if bool(pinned_scale_cfg["disable_phase31_scale_probe"]):
        scale_probe_cfg["enabled"] = False
    scale_probe_algorithms = [
        algo
        for algo in [str(item).strip().lower() for item in _as_list(scale_probe_cfg.get("algorithms", []))]
        if algo in set(algorithm_names)
    ]
    if not scale_probe_algorithms:
        scale_probe_algorithms = list(algorithm_names)
    print(
        "AUTO_SCALE_PROBE_CONFIG "
        f"algorithms={scale_probe_algorithms} "
        f"logit_scales={scale_probe_cfg['logit_scales']} "
        f"cash_scales={scale_probe_cfg['cash_scales']} "
        f"enabled={int(bool(scale_probe_cfg['enabled']))}",
        flush=True,
    )
    if not bool(scale_probe_cfg["enabled"]):
        print(
            "AUTO_SCALE_PROBE_DISABLED "
            f"reason={'pinned_phase30_default_scale' if bool(pinned_scale_cfg['disable_phase31_scale_probe']) else 'config_disabled'}",
            flush=True,
        )
    if dry_run:
        print(
            "AUTO_DRY_RUN_FASTPATH "
            f"scale_probe_grid={len(scale_probe_cfg['logit_scales'])}x{len(scale_probe_cfg['cash_scales'])}",
            flush=True,
        )
    algo_offset = STRUCTURAL_ALGORITHM_OFFSETS
    default_logit_scale = (
        float(pinned_scale_cfg["logit_scale"])
        if bool(pinned_scale_cfg["use_pinned_default_scale"])
        and pinned_scale_cfg["logit_scale"] is not None
        else None
    )
    default_cash_scale = (
        float(pinned_scale_cfg["cash_scale"])
        if bool(pinned_scale_cfg["use_pinned_default_scale"])
        and pinned_scale_cfg["cash_scale"] is not None
        else None
    )
    if bool(pinned_scale_cfg["disable_phase31_scale_probe"]) and default_logit_scale is not None and default_cash_scale is not None:
        scale_probe_summary = _build_phase3_pinned_scale_summary(
            logit_scale=float(default_logit_scale),
            cash_scale=float(default_cash_scale),
            stage_name="Phase3 structural_auto_iteration",
        )

    def _write_phase3_trial_spec_if_missing(
        *,
        trial_dir: Path,
        payload: dict[str, Any],
        allow_update: bool = False,
    ) -> Path:
        path = _phase3_trial_spec_path(trial_dir)
        existing = _load_json_payload(path)
        if not isinstance(existing, dict) or (bool(allow_update) and dict(existing) != dict(payload)):
            _write_json_atomic(path, payload)
        return path

    def _auto_result_from_summary(
        *,
        planned_item: dict[str, Any],
        summary: Phase3TrialSummary,
    ) -> AutoIterationTrialResult:
        (
            val_sharpe,
            total_return,
            checkpoint_path,
            metrics_by_fold,
            metrics_agg,
            val_score,
        ) = summary
        return AutoIterationTrialResult(
            variant=planned_item["variant_obj"],
            algorithm=str(planned_item["algorithm"]),
            seed=int(planned_item["seed"]),
            structural_id=int(planned_item["structural_id"]),
            logit_scale=float(planned_item["logit_scale"]),
            cash_scale=float(planned_item["cash_scale"]),
            topk=_to_optional_int(planned_item.get("topk")),
            val_sharpe=float(val_sharpe),
            total_return=float(total_return),
            model_overrides=copy.deepcopy(dict(planned_item["model_overrides"])),
            checkpoint_path=None if checkpoint_path is None else Path(checkpoint_path),
            metrics_by_fold=copy.deepcopy(list(metrics_by_fold)),
            metrics_agg=copy.deepcopy(dict(metrics_agg)),
            val_score=float(val_score),
        )

    def _compute_diffusion_schedule_state(
        *,
        planned_trials: list[dict[str, Any]],
        completed_results: list[AutoIterationTrialResult],
    ) -> dict[str, Any]:
        trial_state_lookup = _load_phase3_trial_state_lookup(planned_trials=planned_trials)
        if frozen_diffusion_schedule_snapshot is not None:
            return _build_phase3_diffusion_progressive_schedule_state_from_snapshot(
                planned_trials=planned_trials,
                schedule_cfg=diffusion_schedule_cfg,
                trial_state_lookup=trial_state_lookup,
                selection_snapshot=frozen_diffusion_schedule_snapshot,
            )
        return _build_phase3_diffusion_progressive_schedule_state(
            planned_trials=planned_trials,
            completed_results=completed_results,
            runtime_mode=runtime_mode,
            stage1_hard_filters=hard_filters_stage1,
            real_hard_filters=hard_filters_real,
            score_weights=score_weights,
            schedule_cfg=diffusion_schedule_cfg,
            trial_state_lookup=trial_state_lookup,
        )

    try:
        scale_probe_dir = run_dir / "scale_probe"
        if bool(scale_probe_cfg["enabled"]):
            scale_probe_calls_by_group: dict[str, list[dict[str, Any]]] = {
                "sb3": [],
                "diffusion": [],
            }
            for baseline_idx, baseline in enumerate(selected_baselines, start=1):
                variant_name = str(baseline["variant"])
                temporal, mixer, execution_mapping = _parse_variant_signature(variant_name)
                variant = MatrixVariant(
                    temporal=temporal,
                    mixer=mixer,
                    execution_mapping=execution_mapping,
                )

                temporal_space = _build_temporal_trial_space(
                    variant.temporal,
                    search_cfg=search_cfg,
                )
                if not temporal_space:
                    raise RuntimeError(f"Scale probe temporal space is empty: {variant.signature}")
                temporal_override = copy.deepcopy(temporal_space[0])
                d_model = _infer_temporal_output_dim(
                    variant.temporal,
                    temporal_cfg=temporal_override,
                    model_cfg=model_cfg,
                )
                mixer_space = _build_mixer_trial_space(
                    variant.mixer,
                    d_model=d_model,
                    search_cfg=search_cfg,
                )
                if not mixer_space:
                    raise RuntimeError(f"Scale probe mixer space is empty: {variant.signature}")
                mixer_override = copy.deepcopy(mixer_space[0])
                trial_model_cfg = _apply_structural_overrides(
                    base_model_cfg=model_cfg,
                    variant=variant,
                    temporal_override=temporal_override,
                    mixer_override=mixer_override,
                )

                probe_serial = 0
                for logit_scale, cash_scale in itertools.product(
                    scale_probe_cfg["logit_scales"],
                    scale_probe_cfg["cash_scales"],
                ):
                    probe_serial += 1
                    if variant.execution_mapping == "EntmaxHard":
                        topk_value = 15
                    else:
                        topk_value = None
                    structural_id = -int((baseline_idx * 10_000) + probe_serial)
                    trial_spec = {
                        "temporal": copy.deepcopy(temporal_override),
                        "mixer": copy.deepcopy(mixer_override),
                        "mapping": {
                            "logit_scale": float(logit_scale),
                            "cash_scale": float(cash_scale),
                            "topk": topk_value,
                        },
                    }

                    for algorithm in scale_probe_algorithms:
                        trial_seed = (
                            seed
                            + baseline_idx * 100_000
                            + probe_serial * 37
                            + algo_offset.get(algorithm, 17)
                        )
                        probe_trial_dir = _phase3_trial_dir(
                            base_run_dir=scale_probe_dir,
                            variant=variant,
                            algorithm=algorithm,
                            structural_id=structural_id,
                            seed=trial_seed,
                            logit_scale=float(logit_scale),
                            cash_scale=float(cash_scale),
                        )
                        trial_key = _build_phase3_trial_key(
                            variant=variant,
                            algorithm=algorithm,
                            structural_id=structural_id,
                            seed=trial_seed,
                            logit_scale=float(logit_scale),
                            cash_scale=float(cash_scale),
                            topk=topk_value,
                            lookback=_to_optional_int(env_cfg.get("lookback")),
                        )
                        trial_spec_payload = {
                            "manifest_version": 1,
                            "stage_name": "Phase3 structural_auto_iteration.scale_probe",
                            "trial_key": trial_key,
                            "baseline_index": int(baseline_idx),
                            "baseline_variant": variant.signature,
                            "algorithm": str(algorithm),
                            "algorithm_group": "diffusion" if _is_diffusion_algorithm(algorithm) else "sb3",
                            "seed": int(trial_seed),
                            "structural_id": int(structural_id),
                            "temporal": copy.deepcopy(temporal_override),
                            "mixer": copy.deepcopy(mixer_override),
                            "mapping": copy.deepcopy(dict(trial_spec["mapping"])),
                            "env": {
                                "lookback": _to_optional_int(env_cfg.get("lookback")),
                            },
                            "source_run_id": str(run_id),
                            "artifact_policy": copy.deepcopy(phase3_artifact_policy),
                        }
                        trial_spec_path = _write_phase3_trial_spec_if_missing(
                            trial_dir=probe_trial_dir,
                            payload=trial_spec_payload,
                        )
                        _ensure_phase3_trial_state(
                            stage_name="Phase3 structural_auto_iteration.scale_probe",
                            trial_key=trial_key,
                            variant=variant,
                            algorithm=algorithm,
                            seed=trial_seed,
                            structural_id=structural_id,
                            logit_scale=float(logit_scale),
                            cash_scale=float(cash_scale),
                            topk=topk_value,
                            validation_folds=validation_folds,
                            run_dir=probe_trial_dir,
                            trial_spec_path=trial_spec_path,
                            artifact_policy=phase3_artifact_policy,
                        )

                        planned_item = {
                            "trial_key": trial_key,
                            "variant": variant.signature,
                            "variant_obj": variant,
                            "algorithm": str(algorithm),
                            "algorithm_group": "diffusion" if _is_diffusion_algorithm(algorithm) else "sb3",
                            "seed": int(trial_seed),
                            "structural_id": int(structural_id),
                            "logit_scale": float(logit_scale),
                            "cash_scale": float(cash_scale),
                            "topk": topk_value,
                            "temporal": copy.deepcopy(temporal_override),
                            "mixer": copy.deepcopy(mixer_override),
                            "mapping": copy.deepcopy(dict(trial_spec["mapping"])),
                            "env": {
                                "lookback": _to_optional_int(env_cfg.get("lookback")),
                            },
                            "model_overrides": copy.deepcopy(trial_spec),
                            "trial_dir": probe_trial_dir,
                            "call_kwargs": {
                                "variant": variant,
                                "algorithm": algorithm,
                                "seed": trial_seed,
                                "structural_id": structural_id,
                                "logit_scale": float(logit_scale),
                                "cash_scale": float(cash_scale),
                                "topk": topk_value,
                                "validation_folds": validation_folds,
                                "env_cfg": copy.deepcopy(env_cfg),
                                "model_cfg": copy.deepcopy(trial_model_cfg),
                                "rl_cfg": copy.deepcopy(stage1_rl_cfg),
                                "tiny_paths": tiny_paths,
                                "run_dir": probe_trial_dir,
                                "dry_run": dry_run,
                                "deploy_after_trial": bool(phase3_artifact_policy["deploy_after_trial"]),
                            },
                        }
                        cached_summary = _load_phase3_trial_summary(probe_trial_dir)
                        if cached_summary is not None:
                            result = _auto_result_from_summary(
                                planned_item=planned_item,
                                summary=cached_summary,
                            )
                            scale_probe_results.append(result)
                            print(
                                "AUTO_SCALE_PROBE_RESUME "
                                f"baseline={variant_name} "
                                f"algorithm={algorithm} "
                                f"logit_scale={float(logit_scale):.4f} "
                                f"cash_scale={float(cash_scale):.4f} "
                                f"topk={topk_value} "
                                f"trial_dir={probe_trial_dir}",
                                flush=True,
                            )
                            continue
                        scale_probe_calls_by_group[str(planned_item["algorithm_group"])].append(
                            {
                                "algorithm": str(algorithm),
                                "call_kwargs": dict(planned_item["call_kwargs"]),
                                "planned_item": planned_item,
                            },
                        )

            for algorithm_group in ("sb3", "diffusion"):
                pending_calls = scale_probe_calls_by_group[algorithm_group]
                if not pending_calls:
                    continue
                batch_outputs = _execute_phase3_algorithm_group_calls(
                    algorithm_group=algorithm_group,
                    calls=pending_calls,
                    parallel_workers=int(trial_parallel[algorithm_group]),
                    stage_name=f"Phase3 structural_auto_iteration.scale_probe[{algorithm_group}]",
                    diffusion_gpu_dispatch_cfg=diffusion_gpu_dispatch_cfg,
                )
                for call, summary in batch_outputs:
                    planned_item = dict(call["planned_item"])
                    result = _auto_result_from_summary(
                        planned_item=planned_item,
                        summary=summary,
                    )
                    scale_probe_results.append(result)
                    print(
                        "AUTO_SCALE_PROBE "
                        f"baseline={planned_item['variant']} "
                        f"algorithm={planned_item['algorithm']} "
                        f"logit_scale={float(planned_item['logit_scale']):.4f} "
                        f"cash_scale={float(planned_item['cash_scale']):.4f} "
                        f"topk={planned_item['topk']} "
                        f"val_sharpe={float(result.val_sharpe):.6f} "
                        f"total_return={float(result.total_return):.6f}",
                        flush=True,
                    )

        if scale_probe_results:
            _apply_soft_scores_to_auto_iteration_trials(
                scale_probe_results,
                score_weights=score_weights,
            )
        if scale_probe_summary is None:
            scale_probe_summary = _build_phase3_scale_probe_summary(
                scale_probe_results=scale_probe_results,
                winner_method=str(scale_probe_cfg["winner_method"]),
                std_penalty=float(scale_probe_cfg["std_penalty"]),
            )
        for cross_row in _as_list(scale_probe_summary.get("scale_probe_cross_baseline_summary", [])):
            if not isinstance(cross_row, dict):
                continue
            metric_list = [
                float(value)
                for value in _as_list(cross_row.get("baseline_metric_list", []))
                if _to_optional_float(value) is not None
            ]
            metric_token = ",".join(f"{value:.6f}" for value in metric_list)
            print(
                "AUTO_SCALE_CROSS_BASELINE "
                f"logit_scale={float(cross_row.get('logit_scale', 0.0)):.4f} "
                f"cash_scale={float(cross_row.get('cash_scale', 0.0)):.4f} "
                f"baseline_metric_list=[{metric_token}] "
                f"cross_baseline_metric_min={float(cross_row.get('cross_baseline_metric_min', 0.0)):.6f} "
                f"cross_baseline_metric_mean={float(cross_row.get('cross_baseline_metric_mean', 0.0)):.6f}",
                flush=True,
            )
        default_scale_payload = scale_probe_summary.get("default_scale")
        resolved_default_logit_scale = _to_optional_float(
            default_scale_payload.get("logit_scale") if isinstance(default_scale_payload, dict) else None,
        )
        resolved_default_cash_scale = _to_optional_float(
            default_scale_payload.get("cash_scale") if isinstance(default_scale_payload, dict) else None,
        )
        if resolved_default_logit_scale is not None:
            default_logit_scale = float(resolved_default_logit_scale)
        if resolved_default_cash_scale is not None:
            default_cash_scale = float(resolved_default_cash_scale)
        if default_logit_scale is not None and default_cash_scale is not None:
            print(
                "AUTO_DEFAULT_SCALE "
                f"logit_scale={float(default_logit_scale):.4f} "
                f"cash_scale={float(default_cash_scale):.4f} "
                f"cross_baseline_metric_min={float(default_scale_payload.get('cross_baseline_metric_min', 0.0)):.6f} "
                f"cross_baseline_metric_mean={float(default_scale_payload.get('cross_baseline_metric_mean', 0.0)):.6f} "
                f"selection_rule={str(scale_probe_summary.get('default_scale_selection_rule', default_scale_payload.get('selection_rule', 'n/a')))}",
                flush=True,
            )
        else:
            print("AUTO_DEFAULT_SCALE logit_scale=<none> cash_scale=<none>", flush=True)

        stage1_env_cfg = dict(search_cfg.get("env", {}))
        stage1_lookback_choices = [
            int(v)
            for v in _as_list(stage1_env_cfg.get("lookback", [8, 12, 16]))
        ]
        if not stage1_lookback_choices:
            stage1_lookback_choices = [int(env_cfg.get("lookback", 8))]
        print(
            "AUTO_STAGE1_LOOKBACK_CHOICES "
            f"choices={stage1_lookback_choices}",
            flush=True,
        )
        structural_specs_payload = _load_or_create_phase3_stage1_structural_specs(
            run_dir=run_dir,
            run_id=run_id,
            selected_baselines=selected_baselines,
            model_cfg=model_cfg,
            search_cfg=search_cfg,
            env_cfg=env_cfg,
            scale_source=str(pinned_scale_cfg["scale_source"]),
            default_logit_scale=default_logit_scale,
            default_cash_scale=default_cash_scale,
            dry_run=dry_run,
            seed=seed,
        )
        structural_specs_manifest_path = run_dir / "structural_specs_manifest.json"
        manifest["structural_specs_manifest_path"] = str(structural_specs_manifest_path)
        print(
            "AUTO_STRUCTURAL_SPECS "
            f"path={structural_specs_manifest_path} "
            f"n_specs_total={int(structural_specs_payload.get('n_specs_total', 0))}",
            flush=True,
        )

        selected_baseline_lookup = {
            int(index): copy.deepcopy(item)
            for index, item in enumerate(selected_baselines, start=1)
        }
        planned_trials: list[dict[str, Any]] = []
        pending_trials_by_group: dict[str, list[dict[str, Any]]] = {
            "sb3": [],
            "diffusion": [],
        }
        for spec in _as_list(structural_specs_payload.get("flat_specs", [])):
            if not isinstance(spec, dict):
                continue
            variant_name = str(spec.get("variant", ""))
            temporal, mixer, execution_mapping = _parse_variant_signature(variant_name)
            variant = MatrixVariant(
                temporal=temporal,
                mixer=mixer,
                execution_mapping=execution_mapping,
            )
            structural_id = int(spec.get("structural_id", 0))
            mapping_cfg = dict(spec.get("mapping", {}))
            logit_scale = float(mapping_cfg["logit_scale"])
            cash_scale = float(mapping_cfg["cash_scale"])
            topk_value = _to_optional_int(mapping_cfg.get("topk"))
            spec_env_cfg = dict(spec.get("env", {}))
            trial_lookback = int(spec_env_cfg.get("lookback", env_cfg.get("lookback", 8)))
            baseline_index = int(spec.get("baseline_index", 0))
            baseline_payload = copy.deepcopy(selected_baseline_lookup.get(baseline_index, {}))
            base_temporal_override = copy.deepcopy(dict(spec["temporal"]))
            base_mixer_override = copy.deepcopy(dict(spec["mixer"]))

            for algorithm in algorithm_names:
                algorithm_group = "diffusion" if _is_diffusion_algorithm(algorithm) else "sb3"
                effective_temporal_override = copy.deepcopy(base_temporal_override)
                patchtst_structural_repair: dict[str, Any] | None = None
                if algorithm_group == "diffusion" and variant.temporal == "PatchTST":
                    effective_temporal_override, patchtst_structural_repair = _phase3_repair_patchtst_trial_config(
                        lookback=trial_lookback,
                        temporal_cfg=effective_temporal_override,
                        search_cfg=search_cfg,
                    )
                trial_seed = seed + baseline_index * 1_000 + structural_id * 31 + algo_offset.get(algorithm, 17)
                trial_dir = _phase3_trial_dir(
                    base_run_dir=run_dir,
                    variant=variant,
                    algorithm=algorithm,
                    structural_id=structural_id,
                    seed=trial_seed,
                    logit_scale=logit_scale,
                    cash_scale=cash_scale,
                )
                trial_key = _build_phase3_trial_key(
                    variant=variant,
                    algorithm=algorithm,
                    structural_id=structural_id,
                    seed=trial_seed,
                    logit_scale=logit_scale,
                    cash_scale=cash_scale,
                    topk=topk_value,
                    lookback=trial_lookback,
                )
                repair_override = _resolve_phase3_diffusion_repair_override(
                    planned_item={
                        "trial_key": trial_key,
                        "variant": variant.signature,
                        "algorithm": str(algorithm),
                        "structural_id": int(structural_id),
                    },
                    repair_cfg=diffusion_repair_cfg,
                )
                effective_rl_cfg = _apply_phase3_diffusion_rl_repair_overrides(
                    rl_cfg=stage1_rl_cfg,
                    algorithm=str(algorithm),
                    repair_override=repair_override,
                )
                trial_lookback_env_cfg = copy.deepcopy(env_cfg)
                trial_lookback_env_cfg["lookback"] = int(trial_lookback)
                trial_model_cfg, trial_env_cfg, effective_rl_cfg = _build_phase3_trial_runtime_configs(
                    variant=variant,
                    algorithm=str(algorithm),
                    base_env_cfg=trial_lookback_env_cfg,
                    base_model_cfg=model_cfg,
                    base_rl_cfg=effective_rl_cfg,
                    temporal_override=effective_temporal_override,
                    mixer_override=base_mixer_override,
                    env_overrides=None,
                    rl_overrides=None,
                    apply_structural_overrides_fn=_apply_structural_overrides,
                )
                if (
                    algorithm_group == "diffusion"
                    and isinstance(patchtst_structural_repair, dict)
                    and bool(patchtst_structural_repair.get("repair_applied", False))
                ):
                    print(
                        "AUTO_PATCHTST_STRUCTURAL_REPAIR "
                        f"trial_key={trial_key} "
                        f"patch_len={int(patchtst_structural_repair['original_patch_len'])}->{int(effective_temporal_override['patch_len'])} "
                        f"stride={int(patchtst_structural_repair['original_stride'])}->{int(effective_temporal_override['stride'])} "
                        f"lookback={int(trial_lookback)} "
                        f"reason={patchtst_structural_repair['repair_reason']}",
                        flush=True,
                    )
                trial_spec_payload = {
                    "manifest_version": 1,
                    "stage_name": "Phase3 structural_auto_iteration",
                    "trial_key": trial_key,
                    "source_run_id": str(run_id),
                    "source_structural_specs_manifest_path": str(structural_specs_manifest_path),
                    "baseline_index": int(baseline_index),
                    "baseline_variant": str(spec.get("baseline_variant", variant.signature)),
                    "baseline_temporal_family": str(spec.get("baseline_temporal_family", variant.temporal)),
                    "baseline_mixer_family": str(spec.get("baseline_mixer_family", variant.mixer)),
                    "baseline_execution_mapping": str(
                        spec.get("baseline_execution_mapping", variant.execution_mapping),
                    ),
                    "baseline": baseline_payload,
                    "variant": variant.signature,
                    "algorithm": str(algorithm),
                    "algorithm_group": algorithm_group,
                    "seed": int(trial_seed),
                    "structural_id": int(structural_id),
                    "scale_source": str(pinned_scale_cfg["scale_source"]),
                    "default_scale_center": _phase3_default_scale_center_payload(
                        logit_scale=default_logit_scale,
                        cash_scale=default_cash_scale,
                    ),
                    "temporal": copy.deepcopy(effective_temporal_override),
                    "mixer": copy.deepcopy(base_mixer_override),
                    "mapping": copy.deepcopy(mapping_cfg),
                    "env": {"lookback": int(trial_lookback)},
                    "artifact_policy": copy.deepcopy(phase3_artifact_policy),
                }
                trial_spec_path = _write_phase3_trial_spec_if_missing(
                    trial_dir=trial_dir,
                    payload=trial_spec_payload,
                    allow_update=bool(
                        algorithm_group == "diffusion"
                        and copy.deepcopy(dict(trial_spec_payload["temporal"])) != copy.deepcopy(dict(base_temporal_override))
                    ),
                )
                _ensure_phase3_trial_state(
                    stage_name="Phase3 structural_auto_iteration",
                    trial_key=trial_key,
                    variant=variant,
                    algorithm=algorithm,
                    seed=trial_seed,
                    structural_id=structural_id,
                    logit_scale=logit_scale,
                    cash_scale=cash_scale,
                    topk=topk_value,
                    validation_folds=validation_folds,
                    run_dir=trial_dir,
                    trial_spec_path=trial_spec_path,
                    artifact_policy=phase3_artifact_policy,
                )
                planned_item = {
                    "trial_key": trial_key,
                    "variant": variant.signature,
                    "variant_obj": variant,
                    "algorithm": str(algorithm),
                    "algorithm_group": algorithm_group,
                    "seed": int(trial_seed),
                    "structural_id": int(structural_id),
                    "logit_scale": float(logit_scale),
                    "cash_scale": float(cash_scale),
                    "topk": topk_value,
                    "scale_source": str(pinned_scale_cfg["scale_source"]),
                    "default_scale_center": _phase3_default_scale_center_payload(
                        logit_scale=default_logit_scale,
                        cash_scale=default_cash_scale,
                    ),
                    "temporal": copy.deepcopy(effective_temporal_override),
                    "mixer": copy.deepcopy(base_mixer_override),
                    "mapping": copy.deepcopy(mapping_cfg),
                    "env": {"lookback": int(trial_lookback)},
                    "baseline_index": int(baseline_index),
                    "baseline": copy.deepcopy(baseline_payload),
                    "trial_dir": trial_dir,
                    "model_overrides": {
                        "temporal": copy.deepcopy(effective_temporal_override),
                        "mixer": copy.deepcopy(base_mixer_override),
                        "mapping": copy.deepcopy(mapping_cfg),
                        "env": {"lookback": int(trial_lookback)},
                    },
                    "repair_override": copy.deepcopy(repair_override),
                    "call_kwargs": {
                        "variant": variant,
                        "algorithm": algorithm,
                        "seed": trial_seed,
                        "structural_id": structural_id,
                        "logit_scale": logit_scale,
                        "cash_scale": cash_scale,
                        "topk": topk_value,
                        "validation_folds": validation_folds,
                        "env_cfg": copy.deepcopy(trial_env_cfg),
                        "model_cfg": copy.deepcopy(trial_model_cfg),
                        "rl_cfg": copy.deepcopy(effective_rl_cfg),
                        "tiny_paths": tiny_paths,
                        "run_dir": trial_dir,
                        "dry_run": dry_run,
                        "deploy_after_trial": bool(phase3_artifact_policy["deploy_after_trial"]),
                        **(
                            {
                                "repair_context": {
                                    "reuse_existing_offline_dataset": bool(
                                        diffusion_repair_cfg["reuse_existing_offline_datasets"],
                                    ),
                                    "repair_override": copy.deepcopy(repair_override),
                                    "notes": [
                                        note
                                        for note in [
                                            _to_optional_str(
                                                None
                                                if not isinstance(patchtst_structural_repair, dict)
                                                or not bool(patchtst_structural_repair.get("repair_applied", False))
                                                else _phase3_format_patchtst_validation_message(
                                                    reason=str(patchtst_structural_repair["repair_reason"]),
                                                    details=patchtst_structural_repair,
                                                ),
                                            ),
                                            _to_optional_str(
                                                None
                                                if not isinstance(repair_override, dict)
                                                else repair_override.get("notes"),
                                            ),
                                        ]
                                        if note is not None
                                    ],
                                    "patchtst_structural_repair": (
                                        None
                                        if not isinstance(patchtst_structural_repair, dict)
                                        or not bool(patchtst_structural_repair.get("repair_applied", False))
                                        else copy.deepcopy(patchtst_structural_repair)
                                    ),
                                },
                            }
                            if algorithm_group == "diffusion"
                            else {}
                        ),
                    },
                }
                planned_trials.append(planned_item)
                cached_summary = _load_phase3_trial_summary(trial_dir)
                if cached_summary is not None:
                    result = _auto_result_from_summary(
                        planned_item=planned_item,
                        summary=cached_summary,
                    )
                    results.append(result)
                    print(
                        "AUTO_TRIAL_RESUME "
                        f"baseline={variant_name} "
                        f"structural_id={structural_id} "
                        f"algorithm={algorithm} "
                        f"logit_scale={logit_scale:.2f} "
                        f"cash_scale={cash_scale:.2f} "
                        f"topk={topk_value} "
                        f"lookback={trial_lookback} "
                        f"trial_dir={trial_dir}",
                        flush=True,
                    )
                    continue
                if str(planned_item["algorithm_group"]) == "diffusion":
                    current_state_payload = _load_json_payload(_phase3_trial_state_path(trial_dir))
                    current_state = dict(current_state_payload) if isinstance(current_state_payload, dict) else {}
                    current_state = _prepare_phase3_diffusion_repair_resume(
                        trial_dir=trial_dir,
                        planned_item=planned_item,
                        state_payload=current_state,
                        repair_override=repair_override,
                    )
                    resume_action = _resolve_phase3_diffusion_resume_action(
                        planned_item=planned_item,
                        state_payload=current_state,
                    )
                    if bool(resume_action["reset_running_state"]):
                        _update_phase3_trial_state(
                            trial_dir,
                            lambda state: {
                                **state,
                                "status": "pending",
                                "status_semantic": "pending",
                            },
                        )
                    if not bool(resume_action["should_enqueue"]):
                        print(
                            "AUTO_TRIAL_SKIP_TERMINAL "
                            f"baseline={variant_name} "
                            f"structural_id={structural_id} "
                            f"algorithm={algorithm} "
                            f"status={resume_action['status']} "
                            f"retryable_failure={int(bool(resume_action['retryable_failure']))} "
                            f"trial_dir={trial_dir}",
                            flush=True,
                        )
                        continue
                    if bool(resume_action["retryable_failure"]):
                        print(
                            "AUTO_TRIAL_RETRY_RESUME "
                            f"baseline={variant_name} "
                            f"structural_id={structural_id} "
                            f"algorithm={algorithm} "
                            f"trial_dir={trial_dir}",
                            flush=True,
                        )
                pending_trials_by_group[str(planned_item["algorithm_group"])].append(
                    {
                        "algorithm": str(algorithm),
                        "call_kwargs": dict(planned_item["call_kwargs"]),
                        "planned_item": planned_item,
                    },
                )

        diffusion_schedule_state: dict[str, Any] | None = None
        if diffusion_schedule_cfg["enabled"]:
            diffusion_schedule_state = _compute_diffusion_schedule_state(
                planned_trials=planned_trials,
                completed_results=results,
            )
            _apply_phase3_diffusion_schedule_state_to_trial_states(
                planned_trials=planned_trials,
                schedule_state=diffusion_schedule_state,
            )
            manifest["diffusion_progressive_spec_schedule"] = copy.deepcopy(diffusion_schedule_state)
            print(
                "AUTO_DIFFUSION_SPEC_SCHEDULE_SUMMARY "
                f"groups={int(diffusion_schedule_state['group_count'])} "
                f"materialized_trial_slots_total={int(diffusion_schedule_state['materialized_trial_slots_total'])} "
                f"fixed_trial_total={int(diffusion_schedule_state['fixed_trial_total'])} "
                f"estimated_progressive_trial_total={int(diffusion_schedule_state['estimated_progressive_trial_total'])} "
                f"current_stage={diffusion_schedule_state['current_stage_name']}",
                flush=True,
            )
        trial_registry_path = _write_phase3_trial_registry(
            run_dir=run_dir,
            run_id=run_id,
            stage_name="Phase3 structural_auto_iteration",
            trial_parallel=trial_parallel,
            planned_trials=planned_trials,
            scale_source=str(pinned_scale_cfg["scale_source"]),
            default_logit_scale=default_logit_scale,
            default_cash_scale=default_cash_scale,
            diffusion_schedule_state=diffusion_schedule_state,
        )
        manifest["trial_registry_path"] = str(trial_registry_path)
        print(
            "AUTO_TRIAL_REGISTRY "
            f"path={trial_registry_path} "
            f"planned={len(planned_trials)} "
            f"cached={len(results)} "
            f"pending={sum(len(items) for items in pending_trials_by_group.values())}",
            flush=True,
        )

        for algorithm_group in ("sb3", "diffusion"):
            pending_calls = pending_trials_by_group[algorithm_group]
            if not pending_calls:
                continue
            if algorithm_group == "diffusion" and diffusion_schedule_cfg["enabled"]:
                pending_by_trial_key = {
                    str(call["planned_item"]["trial_key"]): call
                    for call in pending_calls
                }
                while True:
                    diffusion_schedule_state = _compute_diffusion_schedule_state(
                        planned_trials=planned_trials,
                        completed_results=results,
                    )
                    _apply_phase3_diffusion_schedule_state_to_trial_states(
                        planned_trials=planned_trials,
                        schedule_state=diffusion_schedule_state,
                    )
                    manifest["diffusion_progressive_spec_schedule"] = copy.deepcopy(diffusion_schedule_state)
                    stage_trial_keys = [
                        str(key)
                        for key in _as_list(diffusion_schedule_state.get("current_stage_trial_keys", []))
                        if str(key).strip()
                    ]
                    if not stage_trial_keys:
                        break
                    stage_calls = [
                        pending_by_trial_key[key]
                        for key in stage_trial_keys
                        if key in pending_by_trial_key
                    ]
                    if not stage_calls:
                        break
                    print(
                        "AUTO_DIFFUSION_PROGRESSIVE_STAGE "
                        f"stage={diffusion_schedule_state['current_stage_name']} "
                        f"structural_id={diffusion_schedule_state['current_stage_structural_id']} "
                        f"selected_groups={len(_as_list(diffusion_schedule_state.get('current_stage_group_keys', [])))} "
                        f"pending_calls={len(stage_calls)}",
                        flush=True,
                    )
                    batch_outputs = _execute_phase3_algorithm_group_calls(
                        algorithm_group="diffusion",
                        calls=stage_calls,
                        parallel_workers=int(trial_parallel[algorithm_group]),
                        stage_name=(
                            "Phase3 structural_auto_iteration[diffusion]."
                            f"{diffusion_schedule_state['current_stage_name']}"
                        ),
                        diffusion_gpu_dispatch_cfg=diffusion_gpu_dispatch_cfg,
                    )
                    succeeded_trial_keys: set[str] = set()
                    for call, summary in batch_outputs:
                        planned_item = dict(call["planned_item"])
                        trial_key = str(planned_item["trial_key"])
                        result = _auto_result_from_summary(
                            planned_item=planned_item,
                            summary=summary,
                        )
                        results.append(result)
                        succeeded_trial_keys.add(trial_key)
                        pending_by_trial_key.pop(trial_key, None)
                        print(
                            "AUTO_TRIAL "
                            f"baseline={planned_item['variant']} "
                            f"structural_id={int(planned_item['structural_id'])} "
                            f"algorithm={planned_item['algorithm']} "
                            f"logit_scale={float(planned_item['logit_scale']):.2f} "
                            f"cash_scale={float(planned_item['cash_scale']):.2f} "
                            f"topk={planned_item['topk']} "
                            f"lookback={int(dict(planned_item['env']).get('lookback', env_cfg.get('lookback', 8)))} "
                            f"val_sharpe={float(result.val_sharpe):.6f} "
                            f"total_return={float(result.total_return):.6f}",
                            flush=True,
                        )
                    for stage_call in stage_calls:
                        planned_item = dict(stage_call["planned_item"])
                        trial_key = str(planned_item["trial_key"])
                        if trial_key in succeeded_trial_keys:
                            continue
                        trial_dir = Path(str(planned_item["trial_dir"]))
                        state_payload_raw = _load_json_payload(_phase3_trial_state_path(trial_dir))
                        state_payload = dict(state_payload_raw) if isinstance(state_payload_raw, dict) else {}
                        resume_action = _resolve_phase3_diffusion_resume_action(
                            planned_item=planned_item,
                            state_payload=state_payload,
                        )
                        if not bool(resume_action["should_enqueue"]):
                            pending_by_trial_key.pop(trial_key, None)
                    diffusion_schedule_state = _compute_diffusion_schedule_state(
                        planned_trials=planned_trials,
                        completed_results=results,
                    )
                    _apply_phase3_diffusion_schedule_state_to_trial_states(
                        planned_trials=planned_trials,
                        schedule_state=diffusion_schedule_state,
                    )
                    trial_registry_path = _write_phase3_trial_registry(
                        run_dir=run_dir,
                        run_id=run_id,
                        stage_name="Phase3 structural_auto_iteration",
                        trial_parallel=trial_parallel,
                        planned_trials=planned_trials,
                        scale_source=str(pinned_scale_cfg["scale_source"]),
                        default_logit_scale=default_logit_scale,
                        default_cash_scale=default_cash_scale,
                        diffusion_schedule_state=diffusion_schedule_state,
                    )
                    manifest["trial_registry_path"] = str(trial_registry_path)
                diffusion_schedule_state = _compute_diffusion_schedule_state(
                    planned_trials=planned_trials,
                    completed_results=results,
                )
                _apply_phase3_diffusion_schedule_state_to_trial_states(
                    planned_trials=planned_trials,
                    schedule_state=diffusion_schedule_state,
                )
                manifest["diffusion_progressive_spec_schedule"] = copy.deepcopy(diffusion_schedule_state)
            else:
                batch_outputs = _execute_phase3_algorithm_group_calls(
                    algorithm_group=algorithm_group,
                    calls=pending_calls,
                    parallel_workers=int(trial_parallel[algorithm_group]),
                    stage_name=f"Phase3 structural_auto_iteration[{algorithm_group}]",
                    diffusion_gpu_dispatch_cfg=diffusion_gpu_dispatch_cfg,
                )
                for call, summary in batch_outputs:
                    planned_item = dict(call["planned_item"])
                    result = _auto_result_from_summary(
                        planned_item=planned_item,
                        summary=summary,
                    )
                    results.append(result)
                    print(
                        "AUTO_TRIAL "
                        f"baseline={planned_item['variant']} "
                        f"structural_id={int(planned_item['structural_id'])} "
                        f"algorithm={planned_item['algorithm']} "
                        f"logit_scale={float(planned_item['logit_scale']):.2f} "
                        f"cash_scale={float(planned_item['cash_scale']):.2f} "
                        f"topk={planned_item['topk']} "
                        f"lookback={int(dict(planned_item['env']).get('lookback', env_cfg.get('lookback', 8)))} "
                        f"val_sharpe={float(result.val_sharpe):.6f} "
                        f"total_return={float(result.total_return):.6f}",
                        flush=True,
                    )
                trial_registry_path = _write_phase3_trial_registry(
                    run_dir=run_dir,
                    run_id=run_id,
                    stage_name="Phase3 structural_auto_iteration",
                    trial_parallel=trial_parallel,
                    planned_trials=planned_trials,
                    scale_source=str(pinned_scale_cfg["scale_source"]),
                    default_logit_scale=default_logit_scale,
                    default_cash_scale=default_cash_scale,
                    diffusion_schedule_state=diffusion_schedule_state,
                )
                manifest["trial_registry_path"] = str(trial_registry_path)
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    if scale_probe_summary is None:
        if scale_probe_results:
            _apply_soft_scores_to_auto_iteration_trials(
                scale_probe_results,
                score_weights=score_weights,
            )
        scale_probe_summary = _build_phase3_scale_probe_summary(
            scale_probe_results=scale_probe_results,
            winner_method=str(scale_probe_cfg["winner_method"]),
            std_penalty=float(scale_probe_cfg["std_penalty"]),
        )
    if isinstance(scale_probe_summary.get("winner"), dict):
        winner_payload = dict(scale_probe_summary["winner"])
        winner_log_name = (
            "AUTO_SCALE_DEFAULT_PINNED"
            if str(scale_probe_summary.get("scale_source", "")).strip().lower() == "pinned_phase30"
            else "AUTO_SCALE_PROBE_WINNER"
        )
        print(
            f"{winner_log_name} "
            f"logit_scale={float(winner_payload['logit_scale']):.4f} "
            f"cash_scale={float(winner_payload['cash_scale']):.4f} "
            f"objective={float(winner_payload.get('winner_objective', 0.0)):.6f} "
            f"val_sharpe_mean={float(winner_payload.get('val_sharpe_mean', winner_payload.get('probe_metric_mean', 0.0))):.6f}",
        )

    if not results:
        raise RuntimeError("Structural auto-iteration did not produce any trial results.")

    _apply_soft_scores_to_auto_iteration_trials(
        results,
        score_weights=score_weights,
    )
    top_k_diffusion, top_k_non_diffusion = _resolve_phase3_top2_rule(
        auto_cfg,
        stage_name="Phase3 structural_auto_iteration",
    )
    champions = select_structural_champions(
        results,
        top_k_diffusion=top_k_diffusion,
        top_k_non_diffusion=top_k_non_diffusion,
        hard_filters=hard_filters_stage1,
        diffusion_real_filters=hard_filters_real,
        runtime_mode=runtime_mode,
        score_weights=score_weights,
    )
    promotion_meta = dict(champions.get("meta", {}))
    formal_promotion_enabled = bool(real_mode_enabled)
    print(
        "AUTO_PROMOTION_MODE "
        f"formal_promotion_enabled={int(formal_promotion_enabled)} "
        f"run_mode={run_mode} "
        f"dry_run={int(bool(dry_run))}",
        flush=True,
    )
    best_overall = min(
        results,
        key=lambda x: _phase3_trial_sort_key(
            val_score=x.val_score,
            val_sharpe=x.val_sharpe,
            total_return=x.total_return,
            seed=x.seed,
            structural_id=x.structural_id,
        ),
    )

    report_trials = []
    for item in sorted(
        results,
        key=lambda x: _phase3_trial_sort_key(
            val_score=x.val_score,
            val_sharpe=x.val_sharpe,
            total_return=x.total_return,
            seed=x.seed,
            structural_id=x.structural_id,
        ),
    ):
        report_trials.append(
            _with_report_identity(
                _build_phase3_auto_iteration_trial_row_payload(
                    item=item,
                    checkpoint_path=_serialize_optional_path(item.checkpoint_path),
                ),
                manifest=manifest,
                algorithm=item.algorithm,
                variant=item.variant,
                alignment_registry=alignment_registry,
            ),
        )

    def _champion_item_payload(item: AutoIterationTrialResult, *, group: str) -> dict[str, Any]:
        return _with_report_identity(
            _build_phase3_auto_iteration_champion_row_payload(
                item=item,
                group=group,
                checkpoint_path=_serialize_optional_path(item.checkpoint_path),
            ),
            manifest=manifest,
            algorithm=item.algorithm,
            variant=item.variant,
            alignment_registry=alignment_registry,
        )

    champion_records_source = champions if formal_promotion_enabled else {"diffusion": [], "non_diffusion": []}
    champions_payload = {
        "diffusion": [
            _champion_item_payload(item, group="diffusion")
            for item in champion_records_source["diffusion"]
        ],
        "non_diffusion": [
            _champion_item_payload(item, group="non_diffusion")
            for item in champion_records_source["non_diffusion"]
        ],
    }
    tentative_champions_payload = {
        "diffusion": [
            _champion_item_payload(item, group="diffusion")
            for item in champions["diffusion"]
        ],
        "non_diffusion": [
            _champion_item_payload(item, group="non_diffusion")
            for item in champions["non_diffusion"]
        ],
    }
    report_runtime = _build_report_runtime_metadata(manifest=manifest)
    alignment_registry_path = str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH))
    phase3_scale_handoff = copy.deepcopy(dict(manifest.get("phase3_scale_handoff", {})))
    champion_payload = _build_phase3_champion_report_payload(
        manifest=manifest,
        dry_run=bool(dry_run),
        run_mode=run_mode,
        real_mode_enabled=bool(real_mode_enabled),
        formal_promotion_enabled=bool(formal_promotion_enabled),
        report_runtime=report_runtime,
        alignment_registry_path=alignment_registry_path,
        phase3_scale_handoff=phase3_scale_handoff,
        champions=champions_payload,
        promotion_meta=promotion_meta,
        tentative_champions=tentative_champions_payload,
    )
    report_payload = _build_phase3_auto_iteration_report_payload(
        manifest=manifest,
        dry_run=bool(dry_run),
        run_mode=run_mode,
        real_mode_enabled=bool(real_mode_enabled),
        formal_promotion_enabled=bool(formal_promotion_enabled),
        report_runtime=report_runtime,
        alignment_registry_path=alignment_registry_path,
        source_baseline_report=str(baseline_report_path),
        cv_folds_path=cv_folds_path,
        validation_folds=validation_folds,
        selected_baselines=selected_baselines,
        structural_specs_manifest_path=manifest.get("structural_specs_manifest_path"),
        trial_registry_path=manifest.get("trial_registry_path"),
        phase3_scale_handoff=phase3_scale_handoff,
        trial_parallel_sb3=int(trial_parallel["sb3"]),
        trial_parallel_diffusion=int(trial_parallel["diffusion"]),
        rl_candidates_config_path=rl_candidates["config_path"],
        rl_candidates_enabled_statuses=rl_candidates["enabled_statuses"],
        rl_candidates_diffusion_candidates=rl_candidates["diffusion_candidates"],
        rl_candidates_non_diffusion_candidates=rl_candidates["non_diffusion_candidates"],
        top_k_diffusion=top_k_diffusion,
        top_k_non_diffusion=top_k_non_diffusion,
        stage1_hard_filters=_hard_filter_rule_payload(hard_filters_stage1),
        real_hard_filters=_hard_filter_rule_payload(hard_filters_real),
        soft_score=_phase3_soft_score_payload(
            weights=score_weights,
            promotion_rules_path=promotion_rules_path,
        ),
        ranking_direction=RANKING_DIRECTION,
        algorithms=algorithm_names,
        scale_probe=scale_probe_summary,
        n_scale_probe_trials=len(scale_probe_results),
        n_trials=len(results),
        best_overall=_build_phase3_auto_iteration_best_overall_payload(
            item=best_overall,
            checkpoint_path=_serialize_optional_path(best_overall.checkpoint_path),
        ),
        champions=champions_payload,
        tentative_champions=tentative_champions_payload,
        promotion_meta=promotion_meta,
        trials=report_trials,
    )
    if diffusion_schedule_state is not None:
        report_payload["diffusion_progressive_spec_schedule"] = copy.deepcopy(diffusion_schedule_state)
        champion_payload["diffusion_progressive_spec_schedule"] = copy.deepcopy(diffusion_schedule_state)
    report_payload["best_overall"] = _with_report_identity(
        dict(report_payload["best_overall"]),
        manifest=manifest,
        algorithm=best_overall.algorithm,
        variant=best_overall.variant,
        alignment_registry=alignment_registry,
    )

    leaderboard_artifacts = _write_phase3_leaderboard_artifacts(
        run_dir=run_dir,
        run_id=run_id,
        report_trials=report_trials,
        runtime_mode=runtime_mode,
        stage1_hard_filters=hard_filters_stage1,
        real_hard_filters=hard_filters_real,
    )
    report_payload["leaderboard_artifacts"] = leaderboard_artifacts
    champion_payload["leaderboard_artifacts"] = leaderboard_artifacts
    manifest["leaderboard_artifacts"] = leaderboard_artifacts

    report_path = run_dir / "auto_iteration_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)
    champions_path = run_dir / "champions_report.json"
    with champions_path.open("w", encoding="utf-8") as fp:
        json.dump(champion_payload, fp, ensure_ascii=True, indent=2)
    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    write_experiment_run_metadata(
        PROJECT_ROOT,
        phase="phase3",
        run_id=run_id,
        payload={
            "workflow": "structural_auto_iteration",
            "status": "completed",
            "dry_run": bool(dry_run),
            "run_mode": str(manifest.get("run_mode", "")),
            "run_dir": str(run_dir),
            "primary_legacy_root": str(run_dir),
            "primary_report_path": str(report_path),
            "manifest_path": str(manifest_path),
            "lineage_anchors": {
                "source_baseline_report": str(baseline_report_path),
                "champions_report_path": str(champions_path),
                "trial_registry_path": str(manifest.get("trial_registry_path", "")),
            },
        },
    )
    write_experiment_phase_index(
        PROJECT_ROOT,
        phase="phase3",
        payload={
            "current_stage": "auto_iteration",
            "auto_iteration_run_dir": str(run_dir),
            "auto_iteration_report_path": str(report_path),
            "champions_report_path": str(champions_path),
            "trial_registry_path": str(manifest.get("trial_registry_path", "")),
        },
    )

    for label, items in champions_payload.items():
        for rank, payload in enumerate(items, start=1):
            print(
                "AUTO_CHAMPION "
                f"group={label} "
                f"rank={rank} "
                f"variant={payload['variant']} "
                f"algorithm={payload['algorithm']} "
                f"val_sharpe={float(payload['val_sharpe']):.6f} "
                f"checkpoint={payload.get('checkpoint_path') or '<none>'}",
            )

    print(
        "AUTO_DONE "
        f"trials={len(results)} "
        f"best_variant={best_overall.variant.signature} "
        f"best_algorithm={best_overall.algorithm} "
        f"val_sharpe={best_overall.val_sharpe:.6f} "
        f"report={report_path}",
    )

__all__ = ["run_structural_auto_iteration"]
