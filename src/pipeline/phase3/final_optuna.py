from __future__ import annotations

"""Canonical Phase 3 final Optuna orchestration implementation."""

import copy
import json
import shutil
import threading
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src import train_impl as _legacy
from src.canonical_layers import (
    sync_promoted_artifact_metadata,
    write_experiment_phase_index,
    write_experiment_run_metadata,
)
from src.metrics.scoring import RANKING_DIRECTION
from src.pipeline.phase3.common_helpers import (
    _assert_real_k_train_locked_to_15,
    _resolve_validation_folds as _phase23_resolve_validation_folds,
)
from src.pipeline.phase3.promotion_helpers import _phase3_default_scale_center_payload
from src.pipeline.phase3.report_payloads import (
    build_phase3_final_optuna_best_overall_payload as _build_phase3_final_optuna_best_overall_payload,
    build_phase3_final_optuna_finalist_row_payload as _build_phase3_final_optuna_finalist_row_payload,
    build_phase3_final_optuna_report_payload as _build_phase3_final_optuna_report_payload,
    build_phase3_final_optuna_trial_row_payload as _build_phase3_final_optuna_trial_row_payload,
)
from src.pipeline.phase4.runtime_helpers import (
    _build_env_kwargs,
    _build_fee_schedule_from_env_cfg,
    _build_run_manifest,
    _resolve_bool_flag,
    _resolve_dataset_paths,
    _set_seed,
)
from src.pipeline.promotion_payloads import (
    build_phase3_best_model_promotion_record as _build_phase3_best_model_promotion_record,
    build_phase3_best_models_report as _build_phase3_best_models_report,
)

# Transitional dependency aliases: canonical orchestration lives here, while
# many fine-grained Phase 3 helpers still remain in `src.train_impl`.
FinalOptunaTrialResult = _legacy.FinalOptunaTrialResult
FinalistCandidate = _legacy.FinalistCandidate
MODEL_ALIGNMENT_CONFIG_PATH = _legacy.MODEL_ALIGNMENT_CONFIG_PATH
PHASE3_FINAL_OPTUNA_HARD_FILTER_OBJECTIVE_PENALTY = _legacy.PHASE3_FINAL_OPTUNA_HARD_FILTER_OBJECTIVE_PENALTY
PHASE3_FINAL_OPTUNA_LEGACY_STUDY_NAMESPACE = _legacy.PHASE3_FINAL_OPTUNA_LEGACY_STUDY_NAMESPACE
PHASE3_FINAL_OPTUNA_MIN_PRUNE_FOLDS = _legacy.PHASE3_FINAL_OPTUNA_MIN_PRUNE_FOLDS
PHASE3_FINAL_OPTUNA_STUDY_NAMESPACE = _legacy.PHASE3_FINAL_OPTUNA_STUDY_NAMESPACE
PHASE4_REAL_BLIND_START_DATE = _legacy.PHASE4_REAL_BLIND_START_DATE
PROJECT_ROOT = _legacy.PROJECT_ROOT
STRUCTURAL_ALGORITHM_OFFSETS = _legacy.STRUCTURAL_ALGORITHM_OFFSETS
_Phase3FinalOptunaCudaOOM = _legacy._Phase3FinalOptunaCudaOOM
_Phase3FoldPruned = _legacy._Phase3FoldPruned
_apply_structural_overrides = _legacy._apply_structural_overrides
_as_list = _legacy._as_list
_assert_best_models_dir_integrity = _legacy._assert_best_models_dir_integrity
_assert_execution_constraints_for_real_promotion = _legacy._assert_execution_constraints_for_real_promotion
_assert_finalists_use_phase3_roster = _legacy._assert_finalists_use_phase3_roster
_assert_phase3_friction_search_disabled = _legacy._assert_phase3_friction_search_disabled
_assert_promoted_models_policy_loadable = _legacy._assert_promoted_models_policy_loadable
_build_report_runtime_metadata = _legacy._build_report_runtime_metadata
_clear_existing_best_model_artifacts = _legacy._clear_existing_best_model_artifacts
_enforce_phase3_alignment_gate = _legacy._enforce_phase3_alignment_gate
_hard_filter_rule_payload = _legacy._hard_filter_rule_payload
_is_diffusion_algorithm = _legacy._is_diffusion_algorithm
_load_json_payload = _legacy._load_json_payload
_load_model_alignment_registry = _legacy._load_model_alignment_registry
_load_optuna_module = _legacy._load_optuna_module
_load_phase3_rl_candidates = _legacy._load_phase3_rl_candidates
_load_promotion_hard_filters = _legacy._load_promotion_hard_filters
_log_phase3_pinned_scale = _legacy._log_phase3_pinned_scale
_normalize_algorithm_name = _legacy._normalize_algorithm_name
_normalize_final_optuna_trial_summary_payload = _legacy._normalize_final_optuna_trial_summary_payload
_passes_promotion_hard_filters = _legacy._passes_promotion_hard_filters
_phase3_build_final_optuna_failure_record = _legacy._phase3_build_final_optuna_failure_record
_phase3_fail_safe_cuda_cleanup = _legacy._phase3_fail_safe_cuda_cleanup
_phase3_final_optuna_fold_prune_decision = _legacy._phase3_final_optuna_fold_prune_decision
_phase3_final_optuna_objective_formula = _legacy._phase3_final_optuna_objective_formula
_phase3_final_optuna_score_payload = _legacy._phase3_final_optuna_score_payload
_phase3_fold_prune_bucket = _legacy._phase3_fold_prune_bucket
_phase3_format_patchtst_validation_message = _legacy._phase3_format_patchtst_validation_message
_phase3_optuna_categorical = _legacy._phase3_optuna_categorical
_phase3_patchtst_stride = _legacy._phase3_patchtst_stride
_phase3_resolve_patchtst_static_sampling_space = _legacy._phase3_resolve_patchtst_static_sampling_space
_phase3_sample_mixer_override = _legacy._phase3_sample_mixer_override
_phase3_sample_rl_override = _legacy._phase3_sample_rl_override
_phase3_sample_temporal_override = _legacy._phase3_sample_temporal_override
_phase3_soft_score_payload = _legacy._phase3_soft_score_payload
_phase3_summary_metric_fields = _legacy._phase3_summary_metric_fields
_phase3_summary_scale_fields = _legacy._phase3_summary_scale_fields
_phase3_trial_sort_key = _legacy._phase3_trial_sort_key
_phase3_trial_state_path = _legacy._phase3_trial_state_path
_phase3_trial_summary_path = _legacy._phase3_trial_summary_path
_phase3_validate_patchtst_optuna_sample = _legacy._phase3_validate_patchtst_optuna_sample
_resolve_auto_iteration_report_path = _legacy._resolve_auto_iteration_report_path
_resolve_loguniform_bounds = _legacy._resolve_loguniform_bounds
_resolve_phase3_final_optuna_max_trials_per_model = _legacy._resolve_phase3_final_optuna_max_trials_per_model
_resolve_phase3_final_optuna_sampler_and_pruner = _legacy._resolve_phase3_final_optuna_sampler_and_pruner
_resolve_phase3_mode_flags = _legacy._resolve_phase3_mode_flags
_resolve_phase3_pinned_default_scale = _legacy._resolve_phase3_pinned_default_scale
_resolve_phase3_run_dir = _legacy._resolve_phase3_run_dir
_resolve_phase3_top2_rule = _legacy._resolve_phase3_top2_rule
_resolve_phase3_trial_parallel = _legacy._resolve_phase3_trial_parallel
_resolve_soft_score_weights = _legacy._resolve_soft_score_weights
_run_single_diffusion_trial = _legacy._run_single_diffusion_trial
_run_single_structural_sb3_trial = _legacy._run_single_structural_sb3_trial
_safe_slug = _legacy._safe_slug
_serialize_optional_path = _legacy._serialize_optional_path
_to_optional_float = _legacy._to_optional_float
_to_optional_int = _legacy._to_optional_int
_to_optional_str = _legacy._to_optional_str
_with_report_identity = _legacy._with_report_identity
_write_json_atomic = _legacy._write_json_atomic
build_final_optuna_trial_specs = _legacy.build_final_optuna_trial_specs
build_structural_trial_specs = _legacy.build_structural_trial_specs
select_final_optuna_finalists = _legacy.select_final_optuna_finalists


def _resolve_validation_folds(
    stage_cfg: dict[str, Any],
    *,
    runtime_mode: str,
    stage_name: str,
) -> tuple[str | None, list[dict[str, str]]]:
    return _phase23_resolve_validation_folds(
        stage_cfg,
        runtime_mode=runtime_mode,
        stage_name=stage_name,
        project_root=PROJECT_ROOT,
    )

def run_final_optuna_tuning(config: dict[str, Any], *, dry_run: bool) -> None:
    seed = int(config.get("seed", 20260303))
    _set_seed(seed)

    env_cfg = dict(config.get("env", {}))
    model_cfg = dict(config.get("model", {}))
    rl_cfg = dict(config.get("rl", {}))
    search_cfg = dict(config.get("search", {}))
    final_cfg = dict(config.get("final_optuna", {}))
    deploy_only = _resolve_bool_flag(
        final_cfg.get("deploy_only", False),
        stage_name="Phase3 final_optuna_tuning",
        field_name="final_optuna.deploy_only",
        default=False,
    )
    run_cfg = dict(config.get("run", {}))
    pinned_scale_cfg = _resolve_phase3_pinned_default_scale(
        stage_cfg=final_cfg,
        stage_name="Phase3 final_optuna_tuning",
    )
    if not bool(pinned_scale_cfg["use_pinned_default_scale"]):
        raise RuntimeError(
            "Phase3 final_optuna_tuning requires use_pinned_default_scale=true for fixed Phase 3 scale handoff.",
        )
    if not bool(pinned_scale_cfg["phase32_log_local_tuning"]):
        raise RuntimeError(
            "Phase3 final_optuna_tuning requires phase32_log_local_tuning=true for pinned-scale local tuning.",
        )
    run_mode, real_mode_enabled = _resolve_phase3_mode_flags(config, dry_run=dry_run)
    runtime_mode = "REAL" if real_mode_enabled else "SMOKE"
    print(
        "PHASE3_MODE "
        f"stage=final_optuna_tuning "
        f"dry_run={int(bool(dry_run))} "
        f"run_mode={run_mode} "
        f"real_mode_enabled={int(real_mode_enabled)}",
        flush=True,
    )
    if deploy_only:
        print(
            "FINAL_OPTUNA_DEPLOY_ONLY "
            f"enabled=1 run_mode={run_mode} dry_run={int(bool(dry_run))}",
            flush=True,
        )
    _assert_real_k_train_locked_to_15(
        stage_name="Phase3 final_optuna_tuning",
        runtime_mode=run_mode,
        env_cfg=env_cfg,
        search_cfg=search_cfg,
        require_search_topk=True,
    )
    _assert_phase3_friction_search_disabled(
        stage_name="Phase3 final_optuna_tuning",
        search_cfg=search_cfg,
    )
    hard_filters = _load_promotion_hard_filters(final_cfg)
    promotion_rules_path, score_weights = _resolve_soft_score_weights(final_cfg)
    print(
        "FINAL_OPTUNA_FILTER_POLICY "
        f"real_filters=min_total_return:{hard_filters.min_total_return:.6f},"
        f"max_drawdown:{hard_filters.max_drawdown_limit:.6f},"
        f"max_turnover:{hard_filters.max_turnover_limit:.6f} "
        f"ranking_direction={RANKING_DIRECTION}",
        flush=True,
    )
    validation_runtime_mode = "REAL" if (run_mode == "REAL" or dry_run) else "SMOKE"
    cv_folds_path, validation_folds = _resolve_validation_folds(
        final_cfg,
        runtime_mode=validation_runtime_mode,
        stage_name="Phase3 final_optuna_tuning",
    )
    if dry_run and validation_folds:
        validation_folds = validation_folds[:1]
    if dry_run:
        print(
            "FINAL_OPTUNA_DRY_RUN_FASTPATH "
            f"validation_folds={len(validation_folds)}",
            flush=True,
        )
    _log_phase3_pinned_scale(
        stage_label="Phase 3-2",
        logit_scale=float(pinned_scale_cfg["logit_scale"]),
        cash_scale=float(pinned_scale_cfg["cash_scale"]),
        log_local_tuning=bool(pinned_scale_cfg["phase32_log_local_tuning"]),
    )
    print(
        "FINAL_OPTUNA_PINNED_SCALE "
        f"scale_source={pinned_scale_cfg['scale_source']} "
        f"logit_scale={float(pinned_scale_cfg['logit_scale']):.4f} "
        f"cash_scale={float(pinned_scale_cfg['cash_scale']):.4f}",
        flush=True,
    )

    report_path = _resolve_auto_iteration_report_path(final_cfg)
    with report_path.open("r", encoding="utf-8") as fp:
        auto_report = json.load(fp)

    top_k_diffusion, top_k_non_diffusion = _resolve_phase3_top2_rule(
        final_cfg,
        stage_name="Phase3 final_optuna_tuning",
    )
    rl_candidates = _load_phase3_rl_candidates(final_cfg)
    alignment_registry = _load_model_alignment_registry()
    finalists = select_final_optuna_finalists(
        auto_report,
        top_k_diffusion=top_k_diffusion,
        top_k_non_diffusion=top_k_non_diffusion,
        hard_filters=hard_filters,
        runtime_mode=runtime_mode,
        score_weights=score_weights,
    )
    _assert_finalists_use_phase3_roster(
        finalists,
        rl_candidates=rl_candidates,
        alignment_registry=alignment_registry,
        allow_smoke_tier=not real_mode_enabled,
        allow_banned_tier=bool(dry_run),
    )
    if not finalists:
        raise RuntimeError("No finalists selected for final Optuna tuning.")

    for finalist in finalists:
        _enforce_phase3_alignment_gate(
            algorithm=finalist.algorithm,
            stage_name="Phase3 final_optuna_tuning",
            alignment_registry=alignment_registry,
            allow_smoke_tier=not real_mode_enabled,
            allow_banned_tier=bool(dry_run),
        )

    optuna_cfg = dict(search_cfg.get("optuna", {}))
    use_real_optuna = bool(optuna_cfg.get("enabled", True))
    env_search_cfg = dict(search_cfg.get("env", {}))
    lookback_choices = [int(v) for v in _as_list(env_search_cfg.get("lookback", [12, 16, 24, 32, 64]))]
    if not lookback_choices:
        lookback_choices = [int(env_cfg.get("lookback", 12))]
    default_lookback = int(env_cfg.get("lookback", lookback_choices[0]))
    if default_lookback not in lookback_choices:
        default_lookback = int(lookback_choices[0])
    max_lookback = max([default_lookback, *lookback_choices])
    trial_plan: list[tuple[int, int, FinalistCandidate, dict[str, Any]]] = []
    if not use_real_optuna:
        for finalist_idx, finalist in enumerate(finalists, start=1):
            specs = build_final_optuna_trial_specs(
                finalist,
                model_cfg=model_cfg,
                env_cfg=env_cfg,
                rl_cfg=rl_cfg,
                search_cfg=search_cfg,
                dry_run=dry_run,
                seed=seed + finalist_idx * 97,
            )
            for trial_id, spec in enumerate(specs, start=1):
                trial_plan.append((finalist_idx, trial_id, finalist, spec))
                max_lookback = max(max_lookback, int(spec["env"]["lookback"]))

    trial_parallel = _resolve_phase3_trial_parallel(
        stage_cfg=final_cfg,
        stage_name="Phase3 final_optuna_tuning",
    )
    print(
        "FINAL_OPTUNA_TRIAL_PARALLEL "
        f"sb3={int(trial_parallel['sb3'])} "
        f"diffusion={int(trial_parallel['diffusion'])}",
        flush=True,
    )
    run_id, run_dir, resumed_run = _resolve_phase3_run_dir(
        run_cfg=run_cfg,
        default_output_dir="runs/final_optuna",
        expected_model_signature="phase3_final_optuna_tuning",
    )
    final_optuna_study_namespace = PHASE3_FINAL_OPTUNA_STUDY_NAMESPACE
    abandoned_legacy_run_id: str | None = None
    abandoned_legacy_run_dir: Path | None = None
    existing_run_manifest_payload = _load_json_payload(run_dir / "run_manifest.json")
    existing_run_manifest = (
        dict(existing_run_manifest_payload)
        if isinstance(existing_run_manifest_payload, dict)
        else {}
    )
    existing_study_namespace = str(existing_run_manifest.get("optuna_study_namespace", "")).strip()
    run_dir_has_artifacts = any(run_dir.iterdir())
    if deploy_only and not run_dir_has_artifacts:
        raise RuntimeError(
            "final_optuna.deploy_only requires an existing run directory with trial artifacts. "
            f"Set run.resume_dir or run.resume_run_id. run_dir={run_dir}",
        )
    if bool(resumed_run) and run_dir_has_artifacts and existing_study_namespace != final_optuna_study_namespace:
        abandoned_legacy_run_id = str(run_id)
        abandoned_legacy_run_dir = Path(run_dir)
        replacement_run_id = (
            datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            + "-staticfix"
        )
        replacement_run_dir = abandoned_legacy_run_dir.parent / replacement_run_id
        suffix = 1
        while replacement_run_dir.exists():
            suffix += 1
            replacement_run_id = (
                datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
                + f"-staticfix-{suffix}"
            )
            replacement_run_dir = abandoned_legacy_run_dir.parent / replacement_run_id
        replacement_run_dir.mkdir(parents=True, exist_ok=False)
        run_id = replacement_run_id
        run_dir = replacement_run_dir
        resumed_run = False
        print(
            "FINAL_OPTUNA_STUDY_ABANDON "
            f"old_run_id={abandoned_legacy_run_id} "
            f"old_run_dir={abandoned_legacy_run_dir} "
            "reason=invalid_dynamic_search_space "
            f"old_study_namespace={existing_study_namespace or PHASE3_FINAL_OPTUNA_LEGACY_STUDY_NAMESPACE} "
            f"new_run_id={run_id} "
            f"new_run_dir={run_dir} "
            f"new_study_namespace={final_optuna_study_namespace}",
            flush=True,
        )
    print(
        "FINAL_OPTUNA_RUN_DIR "
        f"run_id={run_id} "
        f"run_dir={run_dir} "
        f"resumed={int(bool(resumed_run))}",
        flush=True,
    )

    data_version = str(run_cfg.get("data_version", "tiny_synth_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase3_final_optuna_tuning",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
        run_mode=run_mode,
    )
    manifest["resumed"] = bool(resumed_run)
    manifest["optuna_study_namespace"] = final_optuna_study_namespace
    manifest["optuna_search_space_contract"] = {
        "static_categorical_search_space": True,
        "legacy_study_namespace": PHASE3_FINAL_OPTUNA_LEGACY_STUDY_NAMESPACE,
    }
    manifest["phase3_scale_handoff"] = {
        "scale_source": str(pinned_scale_cfg["scale_source"]),
        "default_scale_center": _phase3_default_scale_center_payload(
            logit_scale=pinned_scale_cfg["logit_scale"],
            cash_scale=pinned_scale_cfg["cash_scale"],
        ),
        "use_pinned_default_scale": bool(pinned_scale_cfg["use_pinned_default_scale"]),
        "phase32_log_local_tuning": bool(pinned_scale_cfg["phase32_log_local_tuning"]),
    }
    if abandoned_legacy_run_dir is not None and abandoned_legacy_run_id is not None:
        manifest["abandoned_legacy_run"] = {
            "run_id": str(abandoned_legacy_run_id),
            "run_dir": str(abandoned_legacy_run_dir),
            "reason": "invalid_dynamic_search_space",
        }

    env_cfg_for_dataset = copy.deepcopy(env_cfg)
    env_cfg_for_dataset["lookback"] = max_lookback
    if bool(env_cfg_for_dataset.get("use_tiny_data", True)):
        tiny_days = int(env_cfg_for_dataset.get("tiny_days", max_lookback + 4))
        env_cfg_for_dataset["tiny_days"] = max(tiny_days, max_lookback + 4)

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg_for_dataset,
        prefix="final_optuna_tuning_",
    )

    results_by_key: dict[tuple[str, int], FinalOptunaTrialResult] = {}
    results_lock = threading.Lock()

    def _finalist_run_dir(finalist: FinalistCandidate) -> Path:
        return run_dir / "finalists" / _safe_slug(finalist.finalist_id)

    def _finalist_trial_dir(finalist: FinalistCandidate, trial_id: int) -> Path:
        return _finalist_run_dir(finalist) / "trials" / f"trial_{int(trial_id):03d}"

    def _finalist_trial_spec_path(trial_dir: Path) -> Path:
        return trial_dir / "trial_spec.json"

    def _finalist_trial_state_path(trial_dir: Path) -> Path:
        return trial_dir / "trial_state.json"

    def _finalist_trial_summary_path(trial_dir: Path) -> Path:
        return trial_dir / "trial_summary.json"

    def _write_finalist_trial_spec_if_missing(
        *,
        trial_dir: Path,
        payload: dict[str, Any],
    ) -> Path:
        path = _finalist_trial_spec_path(trial_dir)
        existing = _load_json_payload(path)
        if not isinstance(existing, dict):
            _write_json_atomic(path, payload)
        return path

    def _ensure_finalist_trial_state(
        *,
        finalist: FinalistCandidate,
        trial_id: int,
        trial_dir: Path,
        trial_spec_path: Path,
    ) -> dict[str, Any]:
        path = _finalist_trial_state_path(trial_dir)
        template = {
            "manifest_version": 1,
            "stage_name": "Phase3 final_optuna_tuning",
            "finalist_id": finalist.finalist_id,
            "group": finalist.group,
            "group_rank": int(finalist.rank),
            "variant": finalist.variant.signature,
            "algorithm": finalist.algorithm,
            "trial_id": int(trial_id),
            "trial_dir": str(trial_dir),
            "trial_spec_path": str(trial_spec_path),
            "trial_summary_path": str(_finalist_trial_summary_path(trial_dir)),
            "status": "pending",
            "checkpoint_path": None,
            "last_error": None,
            "failure_type": None,
            "failure_stage": None,
            "failure_context": None,
            "artifact_policy": {
                "mode": "screening_only",
                "deploy_after_trial": False,
                "checkpoint_expected": False,
                "checkpoint_generated": False,
            },
            "seed_runs": {},
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        existing = _load_json_payload(path)
        if not isinstance(existing, dict):
            _write_json_atomic(path, template)
            return template
        merged = dict(template)
        merged.update(existing)
        merged["seed_runs"] = dict(template["seed_runs"]) | dict(existing.get("seed_runs", {}))
        merged["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json_atomic(path, merged)
        return merged

    def _update_finalist_trial_state(
        trial_dir: Path,
        mutator: Callable[[dict[str, Any]], dict[str, Any] | None],
    ) -> dict[str, Any]:
        path = _finalist_trial_state_path(trial_dir)
        existing = _load_json_payload(path)
        state = dict(existing) if isinstance(existing, dict) else {}
        updated = mutator(state)
        if updated is None:
            updated = state
        updated["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json_atomic(path, updated)
        return updated

    def _load_finalist_trial_summary_payload(trial_dir: Path) -> dict[str, Any] | None:
        payload = _load_json_payload(_finalist_trial_summary_path(trial_dir))
        if not isinstance(payload, dict):
            return None
        return _normalize_final_optuna_trial_summary_payload(
            trial_dir=trial_dir,
            payload=payload,
        )

    def _result_from_finalist_trial_summary(
        *,
        finalist: FinalistCandidate,
        payload: dict[str, Any],
    ) -> FinalOptunaTrialResult:
        metrics_agg = copy.deepcopy(dict(payload.get("metrics_agg", {})))
        objective_payload_raw = payload.get("objective", {})
        objective_payload = (
            copy.deepcopy(dict(objective_payload_raw))
            if isinstance(objective_payload_raw, dict)
            else {}
        )
        if "score" not in objective_payload:
            objective_payload = _phase3_final_optuna_score_payload(
                val_sharpe=float(payload.get("val_sharpe", 0.0)),
                total_return=float(payload.get("total_return", 0.0)),
                metrics_agg=metrics_agg,
                aggregate_method=aggregate_method,
                aggregate_std_penalty=aggregate_std_penalty,
                runtime_mode=runtime_mode,
                hard_filters=hard_filters,
            )
        metrics_agg.setdefault(
            "final_optuna_objective_formula",
            str(objective_payload.get("formula", "")),
        )
        metrics_agg.setdefault(
            "final_optuna_objective_raw",
            float(objective_payload.get("raw_score", payload.get("val_score", 0.0))),
        )
        metrics_agg.setdefault(
            "final_optuna_objective_value",
            float(objective_payload.get("score", payload.get("val_score", 0.0))),
        )
        metrics_agg.setdefault(
            "final_optuna_objective_hard_filters_passed",
            bool(objective_payload.get("hard_filters_passed", True)),
        )
        metrics_agg.setdefault(
            "final_optuna_objective_hard_filter_reason",
            objective_payload.get("hard_filter_reason"),
        )
        checkpoint_value = payload.get("checkpoint_path")
        checkpoint_path = None
        if checkpoint_value not in {None, ""}:
            checkpoint_path = Path(str(checkpoint_value))
        return FinalOptunaTrialResult(
            finalist=finalist,
            trial_id=int(payload.get("trial_id", 0)),
            seed=int(payload.get("seed", finalist.seed)),
            logit_scale=float(payload.get("logit_scale", finalist.logit_scale)),
            cash_scale=float(payload.get("cash_scale", finalist.cash_scale)),
            topk=_to_optional_int(payload.get("topk")),
            lookback=int(payload.get("lookback", env_cfg.get("lookback", 8))),
            band_weight=float(payload.get("band_weight", env_cfg.get("band_weight", 0.0))),
            band_notional=float(payload.get("band_notional", env_cfg.get("band_notional", 0.0))),
            min_trade_notional=float(
                payload.get("min_trade_notional", env_cfg.get("min_trade_notional", 0.0)),
            ),
            min_weight=float(payload.get("min_weight", env_cfg.get("min_weight", 0.0))),
            rl_overrides=copy.deepcopy(dict(payload.get("rl_overrides", {}))),
            temporal_override=copy.deepcopy(dict(payload.get("temporal_override", {}))),
            mixer_override=copy.deepcopy(dict(payload.get("mixer_override", {}))),
            val_sharpe=float(payload.get("val_sharpe", 0.0)),
            total_return=float(payload.get("total_return", 0.0)),
            checkpoint_path=checkpoint_path,
            metrics_by_fold=copy.deepcopy(list(payload.get("metrics_by_fold", []))),
            metrics_agg=metrics_agg,
            val_score=float(objective_payload.get("score", payload.get("val_score", 0.0))),
        )

    def _store_final_result(result: FinalOptunaTrialResult) -> None:
        with results_lock:
            results_by_key[(result.finalist.finalist_id, int(result.trial_id))] = result

    def _write_final_optuna_trial_registry() -> Path:
        records: list[dict[str, Any]] = []
        for finalist in finalists:
            trials_root = _finalist_run_dir(finalist) / "trials"
            if not trials_root.exists():
                continue
            for trial_dir in sorted(path for path in trials_root.iterdir() if path.is_dir()):
                spec_payload = _load_json_payload(_finalist_trial_spec_path(trial_dir))
                state_payload = _load_json_payload(_finalist_trial_state_path(trial_dir))
                summary_payload = _load_json_payload(_finalist_trial_summary_path(trial_dir))
                state_dict = dict(state_payload) if isinstance(state_payload, dict) else {}
                summary_dict = dict(summary_payload) if isinstance(summary_payload, dict) else {}
                spec_dict = dict(spec_payload) if isinstance(spec_payload, dict) else {}
                records.append(
                    {
                        "finalist_id": finalist.finalist_id,
                        "baseline_variant": finalist.variant.signature,
                        "algorithm": finalist.algorithm,
                        "trial_id": int(state_dict.get("trial_id", spec_dict.get("trial_id", 0))),
                        "status": str(state_dict.get("status", "pending")),
                        "trial_dir": str(trial_dir),
                        "trial_spec_path": str(_finalist_trial_spec_path(trial_dir)),
                        "trial_state_path": str(_finalist_trial_state_path(trial_dir)),
                        "trial_summary_path": str(_finalist_trial_summary_path(trial_dir)),
                        "checkpoint_path": state_dict.get("checkpoint_path"),
                        "last_error": state_dict.get("last_error"),
                        "failure_type": state_dict.get("failure_type", summary_dict.get("failure_type")),
                        "failure_stage": state_dict.get("failure_stage", summary_dict.get("failure_stage")),
                        "failure_context": copy.deepcopy(
                            dict(
                                state_dict.get(
                                    "failure_context",
                                    summary_dict.get("failure_context", {}),
                                )
                                or {},
                            ),
                        ),
                        "lookback": spec_dict.get("env", {}).get("lookback")
                        if isinstance(spec_dict.get("env"), dict)
                        else None,
                        "logit_scale": spec_dict.get("mapping", {}).get("logit_scale")
                        if isinstance(spec_dict.get("mapping"), dict)
                        else None,
                        "cash_scale": spec_dict.get("mapping", {}).get("cash_scale")
                        if isinstance(spec_dict.get("mapping"), dict)
                        else None,
                        "topk": spec_dict.get("mapping", {}).get("topk")
                        if isinstance(spec_dict.get("mapping"), dict)
                        else None,
                        "scale_source": spec_dict.get("scale_source", summary_dict.get("scale_source")),
                        "default_scale_center": copy.deepcopy(
                            dict(
                                spec_dict.get(
                                    "default_scale_center",
                                    summary_dict.get("default_scale_center", {}),
                                )
                                or {},
                            ),
                        ),
                        "temporal": copy.deepcopy(dict(spec_dict.get("temporal", {}))),
                        "mixer": copy.deepcopy(dict(spec_dict.get("mixer", {}))),
                        "mapping": copy.deepcopy(dict(spec_dict.get("mapping", {}))),
                        "env": copy.deepcopy(dict(spec_dict.get("env", {}))),
                        "rl": copy.deepcopy(dict(spec_dict.get("rl", {}))),
                        "seed_runs": copy.deepcopy(dict(state_dict.get("seed_runs", {}))),
                        "artifact_policy": copy.deepcopy(
                            dict(
                                state_dict.get(
                                    "artifact_policy",
                                    summary_dict.get("artifact_policy", {}),
                                )
                                or {},
                            ),
                        ),
                        "metrics_agg": copy.deepcopy(dict(summary_dict.get("metrics_agg", {}))),
                        "val_score": summary_dict.get("val_score"),
                        "objective": copy.deepcopy(dict(summary_dict.get("objective", {})))
                        if isinstance(summary_dict.get("objective"), dict)
                        else {},
                    },
                )
        payload = {
            "manifest_version": 1,
            "run_id": str(run_id),
            "stage_name": "Phase3 final_optuna_tuning",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "trial_parallel": {
                "sb3": int(trial_parallel["sb3"]),
                "diffusion": int(trial_parallel["diffusion"]),
            },
            "scale_source": str(pinned_scale_cfg["scale_source"]),
            "default_scale_center": _phase3_default_scale_center_payload(
                logit_scale=pinned_scale_cfg["logit_scale"],
                cash_scale=pinned_scale_cfg["cash_scale"],
            ),
            "records": records,
        }
        path = run_dir / "trial_registry.json"
        _write_json_atomic(path, payload)
        return path

    trial_registry_path: Path | None = None

    def _refresh_final_optuna_trial_registry() -> Path:
        path = _write_final_optuna_trial_registry()
        manifest["trial_registry_path"] = str(path)
        return path

    def _load_abandoned_legacy_trial0(finalist: FinalistCandidate) -> dict[str, Any] | None:
        if abandoned_legacy_run_dir is None:
            return None
        trial_dir = (
            abandoned_legacy_run_dir
            / "finalists"
            / _safe_slug(finalist.finalist_id)
            / "trials"
            / "trial_001"
        )
        if not trial_dir.exists():
            return None
        spec_payload = _load_json_payload(_finalist_trial_spec_path(trial_dir))
        if not isinstance(spec_payload, dict):
            return None
        state_payload = _load_json_payload(_finalist_trial_state_path(trial_dir))
        summary_payload = _load_json_payload(_finalist_trial_summary_path(trial_dir))
        spec_dict = dict(spec_payload)
        state_dict = dict(state_payload) if isinstance(state_payload, dict) else {}
        summary_dict = dict(summary_payload) if isinstance(summary_payload, dict) else {}
        params = copy.deepcopy(dict(spec_dict.get("trial_params", {})))
        temporal_payload = dict(spec_dict.get("temporal", {}))
        mixer_payload = dict(spec_dict.get("mixer", {}))
        mapping_payload = dict(spec_dict.get("mapping", {}))
        env_payload = dict(spec_dict.get("env", {}))
        rl_payload = dict(spec_dict.get("rl", {}))
        params.setdefault("lookback", int(env_payload.get("lookback", default_lookback)))
        params.setdefault("logit_scale", float(mapping_payload.get("logit_scale", finalist.logit_scale)))
        params.setdefault("cash_scale", float(mapping_payload.get("cash_scale", finalist.cash_scale)))
        if "learning_rate" not in params and "learning_rate" in rl_payload:
            params["learning_rate"] = float(rl_payload["learning_rate"])
        if finalist.variant.temporal == "PatchTST":
            params.setdefault("enc_patch_len", int(temporal_payload.get("patch_len", 16)))
            params.setdefault(
                "enc_stride_ratio",
                float(
                    temporal_payload.get(
                        "stride_ratio",
                        float(temporal_payload.get("stride", 1)) / max(1.0, float(temporal_payload.get("patch_len", 1))),
                    ),
                ),
            )
            params.setdefault("enc_d_model", int(temporal_payload.get("d_model", 128)))
            params.setdefault("enc_n_heads", int(temporal_payload.get("n_heads", 8)))
            params.setdefault(
                "enc_n_layers",
                int(temporal_payload.get("n_layers", temporal_payload.get("num_layers", 3))),
            )
        elif finalist.variant.temporal == "TCN":
            params.setdefault("enc_kernel_size", int(temporal_payload.get("kernel_size", 3)))
            params.setdefault("enc_num_layers", int(temporal_payload.get("num_layers", 6)))
            params.setdefault("enc_channels", int(temporal_payload.get("channel_width", 64)))
        elif finalist.variant.temporal == "Mamba":
            params.setdefault("enc_d_model", int(temporal_payload.get("d_model", 128)))
            params.setdefault("enc_n_layers", int(temporal_payload.get("n_layers", 4)))
            params.setdefault("enc_d_conv", int(temporal_payload.get("d_conv", 2)))
        if finalist.variant.mixer == "Attn":
            params.setdefault("mix_n_heads", int(mixer_payload.get("n_heads", 8)))
            params.setdefault("mix_num_layers", int(mixer_payload.get("num_layers", 1)))
        elif finalist.variant.mixer == "DeepSets":
            params.setdefault("mix_hidden_dim", int(mixer_payload.get("hidden_dim", 128)))
            params.setdefault("mix_num_layers", int(mixer_payload.get("num_layers", 2)))
        objective_payload = dict(summary_dict.get("objective", {})) if isinstance(summary_dict.get("objective"), dict) else {}
        value = _to_optional_float(objective_payload.get("score"))
        if value is None:
            value = _to_optional_float(summary_dict.get("val_score"))
        return {
            "params": params,
            "value": value,
            "status": str(state_dict.get("status", summary_dict.get("status", "unknown"))),
            "last_error": state_dict.get("last_error", summary_dict.get("last_error")),
            "trial_dir": trial_dir,
        }

    def _load_existing_finalist_results(finalist: FinalistCandidate) -> list[FinalOptunaTrialResult]:
        items: list[FinalOptunaTrialResult] = []
        trials_root = _finalist_run_dir(finalist) / "trials"
        if not trials_root.exists():
            return items
        for trial_dir in sorted(path for path in trials_root.iterdir() if path.is_dir()):
            payload = _load_finalist_trial_summary_payload(trial_dir)
            if payload is None and deploy_only:
                raw_payload = _load_json_payload(_finalist_trial_summary_path(trial_dir))
                if isinstance(raw_payload, dict):
                    if (
                        _to_optional_float(raw_payload.get("val_score")) is not None
                        or _to_optional_float(raw_payload.get("val_sharpe")) is not None
                    ):
                        payload = dict(raw_payload)
                        payload["checkpoint_path"] = None
            if payload is None:
                continue
            items.append(
                _result_from_finalist_trial_summary(
                    finalist=finalist,
                    payload=payload,
                ),
            )
        return items

    def _finalist_best_trial_deploy_dir(finalist: FinalistCandidate, trial_id: int) -> Path:
        return _finalist_trial_dir(finalist, trial_id) / "best_trial_deploy"

    def _resolve_best_trial_deploy_window(
        *,
        env_cfg_local: dict[str, Any],
        tiny_paths: dict[str, Path],
        logit_scale: float,
        cash_scale: float,
        topk: int | None,
    ) -> tuple[str | None, str]:
        if not validation_folds:
            raise RuntimeError("Best-trial deploy requires validation folds to bound train/val window.")
        deploy_end = str(validation_folds[-1]["val_end"])
        if pd.Timestamp(deploy_end) >= pd.Timestamp(PHASE4_REAL_BLIND_START_DATE):
            raise ValueError(
                "Best-trial deploy window must end before blind/test data. "
                f"deploy_end={deploy_end} blind_start={PHASE4_REAL_BLIND_START_DATE}",
            )
        deploy_start = _to_optional_str(env_cfg_local.get("episode_start_date"))
        if deploy_start is not None:
            return deploy_start, deploy_end
        from src.envs import StockEnv

        fee_schedule_local = _build_fee_schedule_from_env_cfg(env_cfg_local)
        env_kwargs = _build_env_kwargs(
            env_cfg=env_cfg_local,
            tiny_paths=tiny_paths,
            fee_schedule=fee_schedule_local,
            logit_scale=logit_scale,
            cash_scale=cash_scale,
            topk=topk,
        )
        env_kwargs["episode_end_date"] = deploy_end
        probe_env = StockEnv(**env_kwargs)
        try:
            calendar = probe_env.calendar
            if len(calendar) < 1:
                raise RuntimeError("Best-trial deploy calendar is empty; check dataset paths.")
            deploy_start = str(pd.Timestamp(calendar[0]).date())
        finally:
            probe_env.close()
        return deploy_start, deploy_end

    def _resolve_deploy_artifact_stale_reason(
        *,
        deploy_artifact: dict[str, Any],
        expected_start: str | None,
        expected_end: str,
    ) -> str | None:
        existing_end = _to_optional_str(
            deploy_artifact.get("deploy_window_end_date", deploy_artifact.get("deploy_end_date")),
        )
        existing_start = _to_optional_str(
            deploy_artifact.get("deploy_window_start_date", deploy_artifact.get("deploy_start_date")),
        )
        if not existing_end:
            return "missing_deploy_window_end"
        try:
            if pd.Timestamp(existing_end) >= pd.Timestamp(PHASE4_REAL_BLIND_START_DATE):
                return "deploy_end_ge_blind_start"
        except Exception:
            return "invalid_deploy_window_end"
        if existing_end != expected_end:
            return "deploy_window_end_mismatch"
        if expected_start is not None and existing_start not in {None, expected_start}:
            return "deploy_window_start_mismatch"
        return None

    def _materialize_final_optuna_best_trial_checkpoint(
        result: FinalOptunaTrialResult,
    ) -> FinalOptunaTrialResult:
        trial_dir = _finalist_trial_dir(result.finalist, result.trial_id)
        deploy_run_dir = _finalist_best_trial_deploy_dir(result.finalist, result.trial_id)
        summary_payload = _load_json_payload(_finalist_trial_summary_path(trial_dir))
        summary_dict = dict(summary_payload) if isinstance(summary_payload, dict) else {}
        deploy_env_cfg = copy.deepcopy(env_cfg_for_dataset)
        deploy_env_cfg["lookback"] = max(
            int(deploy_env_cfg.get("lookback", result.lookback)),
            int(result.lookback),
        )
        if bool(deploy_env_cfg.get("use_tiny_data", True)):
            deploy_env_cfg["tiny_days"] = max(
                int(deploy_env_cfg.get("tiny_days", deploy_env_cfg["lookback"] + 4)),
                int(deploy_env_cfg["lookback"]) + 4,
            )
        deploy_tiny_paths, deploy_dataset_holder = _resolve_dataset_paths(
            deploy_env_cfg,
            prefix=f"final_optuna_best_trial_{_safe_slug(result.finalist.finalist_id)}_",
        )
        try:
            deploy_window_start, deploy_window_end = _resolve_best_trial_deploy_window(
                env_cfg_local=deploy_env_cfg,
                tiny_paths=deploy_tiny_paths,
                logit_scale=float(result.logit_scale),
                cash_scale=float(result.cash_scale),
                topk=result.topk,
            )
            existing_deploy_artifact = dict(summary_dict.get("deploy_artifact", {}) or {})
            stale_reason = None
            if result.checkpoint_path is not None and result.checkpoint_path.exists():
                stale_reason = _resolve_deploy_artifact_stale_reason(
                    deploy_artifact=existing_deploy_artifact,
                    expected_start=deploy_window_start,
                    expected_end=deploy_window_end,
                )
                if stale_reason is None:
                    return result
            if stale_reason is not None:
                stale_payload = {
                    **existing_deploy_artifact,
                    "status": "stale_full_calendar",
                    "stale_reason": stale_reason,
                    "stale_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                summary_dict["deploy_artifact"] = stale_payload
                _write_json_atomic(_finalist_trial_summary_path(trial_dir), summary_dict)
                _update_finalist_trial_state(
                    trial_dir,
                    lambda state, payload=copy.deepcopy(stale_payload): {
                        **state,
                        "deploy_artifact": payload,
                    },
                )
                if deploy_run_dir.exists():
                    shutil.rmtree(deploy_run_dir)
            trial_model_cfg = _apply_structural_overrides(
                base_model_cfg=model_cfg,
                variant=result.finalist.variant,
                temporal_override=copy.deepcopy(dict(result.temporal_override)),
                mixer_override=copy.deepcopy(dict(result.mixer_override)),
            )
            trial_env_cfg = copy.deepcopy(env_cfg)
            trial_env_cfg.update(
                {
                    "lookback": int(result.lookback),
                    "band_weight": float(result.band_weight),
                    "band_notional": float(result.band_notional),
                    "min_trade_notional": float(result.min_trade_notional),
                    "min_weight": float(result.min_weight),
                },
            )
            trial_env_cfg["episode_end_date"] = deploy_window_end
            if deploy_window_start is not None:
                trial_env_cfg["episode_start_date"] = deploy_window_start
            if bool(trial_env_cfg.get("use_tiny_data", True)):
                trial_env_cfg["tiny_days"] = int(deploy_env_cfg["tiny_days"])
            trial_rl_cfg = copy.deepcopy(rl_cfg)
            algo_cfg = dict(trial_rl_cfg.get(result.finalist.algorithm, {}))
            algo_cfg.update(dict(result.rl_overrides))
            trial_rl_cfg[result.finalist.algorithm] = algo_cfg
            print(
                "FINAL_OPTUNA_BEST_TRIAL_DEPLOY_START "
                f"finalist={result.finalist.finalist_id} "
                f"trial_id={int(result.trial_id)} "
                f"algorithm={result.finalist.algorithm} "
                f"deploy_run_dir={deploy_run_dir}",
                flush=True,
            )
            if _is_diffusion_algorithm(result.finalist.algorithm):
                (
                    _deploy_val_sharpe,
                    _deploy_total_return,
                    checkpoint_path,
                    _deploy_metrics_by_fold,
                    _deploy_metrics_agg,
                    _deploy_val_score,
                ) = _run_single_diffusion_trial(
                    variant=result.finalist.variant,
                    algorithm=result.finalist.algorithm,
                    seed=int(result.seed),
                    structural_id=int(result.trial_id),
                    logit_scale=float(result.logit_scale),
                    cash_scale=float(result.cash_scale),
                    topk=result.topk,
                    validation_folds=[],
                    env_cfg=trial_env_cfg,
                    model_cfg=trial_model_cfg,
                    rl_cfg=trial_rl_cfg,
                    tiny_paths=deploy_tiny_paths,
                    run_dir=deploy_run_dir,
                    dry_run=dry_run,
                    deploy_after_trial=True,
                )
            else:
                (
                    _deploy_val_sharpe,
                    _deploy_total_return,
                    checkpoint_path,
                    _deploy_metrics_by_fold,
                    _deploy_metrics_agg,
                    _deploy_val_score,
                ) = _run_single_structural_sb3_trial(
                    variant=result.finalist.variant,
                    algorithm=result.finalist.algorithm,
                    seed=int(result.seed),
                    structural_id=int(result.trial_id),
                    logit_scale=float(result.logit_scale),
                    cash_scale=float(result.cash_scale),
                    topk=result.topk,
                    validation_folds=[],
                    env_cfg=trial_env_cfg,
                    model_cfg=trial_model_cfg,
                    rl_cfg=trial_rl_cfg,
                    tiny_paths=deploy_tiny_paths,
                    run_dir=deploy_run_dir,
                    dry_run=dry_run,
                    deploy_after_trial=True,
                )
        finally:
            if deploy_dataset_holder is not None:
                deploy_dataset_holder.cleanup()

        if checkpoint_path is None:
            raise RuntimeError(
                "Best-trial deploy did not produce a checkpoint: "
                f"finalist={result.finalist.finalist_id} trial_id={int(result.trial_id)}",
            )

        deploy_artifact = {
            "status": "done",
            "checkpoint_path": str(checkpoint_path),
            "run_dir": str(deploy_run_dir),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "deploy_window_start_date": deploy_window_start,
            "deploy_window_end_date": deploy_window_end,
            "deploy_window_source": {
                "cv_folds_path": cv_folds_path,
                "fold_id": validation_folds[-1]["fold_id"] if validation_folds else None,
                "policy": "phase3_train_plus_val",
            },
        }
        deploy_summary_path = deploy_run_dir / "trial_summary.json"
        deploy_summary_payload = _load_json_payload(deploy_summary_path)
        if isinstance(deploy_summary_payload, dict):
            deploy_summary_payload.update(
                {
                    "deploy_window_start_date": deploy_window_start,
                    "deploy_window_end_date": deploy_window_end,
                    "deploy_window_source": copy.deepcopy(deploy_artifact["deploy_window_source"]),
                },
            )
            _write_json_atomic(deploy_summary_path, deploy_summary_payload)
        summary_dict.update(
            {
                "checkpoint_path": str(checkpoint_path),
                "artifact_policy": {
                    "mode": "best_trial_deploy",
                    "deploy_after_trial": False,
                    "checkpoint_expected": True,
                    "checkpoint_generated": True,
                },
                "deploy_artifact": copy.deepcopy(deploy_artifact),
            },
        )
        _write_json_atomic(_finalist_trial_summary_path(trial_dir), summary_dict)
        _update_finalist_trial_state(
            trial_dir,
            lambda state, checkpoint_path=checkpoint_path, deploy_artifact=copy.deepcopy(deploy_artifact): {
                **state,
                "status": "done",
                "checkpoint_path": str(checkpoint_path),
                "last_error": None,
                "failure_type": None,
                "failure_stage": None,
                "failure_context": None,
                "artifact_policy": {
                    **dict(state.get("artifact_policy", {})),
                    "mode": "best_trial_deploy",
                    "deploy_after_trial": False,
                    "checkpoint_expected": True,
                    "checkpoint_generated": True,
                },
                "deploy_artifact": copy.deepcopy(deploy_artifact),
            },
        )
        updated_result = replace(result, checkpoint_path=checkpoint_path)
        _store_final_result(updated_result)
        _refresh_final_optuna_trial_registry()
        print(
            "FINAL_OPTUNA_BEST_TRIAL_DEPLOY_DONE "
            f"finalist={result.finalist.finalist_id} "
            f"trial_id={int(result.trial_id)} "
            f"checkpoint_path={checkpoint_path}",
            flush=True,
        )
        return updated_result

    def _build_final_seed_run_payload(
        *,
        seed_index: int,
        run_seed: int,
        structural_id: int,
        seed_dir: Path,
        status: str,
        checkpoint_path: Path | None = None,
        last_error: str | None = None,
    ) -> dict[str, Any]:
        return {
            "seed_index": int(seed_index),
            "seed": int(run_seed),
            "structural_id": int(structural_id),
            "status": str(status),
            "trial_dir": str(seed_dir),
            "trial_state_path": str(_phase3_trial_state_path(seed_dir)),
            "trial_summary_path": str(_phase3_trial_summary_path(seed_dir)),
            "checkpoint_path": None if checkpoint_path is None else str(checkpoint_path),
            "last_error": None if last_error is None else str(last_error),
        }
    algo_offset = STRUCTURAL_ALGORITHM_OFFSETS
    phase3_1_logit_scale = float(pinned_scale_cfg["logit_scale"])
    phase3_1_cash_scale = float(pinned_scale_cfg["cash_scale"])
    print(
        "FINAL_OPTUNA_DEFAULT_SCALE "
        f"scale_source={pinned_scale_cfg['scale_source']} "
        f"logit_scale={phase3_1_logit_scale} cash_scale={phase3_1_cash_scale}",
        flush=True,
    )
    aggregation_cfg = dict(optuna_cfg.get("seed_aggregation", {}))
    n_seed_aggregate = max(1, min(3, int(aggregation_cfg.get("n_seeds", 1))))
    aggregate_method = str(aggregation_cfg.get("method", "median")).strip().lower()
    if aggregate_method not in {"median", "mean_std"}:
        aggregate_method = "median"
    aggregate_std_penalty = float(aggregation_cfg.get("std_penalty", 0.25))
    min_prune_folds = max(
        1,
        int(optuna_cfg.get("min_prune_folds", PHASE3_FINAL_OPTUNA_MIN_PRUNE_FOLDS)),
    )
    scale_range_ratio = float(optuna_cfg.get("scale_range_ratio", 1.6))
    final_optuna_fold_prune_counts: dict[str, dict[str, int]] = {}
    print(
        "FINAL_OPTUNA_FOLD_PRUNE_CONFIG "
        f"scale_range_ratio={scale_range_ratio:.3f} "
        f"warmup_folds={int(min_prune_folds)} "
        f"hard_gate_return=completed_folds>=3_and_median_total_return>={float(hard_filters.min_total_return):.1f},"
        f"max_drawdown<={float(hard_filters.max_drawdown_limit):.2f},"
        f"max_turnover<={float(hard_filters.max_turnover_limit):.2f} "
        f"gap_rule=median_sharpe_so_far<best_median_sharpe-0.2 after>={int(min_prune_folds)}folds",
        flush=True,
    )
    final_optuna_max_trials = _resolve_phase3_final_optuna_max_trials_per_model(
        search_cfg=search_cfg,
        dry_run=dry_run,
    )
    print(
        "FINAL_OPTUNA_SEARCH_CAP "
        f"max_trials_per_model={int(final_optuna_max_trials)} "
        f"dry_run={int(bool(dry_run))}",
        flush=True,
    )
    trial_registry_path = _refresh_final_optuna_trial_registry()
    try:
        if deploy_only:
            for finalist in finalists:
                cached_results = _load_existing_finalist_results(finalist)
                if not cached_results:
                    raise RuntimeError(
                        "final_optuna.deploy_only requires cached trials per finalist. "
                        f"Missing cached trials for finalist={finalist.finalist_id}.",
                    )
                for cached_result in cached_results:
                    _store_final_result(cached_result)
                print(
                    "FINAL_OPTUNA_DEPLOY_ONLY_CACHE "
                    f"finalist={finalist.finalist_id} "
                    f"cached_trials={len(cached_results)}",
                    flush=True,
                )
        elif use_real_optuna:
            optuna = _load_optuna_module()
            sampler_seed = int(optuna_cfg.get("sampler_seed", seed))
            pruner_name = str(optuna_cfg.get("pruner", "hyperband")).strip().lower()
            max_trials = int(final_optuna_max_trials)

            for finalist_idx, finalist in enumerate(finalists, start=1):
                structural_defaults = build_structural_trial_specs(
                    finalist.variant,
                    model_cfg=model_cfg,
                    search_cfg=search_cfg,
                    dry_run=dry_run,
                    seed=seed + finalist_idx * 97,
                )
                default_structural = copy.deepcopy(structural_defaults[0])
                base_temporal = dict(finalist.model_overrides.get("temporal", {}))
                base_mixer = dict(finalist.model_overrides.get("mixer", {}))
                if not base_temporal:
                    base_temporal = copy.deepcopy(default_structural["temporal"])
                if finalist.variant.mixer == "None":
                    base_mixer = {}
                elif not base_mixer:
                    base_mixer = copy.deepcopy(default_structural["mixer"])

                base_env = {
                    "lookback": int(default_lookback),
                    "band_weight": float(env_cfg.get("band_weight", 0.0)),
                    "band_notional": float(env_cfg.get("band_notional", 0.0)),
                    "min_trade_notional": float(env_cfg.get("min_trade_notional", 0.0)),
                    "min_weight": float(env_cfg.get("min_weight", 0.0)),
                }
                base_rl = dict(rl_cfg.get(finalist.algorithm, {}))
                scale_logit_bounds = _resolve_loguniform_bounds(
                    center=float(phase3_1_logit_scale),
                    fallback_values=[
                        float(v) for v in _as_list(search_cfg.get("logit_scales", [finalist.logit_scale]))
                    ],
                    range_ratio=scale_range_ratio,
                )
                scale_cash_bounds = _resolve_loguniform_bounds(
                    center=float(phase3_1_cash_scale),
                    fallback_values=[
                        float(v) for v in _as_list(search_cfg.get("cash_scales", [finalist.cash_scale]))
                    ],
                    range_ratio=scale_range_ratio,
                )
                print(
                    "FINAL_OPTUNA_SCALE_BOUNDS "
                    f"finalist={finalist.finalist_id} "
                    f"scale_source={pinned_scale_cfg['scale_source']} "
                    f"default_logit_scale={float(phase3_1_logit_scale):.6f} "
                    f"default_cash_scale={float(phase3_1_cash_scale):.6f} "
                    f"logit_scale_low={float(scale_logit_bounds[0]):.6f} "
                    f"logit_scale_high={float(scale_logit_bounds[1]):.6f} "
                    f"cash_scale_low={float(scale_cash_bounds[0]):.6f} "
                    f"cash_scale_high={float(scale_cash_bounds[1]):.6f} "
                    f"trials={max_trials}",
                    flush=True,
                )

                cached_results = _load_existing_finalist_results(finalist)
                for cached_result in cached_results:
                    _store_final_result(cached_result)
                if cached_results:
                    print(
                        "FINAL_OPTUNA_RESUME_CACHE "
                        f"finalist={finalist.finalist_id} "
                        f"cached_trials={len(cached_results)}",
                        flush=True,
                    )

                best_median_sharpe_ref = {
                    "value": max(
                        [float(item.val_sharpe) for item in cached_results],
                        default=float("-inf"),
                    ),
                }
                finalist_prune_counts = {
                    "hard_gate": 0,
                    "hard_gate_return_median": 0,
                    "hard_gate_mdd": 0,
                    "hard_gate_turnover": 0,
                    "hyperband": 0,
                    "gap_rule": 0,
                    "other": 0,
                    "total": 0,
                }
                final_optuna_fold_prune_counts[finalist.finalist_id] = finalist_prune_counts
                finalist_lock = threading.Lock()
                sampler, pruner = _resolve_phase3_final_optuna_sampler_and_pruner(
                    optuna=optuna,
                    sampler_seed=int(sampler_seed),
                    finalist_index=int(finalist_idx),
                    pruner_name=str(pruner_name),
                )
                study_name = (
                    f"final_optuna_{final_optuna_study_namespace}_{run_id}_"
                    f"{_safe_slug(finalist.finalist_id)}"
                )
                print(
                    "FINAL_OPTUNA_STUDY_CREATE "
                    f"finalist={finalist.finalist_id} "
                    "reason=static_search_space_after_dynamic_space_fix "
                    f"legacy_study_namespace={PHASE3_FINAL_OPTUNA_LEGACY_STUDY_NAMESPACE} "
                    f"study_namespace={final_optuna_study_namespace} "
                    f"study_name={study_name}",
                    flush=True,
                )
                study = optuna.create_study(
                    direction="minimize",
                    sampler=sampler,
                    pruner=pruner,
                    study_name=study_name,
                )

                def _objective(trial: Any) -> float:
                    trial_id = int(trial.number) + 1
                    trial_seed = (
                        seed
                        + finalist_idx * 10_000
                        + trial_id * 131
                        + algo_offset.get(finalist.algorithm, 19)
                    )
                    lookback = int(
                        _phase3_optuna_categorical(
                            trial,
                            param_name="lookback",
                            choices=lookback_choices,
                            default=base_env["lookback"],
                            allow_default_outside_choices=False,
                        ),
                    )
                    temporal_override = _phase3_sample_temporal_override(
                        trial=trial,
                        finalist=finalist,
                        base_temporal=base_temporal,
                        search_cfg=search_cfg,
                        lookback=(int(lookback) if finalist.variant.temporal == "PatchTST" else None),
                    )
                    mixer_override = _phase3_sample_mixer_override(
                        trial=trial,
                        finalist=finalist,
                        base_mixer=base_mixer,
                        search_cfg=search_cfg,
                    )
                    logit_scale = float(
                        trial.suggest_float(
                            "logit_scale",
                            float(scale_logit_bounds[0]),
                            float(scale_logit_bounds[1]),
                            log=True,
                        ),
                    )
                    cash_scale = float(
                        trial.suggest_float(
                            "cash_scale",
                            float(scale_cash_bounds[0]),
                            float(scale_cash_bounds[1]),
                            log=True,
                        ),
                    )
                    topk = finalist.topk
                    patch_validation_is_valid = True
                    patch_validation_reason: str | None = None
                    patch_validation_details: dict[str, Any] | None = None
                    if finalist.variant.temporal == "PatchTST":
                        (
                            patch_validation_is_valid,
                            patch_validation_reason,
                            patch_validation_details,
                        ) = _phase3_validate_patchtst_optuna_sample(
                            lookback=int(lookback),
                            temporal_cfg=temporal_override,
                            patch_cfg=dict(search_cfg.get("patchtst", {})),
                            default_temporal=base_temporal,
                        )
                    learning_rate = float(
                        _phase3_optuna_categorical(
                            trial,
                            param_name="learning_rate",
                            choices=[1e-4, 3e-4],
                            default=float(base_rl.get("learning_rate", 3e-4)),
                        ),
                    )
                    rl_override = _phase3_sample_rl_override(
                        trial=trial,
                        finalist=finalist,
                        base_rl=base_rl,
                        search_cfg=search_cfg,
                        learning_rate=learning_rate,
                    )
                    trial_dir = _finalist_trial_dir(finalist, trial_id)
                    trial_spec_payload = {
                        "manifest_version": 1,
                        "stage_name": "Phase3 final_optuna_tuning",
                        "run_id": str(run_id),
                        "finalist_id": finalist.finalist_id,
                        "group": finalist.group,
                        "group_rank": int(finalist.rank),
                        "trial_id": int(trial_id),
                        "variant": finalist.variant.signature,
                        "algorithm": finalist.algorithm,
                        "trial_seed": int(trial_seed),
                        "trial_params": copy.deepcopy(dict(trial.params)),
                        "scale_source": str(pinned_scale_cfg["scale_source"]),
                        "default_scale_center": _phase3_default_scale_center_payload(
                            logit_scale=phase3_1_logit_scale,
                            cash_scale=phase3_1_cash_scale,
                        ),
                        "phase32_log_local_tuning": bool(pinned_scale_cfg["phase32_log_local_tuning"]),
                        "temporal": copy.deepcopy(temporal_override),
                        "mixer": copy.deepcopy(mixer_override),
                        "mapping": {
                            "logit_scale": float(logit_scale),
                            "cash_scale": float(cash_scale),
                            "topk": topk,
                        },
                        "env": {
                            "lookback": int(lookback),
                            "band_weight": float(base_env["band_weight"]),
                            "band_notional": float(base_env["band_notional"]),
                            "min_trade_notional": float(base_env["min_trade_notional"]),
                            "min_weight": float(base_env["min_weight"]),
                        },
                        "patchtst_validation": (
                            None
                            if patch_validation_details is None
                            else {
                                **copy.deepcopy(patch_validation_details),
                                "valid": bool(patch_validation_is_valid),
                                "reason": patch_validation_reason,
                            }
                        ),
                        "rl": copy.deepcopy(dict(rl_override)),
                        "seed_aggregation": {
                            "method": aggregate_method,
                            "n_seeds": int(n_seed_aggregate),
                            "std_penalty": float(aggregate_std_penalty),
                        },
                    }
                    trial_spec_path = _write_finalist_trial_spec_if_missing(
                        trial_dir=trial_dir,
                        payload=trial_spec_payload,
                    )
                    _ensure_finalist_trial_state(
                        finalist=finalist,
                        trial_id=trial_id,
                        trial_dir=trial_dir,
                        trial_spec_path=trial_spec_path,
                    )
                    if finalist.variant.temporal == "PatchTST":
                        valid = bool(patch_validation_is_valid)
                        reason = patch_validation_reason
                        details = copy.deepcopy(patch_validation_details or {})
                        trial.set_user_attr("patchtst_patch_tokens", int(details.get("patch_tokens", 0)))
                        trial.set_user_attr("patchtst_preferred", int(bool(details.get("preferred", False))))
                        if not valid and reason is not None:
                            message = _phase3_format_patchtst_validation_message(
                                reason=reason,
                                details=details,
                            )
                            _update_finalist_trial_state(
                                trial_dir,
                                lambda state, message=message: {
                                    **state,
                                    "status": "pruned",
                                    "checkpoint_path": None,
                                    "last_error": f"invalid_patch_config:{message}",
                                },
                            )
                            _refresh_final_optuna_trial_registry()
                            trial.set_user_attr("invalid_patch_config", message)
                            print(
                                "FINAL_OPTUNA_INVALID_PATCH_CONFIG "
                                f"finalist={finalist.finalist_id} "
                                f"trial_id={trial_id} "
                                f"{message}",
                                flush=True,
                            )
                            raise optuna.TrialPruned(f"invalid_patch_config:{message}")
                        if not bool(details.get("preferred", False)):
                            message = _phase3_format_patchtst_validation_message(
                                reason="patch_tokens_borderline_preferred_lt_3",
                                details=details,
                            )
                            print(
                                "FINAL_OPTUNA_BORDERLINE_PATCH_CONFIG "
                                f"finalist={finalist.finalist_id} "
                                f"trial_id={trial_id} "
                                f"{message}",
                                flush=True,
                            )
                    cached_payload = _load_finalist_trial_summary_payload(trial_dir)
                    if cached_payload is not None:
                        cached_result = _result_from_finalist_trial_summary(
                            finalist=finalist,
                            payload=cached_payload,
                        )
                        _store_final_result(cached_result)
                        with finalist_lock:
                            best_median_sharpe_ref["value"] = max(
                                float(best_median_sharpe_ref["value"]),
                                float(cached_result.val_sharpe),
                            )
                        _update_finalist_trial_state(
                            trial_dir,
                            lambda state, ckpt=_serialize_optional_path(cached_result.checkpoint_path): {
                                **state,
                                "status": "done",
                                "checkpoint_path": ckpt,
                                "last_error": None,
                                "failure_type": None,
                                "failure_stage": None,
                                "failure_context": None,
                                "artifact_policy": {
                                    **dict(state.get("artifact_policy", {})),
                                    "mode": str(
                                        dict(state.get("artifact_policy", {})).get(
                                            "mode",
                                            "best_trial_deploy"
                                            if cached_result.checkpoint_path is not None
                                            else "screening_only",
                                        ),
                                    ),
                                    "deploy_after_trial": bool(
                                        dict(state.get("artifact_policy", {})).get(
                                            "deploy_after_trial",
                                            False,
                                        ),
                                    ),
                                    "checkpoint_expected": bool(cached_result.checkpoint_path is not None),
                                    "checkpoint_generated": bool(cached_result.checkpoint_path is not None),
                                },
                            },
                        )
                        _refresh_final_optuna_trial_registry()
                        trial.set_user_attr("phase3_seed_agg_method", aggregate_method)
                        trial.set_user_attr("phase3_seed_agg_n", int(n_seed_aggregate))
                        trial.set_user_attr("phase3_val_sharpe", float(cached_result.val_sharpe))
                        trial.set_user_attr("phase3_total_return", float(cached_result.total_return))
                        print(
                            "FINAL_OPTUNA_TRIAL_RESUME "
                            f"finalist={finalist.finalist_id} "
                            f"trial_id={trial_id} "
                            f"trial_dir={trial_dir}",
                            flush=True,
                        )
                        return float(cached_result.val_score)

                    trial_model_cfg = _apply_structural_overrides(
                        base_model_cfg=model_cfg,
                        variant=finalist.variant,
                        temporal_override=temporal_override,
                        mixer_override=mixer_override,
                    )
                    trial_env_cfg = copy.deepcopy(env_cfg)
                    trial_env_cfg.update(
                        {
                            "lookback": int(lookback),
                            "band_weight": float(base_env["band_weight"]),
                            "band_notional": float(base_env["band_notional"]),
                            "min_trade_notional": float(base_env["min_trade_notional"]),
                            "min_weight": float(base_env["min_weight"]),
                        },
                    )
                    if bool(trial_env_cfg.get("use_tiny_data", True)):
                        trial_env_cfg["tiny_days"] = int(env_cfg_for_dataset["tiny_days"])
                    trial_rl_cfg = copy.deepcopy(rl_cfg)
                    algo_cfg_local = dict(trial_rl_cfg.get(finalist.algorithm, {}))
                    algo_cfg_local.update(dict(rl_override))
                    trial_rl_cfg[finalist.algorithm] = algo_cfg_local
                    _update_finalist_trial_state(
                        trial_dir,
                        lambda state: {
                            **state,
                            "status": "running",
                            "last_error": None,
                            "failure_type": None,
                            "failure_stage": None,
                            "failure_context": None,
                        },
                    )

                    def _fold_prune_hook(payload: dict[str, Any]) -> tuple[bool, str | None]:
                        return _phase3_final_optuna_fold_prune_decision(
                            trial=trial,
                            fold_index=int(payload.get("fold_index", 0)),
                            fold_metrics=dict(payload.get("fold_metrics", {})),
                            metrics_by_fold=list(payload.get("metrics_by_fold", [])),
                            hard_filters=hard_filters,
                            best_median_sharpe_so_far=float(best_median_sharpe_ref["value"]),
                            min_completed_folds_before_prune=int(min_prune_folds),
                        )

                    current_seed_index: int | None = None
                    current_run_seed: int | None = None
                    current_run_structural_id: int | None = None
                    current_seed_dir: Path | None = None
                    current_seed_key: str | None = None
                    try:
                        seed_run_payloads: list[dict[str, Any]] = []
                        sharpe_values: list[float] = []
                        return_values: list[float] = []
                        for seed_idx in range(n_seed_aggregate):
                            run_seed = int(trial_seed + (seed_idx * 100_003))
                            run_structural_id = int((trial_id * 100) + (seed_idx + 1))
                            seed_dir = trial_dir / f"seed_{seed_idx + 1}_{run_seed}"
                            seed_key = f"seed_{seed_idx + 1}"
                            current_seed_index = int(seed_idx + 1)
                            current_run_seed = int(run_seed)
                            current_run_structural_id = int(run_structural_id)
                            current_seed_dir = seed_dir
                            current_seed_key = str(seed_key)
                            _update_finalist_trial_state(
                                trial_dir,
                                lambda state,
                                seed_key=seed_key,
                                seed_idx=seed_idx,
                                run_seed=run_seed,
                                run_structural_id=run_structural_id,
                                seed_dir=seed_dir: {
                                    **state,
                                    "status": "running",
                                    "seed_runs": {
                                        **dict(state.get("seed_runs", {})),
                                        seed_key: _build_final_seed_run_payload(
                                            seed_index=seed_idx + 1,
                                            run_seed=run_seed,
                                            structural_id=run_structural_id,
                                            seed_dir=seed_dir,
                                            status="running",
                                        ),
                                    },
                                },
                            )
                            try:
                                if _is_diffusion_algorithm(finalist.algorithm):
                                    (
                                        val_sharpe,
                                        total_return,
                                        checkpoint_path,
                                        metrics_by_fold,
                                        metrics_agg,
                                        val_score,
                                    ) = _run_single_diffusion_trial(
                                        variant=finalist.variant,
                                        algorithm=finalist.algorithm,
                                        seed=run_seed,
                                        structural_id=run_structural_id,
                                        logit_scale=logit_scale,
                                        cash_scale=cash_scale,
                                        topk=topk,
                                        validation_folds=validation_folds,
                                        env_cfg=trial_env_cfg,
                                        model_cfg=trial_model_cfg,
                                        rl_cfg=trial_rl_cfg,
                                        tiny_paths=tiny_paths,
                                        run_dir=seed_dir,
                                        dry_run=dry_run,
                                        deploy_after_trial=False,
                                        fold_prune_hook=_fold_prune_hook,
                                    )
                                else:
                                    (
                                        val_sharpe,
                                        total_return,
                                        checkpoint_path,
                                        metrics_by_fold,
                                        metrics_agg,
                                        val_score,
                                    ) = _run_single_structural_sb3_trial(
                                        variant=finalist.variant,
                                        algorithm=finalist.algorithm,
                                        seed=run_seed,
                                        structural_id=run_structural_id,
                                        logit_scale=logit_scale,
                                        cash_scale=cash_scale,
                                        topk=topk,
                                        validation_folds=validation_folds,
                                        env_cfg=trial_env_cfg,
                                        model_cfg=trial_model_cfg,
                                        rl_cfg=trial_rl_cfg,
                                        tiny_paths=tiny_paths,
                                        run_dir=seed_dir,
                                        dry_run=dry_run,
                                        deploy_after_trial=False,
                                        fold_prune_hook=_fold_prune_hook,
                                    )
                            except _Phase3FoldPruned as fold_pruned_exc:
                                reason = str(fold_pruned_exc.reason)
                                bucket = _phase3_fold_prune_bucket(reason)
                                with finalist_lock:
                                    finalist_prune_counts["total"] = int(finalist_prune_counts["total"]) + 1
                                    if bucket in {
                                        "hard_gate_return_median",
                                        "hard_gate_mdd",
                                        "hard_gate_turnover",
                                    }:
                                        finalist_prune_counts["hard_gate"] = (
                                            int(finalist_prune_counts["hard_gate"]) + 1
                                        )
                                    finalist_prune_counts[bucket] = int(finalist_prune_counts.get(bucket, 0)) + 1
                                _update_finalist_trial_state(
                                    trial_dir,
                                    lambda state,
                                    seed_key=seed_key,
                                    seed_idx=seed_idx,
                                    run_seed=run_seed,
                                    run_structural_id=run_structural_id,
                                    seed_dir=seed_dir,
                                    reason=reason: {
                                        **state,
                                        "status": "pruned",
                                        "last_error": reason,
                                        "seed_runs": {
                                            **dict(state.get("seed_runs", {})),
                                            seed_key: _build_final_seed_run_payload(
                                                seed_index=seed_idx + 1,
                                                run_seed=run_seed,
                                                structural_id=run_structural_id,
                                                seed_dir=seed_dir,
                                                status="pruned",
                                                last_error=reason,
                                            ),
                                        },
                                    },
                                )
                                _refresh_final_optuna_trial_registry()
                                trial.set_user_attr("phase3_fold_prune_reason", reason)
                                trial.set_user_attr("phase3_fold_prune_bucket", bucket)
                                print(
                                    "FINAL_OPTUNA_FOLD_PRUNE "
                                    f"finalist={finalist.finalist_id} "
                                    f"trial_id={trial_id} "
                                    f"seed={run_seed} "
                                    f"reason={reason}",
                                    flush=True,
                                )
                                raise optuna.TrialPruned(reason)

                            sharpe_values.append(float(val_sharpe))
                            return_values.append(float(total_return))
                            seed_run_payloads.append(
                                {
                                    "seed": int(run_seed),
                                    "structural_id": int(run_structural_id),
                                    "trial_dir": str(seed_dir),
                                    "val_sharpe": float(val_sharpe),
                                    "total_return": float(total_return),
                                    "checkpoint_path": _serialize_optional_path(checkpoint_path),
                                    "metrics_by_fold": copy.deepcopy(list(metrics_by_fold)),
                                    "metrics_agg": copy.deepcopy(dict(metrics_agg)),
                                    "val_score": float(val_score),
                                },
                            )
                            _update_finalist_trial_state(
                                trial_dir,
                                lambda state,
                                seed_key=seed_key,
                                seed_idx=seed_idx,
                                run_seed=run_seed,
                                run_structural_id=run_structural_id,
                                seed_dir=seed_dir,
                                checkpoint_path=checkpoint_path: {
                                    **state,
                                    "seed_runs": {
                                        **dict(state.get("seed_runs", {})),
                                        seed_key: _build_final_seed_run_payload(
                                            seed_index=seed_idx + 1,
                                            run_seed=run_seed,
                                            structural_id=run_structural_id,
                                            seed_dir=seed_dir,
                                            status="done",
                                            checkpoint_path=checkpoint_path,
                                        ),
                                    },
                                },
                            )

                        sharpe_array = np.asarray(sharpe_values, dtype=np.float64)
                        return_array = np.asarray(return_values, dtype=np.float64)
                        if aggregate_method == "mean_std":
                            agg_val_sharpe = float(sharpe_array.mean())
                        else:
                            agg_val_sharpe = float(np.median(sharpe_array))
                        agg_total_return = float(np.mean(return_array))
                        representative = max(
                            seed_run_payloads,
                            key=lambda item: (
                                float(item["val_sharpe"]),
                                float(item["total_return"]),
                                -int(item["seed"]),
                            ),
                        )
                        representative_metrics_agg = dict(representative["metrics_agg"])
                        representative_metrics_agg.update(
                            {
                                "seed_agg_method": aggregate_method,
                                "seed_agg_n": int(n_seed_aggregate),
                                "seed_agg_val_sharpe_mean": float(sharpe_array.mean()),
                                "seed_agg_val_sharpe_median": float(np.median(sharpe_array)),
                                "seed_agg_val_sharpe_std": float(sharpe_array.std(ddof=0)),
                                "seed_agg_total_return_mean": float(return_array.mean()),
                                "seed_agg_total_return_std": float(return_array.std(ddof=0)),
                            },
                        )
                        objective_payload = _phase3_final_optuna_score_payload(
                            val_sharpe=float(agg_val_sharpe),
                            total_return=float(agg_total_return),
                            metrics_agg=representative_metrics_agg,
                            aggregate_method=aggregate_method,
                            aggregate_std_penalty=aggregate_std_penalty,
                            runtime_mode=runtime_mode,
                            hard_filters=hard_filters,
                        )
                        aggregate_score = float(objective_payload["score"])
                        representative_metrics_agg.update(
                            {
                                "final_optuna_objective_formula": str(objective_payload["formula"]),
                                "final_optuna_objective_raw": float(objective_payload["raw_score"]),
                                "final_optuna_objective_value": float(objective_payload["score"]),
                                "final_optuna_objective_hard_filters_passed": bool(
                                    objective_payload["hard_filters_passed"]
                                ),
                                "final_optuna_objective_hard_filter_reason": objective_payload[
                                    "hard_filter_reason"
                                ],
                                "final_optuna_objective_hard_filter_failure_penalty": float(
                                    objective_payload["hard_filter_failure_penalty"]
                                ),
                            },
                        )
                        result = FinalOptunaTrialResult(
                            finalist=finalist,
                            trial_id=trial_id,
                            seed=int(representative["seed"]),
                            logit_scale=logit_scale,
                            cash_scale=cash_scale,
                            topk=topk,
                            lookback=int(lookback),
                            band_weight=float(base_env["band_weight"]),
                            band_notional=float(base_env["band_notional"]),
                            min_trade_notional=float(base_env["min_trade_notional"]),
                            min_weight=float(base_env["min_weight"]),
                            rl_overrides=dict(rl_override),
                            temporal_override=copy.deepcopy(temporal_override),
                            mixer_override=copy.deepcopy(mixer_override),
                            val_sharpe=agg_val_sharpe,
                            total_return=agg_total_return,
                            checkpoint_path=(
                                None
                                if representative.get("checkpoint_path") in {None, ""}
                                else Path(str(representative["checkpoint_path"]))
                            ),
                            metrics_by_fold=copy.deepcopy(list(representative["metrics_by_fold"])),
                            metrics_agg=representative_metrics_agg,
                            val_score=float(aggregate_score),
                        )
                        summary_payload = {
                            "manifest_version": 1,
                            "stage_name": "Phase3 final_optuna_tuning",
                            "run_id": str(run_id),
                            "finalist_id": finalist.finalist_id,
                            "group": finalist.group,
                            "group_rank": int(finalist.rank),
                            "trial_id": int(trial_id),
                            "seed": int(result.seed),
                            "variant": finalist.variant.signature,
                            "algorithm": finalist.algorithm,
                            "logit_scale": float(logit_scale),
                            "cash_scale": float(cash_scale),
                            "topk": topk,
                            "lookback": int(lookback),
                            "band_weight": float(base_env["band_weight"]),
                            "band_notional": float(base_env["band_notional"]),
                            "min_trade_notional": float(base_env["min_trade_notional"]),
                            "min_weight": float(base_env["min_weight"]),
                            "rl_overrides": copy.deepcopy(dict(rl_override)),
                            "temporal_override": copy.deepcopy(temporal_override),
                            "mixer_override": copy.deepcopy(mixer_override),
                            "val_sharpe": float(agg_val_sharpe),
                            "total_return": float(agg_total_return),
                            "checkpoint_path": _serialize_optional_path(result.checkpoint_path),
                            "metrics_by_fold": copy.deepcopy(list(result.metrics_by_fold)),
                            "metrics_agg": copy.deepcopy(dict(result.metrics_agg)),
                            "val_score": float(aggregate_score),
                            **_phase3_summary_metric_fields(
                                metrics_agg=dict(result.metrics_agg),
                                val_sharpe=float(agg_val_sharpe),
                            ),
                            **_phase3_summary_scale_fields(
                                scale_source=str(pinned_scale_cfg["scale_source"]),
                                default_logit_scale=phase3_1_logit_scale,
                                default_cash_scale=phase3_1_cash_scale,
                            ),
                            "seed_runs": copy.deepcopy(seed_run_payloads),
                            "objective": copy.deepcopy(objective_payload),
                            "artifact_policy": {
                                "mode": "screening_only",
                                "deploy_after_trial": False,
                                "checkpoint_expected": False,
                                "checkpoint_generated": False,
                            },
                        }
                        _write_json_atomic(_finalist_trial_summary_path(trial_dir), summary_payload)
                        _update_finalist_trial_state(
                            trial_dir,
                            lambda state, checkpoint_path=result.checkpoint_path: {
                                **state,
                                "status": "done",
                                "checkpoint_path": _serialize_optional_path(checkpoint_path),
                                "last_error": None,
                                "failure_type": None,
                                "failure_stage": None,
                                "failure_context": None,
                                "artifact_policy": {
                                    **dict(state.get("artifact_policy", {})),
                                    "mode": "screening_only",
                                    "deploy_after_trial": False,
                                    "checkpoint_expected": False,
                                    "checkpoint_generated": False,
                                },
                            },
                        )
                        _store_final_result(result)
                        with finalist_lock:
                            best_median_sharpe_ref["value"] = max(
                                float(best_median_sharpe_ref["value"]),
                                float(agg_val_sharpe),
                            )
                        _refresh_final_optuna_trial_registry()
                        trial.set_user_attr("phase3_seed_agg_method", aggregate_method)
                        trial.set_user_attr("phase3_seed_agg_n", int(n_seed_aggregate))
                        trial.set_user_attr("phase3_val_sharpe", float(agg_val_sharpe))
                        trial.set_user_attr("phase3_total_return", float(agg_total_return))
                        trial.set_user_attr("phase3_objective_raw", float(objective_payload["raw_score"]))
                        trial.set_user_attr("phase3_objective_score", float(aggregate_score))
                        trial.set_user_attr(
                            "phase3_hard_filters_passed",
                            bool(objective_payload["hard_filters_passed"]),
                        )
                        print(
                            "FINAL_OPTUNA_TRIAL "
                            f"finalist={finalist.finalist_id} "
                            f"trial_id={trial_id} "
                            "deploy_after_trial=0 "
                            f"logit_scale={logit_scale:.4f} "
                            f"cash_scale={cash_scale:.4f} "
                            f"topk={topk} "
                            f"lookback={lookback} "
                            f"learning_rate={learning_rate:.6f} "
                            f"seed_agg={aggregate_method}x{n_seed_aggregate} "
                            f"objective={aggregate_score:.6f} "
                            f"objective_raw={float(objective_payload['raw_score']):.6f} "
                            f"hard_filters_passed={int(bool(objective_payload['hard_filters_passed']))} "
                            f"val_sharpe={agg_val_sharpe:.6f} "
                            f"total_return={agg_total_return:.6f}",
                            flush=True,
                        )
                        return float(aggregate_score)
                    except optuna.TrialPruned:
                        raise
                    except Exception as exc:
                        failure_record = _phase3_build_final_optuna_failure_record(
                            finalist=finalist,
                            run_id=str(run_id),
                            trial_id=int(trial_id),
                            optuna_trial_number=int(trial.number),
                            trial_dir=trial_dir,
                            logit_scale=float(logit_scale),
                            cash_scale=float(cash_scale),
                            topk=topk,
                            lookback=int(lookback),
                            rl_override=dict(rl_override),
                            temporal_override=copy.deepcopy(temporal_override),
                            mixer_override=copy.deepcopy(mixer_override),
                            trial_rl_cfg=trial_rl_cfg,
                            scale_source=str(pinned_scale_cfg["scale_source"]),
                            default_logit_scale=phase3_1_logit_scale,
                            default_cash_scale=phase3_1_cash_scale,
                            exc=exc,
                            seed_index=current_seed_index,
                            run_seed=current_run_seed,
                            run_structural_id=current_run_structural_id,
                            seed_dir=current_seed_dir,
                        )
                        updated_state = _update_finalist_trial_state(
                            trial_dir,
                            lambda state,
                            failure_record=copy.deepcopy(failure_record),
                            current_seed_key=current_seed_key,
                            current_seed_index=current_seed_index,
                            current_run_seed=current_run_seed,
                            current_run_structural_id=current_run_structural_id,
                            current_seed_dir=current_seed_dir: {
                                **state,
                                "status": "failed",
                                "checkpoint_path": None,
                                "last_error": str(failure_record["last_error"]),
                                "failure_type": str(failure_record["failure_type"]),
                                "failure_stage": str(failure_record["failure_stage"]),
                                "failure_context": copy.deepcopy(
                                    dict(failure_record.get("failure_context", {}) or {}),
                                ),
                                "seed_runs": (
                                    {
                                        **dict(state.get("seed_runs", {})),
                                        current_seed_key: _build_final_seed_run_payload(
                                            seed_index=int(current_seed_index),
                                            run_seed=int(current_run_seed),
                                            structural_id=int(current_run_structural_id),
                                            seed_dir=Path(str(current_seed_dir)),
                                            status="failed",
                                            last_error=str(failure_record["last_error"]),
                                        ),
                                    }
                                    if (
                                        current_seed_key is not None
                                        and current_seed_index is not None
                                        and current_run_seed is not None
                                        and current_run_structural_id is not None
                                        and current_seed_dir is not None
                                    )
                                    else dict(state.get("seed_runs", {}))
                                ),
                            },
                        )
                        failure_summary_payload = copy.deepcopy(failure_record)
                        failure_summary_payload["seed_runs"] = copy.deepcopy(
                            dict(updated_state.get("seed_runs", {})),
                        )
                        _write_json_atomic(_finalist_trial_summary_path(trial_dir), failure_summary_payload)
                        trial.set_user_attr("failure_type", str(failure_record["failure_type"]))
                        trial.set_user_attr("phase3_terminal_reason", str(failure_record["terminal_reason"]))
                        trial.set_user_attr("failure_stage", str(failure_record["failure_stage"]))
                        trial.set_user_attr("phase3_algorithm", str(finalist.algorithm))
                        trial.set_user_attr("phase3_variant", str(finalist.variant.signature))
                        trial.set_user_attr("phase3_trial_id", int(trial_id))
                        trial.set_user_attr("phase3_optuna_trial_number", int(trial.number))
                        trial.set_user_attr(
                            "phase3_seed_progress",
                            copy.deepcopy(dict(failure_record.get("seed_progress", {}) or {})),
                        )
                        trial.set_user_attr(
                            "phase3_resource_config",
                            copy.deepcopy(dict(failure_record.get("resource_config", {}) or {})),
                        )
                        if "batch_size" in dict(failure_record.get("resource_config", {})):
                            trial.set_user_attr(
                                "phase3_batch_size",
                                int(dict(failure_record["resource_config"])["batch_size"]),
                            )
                        _refresh_final_optuna_trial_registry()
                        if str(failure_record["failure_type"]) == "cuda_oom":
                            _phase3_fail_safe_cuda_cleanup()
                            print(
                                "FINAL_OPTUNA_TRIAL_OOM "
                                f"finalist={finalist.finalist_id} "
                                f"trial_id={trial_id} "
                                f"optuna_trial_number={int(trial.number)} "
                                f"seed={current_run_seed} "
                                f"batch_size={dict(failure_record.get('resource_config', {})).get('batch_size')} "
                                f"last_error={failure_record['last_error']}",
                                flush=True,
                            )
                            raise _Phase3FinalOptunaCudaOOM(str(failure_record["last_error"])) from exc
                        raise

                def _validate_enqueued_params(
                    params: dict[str, Any],
                ) -> tuple[bool, str | None, dict[str, Any] | None]:
                    logit_scale = _to_optional_float(params.get("logit_scale"))
                    cash_scale = _to_optional_float(params.get("cash_scale"))
                    if (
                        logit_scale is None
                        or logit_scale < float(scale_logit_bounds[0])
                        or logit_scale > float(scale_logit_bounds[1])
                        or cash_scale is None
                        or cash_scale < float(scale_cash_bounds[0])
                        or cash_scale > float(scale_cash_bounds[1])
                    ):
                        return False, "param_outside_local_scale_bounds", None
                    if int(params.get("lookback", base_env["lookback"])) not in lookback_choices:
                        return False, "param_outside_refinement_space", None
                    patch_details: dict[str, Any] | None = None
                    if finalist.variant.temporal == "PatchTST":
                        patch_cfg = dict(search_cfg.get("patchtst", {}))
                        static_space = _phase3_resolve_patchtst_static_sampling_space(
                            patch_cfg=patch_cfg,
                            default_temporal=base_temporal,
                        )
                        if (
                            int(params["enc_patch_len"]) not in static_space["patch_len_choices"]
                            or float(params["enc_stride_ratio"]) not in static_space["stride_ratio_choices"]
                            or int(params["enc_d_model"]) not in static_space["d_model_choices"]
                            or int(params["enc_n_layers"]) not in static_space["n_layers_choices"]
                            or int(params["enc_n_heads"]) not in static_space["n_heads_choices"]
                        ):
                            return False, "param_outside_refinement_space", None
                        temporal_for_validation = copy.deepcopy(base_temporal)
                        temporal_for_validation["patch_len"] = int(params["enc_patch_len"])
                        temporal_for_validation["stride_ratio"] = float(params["enc_stride_ratio"])
                        temporal_for_validation["stride"] = _phase3_patchtst_stride(
                            patch_len=int(params["enc_patch_len"]),
                            stride_ratio=float(params["enc_stride_ratio"]),
                        )
                        temporal_for_validation["d_model"] = int(params["enc_d_model"])
                        temporal_for_validation["n_heads"] = int(params["enc_n_heads"])
                        temporal_for_validation["n_layers"] = int(params["enc_n_layers"])
                        temporal_for_validation["num_layers"] = int(params["enc_n_layers"])
                        valid, reason, details = _phase3_validate_patchtst_optuna_sample(
                            lookback=int(params["lookback"]),
                            temporal_cfg=temporal_for_validation,
                            patch_cfg=patch_cfg,
                            default_temporal=base_temporal,
                        )
                        patch_details = copy.deepcopy(details)
                        if not valid and reason is not None:
                            message = _phase3_format_patchtst_validation_message(
                                reason=reason,
                                details=details,
                            )
                            return False, f"invalid_patch_config:{message}", patch_details
                    elif finalist.variant.temporal == "TCN":
                        tcn_cfg = dict(search_cfg.get("tcn", {}))
                        if (
                            int(params["enc_kernel_size"])
                            not in [int(v) for v in _as_list(tcn_cfg.get("kernel_size", [2, 3, 5]))]
                            or int(params["enc_num_layers"])
                            not in [int(v) for v in _as_list(tcn_cfg.get("num_layers", [4, 6, 8]))]
                            or int(params["enc_channels"])
                            not in [int(v) for v in _as_list(tcn_cfg.get("channels", [32, 64, 128]))]
                        ):
                            return False, "param_outside_refinement_space", None
                    elif finalist.variant.temporal == "Mamba":
                        mamba_cfg = dict(search_cfg.get("mamba", {}))
                        if (
                            int(params["enc_d_model"])
                            not in [int(v) for v in _as_list(mamba_cfg.get("d_model", [64, 128]))]
                            or int(params["enc_n_layers"])
                            not in [int(v) for v in _as_list(mamba_cfg.get("n_layers", [2, 4, 6]))]
                            or int(params["enc_d_conv"])
                            not in [int(v) for v in _as_list(mamba_cfg.get("d_conv", [2, 4]))]
                        ):
                            return False, "param_outside_refinement_space", None

                    if finalist.variant.mixer == "Attn":
                        attn_cfg = dict(search_cfg.get("mixer_attn", {}))
                        if (
                            int(params["mix_n_heads"])
                            not in [int(v) for v in _as_list(attn_cfg.get("n_heads", [4, 8, 16]))]
                            or int(params["mix_num_layers"])
                            not in [int(v) for v in _as_list(attn_cfg.get("num_layers", [1, 2, 3]))]
                        ):
                            return False, "param_outside_refinement_space", patch_details
                    elif finalist.variant.mixer == "DeepSets":
                        deepsets_cfg = dict(search_cfg.get("mixer_deepsets", {}))
                        if (
                            int(params["mix_hidden_dim"])
                            not in [int(v) for v in _as_list(deepsets_cfg.get("hidden_dim", [64, 128]))]
                            or int(params["mix_num_layers"])
                            not in [int(v) for v in _as_list(deepsets_cfg.get("num_layers", [1, 2, 3]))]
                        ):
                            return False, "param_outside_refinement_space", patch_details
                    return True, None, patch_details

                if bool(optuna_cfg.get("enqueue_base_trial", True)):
                    base_params: dict[str, Any] = {
                        "logit_scale": float(phase3_1_logit_scale),
                        "cash_scale": float(phase3_1_cash_scale),
                        "lookback": int(base_env["lookback"]),
                        "learning_rate": float(base_rl.get("learning_rate", 3e-4)),
                    }
                    if finalist.variant.temporal == "PatchTST":
                        base_params["enc_patch_len"] = int(base_temporal.get("patch_len", 16))
                        base_params["enc_stride_ratio"] = float(base_temporal.get("stride_ratio", 0.5))
                        base_params["enc_d_model"] = int(base_temporal.get("d_model", 128))
                        base_params["enc_n_heads"] = int(base_temporal.get("n_heads", 8))
                        base_params["enc_n_layers"] = int(
                            base_temporal.get("n_layers", base_temporal.get("num_layers", 3)),
                        )
                    elif finalist.variant.temporal == "TCN":
                        base_params["enc_kernel_size"] = int(base_temporal.get("kernel_size", 3))
                        base_params["enc_num_layers"] = int(base_temporal.get("num_layers", 6))
                        base_params["enc_channels"] = int(base_temporal.get("channel_width", 64))
                    elif finalist.variant.temporal == "Mamba":
                        base_params["enc_d_model"] = int(base_temporal.get("d_model", 128))
                        base_params["enc_n_layers"] = int(base_temporal.get("n_layers", 4))
                        base_params["enc_d_conv"] = int(base_temporal.get("d_conv", 2))
                    if finalist.variant.mixer == "Attn":
                        base_params["mix_n_heads"] = int(base_mixer.get("n_heads", 8))
                        base_params["mix_num_layers"] = int(base_mixer.get("num_layers", 1))
                    elif finalist.variant.mixer == "DeepSets":
                        base_params["mix_hidden_dim"] = int(base_mixer.get("hidden_dim", 128))
                        base_params["mix_num_layers"] = int(base_mixer.get("num_layers", 2))
                    normalized_algo = _normalize_algorithm_name(finalist.algorithm)
                    if normalized_algo == "sac":
                        base_params["rl_batch_size"] = int(base_rl.get("batch_size", 16))
                        base_params["rl_gamma"] = float(base_rl.get("gamma", 0.99))
                        base_params["rl_tau"] = float(base_rl.get("tau", 0.005))
                    elif normalized_algo == "ppo":
                        base_params["rl_clip_range"] = float(base_rl.get("clip_range", 0.2))
                        base_params["rl_gae_lambda"] = float(base_rl.get("gae_lambda", 0.95))
                        base_params["rl_ent_coef"] = float(base_rl.get("ent_coef", 0.005))
                        base_params["rl_n_steps"] = int(base_rl.get("n_steps", 128))
                    elif normalized_algo == "idql":
                        base_params["rl_diffusion_steps"] = int(base_rl.get("diffusion_steps", 6))
                        base_params["rl_expectile"] = float(base_rl.get("expectile", 0.7))
                        base_params["rl_temperature"] = float(base_rl.get("temperature", 1.0))
                        base_params["rl_weight_clip_max"] = float(base_rl.get("weight_clip_max", 20.0))
                    elif normalized_algo in {"diffusion_ql", "dtql"}:
                        base_params["rl_diffusion_steps"] = int(base_rl.get("diffusion_steps", 6))
                        base_params["rl_hidden_dim"] = int(base_rl.get("hidden_dim", 128))
                        base_params["rl_q_weight"] = float(base_rl.get("q_weight", 1.0))
                        if normalized_algo == "dtql":
                            base_params["rl_trust_region_weight"] = float(base_rl.get("trust_region_weight", 0.5))

                    legacy_trial0 = _load_abandoned_legacy_trial0(finalist)
                    if legacy_trial0 is not None:
                        legacy_value = legacy_trial0.get("value")
                        legacy_value_text = (
                            "unknown"
                            if legacy_value is None
                            else f"{float(legacy_value):.6f}"
                        )
                        print(
                            "FINAL_OPTUNA_LEGACY_TRIAL0 "
                            f"finalist={finalist.finalist_id} "
                            f"source_run_id={abandoned_legacy_run_id} "
                            f"status={legacy_trial0['status']} "
                            f"objective={legacy_value_text} "
                            f"last_error={legacy_trial0.get('last_error')} "
                            f"trial_dir={legacy_trial0['trial_dir']} "
                            f"params={json.dumps(legacy_trial0['params'], sort_keys=True)}",
                            flush=True,
                        )
                        legacy_enqueue_allowed, legacy_enqueue_reason, legacy_patch_details = _validate_enqueued_params(
                            dict(legacy_trial0["params"]),
                        )
                        if not legacy_enqueue_allowed:
                            if isinstance(legacy_enqueue_reason, str) and legacy_enqueue_reason.startswith(
                                "invalid_patch_config:",
                            ):
                                print(
                                    "FINAL_OPTUNA_INVALID_PATCH_CONFIG "
                                    f"finalist={finalist.finalist_id} "
                                    "trial_id=legacy_trial0_enqueue "
                                    f"{legacy_enqueue_reason.split(':', 1)[1]}",
                                    flush=True,
                                )
                            else:
                                print(
                                    "FINAL_OPTUNA_SKIP_LEGACY_TRIAL0_ENQUEUE "
                                    f"finalist={finalist.finalist_id} "
                                    f"reason={legacy_enqueue_reason}",
                                    flush=True,
                                )
                        elif dict(legacy_trial0["params"]) == base_params:
                            print(
                                "FINAL_OPTUNA_SKIP_LEGACY_TRIAL0_ENQUEUE "
                                f"finalist={finalist.finalist_id} "
                                "reason=duplicate_of_base_enqueue",
                                flush=True,
                            )
                        else:
                            if legacy_patch_details is not None and not bool(legacy_patch_details.get("preferred", False)):
                                message = _phase3_format_patchtst_validation_message(
                                    reason="patch_tokens_borderline_preferred_lt_3",
                                    details=legacy_patch_details,
                                )
                                print(
                                    "FINAL_OPTUNA_BORDERLINE_PATCH_CONFIG "
                                    f"finalist={finalist.finalist_id} "
                                    "trial_id=legacy_trial0_enqueue "
                                    f"{message}",
                                    flush=True,
                                )
                            study.enqueue_trial(dict(legacy_trial0["params"]))
                            print(
                                "FINAL_OPTUNA_LEGACY_TRIAL0_ENQUEUE "
                                f"finalist={finalist.finalist_id} "
                                f"source_run_id={abandoned_legacy_run_id} "
                                f"trial_dir={legacy_trial0['trial_dir']}",
                                flush=True,
                            )

                    base_enqueue_allowed, base_enqueue_reason, base_patch_details = _validate_enqueued_params(
                        base_params,
                    )
                    if not base_enqueue_allowed:
                        if isinstance(base_enqueue_reason, str) and base_enqueue_reason.startswith(
                            "invalid_patch_config:",
                        ):
                            print(
                                "FINAL_OPTUNA_INVALID_PATCH_CONFIG "
                                f"finalist={finalist.finalist_id} "
                                "trial_id=base_enqueue "
                                f"{base_enqueue_reason.split(':', 1)[1]}",
                                flush=True,
                            )
                        else:
                            print(
                                "FINAL_OPTUNA_SKIP_BASE_ENQUEUE "
                                f"finalist={finalist.finalist_id} "
                                f"reason={base_enqueue_reason}",
                                flush=True,
                            )
                    else:
                        if base_patch_details is not None and not bool(base_patch_details.get("preferred", False)):
                            message = _phase3_format_patchtst_validation_message(
                                reason="patch_tokens_borderline_preferred_lt_3",
                                details=base_patch_details,
                            )
                            print(
                                "FINAL_OPTUNA_BORDERLINE_PATCH_CONFIG "
                                f"finalist={finalist.finalist_id} "
                                "trial_id=base_enqueue "
                                f"{message}",
                                flush=True,
                            )
                        study.enqueue_trial(base_params)

                study_n_jobs = int(
                    trial_parallel["diffusion" if _is_diffusion_algorithm(finalist.algorithm) else "sb3"],
                )
                study.optimize(
                    _objective,
                    n_trials=max_trials,
                    n_jobs=study_n_jobs,
                    catch=(_Phase3FinalOptunaCudaOOM,),
                    show_progress_bar=False,
                )
                trial_registry_path = _refresh_final_optuna_trial_registry()
                print(
                    "FINAL_OPTUNA_FOLD_PRUNE_SUMMARY "
                    f"finalist={finalist.finalist_id} "
                    f"total={int(finalist_prune_counts['total'])} "
                    f"hard_gate={int(finalist_prune_counts['hard_gate'])} "
                    f"hard_gate_return_median={int(finalist_prune_counts['hard_gate_return_median'])} "
                    f"hard_gate_mdd={int(finalist_prune_counts['hard_gate_mdd'])} "
                    f"hard_gate_turnover={int(finalist_prune_counts['hard_gate_turnover'])} "
                    f"hyperband={int(finalist_prune_counts['hyperband'])} "
                    f"gap_rule={int(finalist_prune_counts['gap_rule'])} "
                    f"other={int(finalist_prune_counts['other'])}",
                    flush=True,
                )
        else:
            for finalist_idx, trial_id, finalist, spec in trial_plan:
                trial_seed = (
                    seed
                    + finalist_idx * 10_000
                    + trial_id * 131
                    + algo_offset.get(finalist.algorithm, 19)
                )
                trial_dir = _finalist_trial_dir(finalist, trial_id)
                trial_spec_payload = {
                    "manifest_version": 1,
                    "stage_name": "Phase3 final_optuna_tuning",
                    "run_id": str(run_id),
                    "finalist_id": finalist.finalist_id,
                    "group": finalist.group,
                    "group_rank": int(finalist.rank),
                    "trial_id": int(trial_id),
                    "variant": finalist.variant.signature,
                    "algorithm": finalist.algorithm,
                    "trial_seed": int(trial_seed),
                    "scale_source": str(pinned_scale_cfg["scale_source"]),
                    "default_scale_center": _phase3_default_scale_center_payload(
                        logit_scale=phase3_1_logit_scale,
                        cash_scale=phase3_1_cash_scale,
                    ),
                    "phase32_log_local_tuning": bool(pinned_scale_cfg["phase32_log_local_tuning"]),
                    "temporal": copy.deepcopy(dict(spec["temporal"])),
                    "mixer": copy.deepcopy(dict(spec["mixer"])),
                    "mapping": copy.deepcopy(dict(spec["mapping"])),
                    "env": copy.deepcopy(dict(spec["env"])),
                    "rl": copy.deepcopy(dict(spec["rl"])),
                }
                trial_spec_path = _write_finalist_trial_spec_if_missing(
                    trial_dir=trial_dir,
                    payload=trial_spec_payload,
                )
                _ensure_finalist_trial_state(
                    finalist=finalist,
                    trial_id=trial_id,
                    trial_dir=trial_dir,
                    trial_spec_path=trial_spec_path,
                )
                cached_payload = _load_finalist_trial_summary_payload(trial_dir)
                if cached_payload is not None:
                    cached_result = _result_from_finalist_trial_summary(
                        finalist=finalist,
                        payload=cached_payload,
                    )
                    _store_final_result(cached_result)
                    _update_finalist_trial_state(
                        trial_dir,
                        lambda state, ckpt=_serialize_optional_path(cached_result.checkpoint_path): {
                            **state,
                            "status": "done",
                            "checkpoint_path": ckpt,
                            "last_error": None,
                            "artifact_policy": {
                                **dict(state.get("artifact_policy", {})),
                                "mode": str(
                                    dict(state.get("artifact_policy", {})).get(
                                        "mode",
                                        "best_trial_deploy"
                                        if cached_result.checkpoint_path is not None
                                        else "screening_only",
                                    ),
                                ),
                                "deploy_after_trial": bool(
                                    dict(state.get("artifact_policy", {})).get(
                                        "deploy_after_trial",
                                        False,
                                    ),
                                ),
                                "checkpoint_expected": bool(cached_result.checkpoint_path is not None),
                                "checkpoint_generated": bool(cached_result.checkpoint_path is not None),
                            },
                        },
                    )
                    trial_registry_path = _refresh_final_optuna_trial_registry()
                    print(
                        "FINAL_OPTUNA_TRIAL_RESUME "
                        f"finalist={finalist.finalist_id} "
                        f"trial_id={trial_id} "
                        f"trial_dir={trial_dir}",
                        flush=True,
                    )
                    continue

                trial_model_cfg = _apply_structural_overrides(
                    base_model_cfg=model_cfg,
                    variant=finalist.variant,
                    temporal_override=dict(spec["temporal"]),
                    mixer_override=dict(spec["mixer"]),
                )
                mapping_cfg = dict(spec["mapping"])
                logit_scale = float(mapping_cfg["logit_scale"])
                cash_scale = float(mapping_cfg["cash_scale"])
                topk = _to_optional_int(mapping_cfg.get("topk"))
                trial_env_cfg = copy.deepcopy(env_cfg)
                trial_env_cfg.update(
                    {
                        "lookback": int(spec["env"]["lookback"]),
                        "band_weight": float(spec["env"]["band_weight"]),
                        "band_notional": float(spec["env"]["band_notional"]),
                        "min_trade_notional": float(spec["env"]["min_trade_notional"]),
                        "min_weight": float(spec["env"]["min_weight"]),
                    },
                )
                if bool(trial_env_cfg.get("use_tiny_data", True)):
                    trial_env_cfg["tiny_days"] = int(env_cfg_for_dataset["tiny_days"])
                trial_rl_cfg = copy.deepcopy(rl_cfg)
                algo_cfg = dict(trial_rl_cfg.get(finalist.algorithm, {}))
                algo_cfg.update(dict(spec["rl"]))
                trial_rl_cfg[finalist.algorithm] = algo_cfg
                seed_dir = trial_dir / f"seed_1_{trial_seed}"
                _update_finalist_trial_state(
                    trial_dir,
                    lambda state, trial_seed=trial_seed, seed_dir=seed_dir, trial_id=trial_id: {
                        **state,
                        "status": "running",
                        "seed_runs": {
                            **dict(state.get("seed_runs", {})),
                            "seed_1": _build_final_seed_run_payload(
                                seed_index=1,
                                run_seed=trial_seed,
                                structural_id=trial_id,
                                seed_dir=seed_dir,
                                status="running",
                            ),
                        },
                    },
                )
                if _is_diffusion_algorithm(finalist.algorithm):
                    (
                        val_sharpe,
                        total_return,
                        checkpoint_path,
                        metrics_by_fold,
                        metrics_agg,
                        val_score,
                    ) = _run_single_diffusion_trial(
                        variant=finalist.variant,
                        algorithm=finalist.algorithm,
                        seed=trial_seed,
                        structural_id=trial_id,
                        logit_scale=logit_scale,
                        cash_scale=cash_scale,
                        topk=topk,
                        validation_folds=validation_folds,
                        env_cfg=trial_env_cfg,
                        model_cfg=trial_model_cfg,
                        rl_cfg=trial_rl_cfg,
                        tiny_paths=tiny_paths,
                        run_dir=seed_dir,
                        dry_run=dry_run,
                        deploy_after_trial=False,
                    )
                else:
                    (
                        val_sharpe,
                        total_return,
                        checkpoint_path,
                        metrics_by_fold,
                        metrics_agg,
                        val_score,
                    ) = _run_single_structural_sb3_trial(
                        variant=finalist.variant,
                        algorithm=finalist.algorithm,
                        seed=trial_seed,
                        structural_id=trial_id,
                        logit_scale=logit_scale,
                        cash_scale=cash_scale,
                        topk=topk,
                        validation_folds=validation_folds,
                        env_cfg=trial_env_cfg,
                        model_cfg=trial_model_cfg,
                        rl_cfg=trial_rl_cfg,
                        tiny_paths=tiny_paths,
                        run_dir=seed_dir,
                        dry_run=dry_run,
                        deploy_after_trial=False,
                    )
                objective_payload = _phase3_final_optuna_score_payload(
                    val_sharpe=float(val_sharpe),
                    total_return=float(total_return),
                    metrics_agg=dict(metrics_agg),
                    aggregate_method=aggregate_method,
                    aggregate_std_penalty=aggregate_std_penalty,
                    runtime_mode=runtime_mode,
                    hard_filters=hard_filters,
                )
                metrics_agg = dict(metrics_agg)
                metrics_agg.update(
                    {
                        "final_optuna_objective_formula": str(objective_payload["formula"]),
                        "final_optuna_objective_raw": float(objective_payload["raw_score"]),
                        "final_optuna_objective_value": float(objective_payload["score"]),
                        "final_optuna_objective_hard_filters_passed": bool(
                            objective_payload["hard_filters_passed"]
                        ),
                        "final_optuna_objective_hard_filter_reason": objective_payload[
                            "hard_filter_reason"
                        ],
                        "final_optuna_objective_hard_filter_failure_penalty": float(
                            objective_payload["hard_filter_failure_penalty"]
                        ),
                    },
                )
                result = FinalOptunaTrialResult(
                    finalist=finalist,
                    trial_id=trial_id,
                    seed=trial_seed,
                    logit_scale=logit_scale,
                    cash_scale=cash_scale,
                    topk=topk,
                    lookback=int(spec["env"]["lookback"]),
                    band_weight=float(spec["env"]["band_weight"]),
                    band_notional=float(spec["env"]["band_notional"]),
                    min_trade_notional=float(spec["env"]["min_trade_notional"]),
                    min_weight=float(spec["env"]["min_weight"]),
                    rl_overrides=dict(spec["rl"]),
                    temporal_override=copy.deepcopy(dict(spec["temporal"])),
                    mixer_override=copy.deepcopy(dict(spec["mixer"])),
                    val_sharpe=val_sharpe,
                    total_return=total_return,
                    checkpoint_path=checkpoint_path,
                    metrics_by_fold=metrics_by_fold,
                    metrics_agg=metrics_agg,
                    val_score=float(objective_payload["score"]),
                )
                summary_payload = {
                    "manifest_version": 1,
                    "stage_name": "Phase3 final_optuna_tuning",
                    "run_id": str(run_id),
                    "finalist_id": finalist.finalist_id,
                    "group": finalist.group,
                    "group_rank": int(finalist.rank),
                    "trial_id": int(trial_id),
                    "seed": int(trial_seed),
                    "variant": finalist.variant.signature,
                    "algorithm": finalist.algorithm,
                    "logit_scale": float(logit_scale),
                    "cash_scale": float(cash_scale),
                    "topk": topk,
                    "lookback": int(spec["env"]["lookback"]),
                    "band_weight": float(spec["env"]["band_weight"]),
                    "band_notional": float(spec["env"]["band_notional"]),
                    "min_trade_notional": float(spec["env"]["min_trade_notional"]),
                    "min_weight": float(spec["env"]["min_weight"]),
                    "rl_overrides": copy.deepcopy(dict(spec["rl"])),
                    "temporal_override": copy.deepcopy(dict(spec["temporal"])),
                    "mixer_override": copy.deepcopy(dict(spec["mixer"])),
                    "val_sharpe": float(val_sharpe),
                    "total_return": float(total_return),
                    "checkpoint_path": _serialize_optional_path(checkpoint_path),
                    "metrics_by_fold": copy.deepcopy(list(metrics_by_fold)),
                    "metrics_agg": copy.deepcopy(dict(metrics_agg)),
                    "val_score": float(objective_payload["score"]),
                    **_phase3_summary_metric_fields(
                        metrics_agg=dict(metrics_agg),
                        val_sharpe=float(val_sharpe),
                    ),
                    **_phase3_summary_scale_fields(
                        scale_source=str(pinned_scale_cfg["scale_source"]),
                        default_logit_scale=phase3_1_logit_scale,
                        default_cash_scale=phase3_1_cash_scale,
                    ),
                    "seed_runs": [
                        {
                            "seed": int(trial_seed),
                            "structural_id": int(trial_id),
                            "trial_dir": str(seed_dir),
                            "checkpoint_path": _serialize_optional_path(checkpoint_path),
                        },
                    ],
                    "objective": copy.deepcopy(objective_payload),
                    "artifact_policy": {
                        "mode": "screening_only",
                        "deploy_after_trial": False,
                        "checkpoint_expected": False,
                        "checkpoint_generated": False,
                    },
                }
                _write_json_atomic(_finalist_trial_summary_path(trial_dir), summary_payload)
                _update_finalist_trial_state(
                    trial_dir,
                    lambda state, checkpoint_path=checkpoint_path, trial_seed=trial_seed, seed_dir=seed_dir, trial_id=trial_id: {
                        **state,
                        "status": "done",
                        "checkpoint_path": _serialize_optional_path(checkpoint_path),
                        "last_error": None,
                        "artifact_policy": {
                            **dict(state.get("artifact_policy", {})),
                            "mode": "screening_only",
                            "deploy_after_trial": False,
                            "checkpoint_expected": False,
                            "checkpoint_generated": False,
                        },
                        "seed_runs": {
                            **dict(state.get("seed_runs", {})),
                            "seed_1": _build_final_seed_run_payload(
                                seed_index=1,
                                run_seed=trial_seed,
                                structural_id=trial_id,
                                seed_dir=seed_dir,
                                status="done",
                                checkpoint_path=checkpoint_path,
                            ),
                        },
                    },
                )
                _store_final_result(result)
                trial_registry_path = _refresh_final_optuna_trial_registry()
                print(
                    "FINAL_OPTUNA_TRIAL "
                    f"finalist={finalist.finalist_id} "
                    f"trial_id={trial_id} "
                    "deploy_after_trial=0 "
                    f"logit_scale={logit_scale:.2f} "
                    f"cash_scale={cash_scale:.2f} "
                    f"topk={topk} "
                    f"lookback={result.lookback} "
                    f"objective={float(objective_payload['score']):.6f} "
                    f"val_sharpe={val_sharpe:.6f} "
                    f"total_return={total_return:.6f}",
                    flush=True,
                )
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    if trial_registry_path is None:
        trial_registry_path = _refresh_final_optuna_trial_registry()
    results = list(results_by_key.values())
    if not results:
        raise RuntimeError("Final Optuna tuning produced zero trials.")

    best_by_finalist: dict[str, FinalOptunaTrialResult] = {}
    for item in results:
        key = item.finalist.finalist_id
        current = best_by_finalist.get(key)
        if current is None or _phase3_trial_sort_key(
            val_score=item.val_score,
            val_sharpe=item.val_sharpe,
            total_return=item.total_return,
            seed=item.seed,
            structural_id=item.trial_id,
        ) < _phase3_trial_sort_key(
            val_score=current.val_score,
            val_sharpe=current.val_sharpe,
            total_return=current.total_return,
            seed=current.seed,
            structural_id=current.trial_id,
        ):
            best_by_finalist[key] = item
    if len(best_by_finalist) != len(finalists):
        missing = [item.finalist_id for item in finalists if item.finalist_id not in best_by_finalist]
        raise RuntimeError(f"Missing tuned result for finalists: {missing}")

    formal_promotion_enabled = bool(real_mode_enabled)
    if formal_promotion_enabled:
        for finalist in finalists:
            materialized = _materialize_final_optuna_best_trial_checkpoint(
                best_by_finalist[finalist.finalist_id],
            )
            best_by_finalist[finalist.finalist_id] = materialized
        results = list(results_by_key.values())

    best_overall = min(
        results,
        key=lambda x: _phase3_trial_sort_key(
            val_score=x.val_score,
            val_sharpe=x.val_sharpe,
            total_return=x.total_return,
            seed=x.seed,
            structural_id=x.trial_id,
        ),
    )

    best_models_dir = Path(final_cfg.get("best_models_dir", "best_models"))
    if not best_models_dir.is_absolute():
        best_models_dir = PROJECT_ROOT / best_models_dir
    promoted_models: list[dict[str, Any]] = []
    if formal_promotion_enabled:
        best_models_dir.mkdir(parents=True, exist_ok=True)
        _clear_existing_best_model_artifacts(best_models_dir)

        name_counter: dict[str, int] = {}
        for finalist in finalists:
            best_item = best_by_finalist[finalist.finalist_id]
            if best_item.checkpoint_path is None or not best_item.checkpoint_path.exists():
                raise RuntimeError(
                    "Best-trial deploy artifact missing before promotion: "
                    f"finalist={finalist.finalist_id} trial_id={best_item.trial_id}",
                )
            hard_passed, hard_reason = _passes_promotion_hard_filters(
                identifier=f"{finalist.finalist_id}/trial{best_item.trial_id}",
                runtime_mode=runtime_mode,
                hard_filters=hard_filters,
                total_return=best_item.total_return,
                metrics_agg=best_item.metrics_agg,
            )
            if not hard_passed:
                raise RuntimeError(
                    "Best-model promotion blocked by hard filters: "
                    f"{hard_reason}",
                )
            _assert_execution_constraints_for_real_promotion(
                stage_name="Phase3 final_optuna_tuning",
                runtime_mode=runtime_mode,
                min_trade_notional=best_item.min_trade_notional,
                min_weight=best_item.min_weight,
                band_weight=best_item.band_weight,
                band_notional=best_item.band_notional,
                hard_filters=hard_filters,
            )
            name_stem = (
                f"{finalist.variant.temporal}_{finalist.variant.mixer}_"
                f"{finalist.variant.execution_mapping}_{finalist.algorithm}_final"
            )
            occurrence = name_counter.get(name_stem, 0) + 1
            name_counter[name_stem] = occurrence
            suffix = "" if occurrence == 1 else f"_r{occurrence}"
            destination = best_models_dir / f"{name_stem}{suffix}.pth"
            shutil.copy2(best_item.checkpoint_path, destination)

            record = _with_report_identity(
                _build_phase3_best_model_promotion_record(
                    finalist=finalist,
                    best_item=best_item,
                    destination_path=str(destination),
                ),
                manifest=manifest,
                algorithm=finalist.algorithm,
                variant=finalist.variant,
                alignment_registry=alignment_registry,
            )
            promoted_models.append(record)
            print(
                "BEST_MODEL_PROMOTE "
                f"finalist={finalist.finalist_id} "
                f"variant={finalist.variant.signature} "
                f"algorithm={finalist.algorithm} "
                f"val_sharpe={best_item.val_sharpe:.6f} "
                f"dst={destination}",
            )

        _assert_best_models_dir_integrity(
            best_models_dir=best_models_dir,
            promoted_models=promoted_models,
        )
        _assert_promoted_models_policy_loadable(
            promoted_models=promoted_models,
            env_cfg=env_cfg,
        )
    else:
        print(
            "BEST_MODEL_PROMOTION_SKIPPED "
            f"formal_promotion_enabled=0 run_mode={run_mode} dry_run={int(bool(dry_run))}",
            flush=True,
        )

    total_fold_prune_counts = {
        "total": 0,
        "hard_gate": 0,
        "hard_gate_return_median": 0,
        "hard_gate_mdd": 0,
        "hard_gate_turnover": 0,
        "hyperband": 0,
        "gap_rule": 0,
        "other": 0,
    }
    for counts in final_optuna_fold_prune_counts.values():
        for key in total_fold_prune_counts:
            total_fold_prune_counts[key] += int(counts.get(key, 0))

    report_trials = []
    for item in sorted(
        results,
        key=lambda x: _phase3_trial_sort_key(
            val_score=x.val_score,
            val_sharpe=x.val_sharpe,
            total_return=x.total_return,
            seed=x.seed,
            structural_id=x.trial_id,
        ),
    ):
        report_trials.append(
            _with_report_identity(
                _build_phase3_final_optuna_trial_row_payload(
                    item=item,
                    checkpoint_path=_serialize_optional_path(item.checkpoint_path),
                    scale_source=str(pinned_scale_cfg["scale_source"]),
                    default_scale_center=_phase3_default_scale_center_payload(
                        logit_scale=phase3_1_logit_scale,
                        cash_scale=phase3_1_cash_scale,
                    ),
                ),
                manifest=manifest,
                algorithm=item.finalist.algorithm,
                variant=item.finalist.variant,
                alignment_registry=alignment_registry,
            ),
        )
    report_payload = _build_phase3_final_optuna_report_payload(
        manifest=manifest,
        dry_run=bool(dry_run),
        run_mode=run_mode,
        real_mode_enabled=bool(real_mode_enabled),
        formal_promotion_enabled=bool(formal_promotion_enabled),
        report_runtime=_build_report_runtime_metadata(manifest=manifest),
        alignment_registry_path=str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH)),
        source_auto_iteration_report=str(report_path),
        trial_registry_path=manifest.get("trial_registry_path"),
        phase3_scale_handoff=copy.deepcopy(dict(manifest.get("phase3_scale_handoff", {}))),
        trial_parallel_sb3=int(trial_parallel["sb3"]),
        trial_parallel_diffusion=int(trial_parallel["diffusion"]),
        cv_folds_path=cv_folds_path,
        validation_folds=validation_folds,
        top_k_diffusion=top_k_diffusion,
        top_k_non_diffusion=top_k_non_diffusion,
        hard_filters=_hard_filter_rule_payload(hard_filters),
        soft_score=_phase3_soft_score_payload(
            weights=score_weights,
            promotion_rules_path=promotion_rules_path,
        ),
        ranking_direction=RANKING_DIRECTION,
        roster_config_path=rl_candidates["config_path"],
        enabled_diffusion=rl_candidates["enabled_diffusion"],
        enabled_non_diffusion=rl_candidates["enabled_non_diffusion"],
        phase3_1_logit_scale=phase3_1_logit_scale,
        phase3_1_cash_scale=phase3_1_cash_scale,
        scale_source=str(pinned_scale_cfg["scale_source"]),
        use_real_optuna=bool(use_real_optuna),
        optuna_pruner=str(optuna_cfg.get("pruner", "hyperband")),
        scale_range_ratio=float(scale_range_ratio),
        objective_formula=_phase3_final_optuna_objective_formula(
            aggregate_method=aggregate_method,
            aggregate_std_penalty=aggregate_std_penalty,
        ),
        aggregate_method=aggregate_method,
        aggregate_std_penalty=float(aggregate_std_penalty),
        hard_filter_failure_penalty=float(
            PHASE3_FINAL_OPTUNA_HARD_FILTER_OBJECTIVE_PENALTY
        ),
        n_seed_aggregate=int(n_seed_aggregate),
        min_prune_folds=int(min_prune_folds),
        hard_filter_min_total_return=float(hard_filters.min_total_return),
        hard_filter_max_drawdown_limit=float(hard_filters.max_drawdown_limit),
        hard_filter_max_turnover_limit=float(hard_filters.max_turnover_limit),
        final_optuna_fold_prune_counts=final_optuna_fold_prune_counts,
        total_fold_prune_counts=total_fold_prune_counts,
        finalists=[
            _with_report_identity(
                _build_phase3_final_optuna_finalist_row_payload(
                    finalist=finalist,
                    source_checkpoint_path=_serialize_optional_path(finalist.checkpoint_path),
                ),
                manifest=manifest,
                algorithm=finalist.algorithm,
                variant=finalist.variant,
                alignment_registry=alignment_registry,
            )
            for finalist in finalists
        ],
        n_trials=len(results),
        best_overall=_build_phase3_final_optuna_best_overall_payload(
            item=best_overall,
            checkpoint_path=_serialize_optional_path(best_overall.checkpoint_path),
        ),
        best_by_finalist=promoted_models,
        trials=report_trials,
    )
    report_payload["best_overall"] = _with_report_identity(
        dict(report_payload["best_overall"]),
        manifest=manifest,
        algorithm=best_overall.finalist.algorithm,
        variant=best_overall.finalist.variant,
        alignment_registry=alignment_registry,
    )

    report_path = run_dir / "final_optuna_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)
    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    best_models_dir.mkdir(parents=True, exist_ok=True)
    best_models_report = _build_phase3_best_models_report(
        manifest=manifest,
        dry_run=bool(dry_run),
        run_mode=run_mode,
        real_mode_enabled=bool(real_mode_enabled),
        formal_promotion_enabled=bool(formal_promotion_enabled),
        report_runtime=_build_report_runtime_metadata(manifest=manifest),
        alignment_registry_path=str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH)),
        source_final_optuna_report=str(report_path),
        trial_registry_path=manifest.get("trial_registry_path"),
        selected_models=promoted_models,
    )
    best_models_report_path = best_models_dir / "best_models_report.json"
    with best_models_report_path.open("w", encoding="utf-8") as fp:
        json.dump(best_models_report, fp, ensure_ascii=True, indent=2)
    if formal_promotion_enabled and not dry_run:
        sync_promoted_artifact_metadata(
            PROJECT_ROOT,
            category="phase3_winners",
            canonical_role="phase3_winners_current",
            canonical_report_path=str(best_models_report_path),
            legacy_payload_root=str(best_models_dir),
            payload_summary={
                "generated_at_utc": best_models_report.get("generated_at_utc"),
                "manifest_run_id": dict(best_models_report.get("manifest", {})).get("run_id"),
                "manifest_model_signature": dict(best_models_report.get("manifest", {})).get("model_signature"),
                "manifest_run_mode": dict(best_models_report.get("manifest", {})).get("run_mode"),
                "selected_models_count": len(best_models_report.get("selected_models", []) or []),
            },
            source_lineage={
                "source_auto_iteration_report": best_models_report.get("source_final_optuna_report"),
                "trial_registry_path": best_models_report.get("trial_registry_path"),
            },
            notes=[
                "Canonical metadata now lives under artifacts/promoted/phase3_winners/current/.",
                "Promoted checkpoints remain under best_models/ for compatibility.",
            ],
        )
        write_experiment_phase_index(
            PROJECT_ROOT,
            phase="phase3",
            payload={
                "current_stage": "final_optuna_promotion",
                "final_optuna_report_path": str(report_path),
                "best_models_report_path": str(best_models_report_path),
                "best_models_dir": str(best_models_dir),
            },
        )
    write_experiment_run_metadata(
        PROJECT_ROOT,
        phase="phase3",
        run_id=run_id,
        payload={
            "workflow": "final_optuna_tuning",
            "status": "completed",
            "dry_run": bool(dry_run),
            "run_mode": str(manifest.get("run_mode", "")),
            "run_dir": str(run_dir),
            "primary_legacy_root": str(run_dir),
            "primary_report_path": str(report_path),
            "manifest_path": str(manifest_path),
            "promoted_artifact_path": str(best_models_report_path) if formal_promotion_enabled else None,
            "lineage_anchors": {
                "source_auto_iteration_report": str(auto_report_path),
                "trial_registry_path": str(manifest.get("trial_registry_path", "")),
                "best_models_report_path": str(best_models_report_path),
            },
        },
    )

    print(
        "FINAL_OPTUNA_DONE "
        f"finalists={len(finalists)} "
        f"trials={len(results)} "
        f"formal_promotion_enabled={int(formal_promotion_enabled)} "
        f"best_variant={best_overall.finalist.variant.signature} "
        f"best_algorithm={best_overall.finalist.algorithm} "
        f"val_sharpe={best_overall.val_sharpe:.6f} "
        f"report={report_path} "
        f"best_models_report={best_models_report_path}",
    )

__all__ = ["run_final_optuna_tuning"]
