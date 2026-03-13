from __future__ import annotations

import argparse
import concurrent.futures
import copy
import fcntl
import gc
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

from src.artifact_resolver import (
    resolve_phase3_active_baseline_report_path,
)
from src.canonical_layers import (
    sync_promoted_artifact_metadata,
    write_experiment_phase_index,
    write_experiment_run_metadata,
    write_phase3_active_baseline_state,
)
from src.pipeline.phase4.facade import (
    _assert_real_lean_runtime_available,
    _assert_real_stage_no_proxy_backend,
    _build_lean_rows_from_result_payload,
    _build_lean_runtime_state,
    _build_phase4_four_track_leaderboard_payload,
    _build_phase4_four_track_report_payload,
    _build_phase4_four_track_tracks_payload,
    _build_phase4_friction_per_model_results,
    _build_phase4_friction_real_per_trial_results,
    _build_phase4_friction_real_report_payload,
    _build_phase4_friction_report_payload,
    _build_phase4_lean_chart_points_payload,
    _build_phase4_lean_launcher_config_payload,
    _build_phase4_lean_sanity_model_report_payload,
    _build_phase4_lean_sanity_model_result_payload,
    _build_phase4_lean_sanity_real_report_payload,
    _build_phase4_local_lean_sanity_instructions,
    _build_phase4_local_lean_sanity_report_payload,
    _build_phase4_local_production_markdown_lines,
    _build_phase4_local_production_report_payload,
    _build_phase4_local_production_summary_metrics,
    _build_phase4_local_production_turnover_stats,
    _build_phase4_paper_instructions,
    _build_phase4_paper_lean_runtime_payload,
    _build_phase4_paper_report_payload,
    _build_phase4_production_artifacts_payload,
    _build_phase4_production_markdown_lines,
    _build_phase4_production_report_payload,
    _build_phase4_production_summary_metrics,
    _build_phase4_production_turnover_stats,
    _build_phase4_proxy_lean_runtime_payload,
    _build_phase4_track_report_payload,
    _build_phase4_weights_replay_algorithm_source,
    _compute_lean_sanity_real_metrics,
    _compute_max_drawdown,
    _load_lean_order_events,
    _load_lean_result_payload,
    _parse_lean_point_timestamp,
    _prepare_ledger_frame,
    _read_ledger_artifact,
    _resolve_four_track_report_path,
    _resolve_lean_data_dir,
    _resolve_lean_results_dir,
    _resolve_optional_lean_result_path,
    _resolve_phase_b_report_path,
    _run_true_lean_launcher_backtest,
    _summarize_lean_order_events,
    _write_grouped_bar_chart_svg,
    _write_line_chart_svg,
    build_period_return_comparison,
    parse_lean_chart_series,
)
from src.pipeline.phase4.four_track_real_paths import (
    PHASE4_REAL_BLIND_END_DATE,
    PHASE4_REAL_BLIND_START_DATE,
    _canonicalize_model_ids,
    _enforce_phase4_single_run_lock,
    _find_existing_phase4_final_lock,
    _resolve_artifact_path,
    _resolve_friction_report_path,
    _sanitize_track_token,
)
from src.pipeline.phase4.four_track_real_reporting import (
    _build_phase4_final_lock_payload,
    _build_phase4_four_track_blind_artifacts,
    _build_phase4_four_track_real_rank_rows,
    _build_phase4_four_track_real_report_payload,
    _build_phase4_four_track_real_tracking_error_row,
    _build_phase4_four_track_real_tracks_payload,
    _build_phase4_ranked_leaderboard_payload,
    _compute_lean_track_metrics,
)
from src.pipeline.phase4.paths import (
    resolve_auto_iteration_report_path as _phase4_resolve_auto_iteration_report_path,
    resolve_matrix_report_path as _phase4_resolve_matrix_report_path,
)
from src.pipeline.phase4.result_types import (
    FinalBacktestTrackResult,
    FrictionCalibrationResult,
    FrictionCandidate,
)
from src.pipeline.phase4.runtime_helpers import (
    _append_local_deps,
    _build_env_kwargs,
    _build_fee_schedule_from_env_cfg,
    _build_run_manifest,
    _compute_val_sharpe,
    _create_tiny_dataset,
    _parse_calendar_date,
    _resolve_bool_flag,
    _resolve_dataset_paths,
    _resolve_eval_window_indices,
    _resolve_run_mode,
    _set_seed,
)
from src.pipeline.model_runtime_helpers import MatrixVariant
from src.pipeline.phase3.report_payloads import (
    build_phase2_matrix_best_overall_payload as _build_phase2_matrix_best_overall_payload,
    build_phase2_matrix_leaderboard_row_payload as _build_phase2_matrix_leaderboard_row_payload,
    build_phase3_auto_iteration_best_overall_payload as _build_phase3_auto_iteration_best_overall_payload,
    build_phase3_auto_iteration_champion_row_payload as _build_phase3_auto_iteration_champion_row_payload,
    build_phase2_matrix_report_payload as _build_phase2_matrix_report_payload,
    build_phase3_auto_iteration_report_payload as _build_phase3_auto_iteration_report_payload,
    build_phase3_champion_report_payload as _build_phase3_champion_report_payload,
    build_phase3_auto_iteration_trial_row_payload as _build_phase3_auto_iteration_trial_row_payload,
    build_phase3_final_optuna_best_overall_payload as _build_phase3_final_optuna_best_overall_payload,
    build_phase3_final_optuna_finalist_row_payload as _build_phase3_final_optuna_finalist_row_payload,
    build_phase3_final_optuna_report_payload as _build_phase3_final_optuna_report_payload,
    build_phase3_final_optuna_trial_row_payload as _build_phase3_final_optuna_trial_row_payload,
)
from src.pipeline.promotion_payloads import (
    build_phase2_baseline_promotion_record as _build_phase2_baseline_promotion_record,
    build_phase2_baseline_promotion_report as _payload_build_phase2_baseline_promotion_report,
    build_phase3_best_model_promotion_record as _build_phase3_best_model_promotion_record,
    build_phase3_best_models_report as _payload_build_phase3_best_models_report,
)
from src.metrics.scoring import (
    DEFAULT_SCORE_WEIGHTS,
    RANKING_DIRECTION,
    SCORING_FORMULA,
    compute_rank_val_scores,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_SUBPROC_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_SUBPROC_THREAD_CAP_ENABLE_ENV = "QTR_SUBPROC_THREAD_CAP"
_SUBPROC_THREAD_CAP_LOG_ENV = "QTR_SUBPROC_THREAD_CAP_LOG"
_SUBPROC_THREAD_CAP_LOGGED = False
_TORCH_ACCEL_ENABLE_ENV = "QTR_TORCH_ACCEL_ENABLE"
_TORCH_ACCEL_LOG_ENV = "QTR_TORCH_ACCEL_LOG"
_TORCH_ACCEL_LOGGED = False

TEMPORAL_ENCODER_REGISTRY: dict[str, str] = {
    "TCN": "tcn",
    "Mamba": "mamba_ssm",
    "PatchTST": "patchtst",
}

MAMBA_ENCODER_IMPL_REGISTRY: set[str] = {
    "mamba_ssm",
    "fallback_gru",
}

CROSS_ASSET_MIXER_REGISTRY: dict[str, str] = {
    "None": "none",
    "Attn": "attn",
    "DeepSets": "deepsets",
}

EXECUTION_MAPPING_REGISTRY: dict[str, str] = {
    "EntmaxOnly": "entmax_only",
    "EntmaxHard": "entmax_hard",
}

RL_AGENT_REGISTRY: dict[str, str] = {
    "sac": "sac",
    "ppo": "ppo",
    "diffusion_q1": "diffusion_ql",
    "diffusion_ql": "diffusion_ql",
    "dtql": "dtql",
    "idql": "idql",
    "idql_mid": "idql_mid",
    "idql_project": "idql_mid",
    "diffusion_bc_proxy": "diffusion_bc_proxy",
}

STRUCTURAL_ALGORITHM_OFFSETS: dict[str, int] = {
    "sac": 1,
    "ppo": 2,
    "diffusion_ql": 3,
    "dtql": 4,
    "idql": 5,
    "diffusion_bc_proxy": 6,
    "idql_mid": 7,
}

DIFFUSION_ALGORITHM_KEYS: set[str] = {
    "diffusion_q1",
    "diffusion_ql",
    "dtql",
    "idql",
    "idql_mid",
    "edp",
    "diffusion_bc_proxy",
    "diffusion_ql_proxy",
}

SMOKE_ONLY_DIFFUSION_ALGORITHM_KEYS: set[str] = {
    "diffusion_bc_proxy",
    "diffusion_ql_proxy",
    "idql_mid",
}

PHASE3_TOP_K_DIFFUSION = 2
PHASE3_TOP_K_NON_DIFFUSION = 2
PHASE3_MIN_DIFFUSION = 1
PHASE3_FINAL_OPTUNA_MIN_PRUNE_FOLDS = 2
PHASE3_FINAL_OPTUNA_HARD_FILTER_OBJECTIVE_PENALTY = 1_000_000.0
PHASE3_FINAL_OPTUNA_STUDY_NAMESPACE = "static_search_space_v2"
PHASE3_FINAL_OPTUNA_LEGACY_STUDY_NAMESPACE = "dynamic_search_space_v1"
MODEL_ALIGNMENT_CONFIG_PATH = PROJECT_ROOT / "conf/model_alignment.yaml"
DEFAULT_DATA_MODE = "rollout_dataset"
DEFAULT_EVAL_PROTOCOL_ID = "v1"

ALIGNMENT_TIER_VALUES: set[str] = {
    "high",
    "mid",
    "low",
    "smoke",
    "banned",
}
IMPL_MODE_VALUES: set[str] = {
    "official-faithful",
    "project-adapted",
}

_ALIGNMENT_KEY_ALIASES: dict[str, dict[str, str]] = {
    "encoders": {
        "tcn": "tcn",
        "mamba": "mamba",
        "mamba_ssm": "mamba",
        "fallback_gru": "mamba",
        "patchtst": "patchtst",
        "patch_tst": "patchtst",
    },
    "mixers": {
        "none": "none",
        "attn": "attn",
        "attention": "attn",
        "deepsets": "deepsets",
        "deep_sets": "deepsets",
    },
    "rl_agents": {
        "sac": "sac",
        "ppo": "ppo",
        "diffusion_q1": "diffusion_ql",
        "diffusion_ql": "diffusion_ql",
        "dtql": "dtql",
        "idql": "idql",
        "idql_mid": "idql_mid",
        "diffusion_bc_proxy": "diffusion_bc_proxy",
    },
}

_MODEL_ALIGNMENT_CACHE: dict[str, Any] | None = None


def _resolve_project_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return _relocate_project_path(path)


def _relocate_project_path(path: Path) -> Path:
    if not path.is_absolute() or path.exists():
        return path

    project_name = PROJECT_ROOT.name
    parts = path.parts
    for idx, part in enumerate(parts):
        if part != project_name:
            continue
        candidate = PROJECT_ROOT.joinpath(*parts[idx + 1 :])
        if candidate.exists():
            return candidate
    return path


def _append_timing_event(run_dir: Path, payload: dict[str, Any]) -> None:
    event = {"ts_utc": datetime.now(timezone.utc).isoformat()}
    event.update(payload)
    path = run_dir / "timing.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, ensure_ascii=True)
    with path.open("a", encoding="utf-8") as fp:
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        except OSError:
            pass
        fp.write(line + "\n")
        fp.flush()
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass


def _safe_slug(value: Any) -> str:
    raw = str(value).strip().lower()
    if not raw:
        return "item"
    normalized = "".join(char if char.isalnum() else "_" for char in raw)
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    normalized = normalized.strip("_")
    return normalized or "item"


def _load_json_payload(path: Path) -> Any | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=True, indent=2)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _resolve_phase3_run_dir(
    *,
    run_cfg: dict[str, Any],
    default_output_dir: str,
    expected_model_signature: str,
) -> tuple[str, Path, bool]:
    output_root = Path(run_cfg.get("output_dir", default_output_dir))
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root

    resume_dir_raw = run_cfg.get("resume_dir")
    resume_run_id_raw = run_cfg.get("resume_run_id")
    run_id_raw = run_cfg.get("run_id")

    resumed = False
    if resume_dir_raw:
        run_dir = Path(str(resume_dir_raw))
        if not run_dir.is_absolute():
            run_dir = PROJECT_ROOT / run_dir
        run_id = run_dir.name
        resumed = run_dir.exists()
    elif resume_run_id_raw:
        run_id = str(resume_run_id_raw).strip()
        if not run_id:
            raise ValueError("run.resume_run_id must be a non-empty string when provided.")
        run_dir = output_root / run_id
        resumed = run_dir.exists()
    elif run_id_raw:
        run_id = str(run_id_raw).strip()
        if not run_id:
            raise ValueError("run.run_id must be a non-empty string when provided.")
        run_dir = output_root / run_id
        resumed = run_dir.exists()
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_dir = output_root / run_id

    if run_dir.exists() and not run_dir.is_dir():
        raise RuntimeError(f"Phase3 run path exists but is not a directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = run_dir / "run_manifest.json"
    manifest_payload = _load_json_payload(manifest_path)
    if isinstance(manifest_payload, dict):
        existing_signature = str(manifest_payload.get("model_signature", "")).strip()
        if existing_signature and existing_signature != expected_model_signature:
            raise RuntimeError(
                "Resume directory model_signature mismatch: "
                f"expected={expected_model_signature}, found={existing_signature}, run_dir={run_dir}",
            )
        resumed = True

    return run_id, run_dir, resumed


def _resolve_phase3_trial_parallel(
    *,
    stage_cfg: dict[str, Any],
    stage_name: str,
) -> dict[str, int]:
    raw_cfg = stage_cfg.get("trial_parallel", 1)
    if isinstance(raw_cfg, dict):
        sb3_raw = raw_cfg.get("sb3", raw_cfg.get("non_diffusion", 1))
        diffusion_raw = raw_cfg.get("diffusion", 1)
    else:
        sb3_raw = raw_cfg
        diffusion_raw = raw_cfg

    try:
        sb3 = int(sb3_raw)
        diffusion = int(diffusion_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{stage_name} trial_parallel must be integer or mapping, got {raw_cfg!r}") from exc
    if sb3 < 1 or diffusion < 1:
        raise ValueError(f"{stage_name} trial_parallel values must be >= 1, got sb3={sb3}, diffusion={diffusion}")
    return {"sb3": sb3, "diffusion": diffusion}


def _resolve_phase3_diffusion_gpu_dispatch(
    *,
    auto_cfg: dict[str, Any],
    trial_parallel: dict[str, int],
    stage_name: str,
) -> dict[str, Any]:
    cfg = dict(auto_cfg.get("diffusion_gpu_dispatch", {}))
    enabled = _resolve_bool_flag(
        cfg.get("enabled", False),
        stage_name=stage_name,
        field_name="auto_iteration.diffusion_gpu_dispatch.enabled",
        default=False,
    )
    isolate_process_per_trial = _resolve_bool_flag(
        cfg.get("isolate_process_per_trial", True),
        stage_name=stage_name,
        field_name="auto_iteration.diffusion_gpu_dispatch.isolate_process_per_trial",
        default=True,
    )
    raw_gpu_ids = cfg.get("gpu_ids", [])
    if raw_gpu_ids in (None, ""):
        gpu_tokens: list[Any] = []
    elif isinstance(raw_gpu_ids, str):
        gpu_tokens = [token.strip() for token in raw_gpu_ids.split(",") if token.strip()]
    elif isinstance(raw_gpu_ids, (list, tuple)):
        gpu_tokens = list(raw_gpu_ids)
    else:
        raise ValueError(
            "auto_iteration.diffusion_gpu_dispatch.gpu_ids must be a list, tuple, comma-separated string, "
            f"or null, got {raw_gpu_ids!r}.",
        )

    gpu_ids: list[int] = []
    seen_gpu_ids: set[int] = set()
    for raw_gpu_id in gpu_tokens:
        try:
            gpu_id = int(raw_gpu_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "auto_iteration.diffusion_gpu_dispatch.gpu_ids entries must be integers, "
                f"got {raw_gpu_id!r}.",
            ) from exc
        if gpu_id < 0:
            raise ValueError(
                "auto_iteration.diffusion_gpu_dispatch.gpu_ids entries must be >= 0, "
                f"got {gpu_id}.",
            )
        if gpu_id in seen_gpu_ids:
            continue
        seen_gpu_ids.add(gpu_id)
        gpu_ids.append(gpu_id)

    effective_parallel_workers = 1
    if enabled and gpu_ids:
        effective_parallel_workers = max(1, min(int(trial_parallel["diffusion"]), len(gpu_ids)))

    return {
        "enabled": bool(enabled),
        "gpu_ids": list(gpu_ids),
        "isolate_process_per_trial": bool(isolate_process_per_trial),
        "effective_parallel_workers": int(effective_parallel_workers),
    }


def _build_phase3_trial_key(
    *,
    variant: MatrixVariant,
    algorithm: str,
    structural_id: int,
    seed: int,
    logit_scale: float,
    cash_scale: float,
    topk: int | None,
    lookback: int | None = None,
) -> str:
    lookback_token = "none" if lookback is None else str(int(lookback))
    topk_token = "none" if topk is None else str(int(topk))
    return (
        f"{variant.signature}|algo={_normalize_algorithm_name(algorithm)}|sid={int(structural_id)}"
        f"|seed={int(seed)}|ls={float(logit_scale):.10g}|cs={float(cash_scale):.10g}"
        f"|topk={topk_token}|lookback={lookback_token}"
    )


def _phase3_trial_dir(
    *,
    base_run_dir: Path,
    variant: MatrixVariant,
    algorithm: str,
    structural_id: int,
    seed: int,
    logit_scale: float,
    cash_scale: float,
) -> Path:
    return (
        base_run_dir
        / "trials"
        / _safe_slug(variant.signature)
        / _safe_slug(_normalize_algorithm_name(algorithm))
        / (
            f"sid_{_safe_slug(structural_id)}"
            f"_seed_{int(seed)}"
            f"_ls_{_safe_float_tag(logit_scale)}"
            f"_cs_{_safe_float_tag(cash_scale)}"
        )
    )


def _phase3_trial_spec_path(run_dir: Path) -> Path:
    return run_dir / "trial_spec.json"


def _phase3_trial_state_path(run_dir: Path) -> Path:
    return run_dir / "trial_state.json"


def _phase3_trial_summary_path(run_dir: Path) -> Path:
    return run_dir / "trial_summary.json"


def _phase3_fold_summary_path(run_dir: Path, fold_id: str) -> Path:
    return run_dir / "folds" / f"{fold_id}_summary.json"


def _serialize_optional_path(path_like: Path | str | None) -> str | None:
    if path_like is None:
        return None
    return str(path_like)


def _resolve_optional_existing_path(path_like: Any, *, base_dir: Path) -> Path | None:
    if path_like in {None, ""}:
        return None
    path = Path(str(path_like))
    if not path.is_absolute():
        path = base_dir / path
    if not path.exists():
        return None
    return path


def _resolve_phase3_trial_artifact_policy(auto_cfg: dict[str, Any]) -> dict[str, Any]:
    stage_name = "Phase3 structural_auto_iteration"
    artifact_cfg = dict(auto_cfg.get("trial_artifacts", {}) or {})
    screening_only_raw = artifact_cfg.get("screening_only", auto_cfg.get("screening_only"))
    deploy_after_trial_raw = artifact_cfg.get("deploy_after_trial", auto_cfg.get("deploy_after_trial"))
    screening_only = _resolve_bool_flag(
        screening_only_raw,
        stage_name=stage_name,
        field_name="auto_iteration.trial_artifacts.screening_only",
        default=False,
    )
    if deploy_after_trial_raw is None:
        deploy_after_trial = not bool(screening_only)
    else:
        deploy_after_trial = _resolve_bool_flag(
            deploy_after_trial_raw,
            stage_name=stage_name,
            field_name="auto_iteration.trial_artifacts.deploy_after_trial",
            default=not bool(screening_only),
        )
    if screening_only and deploy_after_trial:
        raise ValueError(
            "Phase3 structural_auto_iteration artifact policy is contradictory: "
            "screening_only=true requires deploy_after_trial=false.",
        )
    mode = "deploy_after_trial" if deploy_after_trial else "screening_only"
    return {
        "mode": mode,
        "screening_only": bool(not deploy_after_trial),
        "deploy_after_trial": bool(deploy_after_trial),
        "checkpoint_expected": bool(deploy_after_trial),
    }


def _phase3_trial_state_template(
    *,
    stage_name: str,
    trial_key: str,
    variant: MatrixVariant,
    algorithm: str,
    seed: int,
    structural_id: int,
    logit_scale: float,
    cash_scale: float,
    topk: int | None,
    validation_folds: list[dict[str, str]],
    run_dir: Path,
    trial_spec_path: Path | None,
    artifact_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_artifact_policy = dict(artifact_policy or {})
    deploy_after_trial = bool(resolved_artifact_policy.get("deploy_after_trial", True))
    folds_payload = {
        str(fold["fold_id"]): {
            "fold_id": str(fold["fold_id"]),
            "status": "pending",
            "summary_path": str(_phase3_fold_summary_path(run_dir, str(fold["fold_id"]))),
        }
        for fold in validation_folds
    }
    return {
        "manifest_version": 1,
        "stage_name": str(stage_name),
        "trial_key": str(trial_key),
        "variant": variant.signature,
        "algorithm": _normalize_algorithm_name(algorithm),
        "group_key": f"{variant.signature}::{_normalize_algorithm_name(algorithm)}",
        "seed": int(seed),
        "structural_id": int(structural_id),
        "logit_scale": float(logit_scale),
        "cash_scale": float(cash_scale),
        "topk": None if topk is None else int(topk),
        "trial_dir": str(run_dir),
        "trial_spec_path": None if trial_spec_path is None else str(trial_spec_path),
        "trial_summary_path": str(_phase3_trial_summary_path(run_dir)),
        "checkpoint_path": None,
        "status": "pending",
        "status_semantic": "pending",
        "last_error": None,
        "failure_type": None,
        "failure_stage": None,
        "failure_context": None,
        "folds": folds_payload,
        "artifact_policy": {
            "mode": "deploy_after_trial" if deploy_after_trial else "screening_only",
            "deploy_after_trial": bool(deploy_after_trial),
            "checkpoint_expected": bool(deploy_after_trial),
            "checkpoint_generated": False,
        },
        "deploy": {
            "status": "pending" if deploy_after_trial else "skipped",
            "required": bool(deploy_after_trial),
            "checkpoint_path": None,
        },
        "progressive_schedule": {
            "disposition": None,
            "reason": None,
            "status_semantic": "pending",
            "group_key": f"{variant.signature}::{_normalize_algorithm_name(algorithm)}",
            "stage_candidate": None,
            "retryable_failure": False,
        },
        "retry": {
            "max_auto_retries": 0,
            "retry_count": 0,
            "remaining_auto_retries": 0,
            "last_attempt_index": 0,
        },
        "oom_fallback": {
            "eligible": False,
            "scope": None,
            "applied": False,
            "fallback_level": 0,
            "max_auto_retries": 0,
            "original_config": None,
            "resolved_config": None,
            "levels": [],
            "history": [],
        },
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _ensure_phase3_trial_state(
    *,
    stage_name: str,
    trial_key: str,
    variant: MatrixVariant,
    algorithm: str,
    seed: int,
    structural_id: int,
    logit_scale: float,
    cash_scale: float,
    topk: int | None,
    validation_folds: list[dict[str, str]],
    run_dir: Path,
    trial_spec_path: Path | None,
    artifact_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = _phase3_trial_state_path(run_dir)
    template = _phase3_trial_state_template(
        stage_name=stage_name,
        trial_key=trial_key,
        variant=variant,
        algorithm=algorithm,
        seed=seed,
        structural_id=structural_id,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        topk=topk,
        validation_folds=validation_folds,
        run_dir=run_dir,
        trial_spec_path=trial_spec_path,
        artifact_policy=artifact_policy,
    )
    existing = _load_json_payload(path)
    if not isinstance(existing, dict):
        _write_json_atomic(path, template)
        return template

    merged = dict(template)
    merged.update(existing)
    merged_folds = dict(template["folds"])
    for fold_id, fold_payload in dict(existing.get("folds", {})).items():
        if fold_id in merged_folds and isinstance(fold_payload, dict):
            current = dict(merged_folds[fold_id])
            current.update(fold_payload)
            merged_folds[fold_id] = current
    merged["folds"] = merged_folds
    merged["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json_atomic(path, merged)
    return merged


def _update_phase3_trial_state(
    run_dir: Path,
    mutator: Callable[[dict[str, Any]], dict[str, Any] | None],
) -> dict[str, Any]:
    path = _phase3_trial_state_path(run_dir)
    existing = _load_json_payload(path)
    state = dict(existing) if isinstance(existing, dict) else {}
    updated = mutator(state)
    if updated is None:
        updated = state
    updated["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json_atomic(path, updated)
    return updated


_PHASE3_TERMINAL_TRIAL_STATUSES: set[str] = {"done", "failed", "pruned"}


def _normalize_phase3_trial_status(status: Any) -> str:
    value = str(status).strip().lower()
    return value if value else "pending"


def _to_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _phase3_progressive_stage_name_for_structural_id(structural_id: Any) -> str | None:
    resolved = _to_optional_int(structural_id)
    if resolved == 1:
        return "stage1"
    if resolved == 2:
        return "stage2"
    if resolved == 3:
        return "stage3"
    return None


def _iter_exception_chain(exc: BaseException | None) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    cursor = exc
    while cursor is not None and id(cursor) not in seen:
        seen.add(id(cursor))
        chain.append(cursor)
        cursor = cursor.__cause__ if cursor.__cause__ is not None else cursor.__context__
    return chain


def _classify_phase3_failure(
    *,
    exc: BaseException | None = None,
    error_text: str | None = None,
) -> dict[str, Any]:
    exception_class = type(exc).__name__ if exc is not None else "RuntimeError"
    exception_message = str(exc) if exc is not None else str(error_text or "")
    failure_type = "exception"
    for item in _iter_exception_chain(exc):
        message = str(item)
        message_lower = message.lower()
        if "cuda out of memory" in message_lower or "cuda error: out of memory" in message_lower:
            return {
                "failure_type": "cuda_oom",
                "exception_class": type(item).__name__,
                "exception_message": message,
            }
        if "cuda" in message_lower and "invalid configuration argument" in message_lower:
            return {
                "failure_type": "cuda_invalid_config",
                "exception_class": type(item).__name__,
                "exception_message": message,
            }
        if isinstance(item, _Phase3FoldPruned):
            return {
                "failure_type": "phase3_fold_pruned",
                "exception_class": type(item).__name__,
                "exception_message": message,
            }
    message_lower = exception_message.lower()
    if "cuda out of memory" in message_lower or "cuda error: out of memory" in message_lower:
        failure_type = "cuda_oom"
    elif "cuda" in message_lower and "invalid configuration argument" in message_lower:
        failure_type = "cuda_invalid_config"
    elif "phase3_fold_pruned" in message_lower:
        failure_type = "phase3_fold_pruned"
    return {
        "failure_type": failure_type,
        "exception_class": str(exception_class),
        "exception_message": str(exception_message),
    }


def _phase3_fold_sort_key(fold_id: Any) -> tuple[int, str]:
    text = str(fold_id)
    digits = "".join(ch for ch in text if ch.isdigit())
    if digits:
        return int(digits), text
    return sys.maxsize, text


def _summarize_phase3_fold_progress(
    *,
    state_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    folds_payload = (
        copy.deepcopy(dict(state_payload.get("folds", {})))
        if isinstance(state_payload, dict)
        else {}
    )
    counts = {
        "pending": 0,
        "running": 0,
        "done": 0,
        "failed": 0,
        "pruned": 0,
        "skipped": 0,
    }
    current_fold_id: str | None = None
    current_fold_status: str | None = None
    completed_fold_ids: list[str] = []
    last_seen_fold_id: str | None = None
    last_seen_fold_status: str | None = None
    for fold_id, fold_payload_raw in sorted(folds_payload.items(), key=lambda item: _phase3_fold_sort_key(item[0])):
        fold_payload = dict(fold_payload_raw) if isinstance(fold_payload_raw, dict) else {}
        fold_status = _normalize_phase3_trial_status(fold_payload.get("status"))
        counts.setdefault(fold_status, 0)
        counts[fold_status] = int(counts.get(fold_status, 0)) + 1
        if fold_status == "done":
            completed_fold_ids.append(str(fold_id))
        if fold_status == "running":
            current_fold_id = str(fold_id)
            current_fold_status = str(fold_status)
        elif fold_status in {"done", "failed", "pruned", "skipped"}:
            last_seen_fold_id = str(fold_id)
            last_seen_fold_status = str(fold_status)
    if current_fold_id is None:
        current_fold_id = last_seen_fold_id
        current_fold_status = last_seen_fold_status
    return {
        "total_folds": int(len(folds_payload)),
        "counts": counts,
        "completed_fold_ids": completed_fold_ids,
        "current_fold_id": current_fold_id,
        "current_fold_status": current_fold_status,
    }


def _phase3_final_optuna_resource_config(
    *,
    algorithm: str,
    trial_rl_cfg: dict[str, Any],
) -> dict[str, Any]:
    normalized_algorithm = _normalize_algorithm_name(algorithm)
    algo_cfg = dict(trial_rl_cfg.get(normalized_algorithm, {}))
    payload: dict[str, Any] = {
        "algorithm": str(normalized_algorithm),
    }
    resource_keys = (
        "batch_size",
        "epochs",
        "hidden_dim",
        "diffusion_steps",
        "buffer_size",
        "learning_starts",
        "n_steps",
        "train_freq",
        "gradient_steps",
        "utd_ratio",
    )
    for key in resource_keys:
        value = algo_cfg.get(key)
        if value is None:
            continue
        if isinstance(value, (bool, int, float, str)):
            payload[str(key)] = value
        else:
            payload[str(key)] = str(value)
    return payload


def _phase3_build_final_optuna_failure_record(
    *,
    finalist: FinalistCandidate,
    run_id: str,
    trial_id: int,
    optuna_trial_number: int,
    trial_dir: Path,
    logit_scale: float,
    cash_scale: float,
    topk: int | None,
    lookback: int,
    rl_override: dict[str, Any],
    temporal_override: dict[str, Any],
    mixer_override: dict[str, Any],
    trial_rl_cfg: dict[str, Any],
    scale_source: str | None = None,
    default_logit_scale: float | None = None,
    default_cash_scale: float | None = None,
    exc: BaseException,
    seed_index: int | None = None,
    run_seed: int | None = None,
    run_structural_id: int | None = None,
    seed_dir: Path | None = None,
) -> dict[str, Any]:
    failure_payload = _classify_phase3_failure(exc=exc)
    seed_state_payload = (
        _load_json_payload(_phase3_trial_state_path(seed_dir))
        if seed_dir is not None
        else None
    )
    seed_state = dict(seed_state_payload) if isinstance(seed_state_payload, dict) else {}
    fold_progress = _summarize_phase3_fold_progress(state_payload=seed_state)
    resource_config = _phase3_final_optuna_resource_config(
        algorithm=finalist.algorithm,
        trial_rl_cfg=trial_rl_cfg,
    )
    failure_stage = _to_optional_str(seed_state.get("failure_stage")) or "final_optuna_objective"
    seed_progress = {
        "seed_index": None if seed_index is None else int(seed_index),
        "seed": None if run_seed is None else int(run_seed),
        "structural_id": None if run_structural_id is None else int(run_structural_id),
        "trial_dir": None if seed_dir is None else str(seed_dir),
        "trial_status": _normalize_phase3_trial_status(seed_state.get("status")),
        "fold_progress": fold_progress,
    }
    failure_context = {
        "stage": str(failure_stage),
        "group": str(finalist.group),
        "finalist_id": str(finalist.finalist_id),
        "algorithm": str(finalist.algorithm),
        "variant": str(finalist.variant.signature),
        "trial_id": int(trial_id),
        "optuna_trial_number": int(optuna_trial_number),
        "exception_class": str(failure_payload["exception_class"]),
        "exception_message": str(failure_payload["exception_message"]),
        "seed_progress": seed_progress,
        "resource_config": copy.deepcopy(resource_config),
    }
    nested_failure_context = copy.deepcopy(dict(seed_state.get("failure_context", {}) or {}))
    if nested_failure_context:
        failure_context["seed_failure_context"] = nested_failure_context
    terminal_reason = _phase3_final_optuna_terminal_reason_label(
        failure_payload["failure_type"],
    )
    return {
        "manifest_version": 1,
        "stage_name": "Phase3 final_optuna_tuning",
        "run_id": str(run_id),
        "finalist_id": str(finalist.finalist_id),
        "group": str(finalist.group),
        "group_rank": int(finalist.rank),
        "trial_id": int(trial_id),
        "optuna_trial_number": int(optuna_trial_number),
        "variant": str(finalist.variant.signature),
        "algorithm": str(finalist.algorithm),
        "logit_scale": float(logit_scale),
        "cash_scale": float(cash_scale),
        "topk": None if topk is None else int(topk),
        "lookback": int(lookback),
        "sharpe": None,
        "turnover": None,
        "max_drawdown": None,
        "avg_cash_weight": None,
        "avg_net_stock_exposure": None,
        "avg_gross_stock_exposure": None,
        "avg_invested_ratio": None,
        "scale_source": None if scale_source is None else str(scale_source),
        "default_scale_center": _phase3_default_scale_center_payload(
            logit_scale=default_logit_scale,
            cash_scale=default_cash_scale,
        ),
        "rl_overrides": copy.deepcopy(dict(rl_override)),
        "temporal_override": copy.deepcopy(dict(temporal_override)),
        "mixer_override": copy.deepcopy(dict(mixer_override)),
        "status": "failed",
        "failure_type": str(failure_payload["failure_type"]),
        "terminal_reason": str(terminal_reason),
        "failure_stage": str(failure_stage),
        "last_error": f"{failure_payload['exception_class']}: {failure_payload['exception_message']}",
        "failure_context": failure_context,
        "resource_config": resource_config,
        "seed_progress": seed_progress,
    }


def _maybe_release_cuda_cache(device: Any | None = None) -> None:
    try:
        import torch
    except Exception:
        return
    if device is not None:
        device_type = str(getattr(device, "type", device)).strip().lower()
        if not device_type.startswith("cuda"):
            return
    elif not torch.cuda.is_available():
        return
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def _phase3_fail_safe_cuda_cleanup(device: Any | None = None) -> None:
    _maybe_release_cuda_cache(device=device)
    try:
        gc.collect()
    except Exception:
        pass


def _resolve_phase3_trial_status_semantic(
    *,
    status: Any,
    algorithm_group: str,
    schedule_disposition: str | None = None,
    retryable_failure: bool = False,
) -> str:
    from src.pipeline.phase3.promotion_helpers import (
        _resolve_phase3_trial_status_semantic as _resolve_phase3_trial_status_semantic_impl,
    )

    return _resolve_phase3_trial_status_semantic_impl(
        status=status,
        algorithm_group=algorithm_group,
        schedule_disposition=schedule_disposition,
        retryable_failure=retryable_failure,
    )


def _resolve_phase3_diffusion_repair_config(
    auto_cfg: dict[str, Any],
) -> dict[str, Any]:
    cfg = dict(auto_cfg.get("diffusion_repair", {}))
    enabled = bool(cfg.get("enabled", False))
    trial_overrides: list[dict[str, Any]] = []
    for raw_item in _as_list(cfg.get("trial_overrides", [])):
        if not isinstance(raw_item, dict):
            continue
        algorithm = raw_item.get("algorithm")
        trial_overrides.append(
            {
                "trial_key": _to_optional_str(raw_item.get("trial_key")),
                "variant": _to_optional_str(raw_item.get("variant")),
                "algorithm": None if algorithm in {None, ""} else _normalize_algorithm_name(str(algorithm)),
                "structural_id": _to_optional_int(raw_item.get("structural_id")),
                "allow_failed_resume": bool(raw_item.get("allow_failed_resume", False)),
                "max_resume_attempts": max(0, int(raw_item.get("max_resume_attempts", 0))),
                "failure_types": [
                    str(item).strip()
                    for item in _as_list(raw_item.get("failure_types", []))
                    if str(item).strip()
                ],
                "rl_overrides": copy.deepcopy(dict(raw_item.get("rl_overrides", {}) or {})),
                "notes": _to_optional_str(raw_item.get("notes")),
            },
        )
    return {
        "enabled": bool(enabled),
        "freeze_existing_schedule_selection": bool(cfg.get("freeze_existing_schedule_selection", False)),
        "reuse_existing_offline_datasets": bool(cfg.get("reuse_existing_offline_datasets", False)),
        "trial_overrides": trial_overrides,
    }


def _resolve_phase3_diffusion_repair_override(
    *,
    planned_item: dict[str, Any],
    repair_cfg: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(repair_cfg, dict) or not bool(repair_cfg.get("enabled", False)):
        return None
    trial_key = str(planned_item.get("trial_key", "")).strip()
    variant = str(planned_item.get("variant", "")).strip()
    algorithm = _normalize_algorithm_name(str(planned_item.get("algorithm", "")))
    structural_id = _to_optional_int(planned_item.get("structural_id"))
    for raw_override in _as_list(repair_cfg.get("trial_overrides", [])):
        if not isinstance(raw_override, dict):
            continue
        override = dict(raw_override)
        override_trial_key = _to_optional_str(override.get("trial_key"))
        if override_trial_key is not None and override_trial_key != trial_key:
            continue
        override_variant = _to_optional_str(override.get("variant"))
        if override_variant is not None and override_variant != variant:
            continue
        override_algorithm = override.get("algorithm")
        if override_algorithm is not None and _normalize_algorithm_name(str(override_algorithm)) != algorithm:
            continue
        override_structural_id = _to_optional_int(override.get("structural_id"))
        if override_structural_id is not None and override_structural_id != structural_id:
            continue
        return copy.deepcopy(override)
    return None


def _apply_phase3_diffusion_rl_repair_overrides(
    *,
    rl_cfg: dict[str, Any],
    algorithm: str,
    repair_override: dict[str, Any] | None,
) -> dict[str, Any]:
    payload = copy.deepcopy(dict(rl_cfg))
    if not isinstance(repair_override, dict):
        return payload
    override_cfg = dict(repair_override.get("rl_overrides", {}) or {})
    if not override_cfg:
        return payload
    algorithm_key = _normalize_algorithm_name(algorithm)
    algo_payload = copy.deepcopy(dict(payload.get(algorithm_key, {}) or {}))
    algo_payload.update(copy.deepcopy(override_cfg))
    payload[algorithm_key] = algo_payload
    return payload


def _prepare_phase3_diffusion_repair_resume(
    *,
    trial_dir: Path,
    planned_item: dict[str, Any],
    state_payload: dict[str, Any],
    repair_override: dict[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(repair_override, dict):
        return dict(state_payload)
    if not bool(repair_override.get("allow_failed_resume", False)):
        return dict(state_payload)
    normalized_status = _normalize_phase3_trial_status(state_payload.get("status", "pending"))
    if normalized_status != "failed":
        return dict(state_payload)

    failure_payload = _classify_phase3_failure(
        error_text=str(
            dict(state_payload.get("failure_context", {}) or {}).get(
                "exception_message",
                state_payload.get("last_error", ""),
            ),
        ),
    )
    failure_type = str(failure_payload["failure_type"])
    allowed_failure_types = {
        str(item).strip()
        for item in _as_list(repair_override.get("failure_types", []))
        if str(item).strip()
    }
    if allowed_failure_types and failure_type not in allowed_failure_types:
        return dict(state_payload)

    repair_payload = dict(state_payload.get("repair", {}) or {})
    resume_attempt_count = max(0, int(repair_payload.get("resume_attempt_count", 0)))
    max_resume_attempts = max(
        resume_attempt_count,
        max(0, int(repair_override.get("max_resume_attempts", 0))),
    )
    if max_resume_attempts <= 0 or resume_attempt_count >= max_resume_attempts:
        return dict(state_payload)

    previous_failure_snapshot = {
        "status": str(state_payload.get("status", "failed")),
        "status_semantic": str(state_payload.get("status_semantic", "failed")),
        "last_error": state_payload.get("last_error"),
        "failure_type": state_payload.get("failure_type"),
        "failure_stage": state_payload.get("failure_stage"),
        "failure_context": copy.deepcopy(state_payload.get("failure_context")),
    }

    def _mutator(state: dict[str, Any]) -> dict[str, Any]:
        deploy_after_trial = bool(dict(state.get("artifact_policy", {}) or {}).get("deploy_after_trial", True))
        folds_payload: dict[str, Any] = {}
        for fold_id, fold_payload in dict(state.get("folds", {})).items():
            current = dict(fold_payload)
            if _normalize_phase3_trial_status(current.get("status")) != "done":
                current["status"] = "pending"
            folds_payload[fold_id] = current
        return {
            **state,
            "status": "pending",
            "status_semantic": "pending",
            "checkpoint_path": None,
            "last_error": None,
            "failure_type": None,
            "failure_stage": None,
            "failure_context": None,
            "folds": folds_payload or dict(state.get("folds", {})),
            "deploy": {
                **dict(state.get("deploy", {})),
                "status": "pending" if deploy_after_trial else "skipped",
                "checkpoint_path": None,
            },
            "artifact_policy": {
                **dict(state.get("artifact_policy", {})),
                "mode": "deploy_after_trial" if deploy_after_trial else "screening_only",
                "deploy_after_trial": bool(deploy_after_trial),
                "checkpoint_expected": bool(deploy_after_trial),
                "checkpoint_generated": False,
            },
            "repair": {
                **repair_payload,
                "enabled": True,
                "trial_key": str(planned_item.get("trial_key", state.get("trial_key", ""))),
                "variant": str(planned_item.get("variant", state.get("variant", ""))),
                "algorithm": str(planned_item.get("algorithm", state.get("algorithm", ""))),
                "structural_id": _to_optional_int(
                    planned_item.get("structural_id", state.get("structural_id")),
                ),
                "resume_attempt_count": int(resume_attempt_count + 1),
                "max_resume_attempts": int(max_resume_attempts),
                "allow_failed_resume": True,
                "failure_types": sorted(allowed_failure_types),
                "notes": repair_override.get("notes"),
                "rl_overrides": copy.deepcopy(dict(repair_override.get("rl_overrides", {}) or {})),
                "last_failure_snapshot": previous_failure_snapshot,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        }

    _update_phase3_trial_state(trial_dir, _mutator)
    repaired_state = _load_json_payload(_phase3_trial_state_path(trial_dir))
    repaired_payload = dict(repaired_state) if isinstance(repaired_state, dict) else {}
    print(
        "AUTO_DIFFUSION_CONTROLLED_REPAIR_RESUME "
        f"trial_key={planned_item.get('trial_key', '<unknown>')} "
        f"failure_type={failure_type} "
        f"resume_attempt={resume_attempt_count + 1}/{max_resume_attempts} "
        f"notes={str(repair_override.get('notes', '')).strip() or 'n/a'}",
        flush=True,
    )
    return repaired_payload


def _resolve_phase3_diffusion_oom_fallback_plan(
    *,
    variant: MatrixVariant,
    algorithm: str,
    rl_cfg: dict[str, Any],
) -> dict[str, Any]:
    normalized_algorithm = _normalize_algorithm_name(algorithm)
    cfg_key = normalized_algorithm
    if normalized_algorithm == "diffusion_bc_proxy" and cfg_key not in rl_cfg and "diffusion_ql_proxy" in rl_cfg:
        cfg_key = "diffusion_ql_proxy"
    diffusion_cfg = dict(rl_cfg.get(cfg_key, {}))
    original_batch_size = max(1, int(diffusion_cfg.get("batch_size", 16)))
    eligible = normalized_algorithm == "idql" and str(variant.temporal) == "Mamba"
    levels: list[dict[str, Any]] = []
    if eligible:
        for target_batch_size in (64, 32):
            if int(original_batch_size) > int(target_batch_size):
                levels.append(
                    {
                        "fallback_level": int(len(levels) + 1),
                        "batch_size": int(target_batch_size),
                    },
                )
    max_auto_retries = min(1, len(levels))
    return {
        "eligible": bool(eligible and levels),
        "scope": "idql_mamba_batch_size",
        "max_auto_retries": int(max_auto_retries),
        "original_config": {"batch_size": int(original_batch_size)},
        "levels": levels,
    }


def _resolve_phase3_diffusion_retry_state(
    *,
    planned_item: dict[str, Any],
    state_payload: dict[str, Any],
) -> dict[str, Any]:
    variant_obj = planned_item.get("variant_obj")
    if not isinstance(variant_obj, MatrixVariant):
        temporal, mixer, execution_mapping = _parse_variant_signature(str(planned_item.get("variant", "")))
        variant_obj = MatrixVariant(temporal=temporal, mixer=mixer, execution_mapping=execution_mapping)
    algorithm = str(planned_item.get("algorithm", state_payload.get("algorithm", "")))
    fallback_plan = _resolve_phase3_diffusion_oom_fallback_plan(
        variant=variant_obj,
        algorithm=algorithm,
        rl_cfg=dict(planned_item.get("call_kwargs", {}).get("rl_cfg", {})),
    )
    existing_retry = dict(state_payload.get("retry", {}) or {})
    retry_count = max(0, int(existing_retry.get("retry_count", 0)))
    existing_max_auto_retries = _to_optional_int(existing_retry.get("max_auto_retries"))
    max_auto_retries = max(
        int(existing_max_auto_retries or 0),
        int(fallback_plan["max_auto_retries"]),
    )
    failure_payload = _classify_phase3_failure(
        error_text=str(
            dict(state_payload.get("failure_context", {}) or {}).get(
                "exception_message",
                state_payload.get("last_error", ""),
            ),
        ),
    )
    retryable_failure = (
        _normalize_phase3_trial_status(state_payload.get("status")) == "failed"
        and str(failure_payload["failure_type"]) == "cuda_oom"
        and bool(fallback_plan["eligible"])
        and int(retry_count) < int(max_auto_retries)
    )
    remaining_auto_retries = max(0, int(max_auto_retries) - int(retry_count))
    return {
        "eligible": bool(fallback_plan["eligible"]),
        "scope": fallback_plan["scope"],
        "levels": copy.deepcopy(list(fallback_plan["levels"])),
        "original_config": copy.deepcopy(dict(fallback_plan["original_config"])),
        "max_auto_retries": int(max_auto_retries),
        "retry_count": int(retry_count),
        "remaining_auto_retries": int(remaining_auto_retries),
        "retryable_failure": bool(retryable_failure),
    }


def _phase3_trial_is_terminal(
    *,
    status: Any,
    retryable_failure: bool = False,
) -> bool:
    normalized_status = _normalize_phase3_trial_status(status)
    if normalized_status == "failed" and bool(retryable_failure):
        return False
    return normalized_status in _PHASE3_TERMINAL_TRIAL_STATUSES


def _record_phase3_trial_failure(
    *,
    call: dict[str, Any],
    exc: BaseException,
    stage_name: str,
) -> None:
    planned_item = dict(call.get("planned_item", {}))
    trial_dir_raw = planned_item.get("trial_dir", call.get("call_kwargs", {}).get("run_dir"))
    if trial_dir_raw in {None, ""}:
        return
    trial_dir = Path(str(trial_dir_raw))
    failure_payload = _classify_phase3_failure(exc=exc)
    structural_id = _to_optional_int(
        planned_item.get("structural_id", call.get("call_kwargs", {}).get("structural_id")),
    )
    progressive_stage = _phase3_progressive_stage_name_for_structural_id(structural_id) or str(stage_name)
    group_key = str(
        planned_item.get(
            "group_key",
            f"{planned_item.get('variant', '')}::{_normalize_algorithm_name(str(planned_item.get('algorithm', '')))}",
        ),
    )

    def _mutator(state: dict[str, Any]) -> dict[str, Any]:
        folds_payload = {}
        for fold_id, fold_payload in dict(state.get("folds", {})).items():
            current = dict(fold_payload)
            fold_status = _normalize_phase3_trial_status(current.get("status"))
            if fold_status == "done":
                folds_payload[fold_id] = current
                continue
            current["status"] = "failed" if fold_status == "running" else "skipped"
            folds_payload[fold_id] = current
        return {
            **state,
            "group_key": group_key,
            "status": "failed",
            "status_semantic": "failed",
            "last_error": f"{failure_payload['exception_class']}: {failure_payload['exception_message']}",
            "failure_type": str(failure_payload["failure_type"]),
            "failure_stage": str(progressive_stage),
            "failure_context": {
                "stage": str(progressive_stage),
                "group_key": str(group_key),
                "algorithm": str(planned_item.get("algorithm", state.get("algorithm"))),
                "structural_id": structural_id,
                "exception_class": str(failure_payload["exception_class"]),
                "exception_message": str(failure_payload["exception_message"]),
            },
            "folds": folds_payload or dict(state.get("folds", {})),
            "deploy": {
                **dict(state.get("deploy", {})),
                "status": "failed",
            },
        }

    _update_phase3_trial_state(trial_dir, _mutator)
    print(
        "AUTO_DIFFUSION_TRIAL_FAILURE "
        f"stage={progressive_stage} "
        f"group={group_key} "
        f"algorithm={planned_item.get('algorithm', '<unknown>')} "
        f"structural_id={structural_id} "
        f"failure_type={failure_payload['failure_type']} "
        f"exception_class={failure_payload['exception_class']} "
        f"message={str(failure_payload['exception_message']).replace(chr(10), ' ').strip()}",
        flush=True,
    )


def _load_phase3_trial_summary(
    run_dir: Path,
) -> Phase3TrialSummary | None:
    payload = _load_json_payload(_phase3_trial_summary_path(run_dir))
    if not isinstance(payload, dict):
        return None
    artifact_policy = dict(payload.get("artifact_policy", {}) or {})
    checkpoint_value = payload.get("checkpoint_path")
    checkpoint_expected = bool(
        artifact_policy.get(
            "checkpoint_expected",
            checkpoint_value not in {None, ""},
        ),
    )
    checkpoint_path = _resolve_optional_existing_path(checkpoint_value, base_dir=run_dir)
    if checkpoint_value not in {None, ""} and checkpoint_path is None and checkpoint_expected:
        return None
    if checkpoint_value in {None, ""} and checkpoint_expected:
        return None
    metrics_by_fold = list(payload.get("metrics_by_fold", []))
    metrics_agg = dict(payload.get("metrics_agg", {}))
    return (
        float(payload.get("val_sharpe", 0.0)),
        float(payload.get("total_return", 0.0)),
        checkpoint_path,
        metrics_by_fold,
        metrics_agg,
        float(payload.get("val_score", 0.0)),
    )


def _resolve_phase3_trial_scale_metadata(
    *,
    run_dir: Path,
    fallback_scale_source: str | None = None,
    fallback_logit_scale: float | None = None,
    fallback_cash_scale: float | None = None,
) -> tuple[str, float | None, float | None]:
    trial_spec_payload = _load_json_payload(_phase3_trial_spec_path(run_dir))
    trial_spec = dict(trial_spec_payload) if isinstance(trial_spec_payload, dict) else {}
    default_scale_center = dict(trial_spec.get("default_scale_center", {}))
    scale_source = _to_optional_str(trial_spec.get("scale_source"))
    return (
        str(scale_source or fallback_scale_source or "trial_mapping"),
        _resolve_first_numeric(default_scale_center.get("logit_scale"), fallback_logit_scale),
        _resolve_first_numeric(default_scale_center.get("cash_scale"), fallback_cash_scale),
    )


def _normalize_final_optuna_trial_summary_payload(
    *,
    trial_dir: Path,
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    raw_status = payload.get("status")
    if raw_status not in {None, ""}:
        normalized_status = _normalize_phase3_trial_status(raw_status)
        if normalized_status != "done":
            return None
    artifact_policy = dict(payload.get("artifact_policy", {}) or {})
    checkpoint_value = payload.get("checkpoint_path")
    checkpoint_expected = bool(
        artifact_policy.get(
            "checkpoint_expected",
            checkpoint_value not in {None, ""},
        ),
    )
    checkpoint_path = _resolve_optional_existing_path(checkpoint_value, base_dir=trial_dir)
    if checkpoint_value not in {None, ""} and checkpoint_path is None and checkpoint_expected:
        return None
    if checkpoint_value in {None, ""} and checkpoint_expected:
        return None
    objective_payload = dict(payload.get("objective", {}) or {})
    resolved_score = _to_optional_float(payload.get("val_score"))
    if resolved_score is None:
        resolved_score = _to_optional_float(objective_payload.get("score"))
    if resolved_score is None and _to_optional_float(payload.get("val_sharpe")) is None:
        return None
    normalized = dict(payload)
    normalized["checkpoint_path"] = _serialize_optional_path(checkpoint_path)
    return normalized


def _write_phase3_fold_summary(
    *,
    run_dir: Path,
    fold_payload: dict[str, Any],
) -> Path:
    fold_id = str(fold_payload["fold_id"])
    path = _phase3_fold_summary_path(run_dir, fold_id)
    _write_json_atomic(path, fold_payload)
    return path


def _load_phase3_fold_summary(
    *,
    run_dir: Path,
    fold_id: str,
) -> dict[str, Any] | None:
    payload = _load_json_payload(_phase3_fold_summary_path(run_dir, fold_id))
    return payload if isinstance(payload, dict) else None


def _write_phase3_trial_summary(
    *,
    run_dir: Path,
    payload: dict[str, Any],
) -> Path:
    path = _phase3_trial_summary_path(run_dir)
    _write_json_atomic(path, payload)
    return path


def get_runtime_registry_ids() -> dict[str, set[str]]:
    encoder_keys = set(TEMPORAL_ENCODER_REGISTRY.values())
    encoder_keys.update(MAMBA_ENCODER_IMPL_REGISTRY)
    return {
        "encoder": encoder_keys,
        "mixer": set(CROSS_ASSET_MIXER_REGISTRY.values()),
        "mapping": set(EXECUTION_MAPPING_REGISTRY.values()),
        "rl_agent": set(RL_AGENT_REGISTRY.values()),
    }


def _normalize_alignment_key(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_")


def _resolve_alignment_key(*, section: str, key: Any) -> str:
    normalized = _normalize_alignment_key(key)
    aliases = _ALIGNMENT_KEY_ALIASES.get(section, {})
    return aliases.get(normalized, normalized)


def _load_model_alignment_registry(*, force_reload: bool = False) -> dict[str, Any]:
    from src.pipeline.phase4.friction_real_helpers import (
        _load_model_alignment_registry as _load_model_alignment_registry_impl,
    )

    return _load_model_alignment_registry_impl(force_reload=force_reload)


def _get_alignment_entry(
    *,
    section: str,
    key: Any,
    alignment_registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    registry = _load_model_alignment_registry() if alignment_registry is None else alignment_registry
    canonical_key = _resolve_alignment_key(section=section, key=key)
    section_payload = registry.get(section, {})
    if not isinstance(section_payload, dict):
        section_payload = {}
    entry = section_payload.get(canonical_key)
    if not isinstance(entry, dict):
        entry = {
            "alignment_tier": "low",
            "impl_mode": "project-adapted",
            "impl_mode_version": "unknown",
        }
    payload = dict(entry)
    payload["resolved_key"] = canonical_key
    return payload


def _build_alignment_metadata(
    *,
    algorithm: str,
    temporal: str,
    mixer: str,
    alignment_registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    registry = _load_model_alignment_registry() if alignment_registry is None else alignment_registry
    algo_entry = _get_alignment_entry(
        section="rl_agents",
        key=algorithm,
        alignment_registry=registry,
    )
    encoder_entry = _get_alignment_entry(
        section="encoders",
        key=temporal,
        alignment_registry=registry,
    )
    mixer_entry = _get_alignment_entry(
        section="mixers",
        key=mixer,
        alignment_registry=registry,
    )
    return {
        "algo_key": str(algo_entry["resolved_key"]),
        "encoder_key": str(encoder_entry["resolved_key"]),
        "mixer_key": str(mixer_entry["resolved_key"]),
        "alignment_tier": str(algo_entry["alignment_tier"]),
        "impl_mode": str(algo_entry["impl_mode"]),
        "impl_mode_version": str(algo_entry["impl_mode_version"]),
        "alignment": {
            "algo": algo_entry,
            "encoder": encoder_entry,
            "mixer": mixer_entry,
        },
    }


def _build_report_runtime_metadata(
    *,
    manifest: dict[str, Any],
    data_mode: str = DEFAULT_DATA_MODE,
    eval_protocol_id: str = DEFAULT_EVAL_PROTOCOL_ID,
) -> dict[str, Any]:
    from src.pipeline.phase4.friction_real_helpers import (
        _build_report_runtime_metadata as _build_report_runtime_metadata_impl,
    )

    return _build_report_runtime_metadata_impl(
        manifest=manifest,
        data_mode=data_mode,
        eval_protocol_id=eval_protocol_id,
    )


def _resolve_temporal_mixer(
    *,
    variant: MatrixVariant | str | None = None,
    temporal: str | None = None,
    mixer: str | None = None,
) -> tuple[str, str]:
    if temporal is not None and mixer is not None:
        return str(temporal), str(mixer)
    if isinstance(variant, MatrixVariant):
        return str(variant.temporal), str(variant.mixer)
    if isinstance(variant, str) and variant:
        try:
            parsed_temporal, parsed_mixer, _ = _parse_variant_signature(variant)
            return parsed_temporal, parsed_mixer
        except Exception:
            pass
    return str(temporal or "unknown"), str(mixer or "unknown")


def _resolve_algo_semantics_id(algorithm: str) -> str:
    normalized = _normalize_algorithm_name(algorithm)
    known = {
        "sac": "sac_sb3_v1",
        "ppo": "ppo_sb3_v1",
        "diffusion_ql": "diffusion_ql_v1",
        "dtql": "dtql_v1",
        "idql": "idql_official_v1",
        "idql_mid": "idql_mid_project_v1",
        "diffusion_bc_proxy": "diffusion_bc_proxy_v1",
    }
    return known.get(normalized, f"{normalized}_v1")


def _with_report_identity(
    payload: dict[str, Any],
    *,
    manifest: dict[str, Any],
    algorithm: str,
    variant: MatrixVariant | str | None = None,
    temporal: str | None = None,
    mixer: str | None = None,
    alignment_registry: dict[str, Any] | None = None,
    data_mode: str = DEFAULT_DATA_MODE,
    eval_protocol_id: str = DEFAULT_EVAL_PROTOCOL_ID,
) -> dict[str, Any]:
    from src.pipeline.phase4.friction_real_helpers import (
        _with_report_identity as _with_report_identity_impl,
    )

    return _with_report_identity_impl(
        payload,
        manifest=manifest,
        algorithm=algorithm,
        variant=variant,
        temporal=temporal,
        mixer=mixer,
        alignment_registry=alignment_registry,
        data_mode=data_mode,
        eval_protocol_id=eval_protocol_id,
    )


def _enforce_phase3_alignment_gate(
    *,
    algorithm: str,
    stage_name: str,
    alignment_registry: dict[str, Any] | None = None,
    allow_smoke_tier: bool = False,
    allow_banned_tier: bool = False,
) -> dict[str, Any]:
    entry = _get_alignment_entry(
        section="rl_agents",
        key=algorithm,
        alignment_registry=alignment_registry,
    )
    tier = str(entry.get("alignment_tier", "low")).strip().lower()
    resolved = str(entry.get("resolved_key", _normalize_algorithm_name(algorithm)))
    if tier == "banned" and not allow_banned_tier:
        raise RuntimeError(
            f"{stage_name} forbids banned algorithm: {resolved}. "
            "Check conf/model_alignment.yaml alignment_tier.",
        )
    if tier == "smoke" and not allow_smoke_tier:
        raise RuntimeError(
            f"{stage_name} forbids smoke-tier algorithm: {resolved}. "
            "Smoke-tier algorithms are only allowed in validate/dry-run scripts.",
        )
    return entry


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


class _Phase3FoldPruned(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = str(reason)


class _Phase3FinalOptunaCudaOOM(RuntimeError):
    """Internal Optuna catch wrapper for CUDA OOM final-tuning failures."""


Phase3TrialSummary = tuple[
    float,
    float,
    Path | None,
    list[dict[str, Any]],
    dict[str, Any],
    float,
]


@dataclass(frozen=True)
class PromotionHardFilters:
    config_path: str
    min_total_return: float
    max_drawdown_limit: float
    max_turnover_limit: float
    min_trade_notional: float
    min_weight: float
    require_band_weight_or_band_notional: bool
    enabled_run_modes: tuple[str, ...]

    def applies_to(self, runtime_mode: str) -> bool:
        return str(runtime_mode).strip().upper() in self.enabled_run_modes


def _resolve_torch_device(
    *,
    runtime_mode: str,
    rl_cfg: dict[str, Any] | None = None,
    stage_name: str,
) -> str:
    import torch

    cfg = rl_cfg or {}
    raw = cfg.get("device", cfg.get("torch_device", "auto"))
    token = "auto" if raw is None else str(raw).strip().lower()
    if token == "":
        token = "auto"

    cuda_available = bool(torch.cuda.is_available())
    if token in {"auto", "default"}:
        return "cuda" if cuda_available else "cpu"
    if token in {"cpu"}:
        return "cpu"
    if token in {"cuda", "gpu"} or token.startswith("cuda:"):
        if not cuda_available:
            raise RuntimeError(
                f"{stage_name} requested device={raw!r}, but CUDA is unavailable "
                f"(run_mode={runtime_mode}).",
            )
        return "cuda" if token in {"cuda", "gpu"} else str(raw)
    return str(raw)


def _preferred_torch_device() -> str:
    import torch

    return "cuda" if bool(torch.cuda.is_available()) else "cpu"


def _resolve_sb3_n_envs(
    *,
    rl_cfg: dict[str, Any] | None = None,
    algo_cfg: dict[str, Any] | None = None,
    stage_name: str,
) -> int:
    shared_cfg = rl_cfg or {}
    local_cfg = algo_cfg or {}
    raw = local_cfg.get("n_envs", local_cfg.get("num_envs", shared_cfg.get("n_envs", shared_cfg.get("num_envs", 1))))
    try:
        n_envs = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{stage_name} requires integer n_envs, got {raw!r}") from exc
    if n_envs < 1:
        raise ValueError(f"{stage_name} requires n_envs >= 1, got {n_envs}")
    return n_envs


def _resolve_sb3_vec_env_backend(
    *,
    rl_cfg: dict[str, Any] | None = None,
    algo_cfg: dict[str, Any] | None = None,
    stage_name: str,
) -> str:
    shared_cfg = rl_cfg or {}
    local_cfg = algo_cfg or {}
    raw = local_cfg.get("vec_env", shared_cfg.get("vec_env", "auto"))
    token = "auto" if raw is None else str(raw).strip().lower()
    if token == "":
        token = "auto"
    if token not in {"auto", "dummy", "subproc"}:
        raise ValueError(
            f"{stage_name} vec_env must be one of auto/dummy/subproc, got {raw!r}",
        )
    return token


def _resolve_sb3_vec_env_start_method(
    *,
    rl_cfg: dict[str, Any] | None = None,
    algo_cfg: dict[str, Any] | None = None,
    stage_name: str,
) -> str | None:
    shared_cfg = rl_cfg or {}
    local_cfg = algo_cfg or {}
    raw = local_cfg.get("vec_env_start_method", shared_cfg.get("vec_env_start_method"))
    if raw is None:
        return None
    token = str(raw).strip().lower()
    if token in {"", "none"}:
        return None
    if token not in {"fork", "forkserver", "spawn"}:
        raise ValueError(
            f"{stage_name} vec_env_start_method must be one of fork/forkserver/spawn, got {raw!r}",
        )
    return token


def _build_sb3_vec_env(
    *,
    make_env: Callable[[], Any],
    n_envs: int,
    backend: str,
    start_method: str | None = None,
) -> Any:
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    if n_envs <= 1:
        return DummyVecEnv([make_env])

    resolved_backend = "subproc" if backend == "auto" else backend
    if resolved_backend == "dummy":
        return DummyVecEnv([make_env for _ in range(n_envs)])
    if resolved_backend != "subproc":
        raise ValueError(f"Unsupported vec env backend: {resolved_backend!r}")

    _configure_subproc_thread_cap(
        context="parent",
        emit_log=True,
        cap_torch_threads=False,
    )

    def _env_fn_factory() -> Callable[[], Any]:
        def _thunk() -> Any:
            _configure_subproc_thread_cap(
                context="worker",
                emit_log=False,
                cap_torch_threads=True,
            )
            return make_env()

        return _thunk

    env_fns = [_env_fn_factory() for _ in range(n_envs)]
    if start_method is None:
        return SubprocVecEnv(env_fns)
    return SubprocVecEnv(env_fns, start_method=start_method)


def _env_flag(name: str, *, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    token = str(raw).strip().lower()
    if token in {"1", "true", "yes", "y", "on"}:
        return True
    if token in {"0", "false", "no", "n", "off", ""}:
        return False
    return default


def _configure_subproc_thread_cap(
    *,
    context: str,
    emit_log: bool,
    cap_torch_threads: bool,
) -> None:
    global _SUBPROC_THREAD_CAP_LOGGED

    if not _env_flag(_SUBPROC_THREAD_CAP_ENABLE_ENV, default=True):
        return

    for key in _SUBPROC_THREAD_ENV_KEYS:
        os.environ[key] = "1"

    torch_num_threads = "na"
    torch_num_interop_threads = "na"
    try:
        import torch

        if cap_torch_threads:
            try:
                torch.set_num_threads(1)
            except Exception:
                pass
            try:
                if hasattr(torch, "set_num_interop_threads"):
                    torch.set_num_interop_threads(1)
            except Exception:
                pass
        try:
            torch_num_threads = str(int(torch.get_num_threads()))
        except Exception:
            pass
        try:
            torch_num_interop_threads = str(int(torch.get_num_interop_threads()))
        except Exception:
            pass
    except Exception:
        pass

    if (
        emit_log
        and not _SUBPROC_THREAD_CAP_LOGGED
        and _env_flag(_SUBPROC_THREAD_CAP_LOG_ENV, default=False)
    ):
        _SUBPROC_THREAD_CAP_LOGGED = True
        print(
            "SUBPROC_THREAD_CAP "
            f"context={context} "
            "OMP_NUM_THREADS=1 "
            "MKL_NUM_THREADS=1 "
            "OPENBLAS_NUM_THREADS=1 "
            "NUMEXPR_NUM_THREADS=1 "
            f"cap_torch_threads={int(cap_torch_threads)} "
            f"torch_num_threads={torch_num_threads} "
            f"torch_num_interop_threads={torch_num_interop_threads}",
            flush=True,
        )


def _configure_torch_runtime_acceleration(
    *,
    context: str,
    resolved_device: str,
) -> None:
    global _TORCH_ACCEL_LOGGED

    if not _env_flag(_TORCH_ACCEL_ENABLE_ENV, default=True):
        return

    token = str(resolved_device).strip().lower()
    if token in {"gpu"}:
        token = "cuda"
    if token in {"auto", "default"}:
        token = _preferred_torch_device()
    if not (token == "cuda" or token.startswith("cuda:")):
        return

    try:
        import torch
    except Exception:
        return
    if not bool(torch.cuda.is_available()):
        return

    allow_tf32_matmul = "na"
    allow_tf32_cudnn = "na"
    cudnn_benchmark = "na"
    matmul_precision = "na"
    try:
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
            allow_tf32_matmul = str(int(bool(torch.backends.cuda.matmul.allow_tf32)))
    except Exception:
        pass
    try:
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            allow_tf32_cudnn = str(int(bool(torch.backends.cudnn.allow_tf32)))
            cudnn_benchmark = str(int(bool(torch.backends.cudnn.benchmark)))
    except Exception:
        pass
    try:
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
            if hasattr(torch, "get_float32_matmul_precision"):
                matmul_precision = str(torch.get_float32_matmul_precision())
            else:
                matmul_precision = "high"
    except Exception:
        pass

    if not _TORCH_ACCEL_LOGGED and _env_flag(_TORCH_ACCEL_LOG_ENV, default=False):
        _TORCH_ACCEL_LOGGED = True
        print(
            "TORCH_ACCEL_CONFIG "
            f"context={context} "
            f"device={resolved_device} "
            f"allow_tf32_matmul={allow_tf32_matmul} "
            f"allow_tf32_cudnn={allow_tf32_cudnn} "
            f"cudnn_benchmark={cudnn_benchmark} "
            f"float32_matmul_precision={matmul_precision}",
            flush=True,
        )
def _resolve_optional_positive_int(
    raw: Any,
    *,
    stage_name: str,
    field_name: str,
) -> int | None:
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{stage_name} field '{field_name}' expects integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{stage_name} field '{field_name}' expects >= 1, got {value}")
    return value


def _build_training_env_kwargs(
    *,
    env_kwargs: dict[str, Any],
    rl_cfg: dict[str, Any],
    stage_name: str,
) -> tuple[dict[str, Any], bool, int | None]:
    training_kwargs = dict(env_kwargs)
    training_kwargs["rich_info"] = _resolve_bool_flag(
        rl_cfg.get("rich_info", False),
        stage_name=stage_name,
        field_name="rich_info",
        default=False,
    )
    training_kwargs["emit_step_info"] = _resolve_bool_flag(
        rl_cfg.get("train_emit_step_info", True),
        stage_name=stage_name,
        field_name="train_emit_step_info",
        default=True,
    )
    random_reset_start = _resolve_bool_flag(
        rl_cfg.get("random_reset_start", False),
        stage_name=stage_name,
        field_name="random_reset_start",
        default=False,
    )
    min_episode_steps = _resolve_optional_positive_int(
        rl_cfg.get("min_episode_steps"),
        stage_name=stage_name,
        field_name="min_episode_steps",
    )
    if random_reset_start:
        training_kwargs["random_reset_start"] = True
        if min_episode_steps is not None:
            training_kwargs["min_episode_steps"] = int(min_episode_steps)
    return training_kwargs, random_reset_start, min_episode_steps


def _deep_merge_mappings(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = copy.deepcopy(base)
    for key, value in override.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(value, dict):
            merged[key] = _deep_merge_mappings(base_value, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _resolve_config_include_path(include_path: str, *, parent_path: Path) -> Path:
    include = Path(include_path)
    if include.is_absolute():
        return include

    relative_to_parent = (parent_path / include).resolve()
    if relative_to_parent.exists():
        return relative_to_parent

    return _resolve_project_path(include).resolve()


def _load_config(
    path: str | Path,
    *,
    _loading_stack: tuple[Path, ...] = (),
) -> dict[str, Any]:
    config_path = _resolve_project_path(path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")
    if config_path in _loading_stack:
        chain = " -> ".join([*(str(item) for item in _loading_stack), str(config_path)])
        raise ValueError(f"Config include cycle detected: {chain}")

    with config_path.open("r", encoding="utf-8") as fp:
        raw_config = yaml.safe_load(fp) or {}
    if not isinstance(raw_config, dict):
        raise ValueError("Config root must be a mapping/dict.")

    include_items_raw: list[Any] = []
    for include_key in ("includes", "defaults"):
        if include_key in raw_config:
            include_payload = raw_config.pop(include_key)
            if include_payload is None:
                continue
            if not isinstance(include_payload, list):
                raise ValueError(f"Config key `{include_key}` must be a list of include paths.")
            include_items_raw.extend(include_payload)

    merged_config: dict[str, Any] = {}
    next_stack = (*_loading_stack, config_path)
    for include_item in include_items_raw:
        if isinstance(include_item, dict):
            include_path_raw = include_item.get("path")
        else:
            include_path_raw = include_item
        if include_path_raw is None:
            raise ValueError(f"Config include in {config_path} is missing path.")
        include_path = _resolve_config_include_path(str(include_path_raw), parent_path=config_path.parent)
        included_config = _load_config(include_path, _loading_stack=next_stack)
        merged_config = _deep_merge_mappings(merged_config, included_config)

    return _deep_merge_mappings(merged_config, raw_config)


def _to_optional_float(value: Any) -> float | None:
    try:
        resolved = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(resolved):
        return None
    return resolved


def _resolve_first_numeric(*values: Any) -> float | None:
    for value in values:
        resolved = _to_optional_float(value)
        if resolved is not None:
            return resolved
    return None


def _load_promotion_hard_filters(stage_cfg: dict[str, Any]) -> PromotionHardFilters:
    rules_path = _resolve_project_path(
        str(stage_cfg.get("promotion_rules_path", "conf/exec/promotion_rules.yaml")),
    )
    payload = _load_config(rules_path)
    execution_cfg = dict(payload.get("execution_constraints", {}))

    enabled_modes_raw = payload.get("enabled_run_modes", ["REAL"])
    enabled_modes = tuple(
        sorted(
            {
                str(mode).strip().upper()
                for mode in _as_list(enabled_modes_raw)
                if str(mode).strip()
            },
        ),
    )
    if not enabled_modes:
        enabled_modes = ("REAL",)

    return PromotionHardFilters(
        config_path=str(rules_path),
        min_total_return=float(payload.get("min_total_return", -np.inf)),
        max_drawdown_limit=float(payload.get("max_drawdown_limit", np.inf)),
        max_turnover_limit=float(payload.get("max_turnover_limit", np.inf)),
        min_trade_notional=float(execution_cfg.get("min_trade_notional", 0.0)),
        min_weight=float(execution_cfg.get("min_weight", 0.0)),
        require_band_weight_or_band_notional=bool(
            execution_cfg.get("require_band_weight_or_band_notional", True),
        ),
        enabled_run_modes=enabled_modes,
    )


def _resolve_phase3_stage1_hard_filters(
    *,
    auto_cfg: dict[str, Any],
    base_hard_filters: PromotionHardFilters,
) -> PromotionHardFilters:
    raw_cfg = auto_cfg.get("phase3_stage1_filters", {})
    cfg = dict(raw_cfg) if isinstance(raw_cfg, dict) else {}
    min_total_return = _resolve_first_numeric(
        cfg.get("min_total_return"),
        base_hard_filters.min_total_return,
    )
    max_drawdown = _resolve_first_numeric(
        cfg.get("max_drawdown"),
        cfg.get("max_drawdown_limit"),
        base_hard_filters.max_drawdown_limit,
    )
    max_turnover = _resolve_first_numeric(
        cfg.get("max_turnover"),
        cfg.get("max_turnover_limit"),
        base_hard_filters.max_turnover_limit,
    )
    return replace(
        base_hard_filters,
        min_total_return=float(min_total_return if min_total_return is not None else base_hard_filters.min_total_return),
        max_drawdown_limit=float(max_drawdown if max_drawdown is not None else base_hard_filters.max_drawdown_limit),
        max_turnover_limit=float(max_turnover if max_turnover is not None else base_hard_filters.max_turnover_limit),
    )


def _resolve_phase3_stage1_diffusion_guard(
    *,
    auto_cfg: dict[str, Any],
) -> dict[str, Any]:
    raw_cfg = auto_cfg.get(
        "phase3_stage1_diffusion_guard",
        auto_cfg.get("phase3_stage1_diffusion_oom_guard", {}),
    )
    cfg = dict(raw_cfg) if isinstance(raw_cfg, dict) else {}
    enabled = _resolve_bool_flag(
        cfg.get("enabled", True),
        stage_name="structural_auto_iteration",
        field_name="auto_iteration.phase3_stage1_diffusion_guard.enabled",
        default=True,
    )
    return {
        "enabled": bool(enabled),
        "max_batch_size": int(cfg.get("max_batch_size", 4)),
        "max_hidden_dim": int(cfg.get("max_hidden_dim", 64)),
        "max_diffusion_steps": int(cfg.get("max_diffusion_steps", 4)),
        "max_epochs": int(cfg.get("max_epochs", 32)),
        "max_dry_run_epochs": int(cfg.get("max_dry_run_epochs", 4)),
        "max_utd_ratio": int(cfg.get("max_utd_ratio", 1)),
    }


def _apply_phase3_stage1_diffusion_guard(
    *,
    rl_cfg: dict[str, Any],
    guard_cfg: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    guarded_rl_cfg = copy.deepcopy(rl_cfg)
    if not bool(guard_cfg.get("enabled", True)):
        return guarded_rl_cfg, []

    algo_keys = (
        "diffusion_ql",
        "dtql",
        "idql",
        "idql_mid",
        "diffusion_bc_proxy",
        "diffusion_ql_proxy",
    )
    caps = {
        "batch_size": max(1, int(guard_cfg.get("max_batch_size", 4))),
        "hidden_dim": max(1, int(guard_cfg.get("max_hidden_dim", 64))),
        "diffusion_steps": max(1, int(guard_cfg.get("max_diffusion_steps", 4))),
        "epochs": max(1, int(guard_cfg.get("max_epochs", 32))),
        "dry_run_epochs": max(1, int(guard_cfg.get("max_dry_run_epochs", 4))),
        "utd_ratio": max(1, int(guard_cfg.get("max_utd_ratio", 1))),
    }

    change_log: list[str] = []
    for algo in algo_keys:
        algo_cfg_raw = guarded_rl_cfg.get(algo)
        if not isinstance(algo_cfg_raw, dict):
            continue
        algo_cfg = dict(algo_cfg_raw)
        for key in ("batch_size", "hidden_dim", "diffusion_steps", "epochs", "dry_run_epochs", "utd_ratio"):
            if key not in algo_cfg:
                continue
            old_value = int(algo_cfg[key])
            new_value = min(old_value, int(caps[key]))
            if new_value != old_value:
                algo_cfg[key] = int(new_value)
                change_log.append(f"{algo}.{key}:{old_value}->{new_value}")
        guarded_rl_cfg[algo] = algo_cfg

    return guarded_rl_cfg, change_log


def _collect_execution_constraint_violations(
    *,
    min_trade_notional: Any,
    min_weight: Any,
    band_weight: Any,
    band_notional: Any,
    hard_filters: PromotionHardFilters,
) -> list[str]:
    trade_notional = float(min_trade_notional)
    weight_floor = float(min_weight)
    weight_band = float(band_weight)
    notional_band = float(band_notional)

    violations: list[str] = []
    if trade_notional <= hard_filters.min_trade_notional:
        violations.append(
            f"min_trade_notional={trade_notional:.6f} "
            f"must be > {hard_filters.min_trade_notional:.6f}",
        )
    if weight_floor <= hard_filters.min_weight:
        violations.append(
            f"min_weight={weight_floor:.6f} "
            f"must be > {hard_filters.min_weight:.6f}",
        )
    if hard_filters.require_band_weight_or_band_notional and weight_band <= 0.0 and notional_band <= 0.0:
        violations.append("need band_weight>0 or band_notional>0")
    return violations


def _assert_execution_constraints_for_real_promotion(
    *,
    stage_name: str,
    runtime_mode: str,
    min_trade_notional: Any,
    min_weight: Any,
    band_weight: Any,
    band_notional: Any,
    hard_filters: PromotionHardFilters,
) -> None:
    if not hard_filters.applies_to(runtime_mode):
        return
    violations = _collect_execution_constraint_violations(
        min_trade_notional=min_trade_notional,
        min_weight=min_weight,
        band_weight=band_weight,
        band_notional=band_notional,
        hard_filters=hard_filters,
    )
    if violations:
        joined = "; ".join(violations)
        raise ValueError(
            f"{stage_name} REAL promotion execution constraints violated: {joined}",
        )


def _passes_promotion_hard_filters(
    *,
    identifier: str,
    runtime_mode: str,
    hard_filters: PromotionHardFilters,
    total_return: Any,
    metrics_agg: dict[str, Any] | None,
    payload: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    from src.pipeline.phase3.promotion_helpers import (
        _passes_promotion_hard_filters as _passes_promotion_hard_filters_impl,
    )

    return _passes_promotion_hard_filters_impl(
        identifier=identifier,
        runtime_mode=runtime_mode,
        hard_filters=hard_filters,
        total_return=total_return,
        metrics_agg=metrics_agg,
        payload=payload,
    )


def _hard_filter_rule_payload(hard_filters: PromotionHardFilters) -> dict[str, Any]:
    return {
        "promotion_rules_path": hard_filters.config_path,
        "enabled_run_modes": list(hard_filters.enabled_run_modes),
        "min_total_return": hard_filters.min_total_return,
        "max_drawdown_limit": hard_filters.max_drawdown_limit,
        "max_turnover_limit": hard_filters.max_turnover_limit,
        "execution_constraints": {
            "min_trade_notional": hard_filters.min_trade_notional,
            "min_weight": hard_filters.min_weight,
            "require_band_weight_or_band_notional": (
                hard_filters.require_band_weight_or_band_notional
            ),
        },
    }


def _resolve_soft_score_weights(stage_cfg: dict[str, Any]) -> tuple[str, dict[str, float]]:
    rules_path = _resolve_project_path(
        str(stage_cfg.get("promotion_rules_path", "conf/exec/promotion_rules.yaml")),
    )
    payload = _load_config(rules_path)
    soft_score_cfg = payload.get("soft_score")
    weights_cfg: dict[str, Any] = {}
    if isinstance(soft_score_cfg, dict):
        raw_weights = soft_score_cfg.get("weights")
        if isinstance(raw_weights, dict):
            weights_cfg = dict(raw_weights)

    resolved = dict(DEFAULT_SCORE_WEIGHTS)
    for key in DEFAULT_SCORE_WEIGHTS:
        if key not in weights_cfg:
            continue
        value = _to_optional_float(weights_cfg.get(key))
        if value is None:
            continue
        resolved[key] = float(value)
    return str(rules_path), resolved


def _phase3_soft_score_payload(
    *,
    weights: dict[str, float],
    promotion_rules_path: str,
) -> dict[str, Any]:
    return {
        "formula": SCORING_FORMULA,
        "ranking_direction": RANKING_DIRECTION,
        "weights": dict(weights),
        "promotion_rules_path": promotion_rules_path,
    }
def _to_float(value: Any) -> float:
    if value is None:
        return float("nan")
    return float(value)


def build_equal_weight_target(tradeable_mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(tradeable_mask, dtype=np.float32).reshape(-1) > 0.5
    target = np.zeros(mask.shape[0] + 1, dtype=np.float32)
    active_count = int(mask.sum())
    if active_count <= 0:
        target[-1] = 1.0
        return target

    target[:-1][mask] = 1.0 / float(active_count)
    return target


def build_matrix_variants() -> list[MatrixVariant]:
    temporal_backbones = tuple(TEMPORAL_ENCODER_REGISTRY.keys())
    cross_asset_mixers = tuple(CROSS_ASSET_MIXER_REGISTRY.keys())
    execution_mappings = tuple(EXECUTION_MAPPING_REGISTRY.keys())
    return [
        MatrixVariant(temporal=temporal, mixer=mixer, execution_mapping=execution_mapping)
        for temporal in temporal_backbones
        for mixer in cross_asset_mixers
        for execution_mapping in execution_mappings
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


def _detect_effective_cpu_cores() -> float | None:
    cpu_max_path = Path("/sys/fs/cgroup/cpu.max")
    if cpu_max_path.exists():
        try:
            raw = cpu_max_path.read_text(encoding="utf-8").strip()
            quota_str, period_str = raw.split(maxsplit=1)
            if quota_str != "max":
                quota = int(quota_str)
                period = int(period_str)
                if quota > 0 and period > 0:
                    return float(quota) / float(period)
        except Exception:
            pass

    quota_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    period_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if quota_path.exists() and period_path.exists():
        try:
            quota = int(quota_path.read_text(encoding="utf-8").strip())
            period = int(period_path.read_text(encoding="utf-8").strip())
            if quota > 0 and period > 0:
                return float(quota) / float(period)
        except Exception:
            pass
    return None


def _detect_gpu_memory_snapshot_mb() -> tuple[int, int] | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except Exception:
        return None

    for line in proc.stdout.splitlines():
        text = line.strip()
        if not text:
            continue
        parts = [item.strip() for item in text.split(",")]
        if len(parts) < 2:
            continue
        try:
            total_mb = int(float(parts[0]))
            used_mb = int(float(parts[1]))
        except (TypeError, ValueError):
            continue
        if total_mb > 0 and used_mb >= 0:
            return total_mb, used_mb
    return None


def _resolve_parallel_trial_workers(
    *,
    matrix_cfg: dict[str, Any],
    runtime_mode: str,
    rl_cfg: dict[str, Any] | None = None,
) -> int:
    raw = matrix_cfg.get("parallel_trials", 1)
    if raw is None:
        return 1

    effective_cores = _detect_effective_cpu_cores()
    if effective_cores is None:
        effective_cores = float(os.cpu_count() or 1)
    max_workers_by_cpu = max(1, int(math.floor(effective_cores)))

    max_workers_cap_raw = matrix_cfg.get("parallel_trials_max")
    if max_workers_cap_raw is not None:
        try:
            max_workers_cap = int(max_workers_cap_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"matrix.parallel_trials_max expects integer or null, got {max_workers_cap_raw!r}",
            ) from exc
        if max_workers_cap < 1:
            raise ValueError(f"matrix.parallel_trials_max must be >= 1, got {max_workers_cap}")
        max_workers_by_cpu = min(max_workers_by_cpu, max_workers_cap)

    use_cuda = False
    if runtime_mode == "REAL":
        try:
            resolved_device = _resolve_torch_device(
                runtime_mode=runtime_mode,
                rl_cfg=rl_cfg or {},
                stage_name="matrix_18_sac.parallel_trials",
            )
            normalized_device = str(resolved_device).strip().lower()
            use_cuda = normalized_device == "cuda" or normalized_device.startswith("cuda:")
        except Exception:
            use_cuda = False

    token = str(raw).strip().lower()
    if token in {"auto", "max", "autotune"}:
        candidate_values = [int(value) for value in _as_list(matrix_cfg.get("parallel_trials_candidates", [3, 6, 9]))]
        normalized_candidates = sorted({value for value in candidate_values if value >= 1})
        if not normalized_candidates:
            normalized_candidates = [max_workers_by_cpu]
        feasible = [value for value in normalized_candidates if value <= max_workers_by_cpu]
        if not feasible:
            feasible = [max_workers_by_cpu]

        default_target = 0.75 if use_cuda else 0.90
        target_util = float(matrix_cfg.get("parallel_trials_target_utilization", default_target))
        target_util = min(max(target_util, 0.10), 1.00)
        target_workers = max(1, int(round(effective_cores * target_util)))
        workers = min(feasible, key=lambda value: (abs(value - target_workers), -value))
        print(
            "MATRIX_PARALLEL_AUTOTUNE "
            f"effective_cores={effective_cores:.2f} "
            f"use_cuda={int(use_cuda)} "
            f"target_util={target_util:.2f} "
            f"target_workers={target_workers} "
            f"candidates={feasible} "
            f"selected={workers}",
            flush=True,
        )
    else:
        try:
            workers = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"matrix.parallel_trials expects integer/auto, got {raw!r}") from exc
        if workers < 1:
            raise ValueError(f"matrix.parallel_trials must be >= 1, got {workers}")
        workers = min(workers, max_workers_by_cpu)

    if runtime_mode == "REAL" and use_cuda:
        gpu_cap_raw = matrix_cfg.get("parallel_trials_gpu_cap")
        if gpu_cap_raw is not None:
            try:
                gpu_cap = int(gpu_cap_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"matrix.parallel_trials_gpu_cap expects integer or null, got {gpu_cap_raw!r}",
                ) from exc
            if gpu_cap < 1:
                raise ValueError(f"matrix.parallel_trials_gpu_cap must be >= 1, got {gpu_cap}")
            previous = workers
            workers = min(workers, gpu_cap)
            print(
                "MATRIX_PARALLEL_GPU_CAP "
                f"mode=explicit "
                f"requested={gpu_cap} "
                f"previous={previous} "
                f"selected={workers}",
                flush=True,
            )
        else:
            snapshot = _detect_gpu_memory_snapshot_mb()
            if snapshot is not None:
                total_mb, used_mb = snapshot
                reserve_mb_raw = matrix_cfg.get("parallel_trials_gpu_reserve_mb", 4096)
                mem_per_worker_raw = matrix_cfg.get("parallel_trials_gpu_mem_per_worker_mb", 4500)
                try:
                    reserve_mb = max(0, int(reserve_mb_raw))
                    mem_per_worker_mb = max(1, int(mem_per_worker_raw))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "matrix.parallel_trials_gpu_reserve_mb and "
                        f"matrix.parallel_trials_gpu_mem_per_worker_mb must be integers, got "
                        f"{reserve_mb_raw!r} / {mem_per_worker_raw!r}",
                    ) from exc
                available_mb = max(0, total_mb - used_mb - reserve_mb)
                gpu_budget_cap = max(1, available_mb // mem_per_worker_mb)
                previous = workers
                workers = min(workers, gpu_budget_cap)
                print(
                    "MATRIX_PARALLEL_GPU_CAP "
                    "mode=budget "
                    f"total_mb={total_mb} "
                    f"used_mb={used_mb} "
                    f"reserve_mb={reserve_mb} "
                    f"mem_per_worker_mb={mem_per_worker_mb} "
                    f"budget_cap={gpu_budget_cap} "
                    f"previous={previous} "
                    f"selected={workers}",
                    flush=True,
                )

    if runtime_mode != "REAL":
        workers = min(workers, 2)

    return max(1, workers)


def _resolve_stage_parallel_trial_workers(
    *,
    matrix_cfg: dict[str, Any],
    runtime_mode: str,
    rl_cfg: dict[str, Any] | None,
    stage_name: str,
    default_workers: int,
) -> int:
    stage = str(stage_name).strip().lower()
    if stage in {"", "none"}:
        return max(1, int(default_workers))

    override_key = f"parallel_trials_{stage}"
    override_value = matrix_cfg.get(override_key)
    if override_value is None:
        return max(1, int(default_workers))

    stage_cfg = dict(matrix_cfg)
    stage_cfg["parallel_trials"] = override_value
    stage_key_map = {
        "candidates": "parallel_trials_candidates",
        "max": "parallel_trials_max",
        "gpu_cap": "parallel_trials_gpu_cap",
        "target_utilization": "parallel_trials_target_utilization",
        "gpu_reserve_mb": "parallel_trials_gpu_reserve_mb",
        "gpu_mem_per_worker_mb": "parallel_trials_gpu_mem_per_worker_mb",
    }
    for suffix, base_key in stage_key_map.items():
        stage_specific_key = f"parallel_trials_{stage}_{suffix}"
        stage_specific_value = matrix_cfg.get(stage_specific_key)
        if stage_specific_value is not None:
            stage_cfg[base_key] = stage_specific_value

    selected = _resolve_parallel_trial_workers(
        matrix_cfg=stage_cfg,
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
    )
    print(
        "MATRIX_PARALLEL_STAGE_OVERRIDE "
        f"stage={stage} "
        f"default={int(default_workers)} "
        f"override_key={override_key} "
        f"override_value={override_value} "
        f"selected={int(selected)}",
        flush=True,
    )
    return max(1, int(selected))


def _log_matrix_trial_done(
    *,
    task: MatrixTrialTask,
    result: MatrixTrialResult,
    elapsed_sec: float,
) -> None:
    line = (
        "MATRIX_TRIAL "
        f"idx={task.trial_index}/{task.trial_total} "
        f"variant={result.variant.signature} "
        f"seed={result.seed} "
        f"logit_scale={result.logit_scale:.2f} "
        f"cash_scale={result.cash_scale:.2f} "
        f"val_sharpe={result.val_sharpe:.6f} "
        f"total_return={result.total_return:.6f} "
        f"elapsed_sec={elapsed_sec:.2f} "
        f"deploy_trained={int(bool(result.deploy_trained))}"
    )
    if task.stage:
        line += f" stage={task.stage}"
    print(line, flush=True)


def _run_matrix_trial_tasks(
    *,
    tasks: list[MatrixTrialTask],
    parallel_workers: int,
    validation_folds: list[dict[str, str]],
    env_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    rl_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    run_dir: Path,
    dry_run: bool,
) -> list[MatrixTrialResult]:
    if not tasks:
        return []

    ordered_tasks = sorted(tasks, key=lambda item: int(item.trial_index))
    results_by_index: dict[int, MatrixTrialResult] = {}

    if parallel_workers <= 1 or len(ordered_tasks) <= 1:
        for task in ordered_tasks:
            trial_started_at = time.perf_counter()
            result = _run_single_matrix_trial(
                variant=task.variant,
                seed=task.seed,
                logit_scale=task.logit_scale,
                cash_scale=task.cash_scale,
                validation_folds=validation_folds,
                env_cfg=env_cfg,
                model_cfg=model_cfg,
                rl_cfg=rl_cfg,
                tiny_paths=tiny_paths,
                run_dir=run_dir,
                dry_run=dry_run,
                trial_index=task.trial_index,
                trial_total=task.trial_total,
                stage=task.stage,
            )
            elapsed_sec = time.perf_counter() - trial_started_at
            results_by_index[int(task.trial_index)] = result
            _log_matrix_trial_done(
                task=task,
                result=result,
                elapsed_sec=elapsed_sec,
            )
        return [results_by_index[item.trial_index] for item in ordered_tasks]

    max_workers = max(1, min(int(parallel_workers), len(ordered_tasks)))

    def _is_cuda_oom_error(exc: BaseException) -> bool:
        seen: set[int] = set()
        cursor: BaseException | None = exc
        while cursor is not None and id(cursor) not in seen:
            seen.add(id(cursor))
            message = str(cursor).lower()
            if "cuda out of memory" in message or "cuda error: out of memory" in message:
                return True
            cursor = cursor.__cause__ if cursor.__cause__ is not None else cursor.__context__
        return False
    ctx = mp.get_context("spawn")
    print(
        "MATRIX_PARALLEL_STAGE "
        f"workers={max_workers} "
        f"tasks={len(ordered_tasks)} "
        "start_method=spawn",
        flush=True,
    )

    future_meta: dict[concurrent.futures.Future[MatrixTrialResult], tuple[MatrixTrialTask, float]] = {}
    retry_unresolved_tasks: list[MatrixTrialTask] | None = None
    retry_workers: int | None = None
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=ctx,
    ) as executor:
        for task in ordered_tasks:
            started_at = time.perf_counter()
            future = executor.submit(
                _run_single_matrix_trial,
                variant=task.variant,
                seed=task.seed,
                logit_scale=task.logit_scale,
                cash_scale=task.cash_scale,
                validation_folds=validation_folds,
                env_cfg=env_cfg,
                model_cfg=model_cfg,
                rl_cfg=rl_cfg,
                tiny_paths=tiny_paths,
                run_dir=run_dir,
                dry_run=dry_run,
                trial_index=task.trial_index,
                trial_total=task.trial_total,
                stage=task.stage,
            )
            future_meta[future] = (task, started_at)

        for future in concurrent.futures.as_completed(future_meta):
            task, started_at = future_meta[future]
            try:
                result = future.result()
            except Exception as exc:
                for pending in future_meta:
                    pending.cancel()
                unresolved_tasks = [item for item in ordered_tasks if int(item.trial_index) not in results_by_index]
                if max_workers > 1 and _is_cuda_oom_error(exc):
                    next_workers = max(1, max_workers // 2)
                    print(
                        "MATRIX_PARALLEL_OOM_BACKOFF "
                        f"failed_idx={task.trial_index}/{task.trial_total} "
                        f"failed_variant={task.variant.signature} "
                        f"failed_seed={task.seed} "
                        f"workers={max_workers} "
                        f"next_workers={next_workers} "
                        f"remaining_tasks={len(unresolved_tasks)}",
                        flush=True,
                    )
                    retry_unresolved_tasks = unresolved_tasks
                    retry_workers = next_workers
                    break

                raise RuntimeError(
                    "Matrix trial failed "
                    f"idx={task.trial_index}/{task.trial_total} "
                    f"variant={task.variant.signature} "
                    f"seed={task.seed} "
                    f"logit_scale={task.logit_scale:.2f} "
                    f"cash_scale={task.cash_scale:.2f}",
                ) from exc
            elapsed_sec = time.perf_counter() - started_at
            results_by_index[int(task.trial_index)] = result
            _log_matrix_trial_done(
                task=task,
                result=result,
                elapsed_sec=elapsed_sec,
            )

    if retry_unresolved_tasks is not None:
        assert retry_workers is not None
        retry_results = _run_matrix_trial_tasks(
            tasks=retry_unresolved_tasks,
            parallel_workers=retry_workers,
            validation_folds=validation_folds,
            env_cfg=env_cfg,
            model_cfg=model_cfg,
            rl_cfg=rl_cfg,
            tiny_paths=tiny_paths,
            run_dir=run_dir,
            dry_run=dry_run,
        )
        retry_by_key: dict[tuple[str, int, float, float], MatrixTrialResult] = {
            (
                item.variant.signature,
                int(item.seed),
                float(item.logit_scale),
                float(item.cash_scale),
            ): item
            for item in retry_results
        }
        for unresolved_task in retry_unresolved_tasks:
            key = (
                unresolved_task.variant.signature,
                int(unresolved_task.seed),
                float(unresolved_task.logit_scale),
                float(unresolved_task.cash_scale),
            )
            retry_item = retry_by_key.get(key)
            if retry_item is None:
                raise RuntimeError(
                    "Matrix trial retry missing result "
                    f"idx={unresolved_task.trial_index}/{unresolved_task.trial_total} "
                    f"variant={unresolved_task.variant.signature} "
                    f"seed={unresolved_task.seed} "
                    f"logit_scale={unresolved_task.logit_scale:.2f} "
                    f"cash_scale={unresolved_task.cash_scale:.2f}",
                )
            results_by_index[int(unresolved_task.trial_index)] = retry_item

    return [results_by_index[item.trial_index] for item in ordered_tasks]


def _run_phase3_trial_call(
    *,
    algorithm: str,
    call_kwargs: dict[str, Any],
) -> Phase3TrialSummary:
    normalized_algorithm = _normalize_algorithm_name(algorithm)
    if _is_diffusion_algorithm(normalized_algorithm):
        return _run_single_diffusion_trial(**call_kwargs)
    return _run_single_structural_sb3_trial(**call_kwargs)


def _with_phase3_call_device_override(
    call: dict[str, Any],
    *,
    resolved_device: str,
) -> dict[str, Any]:
    patched_call = dict(call)
    patched_call_kwargs = dict(call["call_kwargs"])
    rl_cfg = copy.deepcopy(dict(patched_call_kwargs.get("rl_cfg", {})))
    rl_cfg["device"] = str(resolved_device)
    rl_cfg["torch_device"] = str(resolved_device)
    patched_call_kwargs["rl_cfg"] = rl_cfg
    patched_call["call_kwargs"] = patched_call_kwargs
    patched_call["assigned_device"] = str(resolved_device)
    return patched_call


def _assign_phase3_diffusion_calls_to_gpu_queues(
    *,
    calls: list[dict[str, Any]],
    gpu_ids: list[int],
) -> dict[int, list[dict[str, Any]]]:
    if not gpu_ids:
        return {}
    gpu_queue_map: dict[int, list[dict[str, Any]]] = {int(gpu_id): [] for gpu_id in gpu_ids}
    for index, call in enumerate(list(calls)):
        gpu_id = int(gpu_ids[index % len(gpu_ids)])
        gpu_queue_map[gpu_id].append(
            _with_phase3_call_device_override(
                call,
                resolved_device=f"cuda:{gpu_id}",
            ),
        )
    return gpu_queue_map


def _execute_phase3_trial_calls_process_pool(
    *,
    calls: list[dict[str, Any]],
    max_workers: int,
    stage_name: str,
    max_tasks_per_child: int | None = None,
    continue_on_failure: bool = False,
) -> list[tuple[dict[str, Any], Phase3TrialSummary]]:
    ordered_calls = list(calls)
    if not ordered_calls:
        return []

    ctx = mp.get_context("spawn")
    log_suffix = ""
    if max_tasks_per_child is not None:
        log_suffix = f" max_tasks_per_child={int(max_tasks_per_child)}"
    print(
        "PHASE3_PARALLEL_STAGE "
        f"stage={stage_name} "
        f"workers={int(max_workers)} "
        f"tasks={len(ordered_calls)} "
        f"start_method=spawn{log_suffix}",
        flush=True,
    )

    outputs: list[tuple[dict[str, Any], Phase3TrialSummary]] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=int(max_workers),
        mp_context=ctx,
        max_tasks_per_child=max_tasks_per_child,
    ) as executor:
        future_meta: dict[
            concurrent.futures.Future[Phase3TrialSummary],
            dict[str, Any],
        ] = {}
        for call in ordered_calls:
            future = executor.submit(
                _run_phase3_trial_call,
                algorithm=str(call["algorithm"]),
                call_kwargs=dict(call["call_kwargs"]),
            )
            future_meta[future] = call

        for future in concurrent.futures.as_completed(future_meta):
            call = future_meta[future]
            try:
                result = future.result()
            except Exception as exc:
                if bool(continue_on_failure):
                    _record_phase3_trial_failure(
                        call=call,
                        exc=exc,
                        stage_name=stage_name,
                    )
                    continue
                raise
            outputs.append((call, result))
    return outputs


def _execute_phase3_diffusion_gpu_queue(
    *,
    calls: list[dict[str, Any]],
    gpu_id: int,
    stage_name: str,
) -> list[tuple[dict[str, Any], Phase3TrialSummary]]:
    if not calls:
        return []
    print(
        "AUTO_DIFFUSION_GPU_QUEUE "
        f"stage={stage_name} "
        f"gpu_id={int(gpu_id)} "
        f"device=cuda:{int(gpu_id)} "
        f"tasks={len(calls)}",
        flush=True,
    )
    return _execute_phase3_trial_calls_process_pool(
        calls=calls,
        max_workers=1,
        stage_name=f"{stage_name}.gpu{int(gpu_id)}",
        max_tasks_per_child=1,
        continue_on_failure=True,
    )


def _execute_phase3_diffusion_trial_calls(
    *,
    calls: list[dict[str, Any]],
    parallel_workers: int,
    stage_name: str,
    gpu_dispatch_cfg: dict[str, Any],
) -> list[tuple[dict[str, Any], Phase3TrialSummary]]:
    ordered_calls = list(calls)
    if not ordered_calls:
        return []

    configured_gpu_ids = [
        int(gpu_id)
        for gpu_id in _as_list(gpu_dispatch_cfg.get("gpu_ids", []))
        if _to_optional_int(gpu_id) is not None
    ]
    active_gpu_ids = configured_gpu_ids[: max(1, min(len(configured_gpu_ids), int(parallel_workers), len(ordered_calls)))] \
        if bool(gpu_dispatch_cfg.get("enabled")) and configured_gpu_ids else []

    if active_gpu_ids:
        print(
            "AUTO_DIFFUSION_GPU_DISPATCH "
            f"stage={stage_name} "
            f"gpu_ids={','.join(str(gpu_id) for gpu_id in active_gpu_ids)} "
            f"requested_workers={int(parallel_workers)} "
            f"effective_workers={len(active_gpu_ids)} "
            f"tasks={len(ordered_calls)} "
            f"isolate_process_per_trial={int(bool(gpu_dispatch_cfg.get('isolate_process_per_trial', True)))}",
            flush=True,
        )
        gpu_queue_map = _assign_phase3_diffusion_calls_to_gpu_queues(
            calls=ordered_calls,
            gpu_ids=active_gpu_ids,
        )
        if len(gpu_queue_map) == 1:
            gpu_id, queue_calls = next(iter(gpu_queue_map.items()))
            return _execute_phase3_diffusion_gpu_queue(
                calls=queue_calls,
                gpu_id=gpu_id,
                stage_name=stage_name,
            )

        outputs: list[tuple[dict[str, Any], Phase3TrialSummary]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_queue_map)) as executor:
            future_meta: dict[
                concurrent.futures.Future[list[tuple[dict[str, Any], Phase3TrialSummary]]],
                int,
            ] = {}
            for gpu_id, queue_calls in gpu_queue_map.items():
                future = executor.submit(
                    _execute_phase3_diffusion_gpu_queue,
                    calls=queue_calls,
                    gpu_id=gpu_id,
                    stage_name=stage_name,
                )
                future_meta[future] = int(gpu_id)
            for future in concurrent.futures.as_completed(future_meta):
                outputs.extend(future.result())
        return outputs

    if int(parallel_workers) > 1:
        print(
            "AUTO_DIFFUSION_PARALLEL_GUARD "
            f"stage={stage_name} "
            f"requested_workers={int(parallel_workers)} "
            "effective_workers=1 "
            "reason=no_gpu_dispatch",
            flush=True,
        )

    if bool(gpu_dispatch_cfg.get("isolate_process_per_trial", True)):
        print(
            "AUTO_DIFFUSION_PROCESS_ISOLATION "
            f"stage={stage_name} "
            f"tasks={len(ordered_calls)} "
            "workers=1",
            flush=True,
        )
        return _execute_phase3_trial_calls_process_pool(
            calls=ordered_calls,
            max_workers=1,
            stage_name=stage_name,
            max_tasks_per_child=1,
            continue_on_failure=True,
        )

    return _execute_phase3_trial_calls(
        calls=ordered_calls,
        parallel_workers=1,
        stage_name=stage_name,
        continue_on_failure=True,
    )


def _execute_phase3_algorithm_group_calls(
    *,
    algorithm_group: str,
    calls: list[dict[str, Any]],
    parallel_workers: int,
    stage_name: str,
    diffusion_gpu_dispatch_cfg: dict[str, Any] | None = None,
) -> list[tuple[dict[str, Any], Phase3TrialSummary]]:
    if str(algorithm_group) == "diffusion":
        return _execute_phase3_diffusion_trial_calls(
            calls=calls,
            parallel_workers=parallel_workers,
            stage_name=stage_name,
            gpu_dispatch_cfg=dict(diffusion_gpu_dispatch_cfg or {}),
        )
    return _execute_phase3_trial_calls(
        calls=calls,
        parallel_workers=parallel_workers,
        stage_name=stage_name,
    )


def _execute_phase3_trial_calls(
    *,
    calls: list[dict[str, Any]],
    parallel_workers: int,
    stage_name: str,
    continue_on_failure: bool = False,
) -> list[tuple[dict[str, Any], Phase3TrialSummary]]:
    if not calls:
        return []

    ordered_calls = list(calls)
    if parallel_workers <= 1 or len(ordered_calls) <= 1:
        outputs: list[tuple[dict[str, Any], Phase3TrialSummary]] = []
        for call in ordered_calls:
            try:
                result = _run_phase3_trial_call(
                    algorithm=str(call["algorithm"]),
                    call_kwargs=dict(call["call_kwargs"]),
                )
            except Exception as exc:
                if bool(continue_on_failure):
                    _record_phase3_trial_failure(
                        call=call,
                        exc=exc,
                        stage_name=stage_name,
                    )
                    continue
                raise
            outputs.append((call, result))
        return outputs

    max_workers = max(1, min(int(parallel_workers), len(ordered_calls)))
    return _execute_phase3_trial_calls_process_pool(
        calls=ordered_calls,
        max_workers=max_workers,
        stage_name=stage_name,
        continue_on_failure=continue_on_failure,
    )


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


def build_friction_candidates(
    *,
    k_live_values: list[int],
    rebalance_bands: list[dict[str, Any]],
    min_weight_values: list[float] | None = None,
    min_trade_notional_values: list[float] | None = None,
) -> list[FrictionCandidate]:
    from src.pipeline.phase4.selection_helpers import (
        build_friction_candidates as _build_friction_candidates_impl,
    )

    return _build_friction_candidates_impl(
        k_live_values=k_live_values,
        rebalance_bands=rebalance_bands,
        min_weight_values=min_weight_values,
        min_trade_notional_values=min_trade_notional_values,
    )


def select_friction_best_candidate(
    results: list[FrictionCalibrationResult],
    *,
    order_weight: float,
    failure_weight: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from src.pipeline.phase4.selection_helpers import (
        select_friction_best_candidate as _select_friction_best_candidate_impl,
    )

    return _select_friction_best_candidate_impl(
        results,
        order_weight=order_weight,
        failure_weight=failure_weight,
    )


def extract_locked_friction_candidate(report_payload: dict[str, Any]) -> dict[str, Any]:
    from src.pipeline.phase4.selection_helpers import (
        extract_locked_friction_candidate as _extract_locked_friction_candidate_impl,
    )

    return _extract_locked_friction_candidate_impl(report_payload)


def validate_phase_b_price_table(price_cfg: dict[str, Any]) -> dict[str, str]:
    from src.pipeline.phase4.paper_helpers import (
        validate_phase_b_price_table as _validate_phase_b_price_table_impl,
    )

    return _validate_phase_b_price_table_impl(price_cfg)


def resolve_phase_b_execution_mode(mode: Any) -> str:
    from src.pipeline.phase4.paper_helpers import (
        resolve_phase_b_execution_mode as _resolve_phase_b_execution_mode_impl,
    )

    return _resolve_phase_b_execution_mode_impl(mode)


def extract_phase_b_paper_profile(report_payload: dict[str, Any]) -> dict[str, Any]:
    from src.pipeline.phase4.paper_helpers import (
        extract_phase_b_paper_profile as _extract_phase_b_paper_profile_impl,
    )

    return _extract_phase_b_paper_profile_impl(report_payload)


def rank_four_track_results(results: list[FinalBacktestTrackResult]) -> list[FinalBacktestTrackResult]:
    from src.pipeline.phase4.selection_helpers import (
        rank_four_track_results as _rank_four_track_results_impl,
    )

    return _rank_four_track_results_impl(results)


def select_final_backtest_winner(
    results: list[FinalBacktestTrackResult],
) -> tuple[FinalBacktestTrackResult, list[FinalBacktestTrackResult]]:
    from src.pipeline.phase4.selection_helpers import (
        select_final_backtest_winner as _select_final_backtest_winner_impl,
    )

    return _select_final_backtest_winner_impl(results)
def _build_calibration_action(
    observation: dict[str, np.ndarray],
    *,
    step: int,
    profile_key: str,
    cash_bias: float,
) -> np.ndarray:
    from src.pipeline.phase4.calibration_action import (
        _build_calibration_action as _build_calibration_action_impl,
    )

    return _build_calibration_action_impl(
        observation,
        step=step,
        profile_key=profile_key,
        cash_bias=cash_bias,
    )


def _resolve_profile_best_model_path(profile: dict[str, Any]) -> Path:
    from src.pipeline.phase4.profile_loading import (
        _resolve_profile_best_model_path as _resolve_profile_best_model_path_impl,
    )

    return _resolve_profile_best_model_path_impl(profile)


def _hydrate_phase_b_profile_paths(
    profile: dict[str, Any],
    *,
    report_base_dir: Path,
) -> dict[str, Any]:
    from src.pipeline.phase4.paper_helpers import (
        _hydrate_phase_b_profile_paths as _hydrate_phase_b_profile_paths_impl,
    )

    return _hydrate_phase_b_profile_paths_impl(
        profile,
        report_base_dir=report_base_dir,
    )


def _build_structural_sb3_policy_from_checkpoint(
    *,
    algorithm: str,
    checkpoint_path: Path,
    profile: dict[str, Any],
    env: Any,
) -> Any:
    from src.pipeline.phase4.policy_loading import (
        _build_structural_sb3_policy_from_checkpoint as _build_structural_sb3_policy_from_checkpoint_impl,
    )

    return _build_structural_sb3_policy_from_checkpoint_impl(
        algorithm=algorithm,
        checkpoint_path=checkpoint_path,
        profile=profile,
        env=env,
    )


def _build_offline_diffusion_policy_from_checkpoint(
    *,
    algorithm: str,
    checkpoint_path: Path,
    profile: dict[str, Any],
    env: Any,
) -> Any:
    from src.pipeline.phase4.policy_loading import (
        _build_offline_diffusion_policy_from_checkpoint as _build_offline_diffusion_policy_from_checkpoint_impl,
    )

    return _build_offline_diffusion_policy_from_checkpoint_impl(
        algorithm=algorithm,
        checkpoint_path=checkpoint_path,
        profile=profile,
        env=env,
    )


def _load_phase4_track_policy(
    profile: dict[str, Any],
    *,
    env: Any,
) -> tuple[Any, Path]:
    from src.pipeline.phase4.policy_loading import (
        _load_phase4_track_policy as _load_phase4_track_policy_impl,
    )

    return _load_phase4_track_policy_impl(
        profile,
        env=env,
    )
def _resolve_phase3_mode_flags(config: dict[str, Any], *, dry_run: bool) -> tuple[str, bool]:
    run_mode = _resolve_run_mode(config, dry_run=False)
    real_mode_enabled = bool(run_mode == "REAL" and not dry_run)
    return run_mode, real_mode_enabled
def _normalize_fold_date(value: Any, *, field: str) -> str:
    if value is None:
        raise ValueError(f"Fold field '{field}' is required.")
    text = str(value).strip()
    if not text:
        raise ValueError(f"Fold field '{field}' is required.")
    try:
        return str(pd.Timestamp(text).date())
    except Exception as exc:  # pragma: no cover - defensive parse guard
        raise ValueError(f"Invalid fold date for '{field}': {value!r}") from exc


def _resolve_validation_folds(
    stage_cfg: dict[str, Any],
    *,
    runtime_mode: str,
    stage_name: str,
) -> tuple[str | None, list[dict[str, str]]]:
    if runtime_mode != "REAL":
        return None, []

    fold_path_raw = stage_cfg.get("cv_folds_path", "conf/exec/cv_folds.yaml")
    folds_path = _resolve_project_path(Path(str(fold_path_raw)))
    if not folds_path.exists():
        raise FileNotFoundError(f"{stage_name} REAL requires fold config: {folds_path}")

    with folds_path.open("r", encoding="utf-8") as fp:
        payload = yaml.safe_load(fp) or {}

    folds_raw = payload.get("folds")
    if not isinstance(folds_raw, list) or not folds_raw:
        raise ValueError(f"{stage_name} REAL requires non-empty folds list in {folds_path}.")

    normalized_folds: list[dict[str, str]] = []
    prev_train_end: pd.Timestamp | None = None
    prev_val_end: pd.Timestamp | None = None
    for idx, fold in enumerate(folds_raw, start=1):
        if not isinstance(fold, dict):
            raise ValueError(f"{stage_name} fold entry #{idx} must be a mapping.")
        fold_id = str(fold.get("fold_id", f"fold_{idx}"))
        train_end = _normalize_fold_date(fold.get("train_end"), field=f"{fold_id}.train_end")
        val_start = _normalize_fold_date(fold.get("val_start"), field=f"{fold_id}.val_start")
        val_end = _normalize_fold_date(fold.get("val_end"), field=f"{fold_id}.val_end")
        train_end_ts = pd.Timestamp(train_end)
        val_start_ts = pd.Timestamp(val_start)
        val_end_ts = pd.Timestamp(val_end)
        if train_end_ts >= val_start_ts:
            raise ValueError(
                f"{stage_name} fold {fold_id} requires train_end < val_start; "
                f"got train_end={train_end}, val_start={val_start}.",
            )
        if val_end_ts < val_start_ts:
            raise ValueError(
                f"{stage_name} fold {fold_id} requires val_end >= val_start; "
                f"got val_start={val_start}, val_end={val_end}.",
            )
        if prev_train_end is not None and train_end_ts < prev_train_end:
            raise ValueError(
                f"{stage_name} folds must be chronological with non-decreasing train_end; "
                f"fold {fold_id} has train_end={train_end} earlier than previous {prev_train_end.date()}.",
            )
        if prev_val_end is not None and val_start_ts <= prev_val_end:
            raise ValueError(
                f"{stage_name} folds must be non-overlapping in validation windows; "
                f"fold {fold_id} has val_start={val_start} not after previous val_end={prev_val_end.date()}.",
            )
        normalized_folds.append(
            {
                "fold_id": fold_id,
                "train_end": train_end,
                "val_start": val_start,
                "val_end": val_end,
            },
        )
        prev_train_end = train_end_ts
        prev_val_end = val_end_ts

    if len(normalized_folds) < 4:
        raise ValueError(
            f"{stage_name} REAL requires at least 4 folds, got {len(normalized_folds)} "
            f"from {folds_path}.",
        )

    return str(folds_path), normalized_folds


def _build_metrics_payload_from_folds(
    metrics_by_fold: list[dict[str, Any]],
) -> tuple[dict[str, Any], float]:
    if not metrics_by_fold:
        raise ValueError("metrics_by_fold cannot be empty.")

    sharpe_values = [float(item["val_sharpe"]) for item in metrics_by_fold]
    total_return_values = [float(item["total_return"]) for item in metrics_by_fold]
    max_drawdown_values = [
        value
        for value in (
            _to_optional_float(item.get("max_drawdown"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    turnover_values = [
        value
        for value in (
            _to_optional_float(item.get("turnover"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    action_entropy_values = [
        value
        for value in (
            _to_optional_float(item.get("action_entropy"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    cash_ratio_values = [
        value
        for value in (
            _resolve_first_numeric(
                item.get("avg_cash_weight"),
                item.get("cash_ratio"),
            )
            for item in metrics_by_fold
        )
        if value is not None
    ]
    net_stock_exposure_values = [
        value
        for value in (
            _to_optional_float(item.get("avg_net_stock_exposure"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    gross_stock_exposure_values = [
        value
        for value in (
            _to_optional_float(item.get("avg_gross_stock_exposure"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    invested_ratio_values = [
        value
        for value in (
            _to_optional_float(item.get("avg_invested_ratio"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    max_weight_values = [
        value
        for value in (
            _to_optional_float(item.get("max_weight"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    metrics_agg = {
        "n_folds": len(metrics_by_fold),
        "val_sharpe_mean": float(np.mean(sharpe_values)),
        "total_return_mean": float(np.mean(total_return_values)),
        "max_drawdown_mean": (
            None if not max_drawdown_values else float(np.mean(max_drawdown_values))
        ),
        "turnover_mean": None if not turnover_values else float(np.mean(turnover_values)),
        "action_entropy_mean": (
            None if not action_entropy_values else float(np.mean(action_entropy_values))
        ),
        "avg_cash_weight": None if not cash_ratio_values else float(np.mean(cash_ratio_values)),
        "cash_ratio_mean": None if not cash_ratio_values else float(np.mean(cash_ratio_values)),
        "avg_net_stock_exposure": (
            None if not net_stock_exposure_values else float(np.mean(net_stock_exposure_values))
        ),
        "avg_gross_stock_exposure": (
            None if not gross_stock_exposure_values else float(np.mean(gross_stock_exposure_values))
        ),
        "avg_invested_ratio": (
            None if not invested_ratio_values else float(np.mean(invested_ratio_values))
        ),
        "max_weight_mean": None if not max_weight_values else float(np.mean(max_weight_values)),
    }
    val_score = float(metrics_agg["val_sharpe_mean"])
    return metrics_agg, val_score


def _evaluate_policy_with_validation_folds(
    policy: Any,
    *,
    env_kwargs: dict[str, Any],
    seed: int,
    validation_folds: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    if not validation_folds:
        metrics = _evaluate_matrix_policy(
            policy,
            env_kwargs=env_kwargs,
            seed=seed,
        )
        metrics_by_fold = [
            {
                "fold_id": "fold_1",
                "val_sharpe": float(metrics["val_sharpe"]),
                "total_return": float(metrics["total_return"]),
                "max_drawdown": float(metrics["max_drawdown"]),
                "turnover": float(metrics["turnover"]),
                "action_entropy": float(metrics.get("action_entropy", 0.0)),
                "avg_cash_weight": float(metrics.get("avg_cash_weight", metrics.get("cash_ratio", 0.0))),
                "avg_net_stock_exposure": float(metrics.get("avg_net_stock_exposure", 0.0)),
                "avg_gross_stock_exposure": float(metrics.get("avg_gross_stock_exposure", 0.0)),
                "avg_invested_ratio": float(metrics.get("avg_invested_ratio", 0.0)),
                "cash_ratio": float(metrics.get("cash_ratio", 0.0)),
                "max_weight": float(metrics.get("max_weight", 0.0)),
            },
        ]
        metrics_agg, val_score = _build_metrics_payload_from_folds(metrics_by_fold)
        return metrics_by_fold, metrics_agg, val_score

    metrics_by_fold: list[dict[str, Any]] = []
    for idx, fold in enumerate(validation_folds, start=1):
        fold_env_kwargs = dict(env_kwargs)
        fold_env_kwargs["episode_start_date"] = fold["val_start"]
        fold_env_kwargs["episode_end_date"] = fold["val_end"]
        fold_metrics = _evaluate_matrix_policy(
            policy,
            env_kwargs=fold_env_kwargs,
            seed=seed + idx,
        )
        metrics_by_fold.append(
            {
                "fold_id": fold["fold_id"],
                "train_end": fold.get("train_end"),
                "val_start": fold["val_start"],
                "val_end": fold["val_end"],
                "val_sharpe": float(fold_metrics["val_sharpe"]),
                "total_return": float(fold_metrics["total_return"]),
                "max_drawdown": float(fold_metrics["max_drawdown"]),
                "turnover": float(fold_metrics["turnover"]),
                "action_entropy": float(fold_metrics.get("action_entropy", 0.0)),
                "avg_cash_weight": float(
                    fold_metrics.get("avg_cash_weight", fold_metrics.get("cash_ratio", 0.0)),
                ),
                "avg_net_stock_exposure": float(fold_metrics.get("avg_net_stock_exposure", 0.0)),
                "avg_gross_stock_exposure": float(fold_metrics.get("avg_gross_stock_exposure", 0.0)),
                "avg_invested_ratio": float(fold_metrics.get("avg_invested_ratio", 0.0)),
                "cash_ratio": float(fold_metrics.get("cash_ratio", 0.0)),
                "max_weight": float(fold_metrics.get("max_weight", 0.0)),
            },
        )

    metrics_agg, val_score = _build_metrics_payload_from_folds(metrics_by_fold)
    return metrics_by_fold, metrics_agg, val_score


def _resolve_execution_topk(
    execution_mapping: str,
    env_cfg: dict[str, Any],
) -> int | None:
    if execution_mapping == "EntmaxOnly":
        return None
    if execution_mapping == "EntmaxHard":
        topk = env_cfg.get("topk")
        if topk is None:
            return 15
        return int(topk)
    raise ValueError(f"Unsupported execution_mapping: {execution_mapping}")


def _assert_real_k_train_locked_to_15(
    *,
    stage_name: str,
    runtime_mode: str,
    env_cfg: dict[str, Any],
    search_cfg: dict[str, Any] | None = None,
    require_search_topk: bool = False,
) -> None:
    if str(runtime_mode).strip().upper() != "REAL":
        return

    env_topk_raw = env_cfg.get("topk")
    if env_topk_raw is not None and int(env_topk_raw) != 15:
        raise ValueError(
            f"{stage_name} REAL requires env.topk=15 (K_train lock), got {env_topk_raw}.",
        )

    if search_cfg is None:
        return
    search_topk_raw = search_cfg.get("topk")
    if search_topk_raw is None:
        if require_search_topk:
            raise ValueError(
                f"{stage_name} REAL requires explicit search.topk=[15] (K_train lock).",
            )
        return
    search_topk_values = {
        int(value)
        for value in _as_list(search_topk_raw)
        if value is not None
    }
    if search_topk_values and search_topk_values != {15}:
        raise ValueError(
            f"{stage_name} REAL requires search.topk fixed to [15] (K_train lock), "
            f"got {sorted(search_topk_values)}.",
        )


def _assert_phase3_friction_search_disabled(
    *,
    stage_name: str,
    search_cfg: dict[str, Any],
) -> None:
    env_search_raw = search_cfg.get("env", {})
    env_search = env_search_raw if isinstance(env_search_raw, dict) else {}
    forbidden = ("band_weight", "band_notional")
    present = [key for key in forbidden if key in env_search]
    if present:
        present_sorted = ", ".join(sorted(present))
        raise ValueError(
            f"{stage_name} forbids tuning execution friction params in search.env "
            f"({present_sorted}). Keep them fixed in env and calibrate in Phase4.",
        )


def run_tcn_sac_sanity(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    _resolve_run_mode(config, dry_run=dry_run)

    import torch
    from gymnasium import spaces
    from stable_baselines3 import SAC
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    from src.envs import FeeSchedule, StockEnv
    from src.models.encoders import TCNTemporalEncoder

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)
    torch.manual_seed(seed)

    env_cfg = dict(config.get("env", {}))
    lookback = int(env_cfg.get("lookback", 8))
    tiny_days = int(env_cfg.get("tiny_days", max(lookback + 4, 12)))

    dataset_holder: tempfile.TemporaryDirectory[str] | None = None
    if bool(env_cfg.get("use_tiny_data", True)):
        dataset_holder = tempfile.TemporaryDirectory(prefix="tcn_sac_sanity_")
        tiny_paths = _create_tiny_dataset(Path(dataset_holder.name), num_days=tiny_days)
    else:
        tiny_paths = {
            "constituents_path": Path(env_cfg["constituents_path"]),
            "universe_path": Path(env_cfg["universe_path"]),
            "ohlcv_dir": Path(env_cfg["ohlcv_dir"]),
            "macro_path": Path(env_cfg["macro_path"]),
            "snapshot_path": Path(env_cfg["intraday_snapshot_path"]),
            "exec_path": Path(env_cfg["intraday_exec_path"]),
        }

    fee_schedule = FeeSchedule(
        commission_bps=float(env_cfg.get("commission_bps", 0.0)),
        slippage_bps=float(env_cfg.get("slippage_bps", 5.0)),
        sec_fee_rate=float(env_cfg.get("sec_fee_rate", 0.0)),
        sec_fee_min=float(env_cfg.get("sec_fee_min", 0.0)),
        taf_per_share=float(env_cfg.get("taf_per_share", 0.0)),
        taf_min=float(env_cfg.get("taf_min", 0.0)),
        taf_max=float(env_cfg.get("taf_max", 0.0)),
    )

    env_kwargs = {
        "execution_mode": env_cfg.get("execution_mode", "EOD"),
        "lookback": lookback,
        "initial_cash": float(env_cfg.get("initial_cash", 4_000.0)),
        "ohlcv_dir": tiny_paths["ohlcv_dir"],
        "intraday_snapshot_path": tiny_paths["snapshot_path"],
        "intraday_exec_path": tiny_paths["exec_path"],
        "macro_path": tiny_paths["macro_path"],
        "constituents_path": tiny_paths["constituents_path"],
        "universe_path": tiny_paths["universe_path"],
        "universe_col": env_cfg.get("universe_col", "symbol"),
        "fee_schedule": fee_schedule,
        "logit_scale": float(env_cfg.get("logit_scale", 5.0)),
        "cash_scale": float(env_cfg.get("cash_scale", 1.0)),
        "simplex_mode": env_cfg.get("simplex_mode", "entmax15"),
        "topk": env_cfg.get("topk", 2),
        "min_weight": float(env_cfg.get("min_weight", 0.0)),
        "band_weight": float(env_cfg.get("band_weight", 0.0)),
        "band_notional": float(env_cfg.get("band_notional", 0.0)),
        "min_trade_notional": float(env_cfg.get("min_trade_notional", 0.0)),
    }

    def make_env() -> StockEnv:
        return StockEnv(**env_kwargs)

    sanity_env = make_env()
    try:
        sanity_env.reset(seed=seed)
        action = sanity_env.action_space.sample()
        _, reward, terminated, truncated, info = sanity_env.step(action)
    finally:
        sanity_env.close()

    print(
        "SANITY_ENV_STEP "
        f"reward={reward:.6f} "
        f"nav={float(info['nav']):.2f} "
        f"terminated={terminated} "
        f"truncated={truncated}",
    )

    tcn_cfg = dict(config.get("model", {}).get("tcn", {}))
    rl_cfg = dict(config.get("rl", {}))

    class TCNMaskAwareExtractor(BaseFeaturesExtractor):
        def __init__(
            self,
            observation_space: spaces.Dict,
            *,
            tcn_channels: tuple[int, ...],
            kernel_size: int,
            dropout: float,
        ) -> None:
            x_shape = observation_space.spaces["x_adj"].shape
            n_assets, _, n_features = x_shape
            macro_dim = observation_space.spaces["macro"].shape[0]
            w_prev_dim = observation_space.spaces["w_prev"].shape[0]
            features_dim = int(tcn_channels[-1] + macro_dim + w_prev_dim + w_prev_dim)

            super().__init__(observation_space, features_dim=features_dim)
            self.encoder = TCNTemporalEncoder(
                input_features=int(n_features),
                channels=tcn_channels,
                kernel_size=kernel_size,
                dropout=dropout,
            )

        def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
            x_adj = observations["x_adj"]
            tradeable_mask = observations["tradeable_mask"] > 0.5

            h_stock = self.encoder(x_adj)
            mask_expanded = tradeable_mask.unsqueeze(-1).to(dtype=h_stock.dtype)
            h_stock = h_stock * mask_expanded
            denom = mask_expanded.sum(dim=1).clamp(min=1.0)
            pooled = h_stock.sum(dim=1) / denom

            macro = observations["macro"]
            w_prev = observations["w_prev"]
            delta_exec = observations["delta_exec"]
            return torch.cat([pooled, macro, w_prev, delta_exec], dim=-1)

    policy_kwargs = {
        "features_extractor_class": TCNMaskAwareExtractor,
        "features_extractor_kwargs": {
            "tcn_channels": tuple(int(v) for v in tcn_cfg.get("channels", [32, 32, 32, 32])),
            "kernel_size": int(tcn_cfg.get("kernel_size", 2)),
            "dropout": float(tcn_cfg.get("dropout", 0.2)),
        },
        "net_arch": [int(v) for v in rl_cfg.get("net_arch", [128, 128])],
    }

    total_timesteps = int(
        rl_cfg.get("dry_run_timesteps", 32) if dry_run else rl_cfg.get("total_timesteps", 10_000),
    )
    sb3_n_envs = _resolve_sb3_n_envs(
        rl_cfg=rl_cfg,
        stage_name="tcn_sac_sanity",
    )
    sb3_vec_env_backend = _resolve_sb3_vec_env_backend(
        rl_cfg=rl_cfg,
        stage_name="tcn_sac_sanity",
    )
    sb3_vec_env_start_method = _resolve_sb3_vec_env_start_method(
        rl_cfg=rl_cfg,
        stage_name="tcn_sac_sanity",
    )
    vec_env = _build_sb3_vec_env(
        make_env=make_env,
        n_envs=sb3_n_envs,
        backend=sb3_vec_env_backend,
        start_method=sb3_vec_env_start_method,
    )
    runtime_mode = _resolve_run_mode(config, dry_run=bool(dry_run))
    sb3_device = _resolve_torch_device(
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
        stage_name="tcn_sac_sanity",
    )

    model = SAC(
        policy="MultiInputPolicy",
        env=vec_env,
        learning_rate=float(rl_cfg.get("learning_rate", 3e-4)),
        buffer_size=int(rl_cfg.get("buffer_size", 512)),
        learning_starts=int(rl_cfg.get("learning_starts", 4)),
        batch_size=int(rl_cfg.get("batch_size", 8)),
        tau=float(rl_cfg.get("tau", 0.005)),
        gamma=float(rl_cfg.get("gamma", 0.99)),
        train_freq=(int(rl_cfg.get("train_freq", 1)), "step"),
        gradient_steps=int(rl_cfg.get("gradient_steps", 1)),
        policy_kwargs=policy_kwargs,
        seed=seed,
        device=sb3_device,
        verbose=0,
    )

    try:
        model.learn(total_timesteps=total_timesteps, progress_bar=False)
    finally:
        vec_env.close()
        if dataset_holder is not None:
            dataset_holder.cleanup()

    actor_loss = _to_float(model.logger.name_to_value.get("train/actor_loss"))
    critic_loss = _to_float(model.logger.name_to_value.get("train/critic_loss"))
    ent_coef_loss = _to_float(model.logger.name_to_value.get("train/ent_coef_loss"))

    if not np.isfinite(actor_loss) or not np.isfinite(critic_loss):
        raise RuntimeError(
            "SAC losses were not produced; increase dry_run_timesteps/learning settings.",
        )

    print(
        "SANITY_LOSS "
        f"actor_loss={actor_loss:.6f} "
        f"critic_loss={critic_loss:.6f} "
        f"ent_coef_loss={ent_coef_loss:.6f}",
    )


def run_tcn_bc_pretrain(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    _resolve_run_mode(config, dry_run=dry_run)

    import torch
    import torch.nn.functional as F
    from entmax import entmax15
    from torch import nn

    from src.envs import FeeSchedule, StockEnv
    from src.models.encoders import TCNTemporalEncoder

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)
    torch.manual_seed(seed)

    env_cfg = dict(config.get("env", {}))
    lookback = int(env_cfg.get("lookback", 8))
    tiny_days = int(env_cfg.get("tiny_days", max(lookback + 4, 12)))

    dataset_holder: tempfile.TemporaryDirectory[str] | None = None
    if bool(env_cfg.get("use_tiny_data", True)):
        dataset_holder = tempfile.TemporaryDirectory(prefix="tcn_bc_pretrain_")
        tiny_paths = _create_tiny_dataset(Path(dataset_holder.name), num_days=tiny_days)
    else:
        tiny_paths = {
            "constituents_path": Path(env_cfg["constituents_path"]),
            "universe_path": Path(env_cfg["universe_path"]),
            "ohlcv_dir": Path(env_cfg["ohlcv_dir"]),
            "macro_path": Path(env_cfg["macro_path"]),
            "snapshot_path": Path(env_cfg["intraday_snapshot_path"]),
            "exec_path": Path(env_cfg["intraday_exec_path"]),
        }

    fee_schedule = FeeSchedule(
        commission_bps=float(env_cfg.get("commission_bps", 0.0)),
        slippage_bps=float(env_cfg.get("slippage_bps", 5.0)),
        sec_fee_rate=float(env_cfg.get("sec_fee_rate", 0.0)),
        sec_fee_min=float(env_cfg.get("sec_fee_min", 0.0)),
        taf_per_share=float(env_cfg.get("taf_per_share", 0.0)),
        taf_min=float(env_cfg.get("taf_min", 0.0)),
        taf_max=float(env_cfg.get("taf_max", 0.0)),
    )

    env = StockEnv(
        execution_mode=env_cfg.get("execution_mode", "EOD"),
        lookback=lookback,
        initial_cash=float(env_cfg.get("initial_cash", 4_000.0)),
        ohlcv_dir=tiny_paths["ohlcv_dir"],
        intraday_snapshot_path=tiny_paths["snapshot_path"],
        intraday_exec_path=tiny_paths["exec_path"],
        macro_path=tiny_paths["macro_path"],
        constituents_path=tiny_paths["constituents_path"],
        universe_path=tiny_paths["universe_path"],
        universe_col=env_cfg.get("universe_col", "symbol"),
        fee_schedule=fee_schedule,
        logit_scale=float(env_cfg.get("logit_scale", 5.0)),
        cash_scale=float(env_cfg.get("cash_scale", 1.0)),
        topk=env_cfg.get("topk"),
        min_weight=float(env_cfg.get("min_weight", 0.0)),
        band_weight=float(env_cfg.get("band_weight", 0.0)),
        band_notional=float(env_cfg.get("band_notional", 0.0)),
        min_trade_notional=float(env_cfg.get("min_trade_notional", 0.0)),
    )

    obs_buffer: dict[str, list[np.ndarray]] = {}
    target_buffer: list[np.ndarray] = []
    try:
        obs, _ = env.reset(seed=seed)
        obs_buffer = {key: [] for key in obs}

        while True:
            for key, value in obs.items():
                obs_buffer[key].append(np.asarray(value, dtype=np.float32))

            target = build_equal_weight_target(obs["tradeable_mask"])
            target_buffer.append(target)

            expert_action = np.clip(2.0 * target - 1.0, -1.0, 1.0).astype(np.float32)
            obs, _, terminated, truncated, _ = env.step(expert_action)
            if terminated or truncated:
                break
    finally:
        env.close()
        if dataset_holder is not None:
            dataset_holder.cleanup()

    if not target_buffer:
        raise RuntimeError("BC pretraining dataset is empty.")

    obs_tensor = {
        key: torch.as_tensor(np.stack(values, axis=0), dtype=torch.float32)
        for key, values in obs_buffer.items()
    }
    target_tensor = torch.as_tensor(np.stack(target_buffer, axis=0), dtype=torch.float32)

    model_cfg = dict(config.get("model", {}).get("tcn", {}))
    bc_cfg = dict(config.get("bc", {}))
    stock_logit_scale = float(bc_cfg.get("stock_logit_scale", env_cfg.get("logit_scale", 5.0)))
    num_samples = int(target_tensor.shape[0])

    class TCNBCPolicy(nn.Module):
        def __init__(
            self,
            *,
            input_features: int,
            macro_dim: int,
            tcn_channels: tuple[int, ...],
            kernel_size: int,
            dropout: float,
            hidden_dim: int,
        ) -> None:
            super().__init__()
            self.encoder = TCNTemporalEncoder(
                input_features=input_features,
                channels=tcn_channels,
                kernel_size=kernel_size,
                dropout=dropout,
            )
            stock_in_dim = self.encoder.output_dim + macro_dim + 2
            cash_in_dim = self.encoder.output_dim + macro_dim + 2
            self.stock_head = nn.Sequential(
                nn.Linear(stock_in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            self.cash_head = nn.Sequential(
                nn.Linear(cash_in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
            x_adj = observations["x_adj"]
            tradeable_mask = observations["tradeable_mask"] > 0.5
            macro = observations["macro"]
            w_prev = observations["w_prev"]
            delta_exec = observations["delta_exec"]

            h_stock = self.encoder(x_adj)

            macro_expanded = macro.unsqueeze(1).expand(-1, h_stock.shape[1], -1)
            stock_state = torch.cat(
                [
                    h_stock,
                    macro_expanded,
                    w_prev[:, :-1].unsqueeze(-1),
                    delta_exec[:, :-1].unsqueeze(-1),
                ],
                dim=-1,
            )
            stock_logits = self.stock_head(stock_state).squeeze(-1)

            mask_expanded = tradeable_mask.unsqueeze(-1).to(dtype=h_stock.dtype)
            pooled = (h_stock * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1.0)
            cash_state = torch.cat([pooled, macro, w_prev[:, -1:], delta_exec[:, -1:]], dim=-1)
            cash_logits = self.cash_head(cash_state)
            return torch.cat([stock_logits, cash_logits], dim=-1)

    def logits_to_weights(logits: torch.Tensor, tradeable_mask: torch.Tensor) -> torch.Tensor:
        stock_logits = logits[:, :-1] * stock_logit_scale
        stock_logits = stock_logits.masked_fill(~tradeable_mask, -1e9)
        mapped_logits = torch.cat([stock_logits, logits[:, -1:]], dim=-1)
        return entmax15(mapped_logits, dim=-1)

    model = TCNBCPolicy(
        input_features=int(obs_tensor["x_adj"].shape[-1]),
        macro_dim=int(obs_tensor["macro"].shape[-1]),
        tcn_channels=tuple(int(v) for v in model_cfg.get("channels", [32, 32, 32, 32])),
        kernel_size=int(model_cfg.get("kernel_size", 2)),
        dropout=float(model_cfg.get("dropout", 0.2)),
        hidden_dim=int(model_cfg.get("bc_hidden_dim", 64)),
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(bc_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(bc_cfg.get("weight_decay", 0.0)),
    )

    batch_size = max(1, int(bc_cfg.get("batch_size", 16)))
    epochs = int(bc_cfg.get("dry_run_epochs", 8) if dry_run else bc_cfg.get("epochs", 200))

    def evaluate_full_loss() -> float:
        model.eval()
        with torch.no_grad():
            logits = model(obs_tensor)
            pred_weights = logits_to_weights(logits, obs_tensor["tradeable_mask"] > 0.5)
            return float(F.mse_loss(pred_weights, target_tensor).item())

    init_loss = evaluate_full_loss()
    for _ in range(epochs):
        permutation = torch.randperm(num_samples)
        model.train()
        for start in range(0, num_samples, batch_size):
            idx = permutation[start : start + batch_size]
            batch_obs = {key: value[idx] for key, value in obs_tensor.items()}
            batch_target = target_tensor[idx]
            batch_mask = batch_obs["tradeable_mask"] > 0.5

            logits = model(batch_obs)
            pred_weights = logits_to_weights(logits, batch_mask)
            loss = F.mse_loss(pred_weights, batch_target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    final_loss = evaluate_full_loss()
    if not np.isfinite(final_loss):
        raise RuntimeError("BC pretraining produced non-finite loss.")

    print(
        "BC_PRETRAIN "
        f"samples={num_samples} "
        f"epochs={epochs} "
        f"init_mse={init_loss:.6f} "
        f"final_mse={final_loss:.6f}",
    )

    checkpoint_path_cfg = bc_cfg.get("checkpoint_path")
    if checkpoint_path_cfg and not dry_run:
        checkpoint_path = Path(checkpoint_path_cfg)
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_ROOT / checkpoint_path
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "seed": seed,
                "config": config,
                "final_mse": final_loss,
            },
            checkpoint_path,
        )
        print(f"BC_CHECKPOINT path={checkpoint_path}")


def _build_temporal_encoder(
    temporal_name: str,
    *,
    input_features: int,
    model_cfg: dict[str, Any],
    run_mode: str | None = None,
) -> Any:
    from src.models.encoders import (
        GatedConvGRUTemporalEncoder,
        MambaSSMTemporalEncoder,
        PatchTSTTemporalEncoder,
        TCNTemporalEncoder,
    )

    def _normalize_mode(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = str(value).strip().upper()
        if normalized not in {"SMOKE", "REAL"}:
            raise ValueError(f"Unsupported run mode for encoder build: {value}")
        return normalized

    def _resolve_impl() -> str:
        mamba_cfg = dict(model_cfg.get("mamba", {}))
        alias = {
            "mamba": "mamba_ssm",
            "gru": "fallback_gru",
            "gated_conv_gru": "fallback_gru",
            "gated_conv_gru_encoder": "fallback_gru",
        }
        impl_raw = mamba_cfg.get("encoder_impl")
        normalized_mode = _normalize_mode(run_mode)
        if impl_raw is None:
            if normalized_mode == "SMOKE":
                return "fallback_gru"
            return "mamba_ssm"
        impl_key = alias.get(str(impl_raw).strip().lower(), str(impl_raw).strip().lower())
        if impl_key not in MAMBA_ENCODER_IMPL_REGISTRY:
            valid = ", ".join(sorted(MAMBA_ENCODER_IMPL_REGISTRY))
            raise ValueError(
                f"Unsupported mamba.encoder_impl='{impl_raw}'. Expected one of: {valid}",
            )
        return impl_key

    def _resolve_impl_cfg(impl_key: str) -> dict[str, Any]:
        mamba_cfg = dict(model_cfg.get("mamba", {}))
        nested_raw = mamba_cfg.get(impl_key, {})
        nested = dict(nested_raw) if isinstance(nested_raw, dict) else {}
        for field in ("d_model", "d_state", "d_conv", "expand", "n_layers", "dropout"):
            if field in mamba_cfg and field not in nested:
                nested[field] = mamba_cfg[field]
        return nested

    if temporal_name == "TCN":
        tcn_cfg = dict(model_cfg.get("tcn", {}))
        return TCNTemporalEncoder(
            input_features=input_features,
            channels=tuple(int(v) for v in tcn_cfg.get("channels", [32, 32, 32, 32])),
            kernel_size=int(tcn_cfg.get("kernel_size", 2)),
            dropout=float(tcn_cfg.get("dropout", 0.2)),
        )
    if temporal_name == "Mamba":
        impl_key = _resolve_impl()
        impl_cfg = _resolve_impl_cfg(impl_key)
        if impl_key == "fallback_gru":
            return GatedConvGRUTemporalEncoder(
                input_features=input_features,
                d_model=int(impl_cfg.get("d_model", 64)),
                d_conv=int(impl_cfg.get("d_conv", 4)),
                n_layers=int(impl_cfg.get("n_layers", 2)),
                dropout=float(impl_cfg.get("dropout", 0.1)),
            )

        encoder = MambaSSMTemporalEncoder(
            input_features=input_features,
            d_model=int(impl_cfg.get("d_model", 64)),
            d_state=int(impl_cfg.get("d_state", 16)),
            d_conv=int(impl_cfg.get("d_conv", 4)),
            expand=int(impl_cfg.get("expand", 2)),
            n_layers=int(impl_cfg.get("n_layers", 2)),
            dropout=float(impl_cfg.get("dropout", 0.1)),
        )
        print(
            "MAMBA_SSM_CONFIG "
            f"mamba_ssm_version={encoder.mamba_ssm_version} "
            f"d_model={int(impl_cfg.get('d_model', 64))} "
            f"d_state={int(impl_cfg.get('d_state', 16))} "
            f"d_conv={int(impl_cfg.get('d_conv', 4))} "
            f"expand={int(impl_cfg.get('expand', 2))}",
        )
        return encoder
    if temporal_name == "PatchTST":
        patch_cfg = dict(model_cfg.get("patchtst", {}))
        n_layers = int(patch_cfg.get("n_layers", patch_cfg.get("num_layers", 2)))
        attn_dropout = float(patch_cfg.get("attn_dropout", patch_cfg.get("dropout", 0.1)))
        fc_dropout = float(
            patch_cfg.get(
                "fc_dropout",
                patch_cfg.get("head_dropout", patch_cfg.get("dropout", 0.1)),
            ),
        )
        return PatchTSTTemporalEncoder(
            input_features=input_features,
            d_model=int(patch_cfg.get("d_model", 64)),
            patch_len=int(patch_cfg.get("patch_len", 4)),
            stride=int(patch_cfg.get("stride", 4)),
            n_heads=int(patch_cfg.get("n_heads", 4)),
            n_layers=n_layers,
            d_ff_ratio=float(patch_cfg.get("d_ff_ratio", 4.0)),
            attn_dropout=attn_dropout,
            fc_dropout=fc_dropout,
            norm_type=str(patch_cfg.get("norm_type", "layernorm")),
            norm_first=bool(patch_cfg.get("norm_first", True)),
            pooling_strategy=str(patch_cfg.get("pooling_strategy", "cls")),
            revin_enabled=bool(patch_cfg.get("revin_enabled", True)),
            revin_affine=bool(patch_cfg.get("revin_affine", True)),
            revin_eps=float(patch_cfg.get("revin_eps", 1e-5)),
            max_patches=int(patch_cfg.get("max_patches", 64)),
        )
    raise ValueError(f"Unsupported temporal encoder: {temporal_name}")


def _build_cross_asset_mixer(
    mixer_name: str,
    *,
    d_model: int,
    model_cfg: dict[str, Any],
) -> Any:
    import torch
    from torch import nn

    from src.models.mixers import (
        CrossAssetAttentionMixer,
        DeepSetsMixer,
        IdentityCrossAssetMixer,
    )

    class _StackedMixer(nn.Module):
        def __init__(self, layers: list[Any]) -> None:
            super().__init__()
            self.layers = nn.ModuleList(layers)

        def forward(self, h_in: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            h = h_in
            for layer in self.layers:
                h = layer(h, mask)
            return h

    if mixer_name == "None":
        return IdentityCrossAssetMixer()
    if mixer_name == "Attn":
        mixer_cfg = dict(model_cfg.get("mixer_attn", {}))
        num_layers = int(mixer_cfg.get("num_layers", 1))
        if num_layers < 1:
            raise ValueError("mixer_attn.num_layers must be >= 1")
        layers = [
            CrossAssetAttentionMixer(
                d_model=d_model,
                n_heads=int(mixer_cfg.get("n_heads", 4)),
                dropout=float(mixer_cfg.get("dropout", 0.0)),
            )
            for _ in range(num_layers)
        ]
        if num_layers == 1:
            return layers[0]
        return _StackedMixer(layers)
    if mixer_name == "DeepSets":
        mixer_cfg = dict(model_cfg.get("mixer_deepsets", {}))
        num_layers = int(mixer_cfg.get("num_layers", 1))
        if num_layers < 1:
            raise ValueError("mixer_deepsets.num_layers must be >= 1")
        layers = [
            DeepSetsMixer(
                d_model=d_model,
                hidden_dim=int(mixer_cfg.get("hidden_dim", d_model)),
                dropout=float(mixer_cfg.get("dropout", 0.0)),
                pool=str(mixer_cfg.get("pool", "mean")),
            )
            for _ in range(num_layers)
        ]
        if num_layers == 1:
            return layers[0]
        return _StackedMixer(layers)
    raise ValueError(f"Unsupported cross-asset mixer: {mixer_name}")


def _evaluate_matrix_policy(
    model: Any,
    *,
    env_kwargs: dict[str, Any],
    seed: int,
) -> dict[str, float]:
    from src.envs import StockEnv

    eval_started_at = time.perf_counter()
    env_step_sec_total = 0.0
    env_step_count = 0
    eval_env = StockEnv(**env_kwargs)
    try:
        obs, _ = eval_env.reset(seed=seed)
        returns: list[float] = []
        nav_start = float(eval_env.initial_cash)
        nav_end = nav_start
        nav_series = [nav_start]
        turnover_ratios: list[float] = []
        action_entropy_values: list[float] = []
        cash_ratio_values: list[float] = []
        net_stock_exposure_values: list[float] = []
        gross_stock_exposure_values: list[float] = []
        invested_ratio_values: list[float] = []
        max_weight_values: list[float] = []

        while True:
            action, _ = model.predict(obs, deterministic=True)
            step_started_at = time.perf_counter()
            obs, reward, terminated, truncated, info = eval_env.step(action)
            env_step_sec_total += time.perf_counter() - step_started_at
            env_step_count += 1
            returns.append(float(reward))
            nav_end = float(info["nav"])
            nav_series.append(nav_end)
            turnover_ratios.append(float(info.get("turnover_ratio", 0.0)))
            w_target = np.asarray(info.get("w_target", []), dtype=np.float64).reshape(-1)
            if w_target.size >= 2:
                weights = np.clip(w_target, 0.0, np.inf)
                total = float(weights.sum())
                if total <= 1e-12:
                    probs = np.full_like(weights, 1.0 / float(weights.shape[0]))
                else:
                    probs = np.clip(weights / total, 1e-12, 1.0)
                    probs = probs / float(probs.sum())
                action_entropy_values.append(float(-(probs * np.log(probs)).sum()))
                cash_ratio_values.append(float(np.clip(w_target[-1], 0.0, 1.0)))
                if w_target.shape[0] > 1:
                    stock_weights = np.asarray(w_target[:-1], dtype=np.float64)
                    net_stock_exposure_values.append(float(np.sum(stock_weights)))
                    gross_stock_exposure_values.append(float(np.sum(np.abs(stock_weights))))
                    invested_ratio_values.append(
                        float(np.clip(1.0 - np.clip(w_target[-1], 0.0, 1.0), 0.0, 1.0)),
                    )
                    max_weight_values.append(float(np.max(np.clip(stock_weights, 0.0, 1.0))))
            if terminated or truncated:
                break
    finally:
        eval_env.close()

    val_sharpe = _compute_val_sharpe(np.asarray(returns, dtype=np.float64))
    total_return = float(nav_end / max(nav_start, 1e-12) - 1.0)
    max_drawdown = _compute_max_drawdown(np.asarray(nav_series, dtype=np.float64))
    turnover = float(np.mean(turnover_ratios)) if turnover_ratios else 0.0
    action_entropy = float(np.mean(action_entropy_values)) if action_entropy_values else 0.0
    cash_ratio = float(np.mean(cash_ratio_values)) if cash_ratio_values else 0.0
    avg_net_stock_exposure = float(np.mean(net_stock_exposure_values)) if net_stock_exposure_values else 0.0
    avg_gross_stock_exposure = (
        float(np.mean(gross_stock_exposure_values)) if gross_stock_exposure_values else 0.0
    )
    avg_invested_ratio = float(np.mean(invested_ratio_values)) if invested_ratio_values else 0.0
    max_weight = float(np.mean(max_weight_values)) if max_weight_values else 0.0
    eval_total_sec = time.perf_counter() - eval_started_at
    return {
        "val_sharpe": float(val_sharpe),
        "total_return": float(total_return),
        "max_drawdown": float(max_drawdown),
        "turnover": float(turnover),
        "action_entropy": float(action_entropy),
        "avg_cash_weight": float(cash_ratio),
        "avg_net_stock_exposure": float(avg_net_stock_exposure),
        "avg_gross_stock_exposure": float(avg_gross_stock_exposure),
        "avg_invested_ratio": float(avg_invested_ratio),
        "cash_ratio": float(cash_ratio),
        "max_weight": float(max_weight),
        "eval_total_sec": float(eval_total_sec),
        "env_step_sec_total": float(env_step_sec_total),
        "env_step_count": float(env_step_count),
    }


def _run_single_matrix_trial(
    *,
    variant: MatrixVariant,
    seed: int,
    logit_scale: float,
    cash_scale: float,
    validation_folds: list[dict[str, str]],
    env_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    rl_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    run_dir: Path,
    dry_run: bool,
    trial_index: int | None = None,
    trial_total: int | None = None,
    stage: str | None = None,
) -> MatrixTrialResult:
    _append_local_deps()
    # Cap intra-op/inter-op threads inside matrix trial workers as well.
    # n_envs=1 uses DummyVecEnv, so the vec-env thread cap path is not invoked.
    _configure_subproc_thread_cap(
        context="matrix_trial_worker",
        emit_log=True,
        cap_torch_threads=True,
    )
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    import torch
    from gymnasium import spaces
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    from src.envs import StockEnv
    from src.policies import load_policy
    from src.rl_agents.fast_sac import FeatureCachedSAC

    _set_seed(seed)
    torch.manual_seed(seed)
    runtime_mode = "SMOKE" if dry_run or bool(env_cfg.get("use_tiny_data", False)) else "REAL"
    sb3_device = _resolve_torch_device(
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
        stage_name="matrix_18_sac",
    )
    _configure_torch_runtime_acceleration(
        context="matrix_18_sac",
        resolved_device=sb3_device,
    )
    sb3_n_envs = _resolve_sb3_n_envs(
        rl_cfg=rl_cfg,
        stage_name="matrix_18_sac",
    )
    sb3_vec_env_backend = _resolve_sb3_vec_env_backend(
        rl_cfg=rl_cfg,
        stage_name="matrix_18_sac",
    )
    sb3_vec_env_start_method = _resolve_sb3_vec_env_start_method(
        rl_cfg=rl_cfg,
        stage_name="matrix_18_sac",
    )
    trial_label = "?" if trial_index is None or trial_total is None else f"{trial_index}/{trial_total}"
    trial_started_at = time.perf_counter()

    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)
    topk = _resolve_execution_topk(variant.execution_mapping, env_cfg)
    env_kwargs = _build_env_kwargs(
        env_cfg=env_cfg,
        tiny_paths=tiny_paths,
        fee_schedule=fee_schedule,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        topk=topk,
    )
    train_env_base_kwargs, random_reset_start, min_episode_steps = _build_training_env_kwargs(
        env_kwargs=env_kwargs,
        rl_cfg=rl_cfg,
        stage_name="matrix_18_sac",
    )

    _append_timing_event(
        run_dir,
        {
            "event": "phase2_trial_start",
            "trial_label": trial_label,
            "trial_index": int(trial_index) if trial_index is not None else None,
            "trial_total": int(trial_total) if trial_total is not None else None,
            "variant": variant.signature,
            "seed": int(seed),
            "logit_scale": float(logit_scale),
            "cash_scale": float(cash_scale),
            "stage": stage,
            "device": str(sb3_device),
            "n_envs": int(sb3_n_envs),
            "vec_env": str(sb3_vec_env_backend),
        },
    )

    probe_started_at = time.perf_counter()
    probe_env = StockEnv(**env_kwargs)
    try:
        obs_space = probe_env.observation_space
        input_features = int(obs_space.spaces["x_adj"].shape[-1])
    finally:
        probe_env.close()
    _append_timing_event(
        run_dir,
        {
            "event": "phase2_env_probe_init",
            "trial_label": trial_label,
            "variant": variant.signature,
            "seed": int(seed),
            "elapsed_sec": float(time.perf_counter() - probe_started_at),
        },
    )

    class MatrixFeatureExtractor(BaseFeaturesExtractor):
        def __init__(
            self,
            observation_space: spaces.Dict,
            *,
            temporal_name: str,
            mixer_name: str,
            model_cfg_local: dict[str, Any],
        ) -> None:
            macro_dim = int(observation_space.spaces["macro"].shape[0])
            w_prev_dim = int(observation_space.spaces["w_prev"].shape[0])
            temporal = _build_temporal_encoder(
                temporal_name=temporal_name,
                input_features=input_features,
                model_cfg=model_cfg_local,
                run_mode=runtime_mode,
            )
            d_model = int(temporal.output_dim)
            features_dim = int((2 * d_model) + macro_dim + w_prev_dim + w_prev_dim)
            super().__init__(observation_space, features_dim=features_dim)
            self.temporal = temporal
            self.mixer = _build_cross_asset_mixer(
                mixer_name=mixer_name,
                d_model=d_model,
                model_cfg=model_cfg_local,
            )

        def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
            x_adj = observations["x_adj"]
            tradeable_mask = observations["tradeable_mask"].to(dtype=torch.bool)
            macro = observations["macro"]
            w_prev = observations["w_prev"]
            delta_exec = observations["delta_exec"]

            h_stock = self.temporal(x_adj)
            h_mixed = self.mixer(h_stock, tradeable_mask)
            mask_expanded = tradeable_mask.unsqueeze(-1).to(dtype=h_stock.dtype)
            denom = mask_expanded.sum(dim=1).clamp(min=1.0)
            pooled_stock = (h_stock * mask_expanded).sum(dim=1) / denom
            pooled_mixed = h_mixed.sum(dim=1) / denom
            pooled = torch.cat([pooled_stock, pooled_mixed], dim=-1)
            return torch.cat([pooled, macro, w_prev, delta_exec], dim=-1)

    sac_share_features_extractor = _resolve_bool_flag(
        rl_cfg.get("sac_share_features_extractor", rl_cfg.get("share_features_extractor", True)),
        stage_name="matrix_18_sac",
        field_name="sac_share_features_extractor",
        default=True,
    )
    sac_n_critics_raw = rl_cfg.get("sac_n_critics", rl_cfg.get("n_critics", 2))
    sac_n_critics = _resolve_optional_positive_int(
        sac_n_critics_raw,
        stage_name="matrix_18_sac",
        field_name="sac_n_critics",
    )
    if sac_n_critics is None:
        sac_n_critics = 2
    policy_kwargs = {
        "features_extractor_class": MatrixFeatureExtractor,
        "features_extractor_kwargs": {
            "temporal_name": variant.temporal,
            "mixer_name": variant.mixer,
            "model_cfg_local": model_cfg,
        },
        "net_arch": [int(v) for v in rl_cfg.get("net_arch", [128, 128])],
        "share_features_extractor": sac_share_features_extractor,
        "n_critics": int(sac_n_critics),
    }

    total_timesteps = int(
        rl_cfg.get("dry_run_timesteps", 48) if dry_run else rl_cfg.get("total_timesteps", 20_000),
    )
    phase2_deploy_train_enabled = _resolve_bool_flag(
        rl_cfg.get("phase2_deploy_train_enabled", False),
        stage_name="matrix_18_sac",
        field_name="phase2_deploy_train_enabled",
        default=False,
    )
    fold_progress_report_every = max(
        100,
        int(
            rl_cfg.get(
                "fold_progress_report_every",
                max(200, total_timesteps // 10),
            ),
        ),
    )
    skip_deploy_train = bool(validation_folds) and (
        (not phase2_deploy_train_enabled) or str(stage or "").strip().lower() == "pilot"
    )
    print(
        "MATRIX_TRIAL_START "
        f"idx={trial_label} "
        f"variant={variant.signature} "
        f"seed={seed} "
        f"logit_scale={logit_scale:.2f} "
        f"cash_scale={cash_scale:.2f} "
        f"device={sb3_device} "
        f"n_envs={sb3_n_envs} "
        f"vec_env={sb3_vec_env_backend} "
        f"timesteps={total_timesteps} "
        f"folds={len(validation_folds)} "
        f"random_reset_start={random_reset_start} "
        f"min_episode_steps={min_episode_steps} "
        f"share_features_extractor={sac_share_features_extractor} "
        f"n_critics={int(sac_n_critics)} "
        f"phase2_deploy_train_enabled={int(phase2_deploy_train_enabled)} "
        f"skip_deploy_train={int(skip_deploy_train)}",
        flush=True,
    )

    class _FoldProgressCallback(BaseCallback):
        def __init__(
            self,
            *,
            trial_label_local: str,
            fold_index_local: int,
            fold_total_local: int,
            fold_id_local: str,
            total_timesteps_local: int,
            report_every_local: int,
            stage_local: str | None,
        ) -> None:
            super().__init__(verbose=0)
            self._trial_label = trial_label_local
            self._fold_index = int(fold_index_local)
            self._fold_total = int(fold_total_local)
            self._fold_id = str(fold_id_local)
            self._total_timesteps = max(1, int(total_timesteps_local))
            self._report_every = max(1, int(report_every_local))
            self._next_report = self._report_every
            self._last_reported = 0
            self._started_at = time.perf_counter()
            self._stage = stage_local

        def _on_step(self) -> bool:
            current = min(int(self.num_timesteps), self._total_timesteps)
            should_report = False
            if current >= self._next_report:
                should_report = True
                while self._next_report <= current:
                    self._next_report += self._report_every
            if current >= self._total_timesteps and current != self._last_reported:
                should_report = True
            if not should_report:
                return True

            self._last_reported = current
            pct = 100.0 * float(current) / float(self._total_timesteps)
            elapsed_sec = time.perf_counter() - self._started_at
            print(
                "MATRIX_FOLD_PROGRESS "
                f"idx={self._trial_label} "
                f"fold={self._fold_index}/{self._fold_total} "
                f"fold_id={self._fold_id} "
                f"timesteps={current}/{self._total_timesteps} "
                f"pct={pct:.2f} "
                f"elapsed_sec={elapsed_sec:.2f}",
                flush=True,
            )
            _append_timing_event(
                run_dir,
                {
                    "event": "phase2_fold_progress",
                    "trial_label": self._trial_label,
                    "variant": variant.signature,
                    "seed": int(seed),
                    "fold_index": int(self._fold_index),
                    "fold_total": int(self._fold_total),
                    "fold_id": self._fold_id,
                    "timesteps_done": int(current),
                    "timesteps_total": int(self._total_timesteps),
                    "progress_pct": float(pct),
                    "elapsed_sec": float(elapsed_sec),
                    "stage": self._stage,
                },
            )
            return True

    def _train_sac_model(
        *,
        train_env_kwargs: dict[str, Any],
        train_seed: int,
        fold_index: int | None = None,
        fold_total: int | None = None,
        fold_id: str | None = None,
        phase_tag: str,
    ) -> tuple[Any, dict[str, float]]:
        env_init_started_at = time.perf_counter()

        def make_env() -> StockEnv:
            return StockEnv(**train_env_kwargs)

        vec_env = _build_sb3_vec_env(
            make_env=make_env,
            n_envs=sb3_n_envs,
            backend=sb3_vec_env_backend,
            start_method=sb3_vec_env_start_method,
        )
        env_init_sec = time.perf_counter() - env_init_started_at

        model_init_started_at = time.perf_counter()
        model = FeatureCachedSAC(
            policy="MultiInputPolicy",
            env=vec_env,
            learning_rate=float(rl_cfg.get("learning_rate", 3e-4)),
            buffer_size=int(rl_cfg.get("buffer_size", 512)),
            learning_starts=int(rl_cfg.get("learning_starts", 4)),
            batch_size=int(rl_cfg.get("batch_size", 8)),
            tau=float(rl_cfg.get("tau", 0.005)),
            gamma=float(rl_cfg.get("gamma", 0.99)),
            train_freq=(int(rl_cfg.get("train_freq", 1)), "step"),
            gradient_steps=int(rl_cfg.get("gradient_steps", 1)),
            policy_kwargs=policy_kwargs,
            seed=train_seed,
            device=sb3_device,
            verbose=0,
        )
        model_init_sec = time.perf_counter() - model_init_started_at

        callback = None
        if fold_index is not None and fold_total is not None and fold_id is not None:
            callback = _FoldProgressCallback(
                trial_label_local=trial_label,
                fold_index_local=int(fold_index),
                fold_total_local=int(fold_total),
                fold_id_local=str(fold_id),
                total_timesteps_local=total_timesteps,
                report_every_local=fold_progress_report_every,
                stage_local=stage,
            )

        learn_started_at = time.perf_counter()
        try:
            model.learn(total_timesteps=total_timesteps, progress_bar=False, callback=callback)
        finally:
            vec_env.close()
        learn_sec = time.perf_counter() - learn_started_at
        learn_update_sec = float(getattr(model, "_timing_train_sec", 0.0))
        learn_rollout_sec_est = max(0.0, learn_sec - learn_update_sec)
        timing = {
            "env_init_sec": float(env_init_sec),
            "model_init_sec": float(model_init_sec),
            "learn_sec": float(learn_sec),
            "learn_rollout_sec_est": float(learn_rollout_sec_est),
            "learn_update_sec": float(learn_update_sec),
            "learn_overhead_sec": float(max(0.0, learn_sec - learn_rollout_sec_est - learn_update_sec)),
        }
        # keep phase tag outside numeric timing map to avoid mixed types in typed dict.
        _append_timing_event(
            run_dir,
            {
                "event": "phase2_train_timing",
                "trial_label": trial_label,
                "variant": variant.signature,
                "seed": int(seed),
                "phase_tag": phase_tag,
                "fold_index": None if fold_index is None else int(fold_index),
                "fold_total": None if fold_total is None else int(fold_total),
                "fold_id": fold_id,
                "env_init_sec": float(env_init_sec),
                "model_init_sec": float(model_init_sec),
                "learn_sec": float(learn_sec),
                "learn_rollout_sec_est": float(learn_rollout_sec_est),
                "learn_update_sec": float(learn_update_sec),
                "learn_overhead_sec": float(max(0.0, learn_sec - learn_rollout_sec_est - learn_update_sec)),
            },
        )
        return model, timing

    if validation_folds:
        metrics_by_fold: list[dict[str, Any]] = []
        last_fold_model: Any | None = None
        for idx, fold in enumerate(validation_folds, start=1):
            fold_started_at = time.perf_counter()
            print(
                "MATRIX_FOLD_START "
                f"idx={trial_label} "
                f"fold={idx}/{len(validation_folds)} "
                f"fold_id={fold['fold_id']} "
                f"train_end={fold['train_end']} "
                f"val_start={fold['val_start']} "
                f"val_end={fold['val_end']}",
                flush=True,
            )
            fold_train_env_kwargs = dict(train_env_base_kwargs)
            fold_train_env_kwargs["episode_end_date"] = fold["train_end"]
            fold_model, _ = _train_sac_model(
                train_env_kwargs=fold_train_env_kwargs,
                train_seed=seed + (idx * 1_000),
                fold_index=idx,
                fold_total=len(validation_folds),
                fold_id=fold["fold_id"],
                phase_tag="fold_train",
            )
            last_fold_model = fold_model

            fold_eval_policy = load_policy("sac", checkpoint_path=None, meta={"model": fold_model})
            fold_eval_env_kwargs = dict(env_kwargs)
            fold_eval_env_kwargs["episode_start_date"] = fold["val_start"]
            fold_eval_env_kwargs["episode_end_date"] = fold["val_end"]
            fold_metrics = _evaluate_matrix_policy(
                fold_eval_policy,
                env_kwargs=fold_eval_env_kwargs,
                seed=seed + 17 + idx,
            )
            fold_elapsed_sec = time.perf_counter() - fold_started_at
            _append_timing_event(
                run_dir,
                {
                    "event": "phase2_fold_eval_timing",
                    "trial_label": trial_label,
                    "variant": variant.signature,
                    "seed": int(seed),
                    "fold_index": int(idx),
                    "fold_total": int(len(validation_folds)),
                    "fold_id": fold["fold_id"],
                    "eval_total_sec": float(fold_metrics.get("eval_total_sec", 0.0)),
                    "env_step_sec_total": float(fold_metrics.get("env_step_sec_total", 0.0)),
                    "env_step_count": float(fold_metrics.get("env_step_count", 0.0)),
                    "fold_elapsed_sec": float(fold_elapsed_sec),
                },
            )
            metrics_by_fold.append(
                {
                    "fold_id": fold["fold_id"],
                    "train_end": fold["train_end"],
                    "val_start": fold["val_start"],
                    "val_end": fold["val_end"],
                    "val_sharpe": float(fold_metrics["val_sharpe"]),
                    "total_return": float(fold_metrics["total_return"]),
                    "max_drawdown": float(fold_metrics["max_drawdown"]),
                    "turnover": float(fold_metrics["turnover"]),
                },
            )
            print(
                "MATRIX_FOLD_DONE "
                f"idx={trial_label} "
                f"fold={idx}/{len(validation_folds)} "
                f"fold_id={fold['fold_id']} "
                f"val_sharpe={float(fold_metrics['val_sharpe']):.6f} "
                    f"total_return={float(fold_metrics['total_return']):.6f} "
                    f"elapsed_sec={fold_elapsed_sec:.2f}",
                flush=True,
            )
            _append_timing_event(
                run_dir,
                {
                    "event": "phase2_fold_done",
                    "trial_label": trial_label,
                    "variant": variant.signature,
                    "seed": int(seed),
                    "fold_index": int(idx),
                    "fold_total": int(len(validation_folds)),
                    "fold_id": fold["fold_id"],
                    "val_sharpe": float(fold_metrics["val_sharpe"]),
                    "total_return": float(fold_metrics["total_return"]),
                    "elapsed_sec": float(fold_elapsed_sec),
                },
            )

        metrics_agg, val_score = _build_metrics_payload_from_folds(metrics_by_fold)
        val_sharpe = float(metrics_agg["val_sharpe_mean"])
        total_return = float(metrics_agg["total_return_mean"])
        if skip_deploy_train:
            if last_fold_model is None:
                raise RuntimeError("Expected at least one fold model before deploy skip path.")
            model = last_fold_model
            deploy_trained = False
            print(
                "MATRIX_DEPLOY_TRAIN_SKIPPED "
                f"idx={trial_label} "
                "reason=pilot_stage",
                flush=True,
            )
        else:
            deploy_env_kwargs = dict(train_env_base_kwargs)
            deploy_env_kwargs["episode_end_date"] = validation_folds[-1]["val_end"]
            deploy_started_at = time.perf_counter()
            print(
                "MATRIX_DEPLOY_TRAIN_START "
                f"idx={trial_label} "
                f"train_end={validation_folds[-1]['val_end']} "
                f"seed={seed + 999_001}",
                flush=True,
            )
            model, _ = _train_sac_model(
                train_env_kwargs=deploy_env_kwargs,
                train_seed=seed + 999_001,
                phase_tag="deploy_train",
            )
            deploy_trained = True
            print(
                "MATRIX_DEPLOY_TRAIN_DONE "
                f"idx={trial_label} "
                f"elapsed_sec={time.perf_counter() - deploy_started_at:.2f}",
                flush=True,
            )
    else:
        model, _ = _train_sac_model(
            train_env_kwargs=train_env_base_kwargs,
            train_seed=seed,
            phase_tag="single_train",
        )
        eval_policy = load_policy("sac", checkpoint_path=None, meta={"model": model})
        metrics_by_fold, metrics_agg, val_score = _evaluate_policy_with_validation_folds(
            eval_policy,
            env_kwargs=env_kwargs,
            seed=seed + 17,
            validation_folds=validation_folds,
        )
        val_sharpe = float(metrics_agg["val_sharpe_mean"])
        total_return = float(metrics_agg["total_return_mean"])
        deploy_trained = True

    checkpoint_path = run_dir / "checkpoints" / f"{variant.signature}_seed{seed}_ls{logit_scale:g}_cs{cash_scale:g}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_started_at = time.perf_counter()
    torch.save(
        {
            "policy_state_dict": model.policy.state_dict(),
            "seed": seed,
            "variant": variant.signature,
            "logit_scale": logit_scale,
            "cash_scale": cash_scale,
            "val_sharpe": val_sharpe,
            "total_return": total_return,
            "metrics_by_fold": metrics_by_fold,
            "metrics_agg": metrics_agg,
            "val_score": val_score,
            "deploy_trained": bool(deploy_trained),
        },
        checkpoint_path,
    )
    _append_timing_event(
        run_dir,
        {
            "event": "phase2_checkpoint_save",
            "trial_label": trial_label,
            "variant": variant.signature,
            "seed": int(seed),
            "logit_scale": float(logit_scale),
            "cash_scale": float(cash_scale),
            "elapsed_sec": float(time.perf_counter() - checkpoint_started_at),
            "checkpoint_path": str(checkpoint_path),
        },
    )
    _append_timing_event(
        run_dir,
        {
            "event": "phase2_trial_done",
            "trial_label": trial_label,
            "variant": variant.signature,
            "seed": int(seed),
            "logit_scale": float(logit_scale),
            "cash_scale": float(cash_scale),
            "stage": stage,
            "val_sharpe": float(val_sharpe),
            "total_return": float(total_return),
            "deploy_trained": int(bool(deploy_trained)),
            "elapsed_sec": float(time.perf_counter() - trial_started_at),
        },
    )
    return MatrixTrialResult(
        variant=variant,
        seed=seed,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        val_sharpe=val_sharpe,
        total_return=total_return,
        checkpoint_path=checkpoint_path,
        metrics_by_fold=metrics_by_fold,
        metrics_agg=metrics_agg,
        val_score=val_score,
        deploy_trained=bool(deploy_trained),
    )


def run_matrix_18_sac(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)

    env_cfg = dict(config.get("env", {}))
    model_cfg = dict(config.get("model", {}))
    rl_cfg = dict(config.get("rl", {}))
    matrix_cfg = dict(config.get("matrix", {}))
    run_cfg = dict(config.get("run", {}))
    runtime_mode = "SMOKE" if dry_run or bool(env_cfg.get("use_tiny_data", False)) else "REAL"
    _assert_real_k_train_locked_to_15(
        stage_name="Phase2 matrix_18_sac",
        runtime_mode=runtime_mode,
        env_cfg=env_cfg,
    )
    cv_folds_path, validation_folds = _resolve_validation_folds(
        matrix_cfg,
        runtime_mode=runtime_mode,
        stage_name="Phase2 matrix_18_sac",
    )

    variants = build_matrix_variants()
    seed_grid = [seed] if dry_run else [int(v) for v in matrix_cfg.get("seeds", [seed])]
    logit_scales = [float(v) for v in matrix_cfg.get("logit_scales", [1.0, 5.0, 15.0])]
    cash_scales = [float(v) for v in matrix_cfg.get("cash_scales", [1.0])]
    trial_grid = build_matrix_trial_grid(
        variants,
        seeds=seed_grid,
        logit_scales=logit_scales,
        cash_scales=cash_scales,
    )
    reduction_cfg = dict(matrix_cfg.get("reduction", {}))
    reduction_enabled = (
        runtime_mode == "REAL"
        and _resolve_bool_flag(
            reduction_cfg.get("enabled", False),
            stage_name="matrix_18_sac",
            field_name="matrix.reduction.enabled",
            default=False,
        )
    )
    pilot_variant_signature = str(reduction_cfg.get("pilot_variant", "TCN-None-EntmaxOnly"))
    pilot_cash_scale = float(reduction_cfg.get("pilot_cash_scale", cash_scales[0]))
    final_seed = int(reduction_cfg.get("final_seed", seed_grid[0]))
    final_cash_scale = float(reduction_cfg.get("final_cash_scale", pilot_cash_scale))

    pilot_variant = None
    pilot_grid: list[tuple[MatrixVariant, int, float, float]] = []
    planned_trials = len(trial_grid)
    phase2_deploy_train_enabled = _resolve_bool_flag(
        rl_cfg.get("phase2_deploy_train_enabled", False),
        stage_name="matrix_18_sac",
        field_name="phase2_deploy_train_enabled",
        default=False,
    )
    parallel_trial_workers = _resolve_parallel_trial_workers(
        matrix_cfg=matrix_cfg,
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
    )
    pilot_parallel_workers = _resolve_stage_parallel_trial_workers(
        matrix_cfg=matrix_cfg,
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
        stage_name="pilot",
        default_workers=parallel_trial_workers,
    )
    matrix_parallel_workers = _resolve_stage_parallel_trial_workers(
        matrix_cfg=matrix_cfg,
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
        stage_name="matrix",
        default_workers=parallel_trial_workers,
    )
    full_grid_parallel_workers = _resolve_stage_parallel_trial_workers(
        matrix_cfg=matrix_cfg,
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
        stage_name="full_grid",
        default_workers=parallel_trial_workers,
    )
    if reduction_enabled:
        variants_by_signature = {item.signature: item for item in variants}
        pilot_variant = variants_by_signature.get(pilot_variant_signature)
        if pilot_variant is None:
            known_signatures = sorted(variants_by_signature)
            raise ValueError(
                "matrix.reduction.pilot_variant is not part of the official 18-group roster: "
                f"{pilot_variant_signature}. Known variants={known_signatures}",
            )
        pilot_grid = [
            (pilot_variant, int(seed_item), float(logit_scale_item), float(pilot_cash_scale))
            for seed_item in seed_grid
            for logit_scale_item in logit_scales
        ]
        planned_trials = len(pilot_grid) + len(variants)
    print(
        "MATRIX_RUN_START "
        f"runtime_mode={runtime_mode} "
        f"trials={planned_trials} "
        f"variants={len(variants)} "
        f"seeds={seed_grid} "
        f"logit_scales={logit_scales} "
        f"cash_scales={cash_scales} "
        f"folds={len(validation_folds)} "
        f"parallel_trials={parallel_trial_workers} "
        f"parallel_trials_pilot={pilot_parallel_workers} "
        f"parallel_trials_matrix={matrix_parallel_workers} "
        f"parallel_trials_full_grid={full_grid_parallel_workers} "
        f"phase2_deploy_train_enabled={int(phase2_deploy_train_enabled)} "
        f"reduction_enabled={reduction_enabled}",
        flush=True,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/matrix")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    data_version = str(run_cfg.get("data_version", "tiny_synth_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="matrix_3x3x2_sac",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
    )

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="matrix_18_sac_",
    )

    all_results: list[MatrixTrialResult] = []
    pilot_stage_results: list[MatrixTrialResult] = []
    matrix_stage_results: list[MatrixTrialResult] = []
    reduction_details: dict[str, Any] | None = None
    try:
        if reduction_enabled:
            trial_counter = 0
            pilot_results: list[MatrixTrialResult] = []

            assert pilot_variant is not None
            print(
                "MATRIX_REDUCTION_STAGE "
                "stage=pilot_logit_selection "
                f"pilot_variant={pilot_variant.signature} "
                f"pilot_trials={len(pilot_grid)} "
                f"pilot_cash_scale={pilot_cash_scale:.2f}",
                flush=True,
            )
            pilot_tasks: list[MatrixTrialTask] = []
            for variant, trial_seed, logit_scale, cash_scale in pilot_grid:
                trial_counter += 1
                pilot_tasks.append(
                    MatrixTrialTask(
                        trial_index=trial_counter,
                        trial_total=planned_trials,
                        variant=variant,
                        seed=int(trial_seed),
                        logit_scale=float(logit_scale),
                        cash_scale=float(cash_scale),
                        stage="pilot",
                    ),
                )
            pilot_results = _run_matrix_trial_tasks(
                tasks=pilot_tasks,
                parallel_workers=pilot_parallel_workers,
                validation_folds=validation_folds,
                env_cfg=env_cfg,
                model_cfg=model_cfg,
                rl_cfg=rl_cfg,
                tiny_paths=tiny_paths,
                run_dir=run_dir,
                dry_run=dry_run,
            )
            pilot_stage_results = list(pilot_results)
            all_results.extend(pilot_results)

            pilot_logit_summary = _summarize_logit_pilot_results(pilot_results)
            selected_logit_scale = _select_best_logit_scale_from_summary(pilot_logit_summary)
            print(
                "MATRIX_REDUCTION_PICK "
                f"selected_logit_scale={selected_logit_scale:.2f} "
                f"final_seed={final_seed} "
                f"final_cash_scale={final_cash_scale:.2f}",
                flush=True,
            )

            for entry in pilot_logit_summary:
                print(
                    "MATRIX_REDUCTION_LOGIT "
                    f"logit_scale={float(entry['logit_scale']):.2f} "
                    f"n_trials={int(entry['n_trials'])} "
                    f"n_seeds={int(entry['n_unique_seeds'])} "
                    f"val_sharpe_mean={float(entry['val_sharpe_mean']):.6f} "
                    f"total_return_mean={float(entry['total_return_mean']):.6f}",
                    flush=True,
                )

            print(
                "MATRIX_REDUCTION_STAGE "
                "stage=matrix_full_single_seed "
                f"variants={len(variants)} "
                f"final_seed={final_seed} "
                f"selected_logit_scale={selected_logit_scale:.2f} "
                f"final_cash_scale={final_cash_scale:.2f}",
                flush=True,
            )

            matrix_tasks: list[MatrixTrialTask] = []
            for variant in variants:
                trial_counter += 1
                matrix_tasks.append(
                    MatrixTrialTask(
                        trial_index=trial_counter,
                        trial_total=planned_trials,
                        variant=variant,
                        seed=int(final_seed),
                        logit_scale=float(selected_logit_scale),
                        cash_scale=float(final_cash_scale),
                        stage="matrix",
                    ),
                )
            matrix_results = _run_matrix_trial_tasks(
                tasks=matrix_tasks,
                parallel_workers=matrix_parallel_workers,
                validation_folds=validation_folds,
                env_cfg=env_cfg,
                model_cfg=model_cfg,
                rl_cfg=rl_cfg,
                tiny_paths=tiny_paths,
                run_dir=run_dir,
                dry_run=dry_run,
            )
            matrix_stage_results = list(matrix_results)
            all_results.extend(matrix_results)

            reduction_details = {
                "enabled": True,
                "pilot_variant": pilot_variant.signature,
                "pilot_trial_count": len(pilot_grid),
                "pilot_cash_scale": float(pilot_cash_scale),
                "pilot_logit_summary": pilot_logit_summary,
                "selected_logit_scale": float(selected_logit_scale),
                "final_seed": int(final_seed),
                "final_cash_scale": float(final_cash_scale),
                "final_variant_count": len(variants),
                "reused_trial_count": 0,
                "matrix_reuse_enabled": False,
                "phase2_deploy_train_enabled": bool(phase2_deploy_train_enabled),
            }
        else:
            full_grid_tasks: list[MatrixTrialTask] = []
            for index, (variant, trial_seed, logit_scale, cash_scale) in enumerate(trial_grid, start=1):
                full_grid_tasks.append(
                    MatrixTrialTask(
                        trial_index=index,
                        trial_total=len(trial_grid),
                        variant=variant,
                        seed=int(trial_seed),
                        logit_scale=float(logit_scale),
                        cash_scale=float(cash_scale),
                        stage=None,
                    ),
                )
            full_grid_results = _run_matrix_trial_tasks(
                tasks=full_grid_tasks,
                parallel_workers=full_grid_parallel_workers,
                validation_folds=validation_folds,
                env_cfg=env_cfg,
                model_cfg=model_cfg,
                rl_cfg=rl_cfg,
                tiny_paths=tiny_paths,
                run_dir=run_dir,
                dry_run=dry_run,
            )
            matrix_stage_results = list(full_grid_results)
            all_results.extend(full_grid_results)
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    if not all_results:
        raise RuntimeError("Matrix run did not produce any trial results.")
    if not matrix_stage_results:
        raise RuntimeError("Matrix run did not produce matrix-stage results.")

    # In reduction mode, pilot serves only logit-scale selection and is excluded from matrix ranking.
    ranking_results = matrix_stage_results

    by_variant: dict[str, MatrixTrialResult] = {}
    for result in ranking_results:
        signature = result.variant.signature
        current = by_variant.get(signature)
        if current is None or result.val_sharpe > current.val_sharpe:
            by_variant[signature] = result

    best_overall = max(ranking_results, key=lambda x: x.val_sharpe)
    alignment_registry = _load_model_alignment_registry()
    leaderboard = [
        _with_report_identity(
            _build_phase2_matrix_leaderboard_row_payload(
                item=item,
                checkpoint_path=str(item.checkpoint_path),
            ),
            manifest=manifest,
            algorithm="sac",
            variant=item.variant,
            alignment_registry=alignment_registry,
        )
        for item in sorted(by_variant.values(), key=lambda x: x.val_sharpe, reverse=True)
    ]

    phase2_search_profile = {
        "name": str(matrix_cfg.get("search_profile_name", "default")),
        "objective": str(
            matrix_cfg.get(
                "search_profile_objective",
                "Phase-2 ranking throughput with acceptable ordering stability",
            ),
        ),
        "tradeoff_note": str(
            matrix_cfg.get(
                "search_profile_tradeoff",
                "Lighter widths / critic setup may alter fine-grained ranking; "
                "Phase3+ retrains from its own configs.",
            ),
        ),
        "rl": {
            "net_arch": [int(v) for v in rl_cfg.get("net_arch", [128, 128])],
            "sac_n_critics": int(rl_cfg.get("sac_n_critics", rl_cfg.get("n_critics", 2))),
            "total_timesteps": int(
                rl_cfg.get("dry_run_timesteps", 48)
                if dry_run
                else rl_cfg.get("total_timesteps", 20_000),
            ),
            "train_freq": int(rl_cfg.get("train_freq", 1)),
            "gradient_steps": int(rl_cfg.get("gradient_steps", 1)),
        },
        "model": {
            "tcn_channels": [int(v) for v in dict(model_cfg.get("tcn", {})).get("channels", [32, 32, 32, 32])],
            "mamba_d_model": int(
                dict(dict(model_cfg.get("mamba", {})).get("mamba_ssm", {})).get("d_model", 64),
            ),
            "patchtst_d_model": int(dict(model_cfg.get("patchtst", {})).get("d_model", 64)),
        },
    }

    report_payload = _build_phase2_matrix_report_payload(
        manifest=manifest,
        dry_run=bool(dry_run),
        report_runtime=_build_report_runtime_metadata(manifest=manifest),
        alignment_registry_path=str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH)),
        n_variants=len(variants),
        n_trials=len(ranking_results),
        n_trials_total=len(all_results),
        n_trials_pilot=len(pilot_stage_results),
        n_trials_matrix_stage=len(matrix_stage_results),
        cv_folds_path=cv_folds_path,
        validation_folds=validation_folds,
        seeds=seed_grid,
        logit_scales=logit_scales,
        cash_scales=cash_scales,
        planned_trials=planned_trials,
        executed_trials=len(ranking_results),
        executed_trials_total=len(all_results),
        executed_trials_pilot=len(pilot_stage_results),
        executed_trials_matrix_stage=len(matrix_stage_results),
        parallel_trials=int(parallel_trial_workers),
        parallel_trials_pilot=int(pilot_parallel_workers),
        parallel_trials_matrix=int(matrix_parallel_workers),
        parallel_trials_full_grid=int(full_grid_parallel_workers),
        phase2_deploy_train_enabled=bool(phase2_deploy_train_enabled),
        reduction_enabled=bool(reduction_enabled),
        reduction_details=reduction_details,
        phase2_search_profile=phase2_search_profile,
        best_overall=_build_phase2_matrix_best_overall_payload(
            item=best_overall,
            checkpoint_path=str(best_overall.checkpoint_path),
        ),
        leaderboard=leaderboard,
    )
    report_payload["best_overall"] = _with_report_identity(
        dict(report_payload["best_overall"]),
        manifest=manifest,
        algorithm="sac",
        variant=best_overall.variant,
        alignment_registry=alignment_registry,
    )

    report_path = run_dir / "matrix_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    for signature in sorted(by_variant):
        item = by_variant[signature]
        print(
            "MATRIX_BEST "
            f"variant={signature} "
            f"seed={item.seed} "
            f"logit_scale={item.logit_scale:.2f} "
            f"cash_scale={item.cash_scale:.2f} "
            f"val_sharpe={item.val_sharpe:.6f}",
            flush=True,
        )
    print(
        "MATRIX_DONE "
        f"trials={len(ranking_results)} "
        f"trials_total={len(all_results)} "
        f"best_variant={best_overall.variant.signature} "
        f"val_sharpe={best_overall.val_sharpe:.6f} "
        f"reduction_mode={'two_stage_reduction' if reduction_enabled else 'full_grid'} "
        f"report={report_path}",
        flush=True,
    )
    write_experiment_run_metadata(
        PROJECT_ROOT,
        phase="phase2",
        run_id=run_id,
        payload={
            "workflow": "matrix_screening",
            "status": "completed",
            "dry_run": bool(dry_run),
            "run_mode": str(manifest.get("run_mode", "")),
            "run_dir": str(run_dir),
            "primary_legacy_root": str(run_dir),
            "primary_report_path": str(report_path),
            "manifest_path": str(manifest_path),
            "lineage_anchors": {
                "best_variant": str(best_overall.variant.signature),
                "best_checkpoint_path": str(best_overall.checkpoint_path),
            },
        },
    )
    write_experiment_phase_index(
        PROJECT_ROOT,
        phase="phase2",
        payload={
            "current_stage": "matrix_screening",
            "matrix_run_dir": str(run_dir),
            "matrix_report_path": str(report_path),
            "manifest_path": str(manifest_path),
        },
    )


def _resolve_matrix_report_path(promotion_cfg: dict[str, Any]) -> Path:
    return _phase4_resolve_matrix_report_path(PROJECT_ROOT, promotion_cfg)


def _parse_variant_signature(signature: str) -> tuple[str, str, str]:
    from src.pipeline.model_runtime_helpers import (
        _parse_variant_signature as _parse_variant_signature_impl,
    )

    return _parse_variant_signature_impl(signature)


def run_extract_baseline_models(config: dict[str, Any], *, dry_run: bool) -> None:
    promotion_cfg = dict(config.get("promotion", {}))
    hard_filters = _load_promotion_hard_filters(promotion_cfg)

    report_path = _resolve_matrix_report_path(promotion_cfg)
    with report_path.open("r", encoding="utf-8") as fp:
        matrix_report = json.load(fp)
    source_manifest = dict(matrix_report.get("manifest", {}))
    source_run_mode = str(source_manifest.get("run_mode", "SMOKE")).strip().upper()
    if source_run_mode not in {"SMOKE", "REAL"}:
        source_run_mode = "SMOKE"

    leaderboard_raw = list(matrix_report.get("leaderboard", []))
    if not leaderboard_raw:
        raise RuntimeError(f"Matrix report has empty leaderboard: {report_path}")

    leaderboard = sorted(
        leaderboard_raw,
        key=lambda x: float(x.get("val_sharpe", float("-inf"))),
        reverse=True,
    )

    required_variants = build_matrix_variants()
    required_signatures = [variant.signature for variant in required_variants]
    required_signature_set = set(required_signatures)

    selected_by_variant: dict[str, dict[str, Any]] = {}
    for item in leaderboard:
        signature = str(item["variant"])
        if signature in selected_by_variant:
            continue
        if signature not in required_signature_set:
            raise RuntimeError(
                "Matrix report contains variant outside the official 18-group roster: "
                f"{signature}",
            )
        temporal, mixer, execution_mapping = _parse_variant_signature(signature)

        val_sharpe = float(item.get("val_sharpe", float("-inf")))
        total_return = float(item.get("total_return", float("-inf")))

        checkpoint_path = _normalize_checkpoint_path(item["checkpoint_path"])
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint missing for {signature}: {checkpoint_path}")

        selected_by_variant[signature] = {
            "group_key": signature,
            "group_rank": 1,
            "variant": signature,
            "temporal": temporal,
            "mixer": mixer,
            "execution_mapping": execution_mapping,
            "seed": int(item["seed"]),
            "logit_scale": float(item["logit_scale"]),
            "cash_scale": float(item["cash_scale"]),
            "val_sharpe": val_sharpe,
            "total_return": total_return,
            "checkpoint_path": checkpoint_path,
        }

    missing_signatures = [sig for sig in required_signatures if sig not in selected_by_variant]
    if missing_signatures:
        raise RuntimeError(
            "Baseline archiving requires all 18 matrix variants; missing variants: "
            f"{missing_signatures}",
        )
    selected = [selected_by_variant[sig] for sig in required_signatures]

    output_dir = Path(promotion_cfg.get("output_dir", "baseline_models"))
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    promoted_records: list[dict[str, Any]] = []
    for item in selected:
        destination_name = f"{item['temporal']}_{item['mixer']}_{item['execution_mapping']}_SAC_base.pth"
        destination_path = output_dir / destination_name

        if not dry_run:
            shutil.copy2(item["checkpoint_path"], destination_path)
            if not destination_path.exists():
                raise FileNotFoundError(f"Baseline checkpoint copy failed: {destination_path}")

        promoted_records.append(
            _build_phase2_baseline_promotion_record(
                item=item,
                destination_path=str(destination_path),
            ),
        )
        print(
            "BASELINE_PROMOTE "
            f"group={item['group_key']} "
            f"rank={item['group_rank']} "
            f"variant={item['variant']} "
            f"val_sharpe={item['val_sharpe']:.6f} "
            f"dst={destination_path}",
        )

    baseline_run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    source_seed = int(source_manifest.get("seed", config.get("seed", 20260303)))
    source_data_version = str(source_manifest.get("data_version", "unknown"))
    source_fee_schedule_id = str(source_manifest.get("fee_schedule_id", "unknown"))
    source_run_mode_raw = source_manifest.get("run_mode")
    manifest = _build_run_manifest(
        run_id=baseline_run_id,
        seed=source_seed,
        data_version=source_data_version,
        model_signature="phase3_extract_baseline_models",
        fee_schedule_id=source_fee_schedule_id,
        config=config,
        dry_run=dry_run,
        start_date=source_manifest.get("start_date"),
        end_date=source_manifest.get("end_date"),
        lookback=source_manifest.get("lookback"),
        trading_days_per_year=source_manifest.get("trading_days_per_year"),
        run_mode=None if source_run_mode_raw is None else str(source_run_mode_raw),
    )

    report = _build_phase2_baseline_promotion_report(
        manifest=manifest,
        source_matrix_report=str(report_path),
        dry_run=bool(dry_run),
        required_variants=required_signatures,
        hard_filters_payload=_hard_filter_rule_payload(hard_filters),
        promoted_records=promoted_records,
    )
    report_path = output_dir / "baseline_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=True, indent=2)

    print(
        "BASELINE_DONE "
        f"selected={len(promoted_records)} "
        "group_by=variant "
        f"output={output_dir} "
        f"report={report_path}",
    )
    if not dry_run:
        active_baseline_payload = _build_phase3_active_baseline_payload(
            baseline_report=report,
            source_baseline_report=report_path,
        )
        active_state_paths = write_phase3_active_baseline_state(
            PROJECT_ROOT,
            payload=active_baseline_payload,
            compatibility_legacy_copy=True,
        )
        sync_promoted_artifact_metadata(
            PROJECT_ROOT,
            category="phase2_baselines",
            canonical_role="phase2_baselines_current",
            canonical_report_path=str(report_path),
            legacy_payload_root=str(output_dir),
            payload_summary={
                "generated_at_utc": report.get("generated_at_utc"),
                "manifest_run_id": dict(report.get("manifest", {})).get("run_id"),
                "manifest_model_signature": dict(report.get("manifest", {})).get("model_signature"),
                "manifest_run_mode": dict(report.get("manifest", {})).get("run_mode"),
                "selected_models_count": len(report.get("selected_models", []) or []),
            },
            source_lineage={
                "source_matrix_report": report.get("source_matrix_report"),
                "phase3_active_state_path": str(active_state_paths["canonical_state_path"]),
            },
            notes=[
                "Canonical metadata now lives under artifacts/promoted/phase2_baselines/current/.",
                "Payload checkpoints remain under baseline_models/ for compatibility.",
            ],
        )
        write_experiment_phase_index(
            PROJECT_ROOT,
            phase="phase2",
            payload={
                "current_stage": "baseline_promotion",
                "source_run_dir": str(Path(str(report.get("source_matrix_report", report_path))).parent),
                "promoted_report_path": str(report_path),
                "active_runtime_state_path": str(active_state_paths["canonical_state_path"]),
            },
        )
        write_experiment_run_metadata(
            PROJECT_ROOT,
            phase="phase2",
            run_id=str(dict(report.get("manifest", {})).get("run_id", "unknown")),
            payload={
                "workflow": "baseline_promotion",
                "status": "completed",
                "dry_run": bool(dry_run),
                "run_mode": str(dict(report.get("manifest", {})).get("run_mode", "")),
                "primary_legacy_root": str(output_dir),
                "primary_report_path": str(report_path),
                "promoted_artifact_path": str(report_path),
                "lineage_anchors": {
                    "source_matrix_report": report.get("source_matrix_report"),
                    "active_runtime_state_path": str(active_state_paths["canonical_state_path"]),
                },
            },
        )


def _resolve_phase3_active_baseline_selection_defaults() -> tuple[int, bool]:
    from src.pipeline.phase3.promotion_helpers import (
        _resolve_phase3_active_baseline_selection_defaults as _resolve_phase3_active_baseline_selection_defaults_impl,
    )

    return _resolve_phase3_active_baseline_selection_defaults_impl()


def _build_phase3_active_baseline_payload(
    *,
    baseline_report: dict[str, Any],
    source_baseline_report: Path,
) -> dict[str, Any]:
    from src.pipeline.phase3.runtime_payloads import (
        _build_phase3_active_baseline_payload as _build_phase3_active_baseline_payload_impl,
    )

    return _build_phase3_active_baseline_payload_impl(
        baseline_report=baseline_report,
        source_baseline_report=source_baseline_report,
    )


def _resolve_baseline_report_path(auto_cfg: dict[str, Any]) -> Path:
    return resolve_phase3_active_baseline_report_path(
        PROJECT_ROOT,
        auto_cfg.get("baseline_report_path"),
    )


def _resolve_best_models_report_path(input_cfg: dict[str, Any]) -> Path:
    from src.pipeline.phase4.profile_loading import (
        _resolve_best_models_report_path as _resolve_best_models_report_path_impl,
    )

    return _resolve_best_models_report_path_impl(input_cfg)


def _parse_rl_candidate_group(
    raw_group: Any,
    *,
    group_name: str,
) -> list[dict[str, str]]:
    entries = _as_list(raw_group)
    if not entries:
        raise ValueError(f"RL candidate group is empty: {group_name}")

    parsed: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw_entry in entries:
        if isinstance(raw_entry, dict):
            key_raw = raw_entry.get("key")
            status_raw = raw_entry.get("status", "implemented")
        else:
            key_raw = raw_entry
            status_raw = "implemented"
        if key_raw is None:
            raise ValueError(f"RL candidate entry missing key in group: {group_name}")

        key = _normalize_algorithm_name(str(key_raw))
        status = str(status_raw).strip().lower()
        if not key:
            raise ValueError(f"RL candidate key must be non-empty in group: {group_name}")
        if not status:
            raise ValueError(f"RL candidate status must be non-empty in group: {group_name}")
        if key in seen:
            continue
        seen.add(key)
        parsed.append({"key": key, "status": status})

    if not parsed:
        raise ValueError(f"No valid RL candidates parsed for group: {group_name}")
    return parsed


def _load_phase3_rl_candidates(auto_cfg: dict[str, Any]) -> dict[str, Any]:
    candidate_config_path = _resolve_project_path(
        str(auto_cfg.get("rl_candidates_path", "conf/exec/rl_candidates.yaml")),
    )
    candidate_cfg = _load_config(candidate_config_path)

    diffusion_candidates = _parse_rl_candidate_group(
        candidate_cfg.get("diffusion_candidates"),
        group_name="diffusion_candidates",
    )
    non_diffusion_candidates = _parse_rl_candidate_group(
        candidate_cfg.get("non_diffusion_candidates"),
        group_name="non_diffusion_candidates",
    )

    enabled_statuses_raw = candidate_cfg.get("enabled_statuses", ["implemented"])
    enabled_statuses = {
        str(item).strip().lower()
        for item in _as_list(enabled_statuses_raw)
        if str(item).strip()
    }
    if not enabled_statuses:
        raise ValueError("RL candidate config must define at least one enabled_statuses item.")

    enabled_diffusion = [
        item["key"] for item in diffusion_candidates if item["status"] in enabled_statuses
    ]
    enabled_non_diffusion = [
        item["key"] for item in non_diffusion_candidates if item["status"] in enabled_statuses
    ]
    enabled_algorithms = enabled_diffusion + enabled_non_diffusion
    if not enabled_algorithms:
        raise RuntimeError(
            "No Phase3 algorithms enabled by conf/exec/rl_candidates.yaml (check enabled_statuses).",
        )

    return {
        "config_path": str(candidate_config_path),
        "enabled_statuses": sorted(enabled_statuses),
        "diffusion_candidates": diffusion_candidates,
        "non_diffusion_candidates": non_diffusion_candidates,
        "enabled_diffusion": enabled_diffusion,
        "enabled_non_diffusion": enabled_non_diffusion,
        "enabled_algorithms": enabled_algorithms,
    }


def _normalize_algorithm_name(name: str) -> str:
    from src.pipeline.model_runtime_helpers import (
        _normalize_algorithm_name as _normalize_algorithm_name_impl,
    )

    return _normalize_algorithm_name_impl(name)


def _infer_temporal_output_dim(
    temporal: str,
    *,
    temporal_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
) -> int:
    if temporal == "TCN":
        if "channel_width" in temporal_cfg:
            return int(temporal_cfg["channel_width"])
        tcn_cfg = dict(model_cfg.get("tcn", {}))
        channels = list(tcn_cfg.get("channels", [32]))
        return int(channels[-1])
    if temporal == "Mamba":
        if "d_model" in temporal_cfg:
            return int(temporal_cfg["d_model"])
        mamba_cfg = dict(model_cfg.get("mamba", {}))
        impl_raw = str(mamba_cfg.get("encoder_impl", "mamba_ssm")).strip().lower()
        impl_key = {
            "mamba": "mamba_ssm",
            "gru": "fallback_gru",
            "gated_conv_gru": "fallback_gru",
        }.get(impl_raw, impl_raw)
        nested = mamba_cfg.get(impl_key, {})
        if isinstance(nested, dict) and "d_model" in nested:
            return int(nested["d_model"])
        return int(mamba_cfg.get("d_model", 64))
    if temporal == "PatchTST":
        if "d_model" in temporal_cfg:
            return int(temporal_cfg["d_model"])
        return int(dict(model_cfg.get("patchtst", {})).get("d_model", 64))
    raise ValueError(f"Unsupported temporal encoder: {temporal}")


def _build_temporal_trial_space(
    temporal: str,
    *,
    search_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    if temporal == "TCN":
        tcn_cfg = dict(search_cfg.get("tcn", {}))
        kernel_sizes = [int(v) for v in tcn_cfg.get("kernel_size", [2, 3, 5])]
        num_layers = [int(v) for v in tcn_cfg.get("num_layers", [4, 5, 6, 7, 8])]
        channels = [int(v) for v in tcn_cfg.get("channels", [32, 64, 128])]
        dropouts = [float(v) for v in tcn_cfg.get("dropout", [0.05, 0.15, 0.25])]
        return [
            {
                "kernel_size": kernel_size,
                "num_layers": depth,
                "channel_width": channel,
                "dropout": dropout,
            }
            for kernel_size, depth, channel, dropout in itertools.product(
                kernel_sizes,
                num_layers,
                channels,
                dropouts,
            )
        ]
    if temporal == "Mamba":
        mamba_cfg = dict(search_cfg.get("mamba", {}))
        d_models = [int(v) for v in mamba_cfg.get("d_model", [64, 128, 256])]
        d_convs = [int(v) for v in mamba_cfg.get("d_conv", [2, 4])]
        n_layers = [int(v) for v in mamba_cfg.get("n_layers", [2, 4, 6, 8])]
        dropouts = [float(v) for v in mamba_cfg.get("dropout", [0.05, 0.15, 0.25])]
        return [
            {
                "d_model": d_model,
                "d_conv": d_conv,
                "n_layers": depth,
                "dropout": dropout,
            }
            for d_model, d_conv, depth, dropout in itertools.product(
                d_models,
                d_convs,
                n_layers,
                dropouts,
            )
        ]
    if temporal == "PatchTST":
        patch_cfg = dict(search_cfg.get("patchtst", {}))
        patch_lens = [int(v) for v in patch_cfg.get("patch_len", [8, 16, 32])]
        stride_ratios = [float(v) for v in patch_cfg.get("stride_ratio", [0.25, 0.5, 1.0])]
        d_models = [int(v) for v in patch_cfg.get("d_model", [64, 128, 256])]
        num_layers = [
            int(v)
            for v in patch_cfg.get(
                "n_layers",
                patch_cfg.get("num_layers", [2, 3, 4]),
            )
        ]
        attn_dropouts = [
            float(v)
            for v in patch_cfg.get(
                "attn_dropout",
                patch_cfg.get("dropout", [0.05, 0.15, 0.25]),
            )
        ]
        fc_dropouts = [
            float(v)
            for v in patch_cfg.get(
                "fc_dropout",
                patch_cfg.get("head_dropout", patch_cfg.get("dropout", [0.05, 0.15, 0.25])),
            )
        ]
        d_ff_ratios = [float(v) for v in _as_list(patch_cfg.get("d_ff_ratio", [4.0]))]
        norm_types = [str(v) for v in _as_list(patch_cfg.get("norm_type", ["layernorm"]))]
        norm_first_values = [bool(v) for v in _as_list(patch_cfg.get("norm_first", [True]))]
        pooling_values = [str(v) for v in _as_list(patch_cfg.get("pooling_strategy", ["cls"]))]
        revin_enabled_values = [bool(v) for v in _as_list(patch_cfg.get("revin_enabled", [True]))]
        revin_affine_values = [bool(v) for v in _as_list(patch_cfg.get("revin_affine", [True]))]
        revin_eps_values = [float(v) for v in _as_list(patch_cfg.get("revin_eps", [1e-5]))]
        default_heads_map = {64: [4, 8], 128: [8, 16], 256: [8, 16]}
        raw_heads_map = patch_cfg.get("n_heads_by_d_model", default_heads_map)
        heads_map: dict[int, list[int]] = {}
        for key, value in dict(raw_heads_map).items():
            d_model = int(key)
            if isinstance(value, (list, tuple)):
                heads_map[d_model] = [int(v) for v in value]
            else:
                heads_map[d_model] = [int(value)]

        combos: list[dict[str, Any]] = []
        for (
            patch_len,
            ratio,
            d_model,
            depth,
            attn_dropout,
            fc_dropout,
            d_ff_ratio,
            norm_type,
            norm_first,
            pooling_strategy,
            revin_enabled,
            revin_affine,
            revin_eps,
        ) in itertools.product(
            patch_lens,
            stride_ratios,
            d_models,
            num_layers,
            attn_dropouts,
            fc_dropouts,
            d_ff_ratios,
            norm_types,
            norm_first_values,
            pooling_values,
            revin_enabled_values,
            revin_affine_values,
            revin_eps_values,
        ):
            stride = max(1, int(round(patch_len * ratio)))
            head_choices = heads_map.get(d_model, [h for h in (4, 8, 16) if d_model % h == 0])
            for n_heads in head_choices:
                if n_heads < 1 or d_model % int(n_heads) != 0:
                    continue
                combos.append(
                    {
                        "patch_len": patch_len,
                        "stride": stride,
                        "d_model": d_model,
                        "n_heads": int(n_heads),
                        "num_layers": depth,
                        "n_layers": depth,
                        "dropout": float(attn_dropout),
                        "attn_dropout": float(attn_dropout),
                        "fc_dropout": float(fc_dropout),
                        "d_ff_ratio": float(d_ff_ratio),
                        "norm_type": str(norm_type),
                        "norm_first": bool(norm_first),
                        "pooling_strategy": str(pooling_strategy),
                        "revin_enabled": bool(revin_enabled),
                        "revin_affine": bool(revin_affine),
                        "revin_eps": float(revin_eps),
                    },
                )
        return combos
    raise ValueError(f"Unsupported temporal encoder: {temporal}")


def _build_mixer_trial_space(
    mixer: str,
    *,
    d_model: int,
    search_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    if mixer == "None":
        return [{}]
    if mixer == "Attn":
        mixer_cfg = dict(search_cfg.get("mixer_attn", {}))
        n_heads_cfg = mixer_cfg.get("n_heads")
        if n_heads_cfg is None:
            n_heads = [h for h in (4, 8, 16) if d_model % h == 0]
            if not n_heads:
                n_heads = [1]
        else:
            if isinstance(n_heads_cfg, (list, tuple)):
                n_heads = [int(v) for v in n_heads_cfg]
            else:
                n_heads = [int(n_heads_cfg)]
            n_heads = [h for h in n_heads if h >= 1 and d_model % h == 0]
            if not n_heads:
                n_heads = [1]

        num_layers = [int(v) for v in mixer_cfg.get("num_layers", [1, 2, 3])]
        dropouts = [float(v) for v in mixer_cfg.get("dropout", [0.0, 0.1, 0.2])]
        return [
            {"n_heads": head, "num_layers": depth, "dropout": dropout}
            for head, depth, dropout in itertools.product(n_heads, num_layers, dropouts)
        ]
    if mixer == "DeepSets":
        mixer_cfg = dict(search_cfg.get("mixer_deepsets", {}))
        hidden_dims = [int(v) for v in mixer_cfg.get("hidden_dim", [64, 128, 256])]
        num_layers = [int(v) for v in mixer_cfg.get("num_layers", [1, 2, 3])]
        dropouts = [float(v) for v in mixer_cfg.get("dropout", [0.0, 0.1, 0.2])]
        pools = [str(v) for v in mixer_cfg.get("pool", ["mean", "sum"])]
        return [
            {
                "hidden_dim": hidden_dim,
                "num_layers": depth,
                "dropout": dropout,
                "pool": pool,
            }
            for hidden_dim, depth, dropout, pool in itertools.product(
                hidden_dims,
                num_layers,
                dropouts,
                pools,
            )
        ]
    raise ValueError(f"Unsupported mixer: {mixer}")


def _build_mapping_trial_space(
    variant: MatrixVariant,
    *,
    search_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    logit_scales = [float(v) for v in search_cfg.get("logit_scales", [1.0, 5.0, 15.0])]
    cash_scales = [float(v) for v in search_cfg.get("cash_scales", [1.0])]

    if variant.execution_mapping == "EntmaxHard":
        topk_values = [int(v) for v in search_cfg.get("topk", [20, 30, 50])]
    else:
        topk_values = [None]

    return [
        {"logit_scale": logit_scale, "cash_scale": cash_scale, "topk": topk}
        for logit_scale, cash_scale, topk in itertools.product(
            logit_scales,
            cash_scales,
            topk_values,
        )
    ]


def build_structural_trial_specs(
    variant: MatrixVariant,
    *,
    model_cfg: dict[str, Any],
    search_cfg: dict[str, Any],
    dry_run: bool,
    seed: int,
) -> list[dict[str, Any]]:
    from src.pipeline.phase3.structural_helpers import (
        build_structural_trial_specs as _build_structural_trial_specs_impl,
    )

    return _build_structural_trial_specs_impl(
        variant,
        model_cfg=model_cfg,
        search_cfg=search_cfg,
        dry_run=dry_run,
        seed=seed,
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
    from src.pipeline.phase3.runtime_payloads import (
        _build_phase3_stage1_structural_specs_payload as _build_phase3_stage1_structural_specs_payload_impl,
    )

    return _build_phase3_stage1_structural_specs_payload_impl(
        run_id=run_id,
        selected_baselines=selected_baselines,
        model_cfg=model_cfg,
        search_cfg=search_cfg,
        env_cfg=env_cfg,
        scale_source=scale_source,
        default_logit_scale=default_logit_scale,
        default_cash_scale=default_cash_scale,
        dry_run=dry_run,
        seed=seed,
    )


def _load_or_create_phase3_stage1_structural_specs(
    *,
    run_dir: Path,
    run_id: str,
    selected_baselines: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    search_cfg: dict[str, Any],
    env_cfg: dict[str, Any],
    scale_source: str = "unknown",
    default_logit_scale: float | None,
    default_cash_scale: float | None,
    dry_run: bool,
    seed: int,
) -> dict[str, Any]:
    path = run_dir / "structural_specs_manifest.json"
    existing = _load_json_payload(path)
    if isinstance(existing, dict):
        existing_variants = [str(item.get("variant", "")) for item in _as_list(existing.get("selected_baselines", []))]
        current_variants = [str(item.get("variant", "")) for item in selected_baselines]
        if existing_variants and current_variants and existing_variants != current_variants:
            raise RuntimeError(
                "Existing structural_specs_manifest.json selected_baselines mismatch; "
                f"run_dir={run_dir} existing={existing_variants} current={current_variants}",
            )
        existing_default_scale = dict(existing.get("default_scale", {}))
        existing_scale_source = str(existing.get("scale_source", "")).strip()
        compare_default_scale = not (
            str(scale_source).strip() == "unknown"
            and existing_scale_source in {"", "unknown"}
        )
        if (
            existing_scale_source
            and existing_scale_source != str(scale_source)
        ) or (
            compare_default_scale
            and (
                _resolve_first_numeric(existing_default_scale.get("logit_scale")) != _resolve_first_numeric(default_logit_scale)
                or _resolve_first_numeric(existing_default_scale.get("cash_scale")) != _resolve_first_numeric(default_cash_scale)
            )
        ):
            raise RuntimeError(
                "Existing structural_specs_manifest.json default_scale mismatch; "
                f"run_dir={run_dir} existing_scale_source={existing_scale_source or '<none>'} "
                f"existing_logit_scale={existing_default_scale.get('logit_scale')} "
                f"existing_cash_scale={existing_default_scale.get('cash_scale')} "
                f"current_scale_source={scale_source} "
                f"current_logit_scale={default_logit_scale} "
                f"current_cash_scale={default_cash_scale}",
            )
        return existing

    payload = _build_phase3_stage1_structural_specs_payload(
        run_id=run_id,
        selected_baselines=selected_baselines,
        model_cfg=model_cfg,
        search_cfg=search_cfg,
        env_cfg=env_cfg,
        scale_source=scale_source,
        default_logit_scale=default_logit_scale,
        default_cash_scale=default_cash_scale,
        dry_run=dry_run,
        seed=seed,
    )
    _write_json_atomic(path, payload)
    return payload


def _build_phase3_trial_registry_payload(
    *,
    run_id: str,
    stage_name: str,
    trial_parallel: dict[str, int],
    planned_trials: list[dict[str, Any]],
    scale_source: str | None = None,
    default_logit_scale: float | None = None,
    default_cash_scale: float | None = None,
    diffusion_schedule_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from src.pipeline.phase3.runtime_payloads import (
        _build_phase3_trial_registry_payload as _build_phase3_trial_registry_payload_impl,
    )

    return _build_phase3_trial_registry_payload_impl(
        run_id=run_id,
        stage_name=stage_name,
        trial_parallel=trial_parallel,
        planned_trials=planned_trials,
        scale_source=scale_source,
        default_logit_scale=default_logit_scale,
        default_cash_scale=default_cash_scale,
        diffusion_schedule_state=diffusion_schedule_state,
    )


def _write_phase3_trial_registry(
    *,
    run_dir: Path,
    run_id: str,
    stage_name: str,
    trial_parallel: dict[str, int],
    planned_trials: list[dict[str, Any]],
    scale_source: str | None = None,
    default_logit_scale: float | None = None,
    default_cash_scale: float | None = None,
    diffusion_schedule_state: dict[str, Any] | None = None,
) -> Path:
    payload = _build_phase3_trial_registry_payload(
        run_id=run_id,
        stage_name=stage_name,
        trial_parallel=trial_parallel,
        planned_trials=planned_trials,
        scale_source=scale_source,
        default_logit_scale=default_logit_scale,
        default_cash_scale=default_cash_scale,
        diffusion_schedule_state=diffusion_schedule_state,
    )
    path = run_dir / "trial_registry.json"
    _write_json_atomic(path, payload)
    return path


def _resolve_phase3_diffusion_progressive_spec_schedule(
    auto_cfg: dict[str, Any],
) -> dict[str, Any]:
    cfg = dict(auto_cfg.get("diffusion_progressive_spec_schedule", {}))
    stage_name = "Phase3 structural_auto_iteration"
    enabled = _resolve_bool_flag(
        cfg.get("enabled", True),
        stage_name=stage_name,
        field_name="auto_iteration.diffusion_progressive_spec_schedule.enabled",
        default=True,
    )
    stage2_top_fraction = float(cfg.get("stage2_top_fraction", 0.5))
    if not (0.0 < stage2_top_fraction <= 1.0):
        raise ValueError(
            "auto_iteration.diffusion_progressive_spec_schedule.stage2_top_fraction "
            f"must be in (0, 1], got {stage2_top_fraction}.",
        )
    stage3_top_k = int(cfg.get("stage3_top_k", 4))
    if stage3_top_k <= 0:
        raise ValueError(
            "auto_iteration.diffusion_progressive_spec_schedule.stage3_top_k "
            f"must be positive, got {stage3_top_k}.",
        )
    max_structural_specs = int(cfg.get("max_structural_specs", 3))
    if max_structural_specs <= 0:
        raise ValueError(
            "auto_iteration.diffusion_progressive_spec_schedule.max_structural_specs "
            f"must be positive, got {max_structural_specs}.",
        )
    return {
        "enabled": bool(enabled),
        "stage2_top_fraction": float(stage2_top_fraction),
        "stage3_top_k": int(stage3_top_k),
        "max_structural_specs": int(max_structural_specs),
    }


def _phase3_variant_algorithm_group_key(
    *,
    variant: str,
    algorithm: str,
) -> str:
    return f"{str(variant)}::{_normalize_algorithm_name(str(algorithm))}"


def _phase3_result_group_key(result: AutoIterationTrialResult) -> str:
    return _phase3_variant_algorithm_group_key(
        variant=result.variant.signature,
        algorithm=result.algorithm,
    )


def _phase3_planned_item_group_key(planned_item: dict[str, Any]) -> str:
    return _phase3_variant_algorithm_group_key(
        variant=str(planned_item["variant"]),
        algorithm=str(planned_item["algorithm"]),
    )


def _infer_phase3_diffusion_schedule_disposition_from_snapshot(
    *,
    planned_item: dict[str, Any],
    max_structural_specs: int,
    selection_snapshot: dict[str, Any],
) -> tuple[str | None, str | None]:
    structural_id = int(planned_item["structural_id"])
    if structural_id > int(max_structural_specs):
        return "dropped", "structural_id_exceeds_max_structural_specs"

    group_key = _phase3_planned_item_group_key(planned_item)
    current_stage_name = str(selection_snapshot.get("current_stage_name", "")).strip().lower()
    stage2_snapshot = dict(selection_snapshot.get("stage2", {}) or {})
    stage3_snapshot = dict(selection_snapshot.get("stage3", {}) or {})
    stage2_group_keys = {
        str(key)
        for key in _as_list(stage2_snapshot.get("group_keys", []))
        if str(key).strip()
    }
    stage3_group_keys = {
        str(key)
        for key in _as_list(stage3_snapshot.get("group_keys", []))
        if str(key).strip()
    }

    if structural_id == 1:
        return "scheduled", "stage1_all_groups"
    if structural_id == 2:
        if group_key in stage2_group_keys:
            return "scheduled", "selected_for_stage2"
        if stage2_group_keys or current_stage_name in {"stage2", "stage3", "complete"}:
            return "dropped", "group_not_selected_for_stage2"
        return "unscheduled", "awaiting_stage1_ranking"
    if structural_id == 3:
        if group_key in stage3_group_keys:
            return "scheduled", "selected_for_stage3"
        if group_key not in stage2_group_keys:
            if stage2_group_keys or current_stage_name in {"stage2", "stage3", "complete"}:
                return "dropped", "group_not_selected_for_stage2"
            return "unscheduled", "awaiting_stage1_ranking"
        if stage3_group_keys or current_stage_name in {"stage3", "complete"}:
            return "dropped", "group_not_selected_for_stage3"
        return "unscheduled", "awaiting_stage2_completion"
    return None, None


def _rank_phase3_diffusion_variant_algorithm_groups(
    *,
    completed_results: list[AutoIterationTrialResult],
    runtime_mode: str,
    stage1_hard_filters: PromotionHardFilters,
    real_hard_filters: PromotionHardFilters,
    score_weights: dict[str, float],
) -> list[dict[str, Any]]:
    if not completed_results:
        return []

    scored_results = copy.deepcopy(list(completed_results))
    _apply_soft_scores_to_auto_iteration_trials(
        scored_results,
        score_weights=score_weights,
    )

    grouped: dict[str, list[AutoIterationTrialResult]] = {}
    for item in scored_results:
        grouped.setdefault(_phase3_result_group_key(item), []).append(item)

    rows: list[dict[str, Any]] = []
    active_real_filters = real_hard_filters if real_hard_filters is not None else stage1_hard_filters
    for group_key, items in grouped.items():
        ranked_items = sorted(
            items,
            key=lambda x: _phase3_trial_sort_key(
                val_score=x.val_score,
                val_sharpe=x.val_sharpe,
                total_return=x.total_return,
                seed=x.seed,
                structural_id=x.structural_id,
            ),
        )
        stage1_pass_items: list[AutoIterationTrialResult] = []
        real_pass_items: list[AutoIterationTrialResult] = []
        for item in ranked_items:
            passed_stage1, _ = _passes_promotion_hard_filters(
                identifier=f"{item.variant.signature}/{item.algorithm}/seed{item.seed}/sid{item.structural_id}",
                runtime_mode=runtime_mode,
                hard_filters=stage1_hard_filters,
                total_return=item.total_return,
                metrics_agg=item.metrics_agg,
            )
            if passed_stage1:
                stage1_pass_items.append(item)
            passed_real, _ = _passes_promotion_hard_filters(
                identifier=f"{item.variant.signature}/{item.algorithm}/seed{item.seed}/sid{item.structural_id}",
                runtime_mode="REAL",
                hard_filters=active_real_filters,
                total_return=item.total_return,
                metrics_agg=item.metrics_agg,
            )
            if passed_real:
                real_pass_items.append(item)

        candidate_pool = real_pass_items or stage1_pass_items or ranked_items
        representative = min(
            candidate_pool,
            key=lambda x: _phase3_trial_sort_key(
                val_score=x.val_score,
                val_sharpe=x.val_sharpe,
                total_return=x.total_return,
                seed=x.seed,
                structural_id=x.structural_id,
            ),
        )
        pass_bucket = "real_pass" if real_pass_items else "stage1_pass" if stage1_pass_items else "fallback"
        bucket_rank = 0 if real_pass_items else 1 if stage1_pass_items else 2
        rows.append(
            {
                "group_key": group_key,
                "variant": representative.variant.signature,
                "algorithm": str(representative.algorithm),
                "representative": representative,
                "selected_structural_id": int(representative.structural_id),
                "completed_structural_ids": sorted({int(item.structural_id) for item in ranked_items}),
                "n_completed_specs": len(ranked_items),
                "passes_stage1_hard_filters": bool(stage1_pass_items),
                "passes_real_hard_filters": bool(real_pass_items),
                "pass_bucket": pass_bucket,
                "bucket_rank": int(bucket_rank),
            },
        )

    rows.sort(
        key=lambda row: (
            int(row["bucket_rank"]),
            *_phase3_trial_sort_key(
                val_score=row["representative"].val_score,
                val_sharpe=row["representative"].val_sharpe,
                total_return=row["representative"].total_return,
                seed=row["representative"].seed,
                structural_id=row["representative"].structural_id,
            ),
        ),
    )
    for rank, row in enumerate(rows, start=1):
        row["group_rank"] = int(rank)
    return rows


def _build_phase3_diffusion_progressive_schedule_state(
    *,
    planned_trials: list[dict[str, Any]],
    completed_results: list[AutoIterationTrialResult],
    runtime_mode: str,
    stage1_hard_filters: PromotionHardFilters,
    real_hard_filters: PromotionHardFilters,
    score_weights: dict[str, float],
    schedule_cfg: dict[str, Any],
    trial_state_lookup: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    max_structural_specs = int(schedule_cfg["max_structural_specs"])
    diffusion_planned = [
        item
        for item in planned_trials
        if str(item.get("algorithm_group", "")) == "diffusion"
    ]
    state_lookup: dict[str, dict[str, Any]] = {}
    if trial_state_lookup is not None:
        state_lookup = {
            str(key): dict(value)
            for key, value in dict(trial_state_lookup).items()
            if isinstance(value, dict)
        }
    else:
        for item in diffusion_planned:
            trial_dir_raw = item.get("trial_dir")
            if trial_dir_raw in {None, ""}:
                continue
            state_payload = _load_json_payload(_phase3_trial_state_path(Path(str(trial_dir_raw))))
            if isinstance(state_payload, dict):
                state_lookup[str(item["trial_key"])] = dict(state_payload)

    groups: dict[str, list[dict[str, Any]]] = {}
    for item in diffusion_planned:
        group_key = _phase3_planned_item_group_key(item)
        groups.setdefault(group_key, []).append(item)
    for items in groups.values():
        items.sort(key=lambda item: (int(item["structural_id"]), int(item["seed"])))

    group_keys = sorted(groups)
    group_count = len(group_keys)
    materialized_trial_slots_total = int(sum(len(items) for items in groups.values()))

    per_group_progressive_capacity = [
        min(
            int(max_structural_specs),
            len([item for item in items if int(item["structural_id"]) <= int(max_structural_specs)]),
        )
        for items in groups.values()
    ]
    fixed_trial_total = int(sum(per_group_progressive_capacity))

    retry_state_by_trial_key: dict[str, dict[str, Any]] = {}
    retryable_failed_trial_keys: set[str] = set()
    terminal_trial_keys: set[str] = set()
    terminal_group_sid_map: dict[str, set[int]] = {}
    failed_group_sid_map: dict[str, set[int]] = {}
    for item in diffusion_planned:
        trial_key = str(item["trial_key"])
        state_payload = dict(state_lookup.get(trial_key, {}))
        retry_state = _resolve_phase3_diffusion_retry_state(
            planned_item=item,
            state_payload=state_payload,
        )
        retry_state_by_trial_key[trial_key] = retry_state
        retryable_failure = bool(retry_state["retryable_failure"])
        if retryable_failure:
            retryable_failed_trial_keys.add(trial_key)
        raw_status = _normalize_phase3_trial_status(state_payload.get("status", "pending"))
        structural_id = int(item["structural_id"])
        if structural_id > max_structural_specs:
            continue
        if _phase3_trial_is_terminal(status=raw_status, retryable_failure=retryable_failure):
            terminal_trial_keys.add(trial_key)
            group_key = _phase3_planned_item_group_key(item)
            terminal_group_sid_map.setdefault(group_key, set()).add(structural_id)
            if raw_status == "failed" and not retryable_failure:
                failed_group_sid_map.setdefault(group_key, set()).add(structural_id)

    completed_by_group_and_sid: dict[tuple[str, int], AutoIterationTrialResult] = {}
    for result in completed_results:
        if not _is_diffusion_algorithm(result.algorithm):
            continue
        structural_id = int(result.structural_id)
        if structural_id > max_structural_specs:
            continue
        group_key = _phase3_result_group_key(result)
        existing = completed_by_group_and_sid.get((group_key, structural_id))
        if existing is None:
            completed_by_group_and_sid[(group_key, structural_id)] = result
            continue
        replacement = min(
            [existing, result],
            key=lambda x: _phase3_trial_sort_key(
                val_score=x.val_score,
                val_sharpe=x.val_sharpe,
                total_return=x.total_return,
                seed=x.seed,
                structural_id=x.structural_id,
            ),
        )
        completed_by_group_and_sid[(group_key, structural_id)] = replacement
    relevant_results = list(completed_by_group_and_sid.values())

    completed_group_sid_map: dict[str, set[int]] = {}
    for (group_key, structural_id), _ in completed_by_group_and_sid.items():
        completed_group_sid_map.setdefault(group_key, set()).add(int(structural_id))
        terminal_group_sid_map.setdefault(group_key, set()).add(int(structural_id))

    stage1_group_keys = [key for key in group_keys if any(int(item["structural_id"]) == 1 for item in groups[key])]
    stage1_terminal_group_keys = [
        key for key in stage1_group_keys if 1 in terminal_group_sid_map.get(key, set())
    ]
    stage1_completed_group_keys = [
        key for key in stage1_group_keys if 1 in completed_group_sid_map.get(key, set())
    ]

    stage2_target_keep_count = min(
        len(group_keys),
        max(1, int(math.ceil(len(group_keys) * float(schedule_cfg["stage2_top_fraction"])))),
    ) if group_keys else 0
    stage2_keep_count = 0
    stage2_group_keys: list[str] = []
    stage2_ranking_rows: list[dict[str, Any]] = []
    if len(stage1_terminal_group_keys) == len(stage1_group_keys) and stage1_group_keys:
        stage1_results = [
            result
            for result in relevant_results
            if int(result.structural_id) == 1
        ]
        stage1_ranking_rows = _rank_phase3_diffusion_variant_algorithm_groups(
            completed_results=stage1_results,
            runtime_mode=runtime_mode,
            stage1_hard_filters=stage1_hard_filters,
            real_hard_filters=real_hard_filters,
            score_weights=score_weights,
        )
        stage2_keep_count = min(int(stage2_target_keep_count), len(stage1_ranking_rows))
        stage2_group_keys = [str(row["group_key"]) for row in stage1_ranking_rows[:stage2_keep_count]]
        stage2_results = [
            result
            for result in relevant_results
            if _phase3_result_group_key(result) in set(stage2_group_keys)
            and int(result.structural_id) <= 2
        ]
        if stage2_results:
            stage2_ranking_rows = _rank_phase3_diffusion_variant_algorithm_groups(
                completed_results=stage2_results,
                runtime_mode=runtime_mode,
                stage1_hard_filters=stage1_hard_filters,
                real_hard_filters=real_hard_filters,
                score_weights=score_weights,
            )

    stage2_terminal_group_keys = [
        key
        for key in stage2_group_keys
        if 2 in terminal_group_sid_map.get(key, set())
        or not any(int(item["structural_id"]) == 2 for item in groups.get(key, []))
    ]
    stage3_target_keep_count = min(int(stage2_keep_count), int(schedule_cfg["stage3_top_k"]))
    stage3_keep_count = 0
    stage3_group_keys: list[str] = []
    if stage2_group_keys:
        if len(stage2_terminal_group_keys) == len(stage2_group_keys):
            ranked_stage2_keys = [str(row["group_key"]) for row in stage2_ranking_rows]
            stage3_keep_count = min(int(stage3_target_keep_count), len(ranked_stage2_keys))
            stage3_group_keys = ranked_stage2_keys[:stage3_keep_count]

    stage1_trial_total = len(stage1_group_keys)
    stage2_estimated_keep_count = int(stage2_target_keep_count)
    stage2_estimated_trial_total = sum(
        1
        for key in group_keys[:stage2_estimated_keep_count]
        if any(int(item["structural_id"]) == 2 for item in groups.get(key, []))
    )
    stage3_estimated_keep_count = min(stage2_estimated_keep_count, int(schedule_cfg["stage3_top_k"]))
    stage3_estimated_trial_total = sum(
        1
        for key in group_keys[:stage3_estimated_keep_count]
        if any(int(item["structural_id"]) == 3 for item in groups.get(key, []))
    )
    stage2_trial_total = sum(
        1
        for key in stage2_group_keys
        if any(int(item["structural_id"]) == 2 for item in groups.get(key, []))
    )
    stage3_trial_total = sum(
        1
        for key in stage3_group_keys
        if any(int(item["structural_id"]) == 3 for item in groups.get(key, []))
    )
    estimated_progressive_trial_total = int(
        stage1_trial_total + stage2_estimated_trial_total + stage3_estimated_trial_total
    )

    current_stage_name = "complete"
    current_stage_structural_id: int | None = None
    current_stage_group_keys: list[str] = []
    if len(stage1_terminal_group_keys) < len(stage1_group_keys):
        current_stage_name = "stage1"
        current_stage_structural_id = 1
        current_stage_group_keys = [
            key for key in stage1_group_keys if 1 not in terminal_group_sid_map.get(key, set())
        ]
    elif stage2_group_keys:
        pending_stage2_group_keys = [
            key
            for key in stage2_group_keys
            if 2 not in terminal_group_sid_map.get(key, set())
            and any(int(item["structural_id"]) == 2 for item in groups.get(key, []))
        ]
        if pending_stage2_group_keys:
            current_stage_name = "stage2"
            current_stage_structural_id = 2
            current_stage_group_keys = pending_stage2_group_keys
        elif stage3_group_keys:
            pending_stage3_group_keys = [
                key
                for key in stage3_group_keys
                if 3 not in terminal_group_sid_map.get(key, set())
                and any(int(item["structural_id"]) == 3 for item in groups.get(key, []))
            ]
            if pending_stage3_group_keys:
                current_stage_name = "stage3"
                current_stage_structural_id = 3
                current_stage_group_keys = pending_stage3_group_keys

    current_stage_trial_keys: list[str] = []
    if current_stage_structural_id is not None:
        for group_key in current_stage_group_keys:
            for item in groups.get(group_key, []):
                if int(item["structural_id"]) != int(current_stage_structural_id):
                    continue
                current_stage_trial_keys.append(str(item["trial_key"]))
                break

    trial_schedule_disposition_by_key: dict[str, str] = {}
    trial_schedule_reason_by_key: dict[str, str] = {}
    pending_scheduled_trial_keys: list[str] = []
    pending_unscheduled_trial_keys: list[str] = []
    dropped_trial_keys: list[str] = []
    for item in diffusion_planned:
        trial_key = str(item["trial_key"])
        group_key = _phase3_planned_item_group_key(item)
        structural_id = int(item["structural_id"])
        raw_status = _normalize_phase3_trial_status(state_lookup.get(trial_key, {}).get("status", "pending"))
        retryable_failure = bool(trial_key in retryable_failed_trial_keys)
        disposition = "unscheduled"
        reason = "awaiting_progressive_selection"
        if structural_id > max_structural_specs:
            disposition = "dropped"
            reason = "structural_id_exceeds_max_structural_specs"
        elif structural_id == 1:
            disposition = "scheduled"
            reason = "stage1_all_groups"
        elif structural_id == 2:
            if len(stage1_terminal_group_keys) < len(stage1_group_keys):
                disposition = "unscheduled"
                reason = "awaiting_stage1_ranking"
            elif group_key in set(stage2_group_keys):
                disposition = "scheduled"
                reason = "selected_for_stage2"
            else:
                disposition = "dropped"
                reason = "group_not_selected_for_stage2"
        elif structural_id == 3:
            if len(stage1_terminal_group_keys) < len(stage1_group_keys):
                disposition = "unscheduled"
                reason = "awaiting_stage1_ranking"
            elif group_key not in set(stage2_group_keys):
                disposition = "dropped"
                reason = "group_not_selected_for_stage2"
            elif stage2_group_keys and len(stage2_terminal_group_keys) < len(stage2_group_keys):
                disposition = "unscheduled"
                reason = "awaiting_stage2_completion"
            elif group_key in set(stage3_group_keys):
                disposition = "scheduled"
                reason = "selected_for_stage3"
            elif stage2_group_keys:
                disposition = "dropped"
                reason = "group_not_selected_for_stage3"
            else:
                disposition = "dropped"
                reason = "no_stage3_selection"
        trial_schedule_disposition_by_key[trial_key] = disposition
        trial_schedule_reason_by_key[trial_key] = reason
        if raw_status in {"done", "failed", "pruned", "running"}:
            if raw_status != "failed" or not retryable_failure:
                continue
        if disposition == "scheduled":
            pending_scheduled_trial_keys.append(trial_key)
        elif disposition == "unscheduled":
            pending_unscheduled_trial_keys.append(trial_key)
        else:
            dropped_trial_keys.append(trial_key)

    semantic_status_counts: dict[str, int] = {}
    for item in diffusion_planned:
        trial_key = str(item["trial_key"])
        state_payload = dict(state_lookup.get(trial_key, {}))
        status_semantic = _resolve_phase3_trial_status_semantic(
            status=state_payload.get("status", "pending"),
            algorithm_group="diffusion",
            schedule_disposition=trial_schedule_disposition_by_key.get(trial_key),
            retryable_failure=bool(trial_key in retryable_failed_trial_keys),
        )
        semantic_status_counts[status_semantic] = int(semantic_status_counts.get(status_semantic, 0) + 1)

    return {
        "enabled": bool(schedule_cfg["enabled"]),
        "max_structural_specs": int(max_structural_specs),
        "group_count": int(group_count),
        "group_keys": group_keys,
        "materialized_trial_slots_total": int(materialized_trial_slots_total),
        "fixed_trial_total": int(fixed_trial_total),
        "estimated_progressive_trial_total": int(estimated_progressive_trial_total),
        "stage2_top_fraction": float(schedule_cfg["stage2_top_fraction"]),
        "stage3_top_k": int(schedule_cfg["stage3_top_k"]),
        "current_stage_name": str(current_stage_name),
        "current_stage_structural_id": (
            None if current_stage_structural_id is None else int(current_stage_structural_id)
        ),
        "current_stage_group_keys": list(current_stage_group_keys),
        "current_stage_trial_keys": list(current_stage_trial_keys),
        "stage1": {
            "trial_total": int(stage1_trial_total),
            "completed_group_count": int(len(stage1_completed_group_keys)),
            "terminal_group_count": int(len(stage1_terminal_group_keys)),
            "group_keys": list(stage1_group_keys),
        },
        "stage2": {
            "trial_total": int(stage2_trial_total),
            "keep_count": int(stage2_keep_count),
            "estimated_keep_count": int(stage2_estimated_keep_count),
            "estimated_trial_total": int(stage2_estimated_trial_total),
            "group_keys": list(stage2_group_keys),
            "ranking": [
                {
                    "group_rank": int(row["group_rank"]),
                    "group_key": str(row["group_key"]),
                    "variant": str(row["variant"]),
                    "algorithm": str(row["algorithm"]),
                    "selected_structural_id": int(row["selected_structural_id"]),
                    "pass_bucket": str(row["pass_bucket"]),
                }
                for row in stage2_ranking_rows[:stage2_keep_count]
            ],
        },
        "stage3": {
            "trial_total": int(stage3_trial_total),
            "keep_count": int(stage3_keep_count),
            "estimated_keep_count": int(stage3_estimated_keep_count),
            "estimated_trial_total": int(stage3_estimated_trial_total),
            "group_keys": list(stage3_group_keys),
        },
        "completed_trial_count": int(len(completed_by_group_and_sid)),
        "terminal_trial_count": int(len(terminal_trial_keys)),
        "retryable_failed_trial_keys": sorted(retryable_failed_trial_keys),
        "pending_scheduled_trial_keys": sorted(pending_scheduled_trial_keys),
        "pending_unscheduled_trial_keys": sorted(pending_unscheduled_trial_keys),
        "dropped_trial_keys": sorted(dropped_trial_keys),
        "trial_schedule_disposition_by_key": trial_schedule_disposition_by_key,
        "trial_schedule_reason_by_key": trial_schedule_reason_by_key,
        "semantic_status_counts": semantic_status_counts,
        "completed_group_count": int(len({group_key for group_key, _ in completed_by_group_and_sid})),
    }


def _load_phase3_existing_diffusion_schedule_snapshot(
    *,
    run_dir: Path,
) -> dict[str, Any] | None:
    for candidate_path in (run_dir / "auto_iteration_report.json", run_dir / "run_manifest.json"):
        payload = _load_json_payload(candidate_path)
        if not isinstance(payload, dict):
            continue
        snapshot = payload.get("diffusion_progressive_spec_schedule")
        if isinstance(snapshot, dict) and snapshot:
            return copy.deepcopy(snapshot)
        manifest = payload.get("manifest")
        if isinstance(manifest, dict):
            nested_snapshot = manifest.get("diffusion_progressive_spec_schedule")
            if isinstance(nested_snapshot, dict) and nested_snapshot:
                return copy.deepcopy(nested_snapshot)
    return None


def _build_phase3_diffusion_progressive_schedule_state_from_snapshot(
    *,
    planned_trials: list[dict[str, Any]],
    schedule_cfg: dict[str, Any],
    trial_state_lookup: dict[str, dict[str, Any]],
    selection_snapshot: dict[str, Any],
) -> dict[str, Any]:
    max_structural_specs = int(schedule_cfg["max_structural_specs"])
    diffusion_planned = [
        item
        for item in planned_trials
        if str(item.get("algorithm_group", "")) == "diffusion"
    ]
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in diffusion_planned:
        group_key = _phase3_planned_item_group_key(item)
        groups.setdefault(group_key, []).append(item)
    for items in groups.values():
        items.sort(key=lambda item: (int(item["structural_id"]), int(item["seed"])))

    group_keys = sorted(groups)
    group_count = len(group_keys)
    materialized_trial_slots_total = int(sum(len(items) for items in groups.values()))
    fixed_trial_total = int(
        sum(
            min(
                int(max_structural_specs),
                len([item for item in items if int(item["structural_id"]) <= int(max_structural_specs)]),
            )
            for items in groups.values()
        ),
    )

    schedule_disposition_by_trial_key = {
        str(key): str(value)
        for key, value in dict(selection_snapshot.get("trial_schedule_disposition_by_key", {})).items()
        if str(key).strip()
    }
    schedule_reason_by_trial_key = {
        str(key): str(value)
        for key, value in dict(selection_snapshot.get("trial_schedule_reason_by_key", {})).items()
        if str(key).strip()
    }
    retryable_failed_trial_keys = {
        str(key)
        for key in _as_list(selection_snapshot.get("retryable_failed_trial_keys", []))
        if str(key).strip()
    }

    semantic_status_counts: dict[str, int] = {}
    pending_scheduled_trial_keys: list[str] = []
    pending_unscheduled_trial_keys: list[str] = []
    dropped_trial_keys: list[str] = []
    completed_trial_count = 0
    terminal_trial_count = 0
    completed_group_keys: set[str] = set()

    for item in diffusion_planned:
        trial_key = str(item["trial_key"])
        state_payload = dict(trial_state_lookup.get(trial_key, {}))
        normalized_status = _normalize_phase3_trial_status(state_payload.get("status", "pending"))
        retryable_failure = bool(
            trial_key in retryable_failed_trial_keys
            or dict(state_payload.get("progressive_schedule", {}) or {}).get("retryable_failure", False)
        )
        schedule_disposition = schedule_disposition_by_trial_key.get(trial_key)
        schedule_reason = schedule_reason_by_trial_key.get(trial_key)
        if schedule_disposition is None:
            inferred_disposition, inferred_reason = _infer_phase3_diffusion_schedule_disposition_from_snapshot(
                planned_item=item,
                max_structural_specs=max_structural_specs,
                selection_snapshot=selection_snapshot,
            )
            if inferred_disposition is not None:
                schedule_disposition = inferred_disposition
                schedule_disposition_by_trial_key[trial_key] = inferred_disposition
            if inferred_reason is not None:
                schedule_reason = inferred_reason
                schedule_reason_by_trial_key[trial_key] = inferred_reason
        status_semantic = _resolve_phase3_trial_status_semantic(
            status=normalized_status,
            algorithm_group="diffusion",
            schedule_disposition=schedule_disposition,
            retryable_failure=retryable_failure,
        )
        semantic_status_counts[status_semantic] = int(semantic_status_counts.get(status_semantic, 0) + 1)
        structural_id = int(item["structural_id"])
        group_key = _phase3_planned_item_group_key(item)
        if structural_id <= max_structural_specs and normalized_status == "done":
            completed_trial_count += 1
            completed_group_keys.add(group_key)
        if structural_id <= max_structural_specs and _phase3_trial_is_terminal(
            status=normalized_status,
            retryable_failure=retryable_failure,
        ):
            terminal_trial_count += 1
        if normalized_status in {"done", "failed", "pruned", "running"}:
            if normalized_status != "failed" or not retryable_failure:
                continue
        if schedule_disposition == "scheduled":
            pending_scheduled_trial_keys.append(trial_key)
        elif schedule_disposition == "unscheduled":
            pending_unscheduled_trial_keys.append(trial_key)
        elif schedule_disposition == "dropped":
            dropped_trial_keys.append(trial_key)

    current_stage_name = "complete"
    current_stage_structural_id: int | None = None
    current_stage_trial_keys: list[str] = []
    current_stage_group_keys: list[str] = []
    if pending_scheduled_trial_keys:
        pending_items = [
            item
            for item in diffusion_planned
            if str(item["trial_key"]) in set(pending_scheduled_trial_keys)
        ]
        current_stage_structural_id = min(int(item["structural_id"]) for item in pending_items)
        current_stage_name = _phase3_progressive_stage_name_for_structural_id(current_stage_structural_id) or "stage1"
        current_stage_trial_keys = [
            str(item["trial_key"])
            for item in pending_items
            if int(item["structural_id"]) == int(current_stage_structural_id)
        ]
        current_stage_group_keys = sorted(
            {
                _phase3_planned_item_group_key(item)
                for item in pending_items
                if int(item["structural_id"]) == int(current_stage_structural_id)
            },
        )

    stage1_snapshot = dict(selection_snapshot.get("stage1", {}) or {})
    stage2_snapshot = dict(selection_snapshot.get("stage2", {}) or {})
    stage3_snapshot = dict(selection_snapshot.get("stage3", {}) or {})
    stage1_group_keys = [str(key) for key in _as_list(stage1_snapshot.get("group_keys", [])) if str(key).strip()]
    completed_group_sid_map: dict[str, set[int]] = {}
    terminal_group_sid_map: dict[str, set[int]] = {}
    for item in diffusion_planned:
        trial_key = str(item["trial_key"])
        structural_id = int(item["structural_id"])
        group_key = _phase3_planned_item_group_key(item)
        state_payload = dict(trial_state_lookup.get(trial_key, {}))
        normalized_status = _normalize_phase3_trial_status(state_payload.get("status", "pending"))
        retryable_failure = bool(
            trial_key in retryable_failed_trial_keys
            or dict(state_payload.get("progressive_schedule", {}) or {}).get("retryable_failure", False)
        )
        if structural_id <= max_structural_specs and normalized_status == "done":
            completed_group_sid_map.setdefault(group_key, set()).add(structural_id)
        if structural_id <= max_structural_specs and _phase3_trial_is_terminal(
            status=normalized_status,
            retryable_failure=retryable_failure,
        ):
            terminal_group_sid_map.setdefault(group_key, set()).add(structural_id)

    return {
        "enabled": bool(schedule_cfg["enabled"]),
        "max_structural_specs": int(max_structural_specs),
        "group_count": int(group_count),
        "group_keys": group_keys,
        "materialized_trial_slots_total": int(materialized_trial_slots_total),
        "fixed_trial_total": int(selection_snapshot.get("fixed_trial_total", fixed_trial_total)),
        "estimated_progressive_trial_total": int(
            selection_snapshot.get(
                "estimated_progressive_trial_total",
                stage1_snapshot.get("trial_total", 0)
                + stage2_snapshot.get("estimated_trial_total", 0)
                + stage3_snapshot.get("estimated_trial_total", 0),
            ),
        ),
        "stage2_top_fraction": float(schedule_cfg["stage2_top_fraction"]),
        "stage3_top_k": int(schedule_cfg["stage3_top_k"]),
        "current_stage_name": str(current_stage_name),
        "current_stage_structural_id": (
            None if current_stage_structural_id is None else int(current_stage_structural_id)
        ),
        "current_stage_group_keys": list(current_stage_group_keys),
        "current_stage_trial_keys": list(current_stage_trial_keys),
        "stage1": {
            "trial_total": int(stage1_snapshot.get("trial_total", 0)),
            "completed_group_count": int(
                len([group_key for group_key in stage1_group_keys if 1 in completed_group_sid_map.get(group_key, set())]),
            ),
            "terminal_group_count": int(
                len([group_key for group_key in stage1_group_keys if 1 in terminal_group_sid_map.get(group_key, set())]),
            ),
            "group_keys": list(stage1_group_keys),
        },
        "stage2": {
            "trial_total": int(stage2_snapshot.get("trial_total", 0)),
            "keep_count": int(stage2_snapshot.get("keep_count", 0)),
            "estimated_keep_count": int(stage2_snapshot.get("estimated_keep_count", 0)),
            "estimated_trial_total": int(stage2_snapshot.get("estimated_trial_total", 0)),
            "group_keys": list(_as_list(stage2_snapshot.get("group_keys", []))),
            "ranking": copy.deepcopy(list(_as_list(stage2_snapshot.get("ranking", [])))),
        },
        "stage3": {
            "trial_total": int(stage3_snapshot.get("trial_total", 0)),
            "keep_count": int(stage3_snapshot.get("keep_count", 0)),
            "estimated_keep_count": int(stage3_snapshot.get("estimated_keep_count", 0)),
            "estimated_trial_total": int(stage3_snapshot.get("estimated_trial_total", 0)),
            "group_keys": list(_as_list(stage3_snapshot.get("group_keys", []))),
        },
        "completed_trial_count": int(completed_trial_count),
        "terminal_trial_count": int(terminal_trial_count),
        "retryable_failed_trial_keys": sorted(retryable_failed_trial_keys),
        "pending_scheduled_trial_keys": sorted(pending_scheduled_trial_keys),
        "pending_unscheduled_trial_keys": sorted(pending_unscheduled_trial_keys),
        "dropped_trial_keys": sorted(dropped_trial_keys),
        "trial_schedule_disposition_by_key": schedule_disposition_by_trial_key,
        "trial_schedule_reason_by_key": schedule_reason_by_trial_key,
        "semantic_status_counts": semantic_status_counts,
        "completed_group_count": int(len(completed_group_keys)),
    }


def _apply_phase3_diffusion_schedule_state_to_trial_states(
    *,
    planned_trials: list[dict[str, Any]],
    schedule_state: dict[str, Any],
) -> None:
    schedule_disposition_by_trial_key = {
        str(key): str(value)
        for key, value in dict(schedule_state.get("trial_schedule_disposition_by_key", {})).items()
        if str(key).strip()
    }
    schedule_reason_by_trial_key = {
        str(key): str(value)
        for key, value in dict(schedule_state.get("trial_schedule_reason_by_key", {})).items()
        if str(key).strip()
    }
    retryable_failed_trial_keys = {
        str(key)
        for key in _as_list(schedule_state.get("retryable_failed_trial_keys", []))
        if str(key).strip()
    }
    for item in planned_trials:
        if str(item.get("algorithm_group", "")) != "diffusion":
            continue
        trial_dir_raw = item.get("trial_dir")
        if trial_dir_raw in {None, ""}:
            continue
        trial_key = str(item["trial_key"])
        trial_dir = Path(str(trial_dir_raw))
        schedule_disposition = schedule_disposition_by_trial_key.get(trial_key)
        schedule_reason = schedule_reason_by_trial_key.get(trial_key)
        retryable_failure = bool(trial_key in retryable_failed_trial_keys)
        retry_state = _resolve_phase3_diffusion_retry_state(
            planned_item=item,
            state_payload=dict(_load_json_payload(_phase3_trial_state_path(trial_dir)) or {}),
        )

        def _mutator(state: dict[str, Any]) -> dict[str, Any]:
            group_key = str(
                state.get(
                    "group_key",
                    f"{item.get('variant', '')}::{_normalize_algorithm_name(str(item.get('algorithm', '')))}",
                ),
            )
            status_semantic = _resolve_phase3_trial_status_semantic(
                status=state.get("status", "pending"),
                algorithm_group="diffusion",
                schedule_disposition=schedule_disposition,
                retryable_failure=retryable_failure,
            )
            retry_payload = {
                **dict(state.get("retry", {}) or {}),
                "max_auto_retries": int(retry_state["max_auto_retries"]),
                "retry_count": int(dict(state.get("retry", {}) or {}).get("retry_count", retry_state["retry_count"])),
                "remaining_auto_retries": int(
                    max(
                        0,
                        int(retry_state["max_auto_retries"])
                        - int(dict(state.get("retry", {}) or {}).get("retry_count", retry_state["retry_count"])),
                    ),
                ),
            }
            oom_payload = {
                **dict(state.get("oom_fallback", {}) or {}),
                "eligible": bool(retry_state["eligible"]),
                "scope": retry_state["scope"],
                "max_auto_retries": int(retry_state["max_auto_retries"]),
                "levels": copy.deepcopy(list(retry_state["levels"])),
                "original_config": copy.deepcopy(dict(retry_state["original_config"])),
            }
            return {
                **state,
                "group_key": group_key,
                "status_semantic": status_semantic,
                "retry": retry_payload,
                "oom_fallback": oom_payload,
                "progressive_schedule": {
                    **dict(state.get("progressive_schedule", {}) or {}),
                    "disposition": schedule_disposition,
                    "reason": schedule_reason,
                    "status_semantic": status_semantic,
                    "group_key": group_key,
                    "stage_candidate": _phase3_progressive_stage_name_for_structural_id(item.get("structural_id")),
                    "retryable_failure": bool(retryable_failure),
                },
            }

        _update_phase3_trial_state(trial_dir, _mutator)


def _resolve_phase3_diffusion_resume_action(
    *,
    planned_item: dict[str, Any],
    state_payload: dict[str, Any],
) -> dict[str, Any]:
    retry_state = _resolve_phase3_diffusion_retry_state(
        planned_item=planned_item,
        state_payload=state_payload,
    )
    normalized_status = _normalize_phase3_trial_status(state_payload.get("status", "pending"))
    retryable_failure = bool(retry_state["retryable_failure"])
    should_enqueue = normalized_status in {"pending", "running", "done"} or retryable_failure
    return {
        "status": normalized_status,
        "should_enqueue": bool(should_enqueue),
        "retryable_failure": bool(retryable_failure),
        "reset_running_state": bool(normalized_status == "running"),
        "retry": retry_state,
    }


def _load_phase3_trial_state_lookup(
    *,
    planned_trials: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for item in planned_trials:
        trial_dir_raw = item.get("trial_dir")
        if trial_dir_raw in {None, ""}:
            continue
        state_payload = _load_json_payload(_phase3_trial_state_path(Path(str(trial_dir_raw))))
        if isinstance(state_payload, dict):
            lookup[str(item["trial_key"])] = dict(state_payload)
    return lookup


PHASE3_LEADERBOARD_COLUMNS: tuple[str, ...] = (
    "overall_rank",
    "group_rank",
    "group",
    "variant",
    "algorithm",
    "seed",
    "structural_id",
    "val_score",
    "val_sharpe",
    "total_return",
    "max_drawdown_mean",
    "turnover_mean",
    "n_folds",
    "logit_scale",
    "cash_scale",
    "topk",
    "encoder_key",
    "mixer_key",
    "algo_key",
    "alignment_tier",
    "passes_stage1_hard_filters",
    "passes_real_hard_filters",
    "stage1_rejection_reason",
    "real_rejection_reason",
    "checkpoint_path",
)


def _build_phase3_leaderboard_rows(
    *,
    report_trials: list[dict[str, Any]],
    runtime_mode: str,
    stage1_hard_filters: PromotionHardFilters,
    real_hard_filters: PromotionHardFilters,
) -> list[dict[str, Any]]:
    from src.pipeline.phase3.runtime_payloads import (
        _build_phase3_leaderboard_rows as _build_phase3_leaderboard_rows_impl,
    )

    return _build_phase3_leaderboard_rows_impl(
        report_trials=report_trials,
        runtime_mode=runtime_mode,
        stage1_hard_filters=stage1_hard_filters,
        real_hard_filters=real_hard_filters,
    )


def _write_phase3_leaderboard_artifacts(
    *,
    run_dir: Path,
    run_id: str,
    report_trials: list[dict[str, Any]],
    runtime_mode: str,
    stage1_hard_filters: PromotionHardFilters,
    real_hard_filters: PromotionHardFilters,
) -> dict[str, str]:
    leaderboards_dir = run_dir / "leaderboards"
    leaderboards_dir.mkdir(parents=True, exist_ok=True)

    all_rows = _build_phase3_leaderboard_rows(
        report_trials=report_trials,
        runtime_mode=runtime_mode,
        stage1_hard_filters=stage1_hard_filters,
        real_hard_filters=real_hard_filters,
    )
    diffusion_rows = [row for row in all_rows if row["group"] == "diffusion"]
    non_diffusion_rows = [row for row in all_rows if row["group"] == "non_diffusion"]

    def _write_rows(label: str, rows: list[dict[str, Any]]) -> tuple[Path, Path]:
        json_path = leaderboards_dir / f"{label}.json"
        csv_path = leaderboards_dir / f"{label}.csv"
        _write_json_atomic(
            json_path,
            {
                "manifest_version": 1,
                "run_id": str(run_id),
                "label": label,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "record_count": len(rows),
                "records": rows,
            },
        )
        pd.DataFrame(rows, columns=list(PHASE3_LEADERBOARD_COLUMNS)).to_csv(csv_path, index=False)
        return json_path, csv_path

    all_json_path, all_csv_path = _write_rows("all_trials_leaderboard", all_rows)
    diffusion_json_path, diffusion_csv_path = _write_rows("diffusion_leaderboard", diffusion_rows)
    non_diffusion_json_path, non_diffusion_csv_path = _write_rows(
        "non_diffusion_leaderboard",
        non_diffusion_rows,
    )

    manifest_path = leaderboards_dir / "manifest.json"
    _write_json_atomic(
        manifest_path,
        {
            "manifest_version": 1,
            "run_id": str(run_id),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "counts": {
                "all_trials": len(all_rows),
                "diffusion": len(diffusion_rows),
                "non_diffusion": len(non_diffusion_rows),
            },
            "paths": {
                "all_trials_json": str(all_json_path),
                "all_trials_csv": str(all_csv_path),
                "diffusion_json": str(diffusion_json_path),
                "diffusion_csv": str(diffusion_csv_path),
                "non_diffusion_json": str(non_diffusion_json_path),
                "non_diffusion_csv": str(non_diffusion_csv_path),
            },
        },
    )

    return {
        "leaderboards_dir": str(leaderboards_dir),
        "manifest_path": str(manifest_path),
        "all_trials_json": str(all_json_path),
        "all_trials_csv": str(all_csv_path),
        "diffusion_json": str(diffusion_json_path),
        "diffusion_csv": str(diffusion_csv_path),
        "non_diffusion_json": str(non_diffusion_json_path),
        "non_diffusion_csv": str(non_diffusion_csv_path),
    }


def _apply_structural_overrides(
    *,
    base_model_cfg: dict[str, Any],
    variant: MatrixVariant,
    temporal_override: dict[str, Any],
    mixer_override: dict[str, Any],
) -> dict[str, Any]:
    model_cfg = copy.deepcopy(base_model_cfg)
    if variant.temporal == "TCN":
        tcn_cfg = dict(model_cfg.get("tcn", {}))
        channel_width = int(temporal_override["channel_width"])
        num_layers = int(temporal_override["num_layers"])
        tcn_cfg.update(
            {
                "kernel_size": int(temporal_override["kernel_size"]),
                "dropout": float(temporal_override["dropout"]),
                "channels": [channel_width for _ in range(num_layers)],
            },
        )
        model_cfg["tcn"] = tcn_cfg
    elif variant.temporal == "Mamba":
        mamba_cfg = dict(model_cfg.get("mamba", {}))
        impl_raw = str(mamba_cfg.get("encoder_impl", "mamba_ssm")).strip().lower()
        impl_key = {
            "mamba": "mamba_ssm",
            "gru": "fallback_gru",
            "gated_conv_gru": "fallback_gru",
        }.get(impl_raw, impl_raw)
        if impl_key not in MAMBA_ENCODER_IMPL_REGISTRY:
            impl_key = "mamba_ssm"
        nested_raw = mamba_cfg.get(impl_key, {})
        nested_cfg = dict(nested_raw) if isinstance(nested_raw, dict) else {}
        nested_cfg.update(
            {
                "d_model": int(temporal_override["d_model"]),
                "d_conv": int(temporal_override["d_conv"]),
                "n_layers": int(temporal_override["n_layers"]),
                "dropout": float(temporal_override["dropout"]),
            },
        )
        mamba_cfg["encoder_impl"] = impl_key
        mamba_cfg[impl_key] = nested_cfg
        mamba_cfg.update(
            {
                "d_model": int(temporal_override["d_model"]),
                "d_conv": int(temporal_override["d_conv"]),
                "n_layers": int(temporal_override["n_layers"]),
                "dropout": float(temporal_override["dropout"]),
            },
        )
        model_cfg["mamba"] = mamba_cfg
    elif variant.temporal == "PatchTST":
        patch_cfg = dict(model_cfg.get("patchtst", {}))
        n_layers = int(temporal_override.get("n_layers", temporal_override.get("num_layers", 2)))
        attn_dropout = float(
            temporal_override.get(
                "attn_dropout",
                temporal_override.get("dropout", patch_cfg.get("attn_dropout", patch_cfg.get("dropout", 0.1))),
            ),
        )
        fc_dropout = float(
            temporal_override.get(
                "fc_dropout",
                temporal_override.get(
                    "head_dropout",
                    patch_cfg.get("fc_dropout", patch_cfg.get("head_dropout", patch_cfg.get("dropout", 0.1))),
                ),
            ),
        )
        patch_cfg.update(
            {
                "patch_len": int(temporal_override["patch_len"]),
                "stride": int(temporal_override["stride"]),
                "d_model": int(temporal_override["d_model"]),
                "n_heads": int(temporal_override["n_heads"]),
                "num_layers": n_layers,
                "n_layers": n_layers,
                "dropout": attn_dropout,
                "attn_dropout": attn_dropout,
                "fc_dropout": fc_dropout,
                "d_ff_ratio": float(temporal_override.get("d_ff_ratio", patch_cfg.get("d_ff_ratio", 4.0))),
                "norm_type": str(temporal_override.get("norm_type", patch_cfg.get("norm_type", "layernorm"))),
                "norm_first": bool(temporal_override.get("norm_first", patch_cfg.get("norm_first", True))),
                "pooling_strategy": str(
                    temporal_override.get("pooling_strategy", patch_cfg.get("pooling_strategy", "cls")),
                ),
                "revin_enabled": bool(temporal_override.get("revin_enabled", patch_cfg.get("revin_enabled", True))),
                "revin_affine": bool(temporal_override.get("revin_affine", patch_cfg.get("revin_affine", True))),
                "revin_eps": float(temporal_override.get("revin_eps", patch_cfg.get("revin_eps", 1e-5))),
            },
        )
        model_cfg["patchtst"] = patch_cfg
    else:
        raise ValueError(f"Unsupported temporal encoder: {variant.temporal}")

    if variant.mixer == "Attn":
        attn_cfg = dict(model_cfg.get("mixer_attn", {}))
        attn_cfg.update(
            {
                "n_heads": int(mixer_override["n_heads"]),
                "num_layers": int(mixer_override["num_layers"]),
                "dropout": float(mixer_override["dropout"]),
            },
        )
        model_cfg["mixer_attn"] = attn_cfg
    elif variant.mixer == "DeepSets":
        deepsets_cfg = dict(model_cfg.get("mixer_deepsets", {}))
        deepsets_cfg.update(
            {
                "hidden_dim": int(mixer_override["hidden_dim"]),
                "num_layers": int(mixer_override["num_layers"]),
                "dropout": float(mixer_override["dropout"]),
                "pool": str(mixer_override["pool"]),
            },
        )
        model_cfg["mixer_deepsets"] = deepsets_cfg
    elif variant.mixer != "None":
        raise ValueError(f"Unsupported mixer: {variant.mixer}")
    return model_cfg


def _safe_float_tag(value: float) -> str:
    text = f"{float(value):g}"
    return text.replace("-", "m").replace(".", "p")


def _is_diffusion_algorithm(name: str) -> bool:
    from src.pipeline.model_runtime_helpers import (
        _is_diffusion_algorithm as _is_diffusion_algorithm_impl,
    )

    return _is_diffusion_algorithm_impl(name)


def _validate_diffusion_algorithm_mode(
    *,
    algorithm: str,
    runtime_mode: str,
) -> str:
    normalized = _normalize_algorithm_name(algorithm)
    if normalized in {"edp"}:
        raise ValueError(f"Diffusion algorithm is planned but not implemented: {normalized}")
    if runtime_mode == "REAL" and normalized in SMOKE_ONLY_DIFFUSION_ALGORITHM_KEYS:
        raise ValueError(f"REAL mode forbids smoke-only diffusion algorithm: {normalized}")
    return normalized


def _resolve_phase3_top2_rule(cfg: dict[str, Any], *, stage_name: str) -> tuple[int, int]:
    configured_diffusion = int(cfg.get("top_k_diffusion", PHASE3_TOP_K_DIFFUSION))
    configured_non_diffusion = int(cfg.get("top_k_non_diffusion", PHASE3_TOP_K_NON_DIFFUSION))
    if (
        configured_diffusion != PHASE3_TOP_K_DIFFUSION
        or configured_non_diffusion != PHASE3_TOP_K_NON_DIFFUSION
    ):
        raise ValueError(
            f"{stage_name} enforces target Top-2 diffusion + Top-2 non-diffusion finalists "
            "(with minimum one diffusion and non-diffusion fallback); "
            f"got top_k_diffusion={configured_diffusion}, "
            f"top_k_non_diffusion={configured_non_diffusion}.",
        )
    return PHASE3_TOP_K_DIFFUSION, PHASE3_TOP_K_NON_DIFFUSION


def _select_baselines_with_temporal_family_coverage(
    baseline_ranked: list[dict[str, Any]],
    *,
    top_architectures: int,
) -> list[dict[str, Any]]:
    from src.pipeline.phase3.promotion_helpers import (
        _select_baselines_with_temporal_family_coverage as _select_baselines_with_temporal_family_coverage_impl,
    )

    return _select_baselines_with_temporal_family_coverage_impl(
        baseline_ranked,
        top_architectures=top_architectures,
    )


def _build_phase3_default_metrics(
    *,
    val_sharpe: float,
    total_return: float,
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    metrics_by_fold = [
        {
            "fold_id": "fold_1",
            "val_sharpe": float(val_sharpe),
            "total_return": float(total_return),
        },
    ]
    metrics_agg, val_score = _build_metrics_payload_from_folds(metrics_by_fold)
    return metrics_by_fold, metrics_agg, val_score


def _build_phase3_metrics_payload(
    payload: dict[str, Any],
    *,
    fallback_val_sharpe: float,
    fallback_total_return: float,
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    metrics_by_fold_raw = payload.get("metrics_by_fold")
    normalized_metrics_by_fold: list[dict[str, Any]] = []
    if isinstance(metrics_by_fold_raw, list):
        for idx, item in enumerate(metrics_by_fold_raw, start=1):
            if not isinstance(item, dict):
                continue
            normalized_metrics_by_fold.append(
                {
                    "fold_id": str(item.get("fold_id", f"fold_{idx}")),
                    "val_sharpe": float(item.get("val_sharpe", fallback_val_sharpe)),
                    "total_return": float(item.get("total_return", fallback_total_return)),
                },
            )

    if not normalized_metrics_by_fold:
        default_metrics_by_fold, default_metrics_agg, default_val_score = _build_phase3_default_metrics(
            val_sharpe=fallback_val_sharpe,
            total_return=fallback_total_return,
        )
        metrics_agg_raw = payload.get("metrics_agg")
        if isinstance(metrics_agg_raw, dict):
            normalized_metrics_agg = dict(metrics_agg_raw)
            normalized_metrics_agg.setdefault("n_folds", default_metrics_agg["n_folds"])
            normalized_metrics_agg.setdefault("val_sharpe_mean", default_metrics_agg["val_sharpe_mean"])
            normalized_metrics_agg.setdefault("total_return_mean", default_metrics_agg["total_return_mean"])
        else:
            normalized_metrics_agg = default_metrics_agg
        val_score = float(payload.get("val_score", default_val_score))
        return default_metrics_by_fold, normalized_metrics_agg, val_score

    sharpe_values = [float(item["val_sharpe"]) for item in normalized_metrics_by_fold]
    total_return_values = [float(item["total_return"]) for item in normalized_metrics_by_fold]
    computed_metrics_agg = {
        "n_folds": len(normalized_metrics_by_fold),
        "val_sharpe_mean": float(np.mean(sharpe_values)),
        "total_return_mean": float(np.mean(total_return_values)),
    }

    metrics_agg_raw = payload.get("metrics_agg")
    if isinstance(metrics_agg_raw, dict):
        normalized_metrics_agg = dict(metrics_agg_raw)
    else:
        normalized_metrics_agg = {}
    normalized_metrics_agg.setdefault("n_folds", computed_metrics_agg["n_folds"])
    normalized_metrics_agg.setdefault("val_sharpe_mean", computed_metrics_agg["val_sharpe_mean"])
    normalized_metrics_agg.setdefault("total_return_mean", computed_metrics_agg["total_return_mean"])

    val_score = float(payload.get("val_score", normalized_metrics_agg["val_sharpe_mean"]))
    return normalized_metrics_by_fold, normalized_metrics_agg, val_score


def _build_soft_score_row(
    *,
    val_sharpe: float,
    total_return: float,
    metrics_agg: dict[str, Any] | None,
) -> dict[str, float]:
    normalized_metrics = dict(metrics_agg or {})
    max_drawdown = _resolve_first_numeric(
        normalized_metrics.get("max_drawdown_mean"),
        normalized_metrics.get("max_drawdown"),
        normalized_metrics.get("mdd"),
    )
    turnover = _resolve_first_numeric(
        normalized_metrics.get("turnover_mean"),
        normalized_metrics.get("turnover"),
        normalized_metrics.get("avg_turnover_ratio"),
        normalized_metrics.get("mean_turnover_ratio"),
    )
    return {
        "sharpe": float(val_sharpe),
        "cagr": float(total_return),
        "max_drawdown": float("nan") if max_drawdown is None else float(max_drawdown),
        "turnover": float("nan") if turnover is None else float(turnover),
    }


def _apply_soft_scores_to_auto_iteration_trials(
    trials: list[AutoIterationTrialResult],
    *,
    score_weights: dict[str, float],
) -> None:
    if not trials:
        return
    rows = [
        _build_soft_score_row(
            val_sharpe=item.val_sharpe,
            total_return=item.total_return,
            metrics_agg=item.metrics_agg,
        )
        for item in trials
    ]
    scores = compute_rank_val_scores(rows, weights=score_weights)
    for item, score in zip(trials, scores):
        item.val_score = float(score)


def _apply_soft_scores_to_finalist_candidates(
    finalists: list[FinalistCandidate],
    *,
    score_weights: dict[str, float],
) -> None:
    if not finalists:
        return
    rows = [
        _build_soft_score_row(
            val_sharpe=item.val_sharpe,
            total_return=item.total_return,
            metrics_agg=item.metrics_agg,
        )
        for item in finalists
    ]
    scores = compute_rank_val_scores(rows, weights=score_weights)
    for item, score in zip(finalists, scores):
        item.val_score = float(score)


def _apply_soft_scores_to_final_optuna_trials(
    trials: list[FinalOptunaTrialResult],
    *,
    score_weights: dict[str, float],
) -> None:
    if not trials:
        return
    rows = [
        _build_soft_score_row(
            val_sharpe=item.val_sharpe,
            total_return=item.total_return,
            metrics_agg=item.metrics_agg,
        )
        for item in trials
    ]
    scores = compute_rank_val_scores(rows, weights=score_weights)
    for item, score in zip(trials, scores):
        item.val_score = float(score)


def _phase3_trial_sort_key(
    *,
    val_score: float,
    val_sharpe: float,
    total_return: float,
    seed: int,
    structural_id: int,
) -> tuple[float, float, float, int, int]:
    return (
        float(val_score),
        -float(val_sharpe),
        -float(total_return),
        int(seed),
        int(structural_id),
    )


def _phase3_final_optuna_objective_formula(
    *,
    aggregate_method: str,
    aggregate_std_penalty: float,
) -> str:
    method = str(aggregate_method).strip().lower()
    if method == "mean_std":
        return (
            "val_score = -(mean(seed val_sharpe) - "
            f"{float(aggregate_std_penalty):.6f} * std(seed val_sharpe))"
        )
    return "val_score = -median(seed val_sharpe)"


def _phase3_final_optuna_resolve_raw_objective_score(
    *,
    val_sharpe: float,
    metrics_agg: dict[str, Any],
    aggregate_method: str,
    aggregate_std_penalty: float,
) -> float:
    method = str(aggregate_method).strip().lower()
    if method == "mean_std":
        sharpe_mean = float(metrics_agg.get("seed_agg_val_sharpe_mean", val_sharpe))
        sharpe_std = float(metrics_agg.get("seed_agg_val_sharpe_std", 0.0))
        return -(
            float(sharpe_mean)
            - (float(aggregate_std_penalty) * float(sharpe_std))
        )
    sharpe_median = float(metrics_agg.get("seed_agg_val_sharpe_median", val_sharpe))
    return -float(sharpe_median)


def _phase3_final_optuna_score_payload(
    *,
    val_sharpe: float,
    total_return: float,
    metrics_agg: dict[str, Any],
    aggregate_method: str,
    aggregate_std_penalty: float,
    runtime_mode: str,
    hard_filters: PromotionHardFilters,
) -> dict[str, Any]:
    raw_score = _phase3_final_optuna_resolve_raw_objective_score(
        val_sharpe=float(val_sharpe),
        metrics_agg=dict(metrics_agg),
        aggregate_method=str(aggregate_method),
        aggregate_std_penalty=float(aggregate_std_penalty),
    )
    hard_filters_passed, hard_filter_reason = _passes_promotion_hard_filters(
        identifier="final_optuna_trial",
        runtime_mode=runtime_mode,
        hard_filters=hard_filters,
        total_return=float(total_return),
        metrics_agg=dict(metrics_agg),
    )
    score = float(raw_score)
    if not hard_filters_passed:
        score += float(PHASE3_FINAL_OPTUNA_HARD_FILTER_OBJECTIVE_PENALTY)
    return {
        "direction": "minimize",
        "formula": _phase3_final_optuna_objective_formula(
            aggregate_method=str(aggregate_method),
            aggregate_std_penalty=float(aggregate_std_penalty),
        ),
        "aggregate_method": str(aggregate_method).strip().lower(),
        "std_penalty": float(aggregate_std_penalty),
        "raw_score": float(raw_score),
        "score": float(score),
        "hard_filters_passed": bool(hard_filters_passed),
        "hard_filter_reason": None if hard_filter_reason is None else str(hard_filter_reason),
        "hard_filter_failure_penalty": float(PHASE3_FINAL_OPTUNA_HARD_FILTER_OBJECTIVE_PENALTY),
    }


def select_structural_champions(
    results: list[AutoIterationTrialResult],
    *,
    top_k_diffusion: int,
    top_k_non_diffusion: int,
    hard_filters: PromotionHardFilters | None = None,
    diffusion_real_filters: PromotionHardFilters | None = None,
    runtime_mode: str = "SMOKE",
    score_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    if (
        int(top_k_diffusion) != PHASE3_TOP_K_DIFFUSION
        or int(top_k_non_diffusion) != PHASE3_TOP_K_NON_DIFFUSION
    ):
        raise ValueError(
            "Phase3 champion selection is fixed to target Top-2 diffusion + Top-2 non-diffusion "
            "(minimum one diffusion + non-diffusion fallback).",
        )
    all_diffusion_candidates = [item for item in results if _is_diffusion_algorithm(item.algorithm)]
    diffusion_candidates = list(all_diffusion_candidates)
    non_diffusion_candidates = [item for item in results if not _is_diffusion_algorithm(item.algorithm)]
    diffusion_rejections: list[str] = []
    non_diffusion_rejections: list[str] = []

    if hard_filters is not None and hard_filters.applies_to(runtime_mode):
        filtered_diffusion: list[AutoIterationTrialResult] = []
        for item in diffusion_candidates:
            passed, reason = _passes_promotion_hard_filters(
                identifier=(
                    f"{item.variant.signature}/{item.algorithm}/seed{item.seed}/sid{item.structural_id}"
                ),
                runtime_mode=runtime_mode,
                hard_filters=hard_filters,
                total_return=item.total_return,
                metrics_agg=item.metrics_agg,
            )
            if passed:
                filtered_diffusion.append(item)
            elif reason is not None:
                diffusion_rejections.append(reason)
        diffusion_candidates = filtered_diffusion

        filtered_non_diffusion: list[AutoIterationTrialResult] = []
        for item in non_diffusion_candidates:
            passed, reason = _passes_promotion_hard_filters(
                identifier=(
                    f"{item.variant.signature}/{item.algorithm}/seed{item.seed}/sid{item.structural_id}"
                ),
                runtime_mode=runtime_mode,
                hard_filters=hard_filters,
                total_return=item.total_return,
                metrics_agg=item.metrics_agg,
            )
            if passed:
                filtered_non_diffusion.append(item)
            elif reason is not None:
                non_diffusion_rejections.append(reason)
        non_diffusion_candidates = filtered_non_diffusion

    resolved_score_weights = dict(score_weights or DEFAULT_SCORE_WEIGHTS)
    _apply_soft_scores_to_auto_iteration_trials(
        diffusion_candidates,
        score_weights=resolved_score_weights,
    )
    _apply_soft_scores_to_auto_iteration_trials(
        non_diffusion_candidates,
        score_weights=resolved_score_weights,
    )
    _apply_soft_scores_to_auto_iteration_trials(
        all_diffusion_candidates,
        score_weights=resolved_score_weights,
    )
    diffusion = sorted(
        diffusion_candidates,
        key=lambda x: _phase3_trial_sort_key(
            val_score=x.val_score,
            val_sharpe=x.val_sharpe,
            total_return=x.total_return,
            seed=x.seed,
            structural_id=x.structural_id,
        ),
    )
    non_diffusion = sorted(
        non_diffusion_candidates,
        key=lambda x: _phase3_trial_sort_key(
            val_score=x.val_score,
            val_sharpe=x.val_sharpe,
            total_return=x.total_return,
            seed=x.seed,
            structural_id=x.structural_id,
        ),
    )
    all_diffusion_ranked = sorted(
        all_diffusion_candidates,
        key=lambda x: _phase3_trial_sort_key(
            val_score=x.val_score,
            val_sharpe=x.val_sharpe,
            total_return=x.total_return,
            seed=x.seed,
            structural_id=x.structural_id,
        ),
    )

    if not diffusion and not non_diffusion and not all_diffusion_ranked:
        raise RuntimeError("No candidates remain after filtering; cannot select champions.")
    total_slots = max(0, int(top_k_diffusion)) + max(0, int(top_k_non_diffusion))
    min_diffusion_required = 1 if all_diffusion_ranked else 0
    min_diffusion_required = min(int(PHASE3_MIN_DIFFUSION), int(total_slots), int(min_diffusion_required))
    if top_k_non_diffusion > 0 and not non_diffusion and total_slots > min_diffusion_required:
        rejected_msg = ""
        if non_diffusion_rejections:
            rejected_msg = f" hard_filter_rejections={non_diffusion_rejections[:3]}"
        raise RuntimeError(f"No non-diffusion trials were produced.{rejected_msg}")

    diffusion_real_pass: list[AutoIterationTrialResult] = []
    diffusion_real_rejections: list[str] = []
    active_real_filters = diffusion_real_filters
    if active_real_filters is None:
        active_real_filters = hard_filters
    if active_real_filters is not None and active_real_filters.applies_to("REAL"):
        for item in diffusion:
            passed, reason = _passes_promotion_hard_filters(
                identifier=(
                    f"{item.variant.signature}/{item.algorithm}/seed{item.seed}/sid{item.structural_id}"
                ),
                runtime_mode="REAL",
                hard_filters=active_real_filters,
                total_return=item.total_return,
                metrics_agg=item.metrics_agg,
            )
            if passed:
                diffusion_real_pass.append(item)
            elif reason is not None:
                diffusion_real_rejections.append(reason)
    else:
        diffusion_real_pass = list(diffusion)

    forced_keep_best_diffusion = False
    min_diffusion_backfill = False
    if diffusion_real_pass:
        promoted_diffusion = diffusion_real_pass[: max(0, int(top_k_diffusion))]
    else:
        promoted_diffusion = []
        if diffusion:
            promoted_diffusion = [diffusion[0]]
            forced_keep_best_diffusion = True

    if len(promoted_diffusion) < min_diffusion_required:
        used_diffusion_ids = {id(item) for item in promoted_diffusion}
        for item in all_diffusion_ranked:
            if id(item) in used_diffusion_ids:
                continue
            promoted_diffusion.append(item)
            forced_keep_best_diffusion = True
            min_diffusion_backfill = True
            break

    fallback_to_non_diffusion_slots = max(
        0,
        total_slots - len(promoted_diffusion) - max(0, int(top_k_non_diffusion)),
    )
    required_non_diffusion = max(0, total_slots - len(promoted_diffusion))
    if len(non_diffusion) < required_non_diffusion:
        raise RuntimeError(
            "Insufficient non-diffusion trials after diffusion fallback: "
            f"required={required_non_diffusion}, got={len(non_diffusion)}.",
        )
    promoted_non_diffusion = non_diffusion[:required_non_diffusion]

    promoted_total = len(promoted_diffusion) + len(promoted_non_diffusion)
    if promoted_total != total_slots:
        raise RuntimeError(
            "Champion selection did not produce expected finalists: "
            f"expected={total_slots}, got={promoted_total}.",
        )
    min_diffusion_satisfied = len(promoted_diffusion) >= min_diffusion_required

    print(
        "AUTO_PROMOTION_DIFFUSION_GATE "
        f"diffusion_candidates={len(diffusion)} "
        f"diffusion_pool_total={len(all_diffusion_ranked)} "
        f"diffusion_pass_hard_filter={len(diffusion_real_pass)} "
        f"diffusion_promoted={len(promoted_diffusion)} "
        f"min_diffusion_required={min_diffusion_required} "
        f"min_diffusion_satisfied={int(min_diffusion_satisfied)} "
        f"fallback_to_non_diffusion_slots={fallback_to_non_diffusion_slots} "
        f"forced_keep_best_diffusion={int(forced_keep_best_diffusion)} "
        f"min_diffusion_backfill={int(min_diffusion_backfill)}",
        flush=True,
    )
    if diffusion_real_rejections:
        print(
            "AUTO_PROMOTION_DIFFUSION_REJECTED "
            f"examples={diffusion_real_rejections[:3]}",
            flush=True,
        )

    return {
        "diffusion": promoted_diffusion,
        "non_diffusion": promoted_non_diffusion[: max(0, total_slots - len(promoted_diffusion))],
        "meta": {
            "diffusion_candidates": len(diffusion),
            "diffusion_pool_total": len(all_diffusion_ranked),
            "diffusion_pass_hard_filter": len(diffusion_real_pass),
            "diffusion_promoted": len(promoted_diffusion),
            "min_diffusion_required": int(min_diffusion_required),
            "min_diffusion_satisfied": bool(min_diffusion_satisfied),
            "fallback_to_non_diffusion_slots": int(fallback_to_non_diffusion_slots),
            "forced_keep_best_diffusion": bool(forced_keep_best_diffusion),
            "min_diffusion_backfill": bool(min_diffusion_backfill),
            "diffusion_hard_filter_rejections": diffusion_real_rejections[:10],
        },
    }


def _run_single_structural_sb3_trial(
    *,
    variant: MatrixVariant,
    algorithm: str,
    seed: int,
    structural_id: int,
    logit_scale: float,
    cash_scale: float,
    topk: int | None,
    validation_folds: list[dict[str, str]],
    env_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    rl_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    run_dir: Path,
    dry_run: bool,
    deploy_after_trial: bool = True,
    fold_prune_hook: Callable[[dict[str, Any]], tuple[bool, str | None]] | None = None,
) -> Phase3TrialSummary:
    _append_local_deps()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    import torch
    from gymnasium import spaces
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    from src.envs import StockEnv
    from src.policies import load_policy

    algorithm = _normalize_algorithm_name(algorithm)
    _set_seed(seed)
    torch.manual_seed(seed)
    runtime_mode = "SMOKE" if dry_run or bool(env_cfg.get("use_tiny_data", False)) else "REAL"
    sb3_device = _resolve_torch_device(
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
        stage_name=f"structural_auto_iteration.{algorithm}",
    )
    _configure_torch_runtime_acceleration(
        context=f"structural_auto_iteration.{algorithm}",
        resolved_device=sb3_device,
    )

    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)
    env_kwargs = _build_env_kwargs(
        env_cfg=env_cfg,
        tiny_paths=tiny_paths,
        fee_schedule=fee_schedule,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        topk=topk,
    )
    train_env_base_kwargs, random_reset_start, min_episode_steps = _build_training_env_kwargs(
        env_kwargs=env_kwargs,
        rl_cfg=rl_cfg,
        stage_name=f"structural_auto_iteration.{algorithm}",
    )
    probe_env = StockEnv(**env_kwargs)
    try:
        obs_space = probe_env.observation_space
        input_features = int(obs_space.spaces["x_adj"].shape[-1])
    finally:
        probe_env.close()

    class StructuralFeatureExtractor(BaseFeaturesExtractor):
        def __init__(
            self,
            observation_space: spaces.Dict,
            *,
            temporal_name: str,
            mixer_name: str,
            model_cfg_local: dict[str, Any],
        ) -> None:
            macro_dim = int(observation_space.spaces["macro"].shape[0])
            w_prev_dim = int(observation_space.spaces["w_prev"].shape[0])
            temporal = _build_temporal_encoder(
                temporal_name=temporal_name,
                input_features=input_features,
                model_cfg=model_cfg_local,
                run_mode=runtime_mode,
            )
            d_model = int(temporal.output_dim)
            features_dim = int((2 * d_model) + macro_dim + w_prev_dim + w_prev_dim)
            super().__init__(observation_space, features_dim=features_dim)
            self.temporal = temporal
            self.mixer = _build_cross_asset_mixer(
                mixer_name=mixer_name,
                d_model=d_model,
                model_cfg=model_cfg_local,
            )

        def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
            x_adj = observations["x_adj"]
            tradeable_mask = observations["tradeable_mask"] > 0.5
            macro = observations["macro"]
            w_prev = observations["w_prev"]
            delta_exec = observations["delta_exec"]

            h_stock = self.temporal(x_adj)
            h_mixed = self.mixer(h_stock, tradeable_mask)
            h_final = torch.cat([h_stock, h_mixed], dim=-1)
            mask_expanded = tradeable_mask.unsqueeze(-1).to(dtype=h_final.dtype)
            pooled = (h_final * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1.0)
            return torch.cat([pooled, macro, w_prev, delta_exec], dim=-1)

    sac_cfg_for_policy = dict(rl_cfg.get("sac", {}))
    sac_share_features_extractor = _resolve_bool_flag(
        sac_cfg_for_policy.get(
            "share_features_extractor",
            rl_cfg.get("sac_share_features_extractor", rl_cfg.get("share_features_extractor", True)),
        ),
        stage_name="structural_auto_iteration.sac",
        field_name="sac.share_features_extractor",
        default=True,
    )
    policy_kwargs = {
        "features_extractor_class": StructuralFeatureExtractor,
        "features_extractor_kwargs": {
            "temporal_name": variant.temporal,
            "mixer_name": variant.mixer,
            "model_cfg_local": model_cfg,
        },
        "net_arch": [int(v) for v in rl_cfg.get("net_arch", [128, 128])],
    }
    print(
        "STRUCTURAL_TRIAL_START "
        f"algorithm={algorithm} "
        f"structural_id={structural_id} "
        f"variant={variant.signature} "
        f"seed={seed} "
        f"logit_scale={logit_scale:.2f} "
        f"cash_scale={cash_scale:.2f} "
        f"topk={topk} "
        f"folds={len(validation_folds)} "
        f"random_reset_start={random_reset_start} "
        f"min_episode_steps={min_episode_steps} "
        f"sac_share_features_extractor={sac_share_features_extractor}",
        flush=True,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    trial_key = _build_phase3_trial_key(
        variant=variant,
        algorithm=algorithm,
        structural_id=structural_id,
        seed=seed,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        topk=topk,
        lookback=_to_optional_int(env_cfg.get("lookback")),
    )
    trial_spec_path = _phase3_trial_spec_path(run_dir)
    trial_state = _ensure_phase3_trial_state(
        stage_name="Phase3 structural_auto_iteration",
        trial_key=trial_key,
        variant=variant,
        algorithm=algorithm,
        seed=seed,
        structural_id=structural_id,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        topk=topk,
        validation_folds=validation_folds,
        run_dir=run_dir,
        trial_spec_path=trial_spec_path if trial_spec_path.exists() else None,
        artifact_policy={
            "deploy_after_trial": bool(deploy_after_trial),
        },
    )
    if str(trial_state.get("status", "")).strip().lower() == "pruned":
        raise _Phase3FoldPruned(str(trial_state.get("last_error", "phase3_fold_pruned")))
    cached_summary = _load_phase3_trial_summary(run_dir)
    if cached_summary is not None:
        checkpoint_path = cached_summary[2]
        _update_phase3_trial_state(
            run_dir,
            lambda state, checkpoint_path=checkpoint_path: {
                **state,
                "status": "done",
                "status_semantic": "done",
                "checkpoint_path": _serialize_optional_path(checkpoint_path),
                "deploy": {
                    **dict(state.get("deploy", {})),
                    "status": "done" if checkpoint_path is not None else "skipped",
                    "checkpoint_path": _serialize_optional_path(checkpoint_path),
                },
                "artifact_policy": {
                    **dict(state.get("artifact_policy", {})),
                    "mode": "deploy_after_trial" if deploy_after_trial else "screening_only",
                    "deploy_after_trial": bool(deploy_after_trial),
                    "checkpoint_expected": bool(deploy_after_trial),
                    "checkpoint_generated": bool(checkpoint_path is not None),
                },
                "last_error": None,
            },
        )
        return cached_summary
    _update_phase3_trial_state(
        run_dir,
        lambda state: {
            **state,
            "status": "running",
            "last_error": None,
        },
    )

    def _train_sb3_model(*, train_env_kwargs: dict[str, Any], train_seed: int) -> Any:
        def make_env() -> StockEnv:
            return StockEnv(**train_env_kwargs)

        if algorithm == "sac":
            sac_cfg = dict(sac_cfg_for_policy)
            sb3_n_envs = _resolve_sb3_n_envs(
                rl_cfg=rl_cfg,
                algo_cfg=sac_cfg,
                stage_name="structural_auto_iteration.sac",
            )
            sb3_vec_env_backend = _resolve_sb3_vec_env_backend(
                rl_cfg=rl_cfg,
                algo_cfg=sac_cfg,
                stage_name="structural_auto_iteration.sac",
            )
            sb3_vec_env_start_method = _resolve_sb3_vec_env_start_method(
                rl_cfg=rl_cfg,
                algo_cfg=sac_cfg,
                stage_name="structural_auto_iteration.sac",
            )
            vec_env = _build_sb3_vec_env(
                make_env=make_env,
                n_envs=sb3_n_envs,
                backend=sb3_vec_env_backend,
                start_method=sb3_vec_env_start_method,
            )
            total_timesteps = int(
                sac_cfg.get("dry_run_timesteps", 48)
                if dry_run
                else sac_cfg.get("total_timesteps", 20_000),
            )
            model_local = SAC(
                policy="MultiInputPolicy",
                env=vec_env,
                learning_rate=float(sac_cfg.get("learning_rate", rl_cfg.get("learning_rate", 3e-4))),
                buffer_size=int(sac_cfg.get("buffer_size", rl_cfg.get("buffer_size", 512))),
                learning_starts=int(sac_cfg.get("learning_starts", rl_cfg.get("learning_starts", 4))),
                batch_size=int(sac_cfg.get("batch_size", rl_cfg.get("batch_size", 8))),
                tau=float(sac_cfg.get("tau", rl_cfg.get("tau", 0.005))),
                gamma=float(sac_cfg.get("gamma", rl_cfg.get("gamma", 0.99))),
                train_freq=(int(sac_cfg.get("train_freq", rl_cfg.get("train_freq", 1))), "step"),
                gradient_steps=int(sac_cfg.get("gradient_steps", rl_cfg.get("gradient_steps", 1))),
                policy_kwargs={
                    **policy_kwargs,
                    "share_features_extractor": sac_share_features_extractor,
                },
                seed=train_seed,
                device=sb3_device,
                verbose=0,
            )
        elif algorithm == "ppo":
            ppo_cfg = dict(rl_cfg.get("ppo", {}))
            sb3_n_envs = _resolve_sb3_n_envs(
                rl_cfg=rl_cfg,
                algo_cfg=ppo_cfg,
                stage_name="structural_auto_iteration.ppo",
            )
            sb3_vec_env_backend = _resolve_sb3_vec_env_backend(
                rl_cfg=rl_cfg,
                algo_cfg=ppo_cfg,
                stage_name="structural_auto_iteration.ppo",
            )
            sb3_vec_env_start_method = _resolve_sb3_vec_env_start_method(
                rl_cfg=rl_cfg,
                algo_cfg=ppo_cfg,
                stage_name="structural_auto_iteration.ppo",
            )
            vec_env = _build_sb3_vec_env(
                make_env=make_env,
                n_envs=sb3_n_envs,
                backend=sb3_vec_env_backend,
                start_method=sb3_vec_env_start_method,
            )
            total_timesteps = int(
                ppo_cfg.get("dry_run_timesteps", 256)
                if dry_run
                else ppo_cfg.get("total_timesteps", 50_000),
            )
            model_local = PPO(
                policy="MultiInputPolicy",
                env=vec_env,
                learning_rate=float(ppo_cfg.get("learning_rate", 3e-4)),
                n_steps=int(ppo_cfg.get("n_steps", 128)),
                batch_size=int(ppo_cfg.get("batch_size", 64)),
                n_epochs=int(ppo_cfg.get("n_epochs", 4)),
                gamma=float(ppo_cfg.get("gamma", 0.99)),
                gae_lambda=float(ppo_cfg.get("gae_lambda", 0.95)),
                ent_coef=float(ppo_cfg.get("ent_coef", 0.0)),
                clip_range=float(ppo_cfg.get("clip_range", 0.2)),
                policy_kwargs=policy_kwargs,
                seed=train_seed,
                device=sb3_device,
                verbose=0,
            )
        else:
            raise ValueError(f"Unsupported SB3 algorithm for structural run: {algorithm}")
        try:
            model_local.learn(total_timesteps=total_timesteps, progress_bar=False)
        finally:
            vec_env.close()
        return model_local

    try:
        if validation_folds:
            metrics_by_fold: list[dict[str, Any]] = []
            for idx, fold in enumerate(validation_folds, start=1):
                fold_id = str(fold["fold_id"])
                cached_fold = _load_phase3_fold_summary(run_dir=run_dir, fold_id=fold_id)
                if cached_fold is not None:
                    metrics_by_fold.append(copy.deepcopy(cached_fold))
                    _update_phase3_trial_state(
                        run_dir,
                        lambda state, fold_id=fold_id: {
                            **state,
                            "folds": {
                                **dict(state.get("folds", {})),
                                fold_id: {
                                    **dict(dict(state.get("folds", {})).get(fold_id, {})),
                                    "status": "done",
                                    "summary_path": str(_phase3_fold_summary_path(run_dir, fold_id)),
                                },
                            },
                        },
                    )
                    continue

                _update_phase3_trial_state(
                    run_dir,
                    lambda state, fold_id=fold_id: {
                        **state,
                        "folds": {
                            **dict(state.get("folds", {})),
                            fold_id: {
                                **dict(dict(state.get("folds", {})).get(fold_id, {})),
                                "status": "running",
                                "summary_path": str(_phase3_fold_summary_path(run_dir, fold_id)),
                            },
                        },
                    },
                )
                fold_train_env_kwargs = dict(train_env_base_kwargs)
                fold_train_env_kwargs["episode_end_date"] = fold["train_end"]
                fold_model = _train_sb3_model(
                    train_env_kwargs=fold_train_env_kwargs,
                    train_seed=seed + (idx * 1_000),
                )
                fold_eval_policy = load_policy(algorithm, checkpoint_path=None, meta={"model": fold_model})
                fold_eval_env_kwargs = dict(env_kwargs)
                fold_eval_env_kwargs["episode_start_date"] = fold["val_start"]
                fold_eval_env_kwargs["episode_end_date"] = fold["val_end"]
                fold_metrics = _evaluate_matrix_policy(
                    fold_eval_policy,
                    env_kwargs=fold_eval_env_kwargs,
                    seed=seed + 19 + idx,
                )
                fold_payload = {
                    "fold_id": fold_id,
                    "train_end": fold["train_end"],
                    "val_start": fold["val_start"],
                    "val_end": fold["val_end"],
                    "val_sharpe": float(fold_metrics["val_sharpe"]),
                    "total_return": float(fold_metrics["total_return"]),
                    "max_drawdown": float(fold_metrics["max_drawdown"]),
                    "turnover": float(fold_metrics["turnover"]),
                }
                _write_phase3_fold_summary(run_dir=run_dir, fold_payload=fold_payload)
                metrics_by_fold.append(copy.deepcopy(fold_payload))
                _update_phase3_trial_state(
                    run_dir,
                    lambda state, fold_id=fold_id: {
                        **state,
                        "folds": {
                            **dict(state.get("folds", {})),
                            fold_id: {
                                **dict(dict(state.get("folds", {})).get(fold_id, {})),
                                "status": "done",
                                "summary_path": str(_phase3_fold_summary_path(run_dir, fold_id)),
                            },
                        },
                    },
                )
                if fold_prune_hook is not None:
                    should_prune, prune_reason = fold_prune_hook(
                        {
                            "fold_index": int(idx),
                            "fold": dict(fold),
                            "fold_metrics": dict(metrics_by_fold[-1]),
                            "metrics_by_fold": copy.deepcopy(metrics_by_fold),
                        },
                    )
                    if should_prune:
                        _update_phase3_trial_state(
                            run_dir,
                            lambda state, prune_reason=prune_reason: {
                                **state,
                                "status": "pruned",
                                "last_error": str(prune_reason or "phase3_fold_pruned"),
                            },
                        )
                        raise _Phase3FoldPruned(prune_reason or "phase3_fold_pruned")

            metrics_agg, val_score = _build_metrics_payload_from_folds(metrics_by_fold)
            val_sharpe = float(metrics_agg["val_sharpe_mean"])
            total_return = float(metrics_agg["total_return_mean"])
            model = None
            if deploy_after_trial:
                _update_phase3_trial_state(
                    run_dir,
                    lambda state: {
                        **state,
                        "deploy": {
                            **dict(state.get("deploy", {})),
                            "status": "running",
                        },
                    },
                )
                deploy_env_kwargs = dict(train_env_base_kwargs)
                deploy_env_kwargs["episode_end_date"] = validation_folds[-1]["val_end"]
                model = _train_sb3_model(
                    train_env_kwargs=deploy_env_kwargs,
                    train_seed=seed + 999_001,
                )
        else:
            if deploy_after_trial:
                _update_phase3_trial_state(
                    run_dir,
                    lambda state: {
                        **state,
                        "deploy": {
                            **dict(state.get("deploy", {})),
                            "status": "running",
                        },
                    },
                )
            model = _train_sb3_model(
                train_env_kwargs=train_env_base_kwargs,
                train_seed=seed,
            )
            eval_policy = load_policy(algorithm, checkpoint_path=None, meta={"model": model})
            metrics_by_fold, metrics_agg, val_score = _evaluate_policy_with_validation_folds(
                eval_policy,
                env_kwargs=env_kwargs,
                seed=seed + 19,
                validation_folds=validation_folds,
            )
            val_sharpe = float(metrics_agg["val_sharpe_mean"])
            total_return = float(metrics_agg["total_return_mean"])

        checkpoint_path: Path | None = None
        if deploy_after_trial:
            if model is None:
                raise RuntimeError("Phase3 structural_auto_iteration expected deploy model before checkpoint save.")
            checkpoint_name = (
                f"{variant.signature}_{algorithm}_sid{structural_id}_seed{seed}"
                f"_ls{_safe_float_tag(logit_scale)}_cs{_safe_float_tag(cash_scale)}.pt"
            )
            checkpoint_path = run_dir / "checkpoints" / checkpoint_name
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "algorithm": algorithm,
                    "policy_state_dict": model.policy.state_dict(),
                    "seed": seed,
                    "variant": variant.signature,
                    "structural_id": structural_id,
                    "logit_scale": logit_scale,
                    "cash_scale": cash_scale,
                    "topk": topk,
                    "val_sharpe": val_sharpe,
                    "total_return": total_return,
                    "metrics_by_fold": metrics_by_fold,
                    "metrics_agg": metrics_agg,
                    "val_score": val_score,
                    "model_cfg": model_cfg,
                },
                checkpoint_path,
            )
        scale_source, default_center_logit, default_center_cash = _resolve_phase3_trial_scale_metadata(
            run_dir=run_dir,
        )
        _write_phase3_trial_summary(
            run_dir=run_dir,
            payload={
                "variant": variant.signature,
                "algorithm": algorithm,
                "seed": int(seed),
                "structural_id": int(structural_id),
                "logit_scale": float(logit_scale),
                "cash_scale": float(cash_scale),
                "topk": None if topk is None else int(topk),
                "val_sharpe": float(val_sharpe),
                "total_return": float(total_return),
                "checkpoint_path": _serialize_optional_path(checkpoint_path),
                "metrics_by_fold": copy.deepcopy(metrics_by_fold),
                "metrics_agg": copy.deepcopy(metrics_agg),
                "val_score": float(val_score),
                **_phase3_summary_metric_fields(
                    metrics_agg=metrics_agg,
                    val_sharpe=float(val_sharpe),
                ),
                **_phase3_summary_scale_fields(
                    scale_source=scale_source,
                    default_logit_scale=default_center_logit,
                    default_cash_scale=default_center_cash,
                ),
                "artifact_policy": {
                    "mode": "deploy_after_trial" if deploy_after_trial else "screening_only",
                    "deploy_after_trial": bool(deploy_after_trial),
                    "checkpoint_expected": bool(deploy_after_trial),
                    "checkpoint_generated": bool(checkpoint_path is not None),
                },
            },
        )
        _update_phase3_trial_state(
            run_dir,
            lambda state, checkpoint_path=checkpoint_path: {
                **state,
                "status": "done",
                "status_semantic": "done",
                "checkpoint_path": _serialize_optional_path(checkpoint_path),
                "last_error": None,
                "artifact_policy": {
                    **dict(state.get("artifact_policy", {})),
                    "mode": "deploy_after_trial" if deploy_after_trial else "screening_only",
                    "deploy_after_trial": bool(deploy_after_trial),
                    "checkpoint_expected": bool(deploy_after_trial),
                    "checkpoint_generated": bool(checkpoint_path is not None),
                },
                "deploy": {
                    **dict(state.get("deploy", {})),
                    "status": "done" if checkpoint_path is not None else "skipped",
                    "checkpoint_path": _serialize_optional_path(checkpoint_path),
                },
            },
        )
        return val_sharpe, total_return, checkpoint_path, metrics_by_fold, metrics_agg, val_score
    except _Phase3FoldPruned:
        raise
    except Exception as exc:
        _update_phase3_trial_state(
            run_dir,
            lambda state, exc=exc: {
                **state,
                "status": "failed",
                "last_error": f"{type(exc).__name__}: {exc}",
            },
        )
        raise


def _collect_behavior_dataset_for_diffusion(
    *,
    env_kwargs: dict[str, Any],
    seed: int,
) -> list[
    tuple[
        dict[str, np.ndarray],
        np.ndarray,
        float,
        dict[str, np.ndarray],
        bool,
        dict[str, Any],
    ]
]:
    from src.envs import StockEnv

    env = StockEnv(**env_kwargs)
    transitions: list[
        tuple[
            dict[str, np.ndarray],
            np.ndarray,
            float,
            dict[str, np.ndarray],
            bool,
            dict[str, Any],
        ]
    ] = []
    try:
        obs, _ = env.reset(seed=seed)

        while True:
            target_weights = build_equal_weight_target(obs["tradeable_mask"])
            expert_action = np.clip(2.0 * target_weights - 1.0, -1.0, 1.0).astype(np.float32)

            next_obs, reward, terminated, truncated, info = env.step(expert_action)
            done = bool(terminated or truncated)
            transition = (
                {key: np.asarray(value, dtype=np.float32).copy() for key, value in obs.items()},
                np.asarray(expert_action, dtype=np.float32).copy(),
                float(reward),
                {key: np.asarray(value, dtype=np.float32).copy() for key, value in next_obs.items()},
                done,
                dict(info),
            )
            transitions.append(transition)
            obs = next_obs
            if done:
                break
    finally:
        env.close()

    if not transitions:
        raise RuntimeError("Diffusion dataset collection returned zero samples.")

    return transitions


def _run_single_diffusion_trial(
    *,
    variant: MatrixVariant,
    algorithm: str,
    seed: int,
    structural_id: int,
    logit_scale: float,
    cash_scale: float,
    topk: int | None,
    validation_folds: list[dict[str, str]],
    env_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    rl_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    run_dir: Path,
    dry_run: bool,
    deploy_after_trial: bool = True,
    repair_context: dict[str, Any] | None = None,
    fold_prune_hook: Callable[[dict[str, Any]], tuple[bool, str | None]] | None = None,
) -> Phase3TrialSummary:
    _append_local_deps()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    import torch

    from src.data import read_offline_dataset, transitions_to_offline_dataset, write_offline_dataset
    from src.rl_agents import get_rl_agent_class

    _set_seed(seed)
    torch.manual_seed(seed)
    runtime_mode = "SMOKE" if dry_run or bool(env_cfg.get("use_tiny_data", False)) else "REAL"
    device = torch.device(
        _resolve_torch_device(
            runtime_mode=runtime_mode,
            rl_cfg=rl_cfg,
            stage_name=f"structural_diffusion_{algorithm}",
        ),
    )
    normalized_algorithm = _validate_diffusion_algorithm_mode(
        algorithm=algorithm,
        runtime_mode=runtime_mode,
    )
    repair_payload = copy.deepcopy(dict(repair_context or {}))
    reuse_existing_offline_dataset = bool(repair_payload.get("reuse_existing_offline_dataset", False))
    repair_notes = [
        str(item).strip()
        for item in _as_list(repair_payload.get("notes", []))
        if str(item).strip()
    ]

    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)
    env_kwargs = _build_env_kwargs(
        env_cfg=env_cfg,
        tiny_paths=tiny_paths,
        fee_schedule=fee_schedule,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        topk=topk,
    )

    cfg_key = normalized_algorithm
    if normalized_algorithm == "diffusion_bc_proxy" and cfg_key not in rl_cfg and "diffusion_ql_proxy" in rl_cfg:
        cfg_key = "diffusion_ql_proxy"
    diffusion_cfg = dict(rl_cfg.get(cfg_key, {}))
    hidden_dim = int(diffusion_cfg.get("hidden_dim", 128))
    diffusion_steps = int(diffusion_cfg.get("diffusion_steps", 6))
    reward_weight = float(diffusion_cfg.get("reward_weight", 1.0))
    learning_rate = float(diffusion_cfg.get("learning_rate", 1e-3))
    weight_decay = float(diffusion_cfg.get("weight_decay", 0.0))
    batch_size = max(1, int(diffusion_cfg.get("batch_size", 16)))
    epochs = int(diffusion_cfg.get("dry_run_epochs", 8) if dry_run else diffusion_cfg.get("epochs", 128))
    gamma = float(diffusion_cfg.get("gamma", 0.99))
    tau = float(diffusion_cfg.get("tau", 0.01))
    q_weight = float(diffusion_cfg.get("q_weight", 1.0))
    bc_weight = float(diffusion_cfg.get("bc_weight", 1.0))
    expectile = float(diffusion_cfg.get("expectile", 0.7))
    temperature = float(diffusion_cfg.get("temperature", 1.0))
    beta = _to_optional_float(diffusion_cfg.get("beta"))
    policy_lr = _to_optional_float(diffusion_cfg.get("policy_lr"))
    critic_lr = _to_optional_float(diffusion_cfg.get("critic_lr"))
    value_lr = _to_optional_float(diffusion_cfg.get("value_lr"))
    weight_clip_enabled = bool(diffusion_cfg.get("weight_clip_enabled", True))
    weight_clip_max = float(diffusion_cfg.get("weight_clip_max", diffusion_cfg.get("max_adv_weight", 20.0)))
    utd_ratio = max(1, int(diffusion_cfg.get("utd_ratio", diffusion_cfg.get("update_to_data_ratio", 1))))
    guidance_scale = _to_optional_float(diffusion_cfg.get("guidance_scale"))
    awr_temperature = float(diffusion_cfg.get("awr_temperature", 3.0))
    max_adv_weight = float(diffusion_cfg.get("max_adv_weight", 100.0))
    trust_region_weight = float(diffusion_cfg.get("trust_region_weight", 0.5))
    trust_noise_std = float(diffusion_cfg.get("trust_noise_std", 0.05))
    algo_semantics_id = _resolve_algo_semantics_id(normalized_algorithm)

    resolved_policy_lr = float(policy_lr if policy_lr is not None else learning_rate)
    resolved_critic_lr = float(critic_lr if critic_lr is not None else learning_rate)
    resolved_value_lr = float(value_lr if value_lr is not None else resolved_critic_lr)
    base_training_config = {
        "hidden_dim": int(hidden_dim),
        "diffusion_steps": int(diffusion_steps),
        "reward_weight": float(reward_weight),
        "learning_rate": float(learning_rate),
        "policy_lr": float(resolved_policy_lr),
        "critic_lr": float(resolved_critic_lr),
        "value_lr": float(resolved_value_lr),
        "weight_decay": float(weight_decay),
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "utd_ratio": int(utd_ratio),
        "update_to_data_ratio": int(utd_ratio),
        "gamma": float(gamma),
        "tau": float(tau),
        "expectile": float(expectile),
        "temperature": float(temperature),
        "beta": None if beta is None else float(beta),
        "weight_clip_enabled": bool(weight_clip_enabled),
        "weight_clip_max": float(weight_clip_max),
        "guidance_scale": None if guidance_scale is None else float(guidance_scale),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    trial_key = _build_phase3_trial_key(
        variant=variant,
        algorithm=normalized_algorithm,
        structural_id=structural_id,
        seed=seed,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        topk=topk,
        lookback=_to_optional_int(env_cfg.get("lookback")),
    )
    trial_spec_path = _phase3_trial_spec_path(run_dir)
    trial_state = _ensure_phase3_trial_state(
        stage_name="Phase3 structural_auto_iteration",
        trial_key=trial_key,
        variant=variant,
        algorithm=normalized_algorithm,
        seed=seed,
        structural_id=structural_id,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        topk=topk,
        validation_folds=validation_folds,
        run_dir=run_dir,
        trial_spec_path=trial_spec_path if trial_spec_path.exists() else None,
        artifact_policy={
            "deploy_after_trial": bool(deploy_after_trial),
        },
    )
    if str(trial_state.get("status", "")).strip().lower() == "pruned":
        raise _Phase3FoldPruned(str(trial_state.get("last_error", "phase3_fold_pruned")))

    retry_planned_item = {
        "trial_key": trial_key,
        "variant": variant.signature,
        "variant_obj": variant,
        "algorithm": normalized_algorithm,
        "structural_id": int(structural_id),
        "call_kwargs": {
            "rl_cfg": copy.deepcopy(rl_cfg),
        },
    }
    retry_state = _resolve_phase3_diffusion_retry_state(
        planned_item=retry_planned_item,
        state_payload=trial_state,
    )
    trial_stage_name = _phase3_progressive_stage_name_for_structural_id(structural_id) or "stage1"
    fallback_levels = copy.deepcopy(list(retry_state["levels"]))
    fallback_history = copy.deepcopy(list(dict(trial_state.get("oom_fallback", {})).get("history", [])))
    math_sdpa_enabled = bool(
        variant.temporal == "PatchTST"
        and normalized_algorithm in {"diffusion_ql", "idql"}
        and device.type == "cuda"
    )

    cached_summary = _load_phase3_trial_summary(run_dir)
    if cached_summary is not None:
        checkpoint_path = cached_summary[2]
        _update_phase3_trial_state(
            run_dir,
            lambda state, checkpoint_path=checkpoint_path: {
                **state,
                "status": "done",
                "checkpoint_path": _serialize_optional_path(checkpoint_path),
                "deploy": {
                    **dict(state.get("deploy", {})),
                    "status": "done" if checkpoint_path is not None else "skipped",
                    "checkpoint_path": _serialize_optional_path(checkpoint_path),
                },
                "last_error": None,
                "status_semantic": "done",
                "artifact_policy": {
                    **dict(state.get("artifact_policy", {})),
                    "mode": "deploy_after_trial" if deploy_after_trial else "screening_only",
                    "deploy_after_trial": bool(deploy_after_trial),
                    "checkpoint_expected": bool(deploy_after_trial),
                    "checkpoint_generated": bool(checkpoint_path is not None),
                },
            },
        )
        return cached_summary

    def _maybe_release_cuda_cache() -> None:
        if device.type != "cuda":
            return
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    def _patchtst_math_sdpa_context():
        if not math_sdpa_enabled:
            return nullcontext()
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            return sdpa_kernel(backends=[SDPBackend.MATH])
        except Exception:
            return torch.backends.cuda.sdp_kernel(
                enable_flash=False,
                enable_mem_efficient=False,
                enable_math=True,
                enable_cudnn=False,
            )

    def _build_dataset_path(dataset_tag: str) -> Path:
        safe_tag = "".join(ch if ch.isalnum() else "_" for ch in str(dataset_tag)).strip("_")
        suffix = "_rollout_dataset.npz" if not safe_tag else f"_rollout_dataset_{safe_tag}.npz"
        return (
            run_dir
            / "offline_datasets"
            / f"{variant.signature}_{normalized_algorithm}_sid{structural_id}_seed{seed}{suffix}"
        )

    def _train_diffusion_agent(
        *,
        train_env_kwargs: dict[str, Any],
        train_seed: int,
        dataset_tag: str,
        train_batch_size: int,
    ) -> tuple[Any, float, Path]:
        _set_seed(train_seed)
        torch.manual_seed(train_seed)
        local_dataset_path = _build_dataset_path(dataset_tag)
        if reuse_existing_offline_dataset and local_dataset_path.exists():
            dataset = read_offline_dataset(local_dataset_path)
            print(
                "AUTO_DIFFUSION_DATASET_REUSE "
                f"variant={variant.signature} "
                f"algorithm={normalized_algorithm} "
                f"structural_id={structural_id} "
                f"dataset_tag={dataset_tag} "
                f"path={local_dataset_path}",
                flush=True,
            )
        else:
            transitions = _collect_behavior_dataset_for_diffusion(
                env_kwargs=train_env_kwargs,
                seed=train_seed,
            )
            write_offline_dataset(
                transitions_to_offline_dataset(transitions),
                local_dataset_path,
            )
            dataset = read_offline_dataset(local_dataset_path)
        observations = dict(dataset["observations"])
        x_shape = np.asarray(observations["x_adj"], dtype=np.float32).shape
        input_features = int(x_shape[-1])
        macro_dim = int(np.asarray(observations["macro"], dtype=np.float32).shape[-1])
        w_prev_dim = int(np.asarray(observations["w_prev"], dtype=np.float32).shape[-1])
        action_dim = int(np.asarray(dataset["actions"], dtype=np.float32).shape[-1])

        temporal = _build_temporal_encoder(
            temporal_name=variant.temporal,
            input_features=input_features,
            model_cfg=model_cfg,
            run_mode=runtime_mode,
        )
        d_model = int(temporal.output_dim)
        mixer = _build_cross_asset_mixer(
            mixer_name=variant.mixer,
            d_model=d_model,
            model_cfg=model_cfg,
        )
        agent_cls = get_rl_agent_class(normalized_algorithm, allow_planned=False)
        agent_kwargs: dict[str, Any] = {
            "temporal": temporal,
            "mixer": mixer,
            "macro_dim": macro_dim,
            "w_prev_dim": w_prev_dim,
            "action_dim": action_dim,
            "hidden_dim": hidden_dim,
            "diffusion_steps": diffusion_steps,
            "reward_weight": reward_weight,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "device": device,
        }
        if normalized_algorithm in {"diffusion_ql", "dtql"}:
            agent_kwargs["gamma"] = gamma
            agent_kwargs["tau"] = tau
            agent_kwargs["q_weight"] = q_weight
            agent_kwargs["bc_weight"] = bc_weight
        if normalized_algorithm == "idql":
            agent_kwargs["gamma"] = gamma
            agent_kwargs["tau"] = tau
            agent_kwargs["expectile"] = expectile
            agent_kwargs["temperature"] = temperature
            agent_kwargs["weight_clip_enabled"] = weight_clip_enabled
            agent_kwargs["weight_clip_max"] = weight_clip_max
            agent_kwargs["utd_ratio"] = utd_ratio
            agent_kwargs["policy_lr"] = resolved_policy_lr
            agent_kwargs["critic_lr"] = resolved_critic_lr
            agent_kwargs["value_lr"] = resolved_value_lr
            if beta is not None:
                agent_kwargs["beta"] = beta
            if _to_optional_float(diffusion_cfg.get("awr_temperature")) is not None:
                agent_kwargs["awr_temperature"] = float(awr_temperature)
            if _to_optional_float(diffusion_cfg.get("max_adv_weight")) is not None:
                agent_kwargs["max_adv_weight"] = float(max_adv_weight)
        if normalized_algorithm == "idql_mid":
            agent_kwargs["gamma"] = gamma
            agent_kwargs["expectile"] = expectile
            agent_kwargs["awr_temperature"] = awr_temperature
            agent_kwargs["max_adv_weight"] = max_adv_weight
        if normalized_algorithm == "dtql":
            agent_kwargs["trust_region_weight"] = trust_region_weight
            agent_kwargs["trust_noise_std"] = trust_noise_std

        agent_local = agent_cls(**agent_kwargs)
        if math_sdpa_enabled:
            print(
                "AUTO_PATCHTST_MATH_SDPA "
                f"variant={variant.signature} "
                f"algorithm={normalized_algorithm} "
                f"structural_id={structural_id} "
                f"dataset_tag={dataset_tag} "
                f"batch_size={int(train_batch_size)}",
                flush=True,
            )
        with _patchtst_math_sdpa_context():
            recon_mse = agent_local.fit(
                local_dataset_path,
                epochs=epochs,
                batch_size=int(train_batch_size),
            )
        return agent_local, float(recon_mse), local_dataset_path

    def _build_training_snapshot(active_batch_size: int) -> dict[str, Any]:
        payload = copy.deepcopy(base_training_config)
        payload["batch_size"] = int(active_batch_size)
        return payload

    def _update_trial_for_attempt(
        *,
        active_batch_size: int,
        fallback_level: int,
        retry_count: int,
        history: list[dict[str, Any]],
        last_error: str | None = None,
        failure_payload: dict[str, Any] | None = None,
    ) -> None:
        resolved_training_config = _build_training_snapshot(active_batch_size)
        _update_phase3_trial_state(
            run_dir,
            lambda state, resolved_training_config=resolved_training_config, history=history: {
                **state,
                "status": "running",
                "status_semantic": "running",
                "last_error": last_error,
                "failure_type": None if failure_payload is None else failure_payload.get("failure_type"),
                "failure_stage": None if failure_payload is None else str(trial_stage_name),
                "failure_context": (
                    None
                    if failure_payload is None
                    else {
                        "stage": str(trial_stage_name),
                        "group_key": str(state.get("group_key", f"{variant.signature}::{normalized_algorithm}")),
                        "algorithm": str(normalized_algorithm),
                        "structural_id": int(structural_id),
                        "exception_class": str(failure_payload.get("exception_class")),
                        "exception_message": str(failure_payload.get("exception_message")),
                    }
                ),
                "retry": {
                    **dict(state.get("retry", {}) or {}),
                    "max_auto_retries": int(retry_state["max_auto_retries"]),
                    "retry_count": int(retry_count),
                    "remaining_auto_retries": int(max(0, int(retry_state["max_auto_retries"]) - int(retry_count))),
                },
                "oom_fallback": {
                    **dict(state.get("oom_fallback", {}) or {}),
                    "eligible": bool(retry_state["eligible"]),
                    "scope": retry_state["scope"],
                    "applied": bool(fallback_level > 0),
                    "fallback_level": int(fallback_level),
                    "max_auto_retries": int(retry_state["max_auto_retries"]),
                    "original_config": copy.deepcopy(dict(retry_state["original_config"])),
                    "resolved_config": copy.deepcopy(resolved_training_config),
                    "levels": copy.deepcopy(list(fallback_levels)),
                    "history": copy.deepcopy(list(history)),
                },
            },
        )

    def _finalize_failed_trial(
        *,
        exc: BaseException,
        retry_count: int,
        history: list[dict[str, Any]],
        active_batch_size: int,
    ) -> None:
        failure_payload = _classify_phase3_failure(exc=exc)
        resolved_training_config = _build_training_snapshot(active_batch_size)

        def _mutator(state: dict[str, Any]) -> dict[str, Any]:
            folds_payload = {}
            for fold_id, fold_payload in dict(state.get("folds", {})).items():
                current = dict(fold_payload)
                fold_status = _normalize_phase3_trial_status(current.get("status"))
                if fold_status == "done":
                    folds_payload[fold_id] = current
                    continue
                current["status"] = "failed" if fold_status == "running" else "skipped"
                folds_payload[fold_id] = current
            return {
                **state,
                "status": "failed",
                "status_semantic": (
                    "failed_retryable"
                    if bool(failure_payload["failure_type"] == "cuda_oom" and retry_count < int(retry_state["max_auto_retries"]))
                    else "failed"
                ),
                "last_error": f"{failure_payload['exception_class']}: {failure_payload['exception_message']}",
                "failure_type": str(failure_payload["failure_type"]),
                "failure_stage": str(trial_stage_name),
                "failure_context": {
                    "stage": str(trial_stage_name),
                    "group_key": str(state.get("group_key", f"{variant.signature}::{normalized_algorithm}")),
                    "algorithm": str(normalized_algorithm),
                    "structural_id": int(structural_id),
                    "exception_class": str(failure_payload["exception_class"]),
                    "exception_message": str(failure_payload["exception_message"]),
                },
                "folds": folds_payload or dict(state.get("folds", {})),
                "deploy": {
                    **dict(state.get("deploy", {})),
                    "status": "failed",
                },
                "retry": {
                    **dict(state.get("retry", {}) or {}),
                    "max_auto_retries": int(retry_state["max_auto_retries"]),
                    "retry_count": int(retry_count),
                    "remaining_auto_retries": int(max(0, int(retry_state["max_auto_retries"]) - int(retry_count))),
                },
                "oom_fallback": {
                    **dict(state.get("oom_fallback", {}) or {}),
                    "eligible": bool(retry_state["eligible"]),
                    "scope": retry_state["scope"],
                    "applied": bool(retry_count > 0),
                    "fallback_level": int(retry_count),
                    "max_auto_retries": int(retry_state["max_auto_retries"]),
                    "original_config": copy.deepcopy(dict(retry_state["original_config"])),
                    "resolved_config": copy.deepcopy(resolved_training_config),
                    "levels": copy.deepcopy(list(fallback_levels)),
                    "history": copy.deepcopy(list(history)),
                },
            }

        _update_phase3_trial_state(run_dir, _mutator)
        if str(failure_payload["failure_type"]) == "cuda_oom":
            _phase3_fail_safe_cuda_cleanup(device=device)

    def _run_diffusion_attempt(
        *,
        active_batch_size: int,
        fallback_level: int,
        retry_count: int,
        history: list[dict[str, Any]],
    ) -> Phase3TrialSummary:
        if validation_folds:
            metrics_by_fold: list[dict[str, Any]] = []
            for idx, fold in enumerate(validation_folds, start=1):
                fold_id = str(fold["fold_id"])
                cached_fold = _load_phase3_fold_summary(run_dir=run_dir, fold_id=fold_id)
                if cached_fold is not None:
                    metrics_by_fold.append(copy.deepcopy(cached_fold))
                    _update_phase3_trial_state(
                        run_dir,
                        lambda state, fold_id=fold_id: {
                            **state,
                            "folds": {
                                **dict(state.get("folds", {})),
                                fold_id: {
                                    **dict(dict(state.get("folds", {})).get(fold_id, {})),
                                    "status": "done",
                                    "summary_path": str(_phase3_fold_summary_path(run_dir, fold_id)),
                                },
                            },
                        },
                    )
                    continue

                _update_phase3_trial_state(
                    run_dir,
                    lambda state, fold_id=fold_id: {
                        **state,
                        "folds": {
                            **dict(state.get("folds", {})),
                            fold_id: {
                                **dict(dict(state.get("folds", {})).get(fold_id, {})),
                                "status": "running",
                                "summary_path": str(_phase3_fold_summary_path(run_dir, fold_id)),
                            },
                        },
                    },
                )
                fold_train_env_kwargs = dict(env_kwargs)
                fold_train_env_kwargs["episode_end_date"] = fold["train_end"]
                fold_agent, _, _ = _train_diffusion_agent(
                    train_env_kwargs=fold_train_env_kwargs,
                    train_seed=seed + (idx * 1_000),
                    dataset_tag=f"fold_{fold_id}",
                    train_batch_size=active_batch_size,
                )

                fold_eval_env_kwargs = dict(env_kwargs)
                fold_eval_env_kwargs["episode_start_date"] = fold["val_start"]
                fold_eval_env_kwargs["episode_end_date"] = fold["val_end"]
                fold_metrics = _evaluate_matrix_policy(
                    fold_agent,
                    env_kwargs=fold_eval_env_kwargs,
                    seed=seed + 19 + idx,
                )
                fold_payload = {
                    "fold_id": fold_id,
                    "train_end": fold["train_end"],
                    "val_start": fold["val_start"],
                    "val_end": fold["val_end"],
                    "val_sharpe": float(fold_metrics["val_sharpe"]),
                    "total_return": float(fold_metrics["total_return"]),
                    "max_drawdown": float(fold_metrics["max_drawdown"]),
                    "turnover": float(fold_metrics["turnover"]),
                    "action_entropy": float(fold_metrics.get("action_entropy", 0.0)),
                    "cash_ratio": float(fold_metrics.get("cash_ratio", 0.0)),
                    "max_weight": float(fold_metrics.get("max_weight", 0.0)),
                }
                _write_phase3_fold_summary(run_dir=run_dir, fold_payload=fold_payload)
                metrics_by_fold.append(copy.deepcopy(fold_payload))
                _update_phase3_trial_state(
                    run_dir,
                    lambda state, fold_id=fold_id: {
                        **state,
                        "folds": {
                            **dict(state.get("folds", {})),
                            fold_id: {
                                **dict(dict(state.get("folds", {})).get(fold_id, {})),
                                "status": "done",
                                "summary_path": str(_phase3_fold_summary_path(run_dir, fold_id)),
                            },
                        },
                    },
                )
                if fold_prune_hook is not None:
                    should_prune, prune_reason = fold_prune_hook(
                        {
                            "fold_index": int(idx),
                            "fold": dict(fold),
                            "fold_metrics": dict(metrics_by_fold[-1]),
                            "metrics_by_fold": copy.deepcopy(metrics_by_fold),
                        },
                    )
                    if should_prune:
                        _update_phase3_trial_state(
                            run_dir,
                            lambda state, prune_reason=prune_reason: {
                                **state,
                                "status": "pruned",
                                "status_semantic": "pruned",
                                "last_error": str(prune_reason or "phase3_fold_pruned"),
                                "failure_type": "phase3_fold_pruned",
                                "failure_stage": str(trial_stage_name),
                            },
                        )
                        raise _Phase3FoldPruned(prune_reason or "phase3_fold_pruned")
                _maybe_release_cuda_cache()

            metrics_agg, val_score = _build_metrics_payload_from_folds(metrics_by_fold)
            val_sharpe = float(metrics_agg["val_sharpe_mean"])
            total_return = float(metrics_agg["total_return_mean"])
            agent = None
            recon_loss = float("nan")
            dataset_path = None
            if deploy_after_trial:
                _update_phase3_trial_state(
                    run_dir,
                    lambda state: {
                        **state,
                        "deploy": {
                            **dict(state.get("deploy", {})),
                            "status": "running",
                        },
                    },
                )
                deploy_env_kwargs = dict(env_kwargs)
                deploy_env_kwargs["episode_end_date"] = validation_folds[-1]["val_end"]
                agent, recon_loss, dataset_path = _train_diffusion_agent(
                    train_env_kwargs=deploy_env_kwargs,
                    train_seed=seed + 999_001,
                    dataset_tag="deploy",
                    train_batch_size=active_batch_size,
                )
                _maybe_release_cuda_cache()
        else:
            if deploy_after_trial:
                _update_phase3_trial_state(
                    run_dir,
                    lambda state: {
                        **state,
                        "deploy": {
                            **dict(state.get("deploy", {})),
                            "status": "running",
                        },
                    },
                )
            agent, recon_loss, dataset_path = _train_diffusion_agent(
                train_env_kwargs=env_kwargs,
                train_seed=seed,
                dataset_tag="deploy",
                train_batch_size=active_batch_size,
            )
            metrics_by_fold, metrics_agg, val_score = _evaluate_policy_with_validation_folds(
                agent,
                env_kwargs=env_kwargs,
                seed=seed + 19,
                validation_folds=validation_folds,
            )
            _maybe_release_cuda_cache()
            val_sharpe = float(metrics_agg["val_sharpe_mean"])
            total_return = float(metrics_agg["total_return_mean"])

        metrics_agg = dict(metrics_agg)
        metrics_agg.update(
            {
                "algo_semantics_id": str(algo_semantics_id),
                "data_mode": DEFAULT_DATA_MODE,
                "diffusion_steps": int(diffusion_steps),
                "policy_lr": float(resolved_policy_lr),
                "critic_lr": float(resolved_critic_lr),
                "value_lr": float(resolved_value_lr),
                "gamma": float(gamma),
                "tau": float(tau),
                "guidance_scale": None if guidance_scale is None else float(guidance_scale),
                "batch_size": int(active_batch_size),
                "utd_ratio": int(utd_ratio),
                "update_to_data_ratio": int(utd_ratio),
                "expectile": float(expectile),
                "temperature": float(temperature),
                "beta": None if beta is None else float(beta),
                "weight_clip_enabled": bool(weight_clip_enabled),
                "weight_clip_max": float(weight_clip_max),
                "fallback_used": bool(fallback_level > 0),
                "fallback_level": int(fallback_level),
                "fallback_scope": retry_state["scope"] if fallback_level > 0 else None,
            },
        )
        if metrics_agg.get("action_entropy_mean") is None:
            action_entropy_values = [
                float(item["action_entropy"])
                for item in metrics_by_fold
                if _to_optional_float(item.get("action_entropy")) is not None
            ]
            metrics_agg["action_entropy_mean"] = (
                None if not action_entropy_values else float(np.mean(action_entropy_values))
            )
        if metrics_agg.get("cash_ratio_mean") is None:
            cash_ratio_values = [
                float(_resolve_first_numeric(item.get("avg_cash_weight"), item.get("cash_ratio")) or 0.0)
                for item in metrics_by_fold
                if _resolve_first_numeric(item.get("avg_cash_weight"), item.get("cash_ratio")) is not None
            ]
            metrics_agg["cash_ratio_mean"] = None if not cash_ratio_values else float(np.mean(cash_ratio_values))
        if metrics_agg.get("avg_cash_weight") is None:
            metrics_agg["avg_cash_weight"] = metrics_agg.get("cash_ratio_mean")
        if metrics_agg.get("avg_net_stock_exposure") is None:
            values = [
                float(item["avg_net_stock_exposure"])
                for item in metrics_by_fold
                if _to_optional_float(item.get("avg_net_stock_exposure")) is not None
            ]
            metrics_agg["avg_net_stock_exposure"] = None if not values else float(np.mean(values))
        if metrics_agg.get("avg_gross_stock_exposure") is None:
            values = [
                float(item["avg_gross_stock_exposure"])
                for item in metrics_by_fold
                if _to_optional_float(item.get("avg_gross_stock_exposure")) is not None
            ]
            metrics_agg["avg_gross_stock_exposure"] = None if not values else float(np.mean(values))
        if metrics_agg.get("avg_invested_ratio") is None:
            values = [
                float(item["avg_invested_ratio"])
                for item in metrics_by_fold
                if _to_optional_float(item.get("avg_invested_ratio")) is not None
            ]
            metrics_agg["avg_invested_ratio"] = None if not values else float(np.mean(values))
        if metrics_agg.get("max_weight_mean") is None:
            max_weight_values = [
                float(item["max_weight"])
                for item in metrics_by_fold
                if _to_optional_float(item.get("max_weight")) is not None
            ]
            metrics_agg["max_weight_mean"] = None if not max_weight_values else float(np.mean(max_weight_values))

        success_history = copy.deepcopy(list(history))
        success_history.append(
            {
                "attempt_index": int(len(history) + 1),
                "fallback_level": int(fallback_level),
                "status": "done",
                "failure_type": None,
                "config": copy.deepcopy(_build_training_snapshot(active_batch_size)),
            },
        )
        checkpoint_path: Path | None = None
        if deploy_after_trial:
            if agent is None or dataset_path is None:
                raise RuntimeError("Phase3 diffusion screening expected deploy artifact inputs before checkpoint save.")
            checkpoint_name = (
                f"{variant.signature}_{normalized_algorithm}_sid{structural_id}_seed{seed}"
                f"_ls{_safe_float_tag(logit_scale)}_cs{_safe_float_tag(cash_scale)}.pt"
            )
            checkpoint_path = run_dir / "checkpoints" / checkpoint_name
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_cfg = {
                "hidden_dim": hidden_dim,
                "diffusion_steps": diffusion_steps,
                "reward_weight": reward_weight,
                "learning_rate": learning_rate,
                "policy_lr": resolved_policy_lr,
                "critic_lr": resolved_critic_lr,
                "value_lr": resolved_value_lr,
                "weight_decay": weight_decay,
                "batch_size": int(active_batch_size),
                "utd_ratio": utd_ratio,
                "update_to_data_ratio": utd_ratio,
                "algo_semantics_id": algo_semantics_id,
                "data_mode": DEFAULT_DATA_MODE,
                "fallback_used": bool(fallback_level > 0),
                "fallback_level": int(fallback_level),
                "fallback_scope": retry_state["scope"] if fallback_level > 0 else None,
                "original_training_config": copy.deepcopy(base_training_config),
                "resolved_training_config": copy.deepcopy(_build_training_snapshot(active_batch_size)),
            }
            if normalized_algorithm in {"diffusion_ql", "dtql"}:
                checkpoint_cfg["gamma"] = gamma
                checkpoint_cfg["tau"] = tau
                checkpoint_cfg["q_weight"] = q_weight
                checkpoint_cfg["bc_weight"] = bc_weight
                checkpoint_cfg["guidance_scale"] = None if guidance_scale is None else float(guidance_scale)
            if normalized_algorithm == "idql":
                checkpoint_cfg["gamma"] = gamma
                checkpoint_cfg["tau"] = tau
                checkpoint_cfg["expectile"] = expectile
                checkpoint_cfg["temperature"] = temperature
                checkpoint_cfg["beta"] = None if beta is None else float(beta)
                checkpoint_cfg["weight_clip_enabled"] = bool(weight_clip_enabled)
                checkpoint_cfg["weight_clip_max"] = float(weight_clip_max)
                checkpoint_cfg["awr_temperature"] = awr_temperature
                checkpoint_cfg["max_adv_weight"] = max_adv_weight
            if normalized_algorithm == "idql_mid":
                checkpoint_cfg["gamma"] = gamma
                checkpoint_cfg["expectile"] = expectile
                checkpoint_cfg["awr_temperature"] = awr_temperature
                checkpoint_cfg["max_adv_weight"] = max_adv_weight
            if normalized_algorithm == "dtql":
                checkpoint_cfg["trust_region_weight"] = trust_region_weight
                checkpoint_cfg["trust_noise_std"] = trust_noise_std

            torch.save(
                {
                    "algorithm": normalized_algorithm,
                    "model_state_dict": agent.state_dict(),
                    "seed": seed,
                    "variant": variant.signature,
                    "structural_id": structural_id,
                    "logit_scale": logit_scale,
                    "cash_scale": cash_scale,
                    "topk": topk,
                    "val_sharpe": val_sharpe,
                    "total_return": total_return,
                    "metrics_by_fold": metrics_by_fold,
                    "metrics_agg": metrics_agg,
                    "val_score": val_score,
                    "recon_mse": recon_loss,
                    "offline_dataset_path": str(dataset_path),
                    "config": checkpoint_cfg,
                    "model_cfg": model_cfg,
                    "algo_semantics_id": str(algo_semantics_id),
                    "data_mode": DEFAULT_DATA_MODE,
                    "fallback_history": copy.deepcopy(success_history),
                    "repair_notes": copy.deepcopy(repair_notes),
                    "repair_override": copy.deepcopy(dict(repair_payload.get("repair_override", {}) or {})),
                    "patchtst_structural_repair": copy.deepcopy(
                        dict(repair_payload.get("patchtst_structural_repair", {}) or {}),
                    ),
                },
                checkpoint_path,
            )
        scale_source, default_center_logit, default_center_cash = _resolve_phase3_trial_scale_metadata(
            run_dir=run_dir,
        )
        _write_phase3_trial_summary(
            run_dir=run_dir,
            payload={
                "variant": variant.signature,
                "algorithm": normalized_algorithm,
                "seed": int(seed),
                "structural_id": int(structural_id),
                "logit_scale": float(logit_scale),
                "cash_scale": float(cash_scale),
                "topk": None if topk is None else int(topk),
                "val_sharpe": float(val_sharpe),
                "total_return": float(total_return),
                "checkpoint_path": _serialize_optional_path(checkpoint_path),
                "metrics_by_fold": copy.deepcopy(metrics_by_fold),
                "metrics_agg": copy.deepcopy(metrics_agg),
                "val_score": float(val_score),
                **_phase3_summary_metric_fields(
                    metrics_agg=metrics_agg,
                    val_sharpe=float(val_sharpe),
                ),
                **_phase3_summary_scale_fields(
                    scale_source=scale_source,
                    default_logit_scale=default_center_logit,
                    default_cash_scale=default_center_cash,
                ),
                "artifact_policy": {
                    "mode": "deploy_after_trial" if deploy_after_trial else "screening_only",
                    "deploy_after_trial": bool(deploy_after_trial),
                    "checkpoint_expected": bool(deploy_after_trial),
                    "checkpoint_generated": bool(checkpoint_path is not None),
                },
                "fallback_used": bool(fallback_level > 0),
                "fallback_level": int(fallback_level),
                "fallback_scope": retry_state["scope"] if fallback_level > 0 else None,
                "original_training_config": copy.deepcopy(base_training_config),
                "resolved_training_config": copy.deepcopy(_build_training_snapshot(active_batch_size)),
                "fallback_history": copy.deepcopy(success_history),
                "repair_notes": copy.deepcopy(repair_notes),
                "repair_override": copy.deepcopy(dict(repair_payload.get("repair_override", {}) or {})),
                "patchtst_structural_repair": copy.deepcopy(
                    dict(repair_payload.get("patchtst_structural_repair", {}) or {}),
                ),
            },
        )
        _update_phase3_trial_state(
            run_dir,
            lambda state, success_history=success_history, checkpoint_path=checkpoint_path: {
                **state,
                "status": "done",
                "status_semantic": "done",
                "checkpoint_path": _serialize_optional_path(checkpoint_path),
                "last_error": None,
                "failure_type": None,
                "failure_stage": None,
                "failure_context": None,
                "artifact_policy": {
                    **dict(state.get("artifact_policy", {})),
                    "mode": "deploy_after_trial" if deploy_after_trial else "screening_only",
                    "deploy_after_trial": bool(deploy_after_trial),
                    "checkpoint_expected": bool(deploy_after_trial),
                    "checkpoint_generated": bool(checkpoint_path is not None),
                },
                "retry": {
                    **dict(state.get("retry", {}) or {}),
                    "max_auto_retries": int(retry_state["max_auto_retries"]),
                    "retry_count": int(retry_count),
                    "remaining_auto_retries": int(max(0, int(retry_state["max_auto_retries"]) - int(retry_count))),
                },
                "oom_fallback": {
                    **dict(state.get("oom_fallback", {}) or {}),
                    "eligible": bool(retry_state["eligible"]),
                    "scope": retry_state["scope"],
                    "applied": bool(fallback_level > 0),
                    "fallback_level": int(fallback_level),
                    "max_auto_retries": int(retry_state["max_auto_retries"]),
                    "original_config": copy.deepcopy(dict(retry_state["original_config"])),
                    "resolved_config": copy.deepcopy(_build_training_snapshot(active_batch_size)),
                    "levels": copy.deepcopy(list(fallback_levels)),
                    "history": copy.deepcopy(success_history),
                },
                "deploy": {
                    **dict(state.get("deploy", {})),
                    "status": "done" if checkpoint_path is not None else "skipped",
                    "checkpoint_path": _serialize_optional_path(checkpoint_path),
                },
            },
        )
        return val_sharpe, total_return, checkpoint_path, metrics_by_fold, metrics_agg, val_score

    initial_retry_count = max(0, int(dict(trial_state.get("retry", {})).get("retry_count", retry_state["retry_count"])))
    resume_from_previous_oom = bool(retry_state["retryable_failure"])
    attempt_plans: list[dict[str, Any]] = []
    if resume_from_previous_oom and initial_retry_count < len(fallback_levels):
        next_level = dict(fallback_levels[initial_retry_count])
        attempt_plans.append(
            {
                "fallback_level": int(next_level["fallback_level"]),
                "batch_size": int(next_level["batch_size"]),
                "retry_count": int(next_level["fallback_level"]),
                "reason": "resume_cuda_oom_fallback",
            },
        )
    else:
        attempt_plans.append(
            {
                "fallback_level": 0,
                "batch_size": int(batch_size),
                "retry_count": int(initial_retry_count),
                "reason": "initial",
            },
        )
        if bool(retry_state["eligible"]) and initial_retry_count < int(retry_state["max_auto_retries"]) and initial_retry_count < len(fallback_levels):
            next_level = dict(fallback_levels[initial_retry_count])
            attempt_plans.append(
                {
                    "fallback_level": int(next_level["fallback_level"]),
                    "batch_size": int(next_level["batch_size"]),
                    "retry_count": int(next_level["fallback_level"]),
                    "reason": "cuda_oom_fallback",
                },
            )

    for plan in attempt_plans:
        fallback_level = int(plan["fallback_level"])
        active_batch_size = int(plan["batch_size"])
        retry_count_for_attempt = int(plan["retry_count"])
        if fallback_level > 0:
            print(
                "AUTO_DIFFUSION_OOM_FALLBACK "
                f"variant={variant.signature} "
                f"algorithm={normalized_algorithm} "
                f"structural_id={structural_id} "
                f"seed={seed} "
                f"fallback_level={fallback_level} "
                f"batch_size={batch_size}->{active_batch_size} "
                f"reason={plan['reason']}",
                flush=True,
            )
        _update_trial_for_attempt(
            active_batch_size=active_batch_size,
            fallback_level=fallback_level,
            retry_count=retry_count_for_attempt,
            history=fallback_history,
        )
        try:
            return _run_diffusion_attempt(
                active_batch_size=active_batch_size,
                fallback_level=fallback_level,
                retry_count=retry_count_for_attempt,
                history=fallback_history,
            )
        except _Phase3FoldPruned:
            raise
        except Exception as exc:
            failure_payload = _classify_phase3_failure(exc=exc)
            attempt_history_entry = {
                "attempt_index": int(len(fallback_history) + 1),
                "fallback_level": int(fallback_level),
                "status": "failed",
                "failure_type": str(failure_payload["failure_type"]),
                "exception_class": str(failure_payload["exception_class"]),
                "exception_message": str(failure_payload["exception_message"]),
                "config": copy.deepcopy(_build_training_snapshot(active_batch_size)),
            }
            next_fallback_available = (
                str(failure_payload["failure_type"]) == "cuda_oom"
                and int(retry_count_for_attempt) < int(retry_state["max_auto_retries"])
                and any(
                    int(level.get("fallback_level", 0)) > int(fallback_level)
                    for level in fallback_levels
                )
            )
            fallback_history.append(copy.deepcopy(attempt_history_entry))
            if next_fallback_available:
                _update_trial_for_attempt(
                    active_batch_size=active_batch_size,
                    fallback_level=fallback_level,
                    retry_count=retry_count_for_attempt,
                    history=fallback_history,
                    last_error=f"{failure_payload['exception_class']}: {failure_payload['exception_message']}",
                    failure_payload=failure_payload,
                )
                _maybe_release_cuda_cache()
                continue
            _finalize_failed_trial(
                exc=exc,
                retry_count=retry_count_for_attempt,
                history=fallback_history,
                active_batch_size=active_batch_size,
            )
            raise

    raise RuntimeError(
        "Diffusion trial exhausted attempt plan without producing a terminal result "
        f"variant={variant.signature} algorithm={normalized_algorithm} sid={structural_id}",
    )


def _resolve_phase3_scale_probe_config(
    *,
    auto_cfg: dict[str, Any],
    search_cfg: dict[str, Any],
    dry_run: bool,
) -> dict[str, Any]:
    raw_cfg = auto_cfg.get("scale_probe", {})
    cfg = dict(raw_cfg) if isinstance(raw_cfg, dict) else {}

    enabled = bool(cfg.get("enabled", True))
    logit_scales = [float(v) for v in _as_list(cfg.get("logit_scales", [0.5, 1.0, 2.0]))]
    cash_scales = [float(v) for v in _as_list(cfg.get("cash_scales", [0.5, 1.0, 2.0]))]
    if not logit_scales:
        logit_scales = [float(v) for v in _as_list(search_cfg.get("logit_scales", [1.0]))]
    if not cash_scales:
        cash_scales = [float(v) for v in _as_list(search_cfg.get("cash_scales", [1.0]))]
    if dry_run:
        logit_scales = logit_scales[: max(1, int(cfg.get("dry_run_logit_count", 1)))]
        cash_scales = cash_scales[: max(1, int(cfg.get("dry_run_cash_count", 1)))]

    method = str(cfg.get("winner_method", "median")).strip().lower()
    if method not in {"median", "mean_std"}:
        method = "median"
    std_penalty = float(cfg.get("std_penalty", 0.25))
    algorithms = [
        _normalize_algorithm_name(item)
        for item in _as_list(cfg.get("scale_probe_algos", auto_cfg.get("scale_probe_algos", ["sac"])))
        if str(item).strip()
    ]
    if not algorithms:
        algorithms = ["sac"]
    return {
        "enabled": enabled,
        "logit_scales": logit_scales,
        "cash_scales": cash_scales,
        "winner_method": method,
        "std_penalty": std_penalty,
        "algorithms": algorithms,
    }


def _resolve_phase3_pinned_default_scale(
    *,
    stage_cfg: dict[str, Any],
    stage_name: str,
) -> dict[str, Any]:
    use_pinned_default_scale = _resolve_bool_flag(
        stage_cfg.get("use_pinned_default_scale", False),
        stage_name=stage_name,
        field_name="use_pinned_default_scale",
        default=False,
    )
    disable_phase31_scale_probe = _resolve_bool_flag(
        stage_cfg.get("disable_phase31_scale_probe", False),
        stage_name=stage_name,
        field_name="disable_phase31_scale_probe",
        default=False,
    )
    phase32_log_local_tuning = _resolve_bool_flag(
        stage_cfg.get("phase32_log_local_tuning", False),
        stage_name=stage_name,
        field_name="phase32_log_local_tuning",
        default=False,
    )
    logit_scale = _to_optional_float(stage_cfg.get("default_scale_logit"))
    cash_scale = _to_optional_float(stage_cfg.get("default_scale_cash"))
    if use_pinned_default_scale:
        if logit_scale is None or logit_scale <= 0.0 or cash_scale is None or cash_scale <= 0.0:
            raise RuntimeError(
                f"{stage_name} requires positive pinned default_scale when use_pinned_default_scale=true "
                "(fields: default_scale_logit/default_scale_cash).",
            )
    return {
        "use_pinned_default_scale": bool(use_pinned_default_scale),
        "disable_phase31_scale_probe": bool(disable_phase31_scale_probe),
        "phase32_log_local_tuning": bool(phase32_log_local_tuning),
        "logit_scale": None if logit_scale is None else float(logit_scale),
        "cash_scale": None if cash_scale is None else float(cash_scale),
        "scale_source": "pinned_phase30" if use_pinned_default_scale else "scale_probe",
        "selection_rule": (
            "phase30_pinned_default_scale"
            if use_pinned_default_scale
            else "cross_baseline_metric_min desc -> cross_baseline_metric_mean desc"
        ),
    }


def _phase3_default_scale_center_payload(
    *,
    logit_scale: float | None,
    cash_scale: float | None,
) -> dict[str, float | None]:
    from src.pipeline.phase3.promotion_helpers import (
        _phase3_default_scale_center_payload as _phase3_default_scale_center_payload_impl,
    )

    return _phase3_default_scale_center_payload_impl(
        logit_scale=logit_scale,
        cash_scale=cash_scale,
    )


def _phase3_summary_scale_fields(
    *,
    scale_source: str,
    default_logit_scale: float | None,
    default_cash_scale: float | None,
) -> dict[str, Any]:
    return {
        "scale_source": str(scale_source),
        "default_scale_center": _phase3_default_scale_center_payload(
            logit_scale=default_logit_scale,
            cash_scale=default_cash_scale,
        ),
    }


def _phase3_summary_metric_fields(
    *,
    metrics_agg: dict[str, Any],
    val_sharpe: float,
) -> dict[str, Any]:
    return {
        "sharpe": float(
            _resolve_first_numeric(
                metrics_agg.get("val_sharpe_mean"),
                metrics_agg.get("sharpe"),
                val_sharpe,
            )
            or val_sharpe
        ),
        "turnover": _resolve_first_numeric(
            metrics_agg.get("turnover_mean"),
            metrics_agg.get("turnover"),
            metrics_agg.get("avg_turnover_ratio"),
            metrics_agg.get("mean_turnover_ratio"),
        ),
        "max_drawdown": _resolve_first_numeric(
            metrics_agg.get("max_drawdown_mean"),
            metrics_agg.get("max_drawdown"),
            metrics_agg.get("mdd"),
        ),
        "avg_cash_weight": _resolve_first_numeric(
            metrics_agg.get("avg_cash_weight"),
            metrics_agg.get("cash_ratio_mean"),
            metrics_agg.get("cash_ratio"),
        ),
        "avg_net_stock_exposure": _resolve_first_numeric(metrics_agg.get("avg_net_stock_exposure")),
        "avg_gross_stock_exposure": _resolve_first_numeric(metrics_agg.get("avg_gross_stock_exposure")),
        "avg_invested_ratio": _resolve_first_numeric(metrics_agg.get("avg_invested_ratio")),
    }


def _build_phase3_pinned_scale_summary(
    *,
    logit_scale: float,
    cash_scale: float,
    stage_name: str,
) -> dict[str, Any]:
    from src.pipeline.phase3.runtime_payloads import (
        _build_phase3_pinned_scale_summary as _build_phase3_pinned_scale_summary_impl,
    )

    return _build_phase3_pinned_scale_summary_impl(
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        stage_name=stage_name,
    )


def _log_phase3_pinned_scale(
    *,
    stage_label: str,
    logit_scale: float,
    cash_scale: float,
    scale_probe_disabled: bool = False,
    log_local_tuning: bool = False,
) -> None:
    print(f"{stage_label} starting", flush=True)
    print("Using pinned Phase3-0 default_scale", flush=True)
    print(f"logit_scale={float(logit_scale):.1f}", flush=True)
    print(f"cash_scale={float(cash_scale):.1f}", flush=True)
    if scale_probe_disabled:
        print("scale_probe disabled", flush=True)
        print(f"scale_probe disabled in {stage_label}", flush=True)
    if log_local_tuning:
        print("Optuna log-local tuning enabled", flush=True)


def _build_phase3_scale_probe_summary(
    *,
    scale_probe_results: list[AutoIterationTrialResult],
    winner_method: str,
    std_penalty: float,
) -> dict[str, Any]:
    from src.pipeline.phase3.runtime_payloads import (
        _build_phase3_scale_probe_summary as _build_phase3_scale_probe_summary_impl,
    )

    return _build_phase3_scale_probe_summary_impl(
        scale_probe_results=scale_probe_results,
        winner_method=winner_method,
        std_penalty=std_penalty,
    )


def run_structural_auto_iteration(config: dict[str, Any], *, dry_run: bool) -> None:
    from src.pipeline.phase3.auto_iteration import (
        run_structural_auto_iteration as _run_structural_auto_iteration,
    )

    _run_structural_auto_iteration(config=config, dry_run=dry_run)


def _resolve_auto_iteration_report_path(final_cfg: dict[str, Any]) -> Path:
    return _phase4_resolve_auto_iteration_report_path(PROJECT_ROOT, final_cfg)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _to_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _normalize_checkpoint_path(path_like: Any) -> Path:
    return _resolve_project_path(Path(str(path_like)))


def select_final_optuna_finalists(
    auto_report: dict[str, Any],
    *,
    top_k_diffusion: int,
    top_k_non_diffusion: int,
    hard_filters: PromotionHardFilters | None = None,
    runtime_mode: str = "SMOKE",
    score_weights: dict[str, float] | None = None,
) -> list[FinalistCandidate]:
    if (
        int(top_k_diffusion) != PHASE3_TOP_K_DIFFUSION
        or int(top_k_non_diffusion) != PHASE3_TOP_K_NON_DIFFUSION
    ):
        raise ValueError(
            "Phase3 finalist selection is fixed to target Top-2 diffusion + Top-2 non-diffusion "
            "(minimum one diffusion + non-diffusion fallback).",
        )
    trials = list(auto_report.get("trials", []))
    if not trials:
        raise RuntimeError("Auto-iteration report has empty trials; cannot select final Optuna candidates.")
    required_count = PHASE3_TOP_K_DIFFUSION + PHASE3_TOP_K_NON_DIFFUSION
    all_diffusion_raw = [
        item for item in trials if _is_diffusion_algorithm(str(item.get("algorithm", "")))
    ]

    trial_index: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for trial in trials:
        key = (
            str(trial["variant"]),
            _normalize_algorithm_name(str(trial["algorithm"])),
            int(trial["seed"]),
            int(trial["structural_id"]),
        )
        trial_index[key] = trial

    champions = dict(auto_report.get("champions", {}))
    diffusion_raw = list(champions.get("diffusion", []))
    non_diffusion_raw = list(champions.get("non_diffusion", []))

    if not diffusion_raw:
        diffusion_raw = [
            item for item in trials if _is_diffusion_algorithm(str(item.get("algorithm", "")))
        ]
    if not non_diffusion_raw:
        non_diffusion_raw = [
            item for item in trials if not _is_diffusion_algorithm(str(item.get("algorithm", "")))
        ]

    diffusion_rejections: list[str] = []
    non_diffusion_rejections: list[str] = []
    if hard_filters is not None and hard_filters.applies_to(runtime_mode):
        filtered_diffusion_raw: list[dict[str, Any]] = []
        for raw_item in diffusion_raw:
            variant_name = str(raw_item["variant"])
            algorithm = _normalize_algorithm_name(str(raw_item["algorithm"]))
            seed = int(raw_item["seed"])
            structural_id = int(raw_item["structural_id"])
            trial_payload = trial_index.get((variant_name, algorithm, seed, structural_id), raw_item)

            fallback_val_sharpe = float(raw_item.get("val_sharpe", trial_payload.get("val_sharpe", 0.0)))
            fallback_total_return = float(raw_item.get("total_return", trial_payload.get("total_return", 0.0)))
            has_raw_metrics = any(
                key in raw_item
                for key in ("metrics_by_fold", "metrics_agg", "val_score")
            )
            metrics_source = raw_item if has_raw_metrics else trial_payload
            _, metrics_agg, _ = _build_phase3_metrics_payload(
                dict(metrics_source),
                fallback_val_sharpe=fallback_val_sharpe,
                fallback_total_return=fallback_total_return,
            )
            passed, reason = _passes_promotion_hard_filters(
                identifier=f"{variant_name}/{algorithm}/seed{seed}/sid{structural_id}",
                runtime_mode=runtime_mode,
                hard_filters=hard_filters,
                total_return=fallback_total_return,
                metrics_agg=metrics_agg,
                payload=dict(metrics_source),
            )
            if passed:
                filtered_diffusion_raw.append(raw_item)
            elif reason is not None:
                diffusion_rejections.append(reason)
        diffusion_raw = filtered_diffusion_raw

        filtered_non_diffusion_raw: list[dict[str, Any]] = []
        for raw_item in non_diffusion_raw:
            variant_name = str(raw_item["variant"])
            algorithm = _normalize_algorithm_name(str(raw_item["algorithm"]))
            seed = int(raw_item["seed"])
            structural_id = int(raw_item["structural_id"])
            trial_payload = trial_index.get((variant_name, algorithm, seed, structural_id), raw_item)

            fallback_val_sharpe = float(raw_item.get("val_sharpe", trial_payload.get("val_sharpe", 0.0)))
            fallback_total_return = float(raw_item.get("total_return", trial_payload.get("total_return", 0.0)))
            has_raw_metrics = any(
                key in raw_item
                for key in ("metrics_by_fold", "metrics_agg", "val_score")
            )
            metrics_source = raw_item if has_raw_metrics else trial_payload
            _, metrics_agg, _ = _build_phase3_metrics_payload(
                dict(metrics_source),
                fallback_val_sharpe=fallback_val_sharpe,
                fallback_total_return=fallback_total_return,
            )
            passed, reason = _passes_promotion_hard_filters(
                identifier=f"{variant_name}/{algorithm}/seed{seed}/sid{structural_id}",
                runtime_mode=runtime_mode,
                hard_filters=hard_filters,
                total_return=fallback_total_return,
                metrics_agg=metrics_agg,
                payload=dict(metrics_source),
            )
            if passed:
                filtered_non_diffusion_raw.append(raw_item)
            elif reason is not None:
                non_diffusion_rejections.append(reason)
        non_diffusion_raw = filtered_non_diffusion_raw

    diffusion_fallback_credit = 1 if (not diffusion_raw and all_diffusion_raw) else 0
    available_count = len(diffusion_raw) + len(non_diffusion_raw) + int(diffusion_fallback_credit)
    if available_count < required_count:
        raise RuntimeError(
            "Insufficient finalists after hard filtering: "
            f"required={required_count}, available={available_count}, "
            f"diffusion={len(diffusion_raw)}, non_diffusion={len(non_diffusion_raw)}, "
            f"diffusion_rejections={diffusion_rejections[:3]}, "
            f"non_diffusion_rejections={non_diffusion_rejections[:3]}",
        )

    def materialize(raw_item: dict[str, Any], *, group: str, rank: int) -> FinalistCandidate:
        variant_name = str(raw_item["variant"])
        algorithm = _normalize_algorithm_name(str(raw_item["algorithm"]))
        seed = int(raw_item["seed"])
        structural_id = int(raw_item["structural_id"])
        key = (variant_name, algorithm, seed, structural_id)
        trial_payload = trial_index.get(key, raw_item)

        temporal, mixer, execution_mapping = _parse_variant_signature(variant_name)
        model_overrides = copy.deepcopy(dict(trial_payload.get("model_overrides", {})))
        mapping_override = dict(model_overrides.get("mapping", {}))

        checkpoint_path: Path | None = None
        checkpoint_value = raw_item.get("checkpoint_path")
        if checkpoint_value in {None, ""}:
            checkpoint_value = trial_payload.get("checkpoint_path")
        if checkpoint_value not in {None, ""}:
            checkpoint_path_candidate = _normalize_checkpoint_path(checkpoint_value)
            if not checkpoint_path_candidate.exists():
                raise FileNotFoundError(f"Finalist checkpoint does not exist: {checkpoint_path_candidate}")
            checkpoint_path = checkpoint_path_candidate

        logit_scale = float(
            raw_item.get(
                "logit_scale",
                trial_payload.get("logit_scale", mapping_override.get("logit_scale", 5.0)),
            ),
        )
        cash_scale = float(
            raw_item.get(
                "cash_scale",
                trial_payload.get("cash_scale", mapping_override.get("cash_scale", 1.0)),
            ),
        )
        topk = _to_optional_int(
            raw_item.get(
                "topk",
                trial_payload.get("topk", mapping_override.get("topk")),
            ),
        )

        fallback_val_sharpe = float(raw_item.get("val_sharpe", trial_payload.get("val_sharpe", 0.0)))
        fallback_total_return = float(raw_item.get("total_return", trial_payload.get("total_return", 0.0)))
        has_raw_metrics = any(
            key in raw_item
            for key in ("metrics_by_fold", "metrics_agg", "val_score")
        )
        metrics_source = raw_item if has_raw_metrics else trial_payload
        metrics_by_fold, metrics_agg, val_score = _build_phase3_metrics_payload(
            dict(metrics_source),
            fallback_val_sharpe=fallback_val_sharpe,
            fallback_total_return=fallback_total_return,
        )

        return FinalistCandidate(
            group=group,
            rank=rank,
            variant=MatrixVariant(
                temporal=temporal,
                mixer=mixer,
                execution_mapping=execution_mapping,
            ),
            algorithm=algorithm,
            seed=seed,
            structural_id=structural_id,
            logit_scale=logit_scale,
            cash_scale=cash_scale,
            topk=topk,
            val_sharpe=fallback_val_sharpe,
            total_return=fallback_total_return,
            model_overrides=model_overrides,
            checkpoint_path=checkpoint_path,
            metrics_by_fold=metrics_by_fold,
            metrics_agg=metrics_agg,
            val_score=val_score,
        )

    finalists: list[FinalistCandidate] = []
    resolved_score_weights = dict(score_weights or DEFAULT_SCORE_WEIGHTS)
    diffusion_candidates = [
        materialize(item, group="diffusion", rank=0)
        for item in diffusion_raw
    ]
    all_diffusion_candidates = [
        materialize(item, group="diffusion", rank=0)
        for item in all_diffusion_raw
    ]
    non_diffusion_candidates = [
        materialize(item, group="non_diffusion", rank=0)
        for item in non_diffusion_raw
    ]
    _apply_soft_scores_to_finalist_candidates(
        diffusion_candidates,
        score_weights=resolved_score_weights,
    )
    _apply_soft_scores_to_finalist_candidates(
        non_diffusion_candidates,
        score_weights=resolved_score_weights,
    )
    _apply_soft_scores_to_finalist_candidates(
        all_diffusion_candidates,
        score_weights=resolved_score_weights,
    )
    diffusion_ranked = sorted(
        diffusion_candidates,
        key=lambda x: _phase3_trial_sort_key(
            val_score=x.val_score,
            val_sharpe=x.val_sharpe,
            total_return=x.total_return,
            seed=x.seed,
            structural_id=x.structural_id,
        ),
    )
    all_diffusion_ranked = sorted(
        all_diffusion_candidates,
        key=lambda x: _phase3_trial_sort_key(
            val_score=x.val_score,
            val_sharpe=x.val_sharpe,
            total_return=x.total_return,
            seed=x.seed,
            structural_id=x.structural_id,
        ),
    )
    non_diffusion_ranked = sorted(
        non_diffusion_candidates,
        key=lambda x: _phase3_trial_sort_key(
            val_score=x.val_score,
            val_sharpe=x.val_sharpe,
            total_return=x.total_return,
            seed=x.seed,
            structural_id=x.structural_id,
        ),
    )

    selected_diffusion = diffusion_ranked[: max(0, int(top_k_diffusion))]
    min_diffusion_required = 1 if all_diffusion_ranked else 0
    min_diffusion_required = min(int(PHASE3_MIN_DIFFUSION), int(required_count), int(min_diffusion_required))
    if len(selected_diffusion) < min_diffusion_required:
        selected_ids = {id(item) for item in selected_diffusion}
        for item in all_diffusion_ranked:
            if id(item) in selected_ids:
                continue
            selected_diffusion.append(item)
            selected_ids.add(id(item))
            if len(selected_diffusion) >= min_diffusion_required:
                break

    finalists.extend(selected_diffusion)
    required_non_diffusion = max(0, int(required_count) - len(finalists))
    if len(non_diffusion_ranked) < required_non_diffusion:
        raise RuntimeError(
            "Insufficient non-diffusion finalists after diffusion fallback: "
            f"required={required_non_diffusion}, got={len(non_diffusion_ranked)}.",
        )
    selected_non_diffusion = non_diffusion_ranked[:required_non_diffusion]
    finalists.extend(selected_non_diffusion)

    if len(finalists) != required_count:
        raise RuntimeError(
            "Phase3 finalist selection failed to fill required slots: "
            f"required={required_count}, got={len(finalists)}",
        )

    diffusion_rank = 0
    non_diffusion_rank = 0
    for item in finalists:
        if item.group == "diffusion":
            diffusion_rank += 1
            item.rank = diffusion_rank
        else:
            non_diffusion_rank += 1
            item.rank = non_diffusion_rank
    return finalists


def _assert_finalists_use_phase3_roster(
    finalists: list[FinalistCandidate],
    *,
    rl_candidates: dict[str, Any],
    alignment_registry: dict[str, Any] | None = None,
    allow_smoke_tier: bool = False,
    allow_banned_tier: bool = False,
) -> None:
    required_count = PHASE3_TOP_K_DIFFUSION + PHASE3_TOP_K_NON_DIFFUSION
    if len(finalists) != required_count:
        raise RuntimeError(
            "Phase3 final promotion requires exactly 4 finalists "
            f"(dynamic diffusion/non-diffusion fallback); got {len(finalists)}.",
        )

    allowed_diffusion = {
        _normalize_algorithm_name(name)
        for name in rl_candidates.get("enabled_diffusion", [])
    }
    allowed_non_diffusion = {
        _normalize_algorithm_name(name)
        for name in rl_candidates.get("enabled_non_diffusion", [])
    }
    if not allowed_diffusion or not allowed_non_diffusion:
        raise RuntimeError(
            "Phase3 RL roster is empty; check conf/exec/rl_candidates.yaml enabled_statuses.",
        )

    diffusion_count = sum(1 for item in finalists if str(item.group).strip().lower() == "diffusion")
    if diffusion_count < int(PHASE3_MIN_DIFFUSION):
        raise RuntimeError(
            "Phase3 final promotion requires at least one diffusion finalist; "
            f"got diffusion={diffusion_count}, non_diffusion={len(finalists) - diffusion_count}.",
        )

    for finalist in finalists:
        algorithm = _normalize_algorithm_name(finalist.algorithm)
        _enforce_phase3_alignment_gate(
            algorithm=algorithm,
            stage_name="Phase3 finalists",
            alignment_registry=alignment_registry,
            allow_smoke_tier=allow_smoke_tier,
            allow_banned_tier=allow_banned_tier,
        )
        if finalist.group == "diffusion":
            if algorithm not in allowed_diffusion:
                raise RuntimeError(
                    "Finalist algorithm is not allowed by conf/exec/rl_candidates.yaml "
                    f"(group=diffusion, algorithm={algorithm}).",
                )
            continue
        if finalist.group == "non_diffusion":
            if algorithm not in allowed_non_diffusion:
                raise RuntimeError(
                    "Finalist algorithm is not allowed by conf/exec/rl_candidates.yaml "
                    f"(group=non_diffusion, algorithm={algorithm}).",
                )
            continue
        raise RuntimeError(f"Unknown finalist group: {finalist.group!r}")


def _clear_existing_best_model_artifacts(best_models_dir: Path) -> None:
    for path in sorted(best_models_dir.glob("*_final*.pth")):
        if path.is_file():
            path.unlink()


def _assert_best_models_dir_integrity(
    *,
    best_models_dir: Path,
    promoted_models: list[dict[str, Any]],
) -> None:
    expected_count = PHASE3_TOP_K_DIFFUSION + PHASE3_TOP_K_NON_DIFFUSION
    if len(promoted_models) != expected_count:
        raise RuntimeError(
            "Best-model promotion must produce exactly 4 models; "
            f"got {len(promoted_models)}.",
        )

    promoted_paths = [
        _resolve_project_path(str(item["best_model_path"]))
        for item in promoted_models
    ]
    missing = [str(path) for path in promoted_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Promoted best_model_path does not exist: {missing}")

    final_paths = sorted(path.resolve() for path in best_models_dir.glob("*_final*.pth") if path.is_file())
    if len(final_paths) != expected_count:
        raise RuntimeError(
            "best_models directory must contain exactly 4 '*_final*.pth' files; "
            f"got {len(final_paths)} under {best_models_dir}.",
        )

    promoted_resolved = sorted(path.resolve() for path in promoted_paths)
    if final_paths != promoted_resolved:
        unexpected = [str(path) for path in final_paths if path not in promoted_resolved]
        missing_from_dir = [str(path) for path in promoted_resolved if path not in final_paths]
        raise RuntimeError(
            "best_models directory contains stale or missing final checkpoints. "
            f"unexpected={unexpected} missing={missing_from_dir}",
        )


def _assert_promoted_models_policy_loadable(
    *,
    promoted_models: list[dict[str, Any]],
    env_cfg: dict[str, Any],
) -> None:
    _append_local_deps()
    from src.envs import StockEnv

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="best_models_policy_loader_check_",
    )
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)
    try:
        for item in promoted_models:
            topk_raw = item.get("topk")
            topk = None if topk_raw is None else int(topk_raw)
            env_kwargs = _build_env_kwargs(
                env_cfg=env_cfg,
                tiny_paths=tiny_paths,
                fee_schedule=fee_schedule,
                logit_scale=float(item.get("logit_scale", 5.0)),
                cash_scale=float(item.get("cash_scale", 1.0)),
                topk=topk,
            )
            env = StockEnv(**env_kwargs)
            try:
                profile = {
                    "model_id": str(item.get("finalist_id", "best_model")),
                    "variant": str(item["variant"]),
                    "algorithm": str(item["algorithm"]),
                    "seed": int(item.get("seed", 20260303)),
                    "best_model_path": str(item["best_model_path"]),
                    "source_checkpoint_path": str(item.get("source_checkpoint_path", "")),
                }
                policy, _ = _load_phase4_track_policy(profile, env=env)
                observation, _ = env.reset(seed=int(profile["seed"]))
                action_raw, _ = policy.predict(observation, deterministic=True)
                action = np.asarray(action_raw, dtype=np.float32).reshape(-1)
                expected_dim = int(np.prod(env.action_space.shape))
                if action.shape[0] != expected_dim:
                    raise RuntimeError(
                        "PolicyLoader action dimension mismatch for best model: "
                        f"model_id={profile['model_id']} expected={expected_dim} got={action.shape[0]}",
                    )
                if not np.isfinite(action).all():
                    raise RuntimeError(
                        "PolicyLoader produced non-finite action for best model: "
                        f"model_id={profile['model_id']}",
                    )
            finally:
                env.close()
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

def _resolve_phase3_final_optuna_max_trials_per_model(
    *,
    search_cfg: dict[str, Any],
    dry_run: bool,
) -> int:
    max_key = "dry_run_max_trials_per_model" if dry_run else "max_trials_per_model"
    max_trials = int(search_cfg.get(max_key, 1 if dry_run else 6))
    return max(1, max_trials)


def build_final_optuna_trial_specs(
    finalist: FinalistCandidate,
    *,
    model_cfg: dict[str, Any],
    env_cfg: dict[str, Any],
    rl_cfg: dict[str, Any],
    search_cfg: dict[str, Any],
    dry_run: bool,
    seed: int,
) -> list[dict[str, Any]]:
    frontend_cfg = search_cfg.get("frontend")
    if isinstance(frontend_cfg, dict) and frontend_cfg:
        structural_cfg = dict(frontend_cfg)
    else:
        structural_cfg = search_cfg

    structural_candidates = build_structural_trial_specs(
        finalist.variant,
        model_cfg=model_cfg,
        search_cfg=structural_cfg,
        dry_run=dry_run,
        seed=seed,
    )
    default_structural = copy.deepcopy(structural_candidates[0])
    base_temporal = dict(finalist.model_overrides.get("temporal", {}))
    base_mixer = dict(finalist.model_overrides.get("mixer", {}))

    if not base_temporal:
        base_temporal = copy.deepcopy(default_structural["temporal"])
    if finalist.variant.mixer == "None":
        base_mixer = {}
    elif not base_mixer:
        base_mixer = copy.deepcopy(default_structural["mixer"])

    base_mapping = {
        "logit_scale": finalist.logit_scale,
        "cash_scale": finalist.cash_scale,
        "topk": finalist.topk,
    }
    env_search = dict(search_cfg.get("env", {}))
    lookback_choices = [int(v) for v in _as_list(env_search.get("lookback"))] or [int(env_cfg.get("lookback", 12))]
    base_lookback = int(env_cfg.get("lookback", lookback_choices[0]))
    if lookback_choices and base_lookback not in lookback_choices:
        base_lookback = int(lookback_choices[0])
    base_env = {
        "lookback": int(base_lookback),
        "band_weight": float(env_cfg.get("band_weight", 0.0)),
        "band_notional": float(env_cfg.get("band_notional", 0.0)),
        "min_trade_notional": float(env_cfg.get("min_trade_notional", 0.0)),
        "min_weight": float(env_cfg.get("min_weight", 0.0)),
    }

    algo_cfg = dict(rl_cfg.get(finalist.algorithm, {}))
    base_rl: dict[str, Any] = {}
    if finalist.algorithm == "sac":
        for key in ("learning_rate", "batch_size", "gamma", "tau", "train_freq", "gradient_steps"):
            if key in algo_cfg:
                base_rl[key] = algo_cfg[key]
    elif finalist.algorithm == "ppo":
        for key in (
            "learning_rate",
            "n_steps",
            "batch_size",
            "n_epochs",
            "gae_lambda",
            "ent_coef",
            "clip_range",
            "gamma",
        ):
            if key in algo_cfg:
                base_rl[key] = algo_cfg[key]
    elif finalist.algorithm in {"diffusion_ql", "dtql", "idql", "idql_mid", "diffusion_bc_proxy"}:
        for key in (
            "learning_rate",
            "batch_size",
            "hidden_dim",
            "diffusion_steps",
            "reward_weight",
            "weight_decay",
        ):
            if key in algo_cfg:
                base_rl[key] = algo_cfg[key]
        if finalist.algorithm in {"diffusion_ql", "dtql", "idql", "idql_mid"}:
            for key in ("gamma", "tau", "q_weight", "bc_weight"):
                if key in algo_cfg:
                    base_rl[key] = algo_cfg[key]
        if finalist.algorithm == "idql":
            for key in (
                "expectile",
                "temperature",
                "beta",
                "weight_clip_enabled",
                "weight_clip_max",
                "utd_ratio",
                "policy_lr",
                "critic_lr",
                "value_lr",
                "awr_temperature",
                "max_adv_weight",
            ):
                if key in algo_cfg:
                    base_rl[key] = algo_cfg[key]
        if finalist.algorithm == "idql_mid":
            for key in ("expectile", "awr_temperature", "max_adv_weight"):
                if key in algo_cfg:
                    base_rl[key] = algo_cfg[key]
        if finalist.algorithm == "dtql":
            for key in ("trust_region_weight", "trust_noise_std"):
                if key in algo_cfg:
                    base_rl[key] = algo_cfg[key]

    band_weight_choices = [float(v) for v in _as_list(env_search.get("band_weight"))] or [base_env["band_weight"]]
    band_notional_choices = [float(v) for v in _as_list(env_search.get("band_notional"))] or [
        base_env["band_notional"]
    ]
    min_trade_notional_choices = [
        float(v) for v in _as_list(env_search.get("min_trade_notional"))
    ] or [base_env["min_trade_notional"]]
    min_weight_choices = [float(v) for v in _as_list(env_search.get("min_weight"))] or [
        base_env["min_weight"]
    ]

    algo_search = dict(dict(search_cfg.get("rl", {})).get(finalist.algorithm, {}))
    rl_choices: dict[str, list[Any]] = {}
    for key, value in algo_search.items():
        values = _as_list(value)
        if values:
            rl_choices[key] = values

    max_trials = _resolve_phase3_final_optuna_max_trials_per_model(
        search_cfg=search_cfg,
        dry_run=dry_run,
    )

    specs: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add_spec(spec: dict[str, Any]) -> None:
        serialized = json.dumps(spec, sort_keys=True, ensure_ascii=True)
        if serialized in seen:
            return
        seen.add(serialized)
        specs.append(spec)

    def maybe_add_spec(spec: dict[str, Any], *, source: str) -> None:
        if finalist.variant.temporal == "PatchTST":
            valid, reason, details = _phase3_validate_patchtst_trial_config(
                lookback=int(dict(spec.get("env", {})).get("lookback", base_env["lookback"])),
                temporal_cfg=dict(spec.get("temporal", {})),
            )
            if not valid and reason is not None:
                message = _phase3_format_patchtst_validation_message(
                    reason=reason,
                    details=details,
                )
                print(
                    "FINAL_OPTUNA_INVALID_PATCH_CONFIG "
                    f"finalist={finalist.finalist_id} "
                    f"source={source} "
                    f"{message}",
                    flush=True,
                )
                return
            if not bool(details.get("preferred", False)):
                message = _phase3_format_patchtst_validation_message(
                    reason="patch_tokens_borderline_preferred_lt_3",
                    details=details,
                )
                print(
                    "FINAL_OPTUNA_BORDERLINE_PATCH_CONFIG "
                    f"finalist={finalist.finalist_id} "
                    f"source={source} "
                    f"{message}",
                    flush=True,
                )
        add_spec(spec)

    maybe_add_spec(
        {
            "temporal": copy.deepcopy(base_temporal),
            "mixer": copy.deepcopy(base_mixer),
            "mapping": copy.deepcopy(base_mapping),
            "env": copy.deepcopy(base_env),
            "rl": copy.deepcopy(base_rl),
        },
        source="base",
    )

    rng = random.Random(seed)
    max_attempts = max_trials * 60
    attempts = 0
    while len(specs) < max_trials and attempts < max_attempts:
        attempts += 1
        env_override = {
            "lookback": int(rng.choice(lookback_choices)),
            "band_weight": float(rng.choice(band_weight_choices)),
            "band_notional": float(rng.choice(band_notional_choices)),
            "min_trade_notional": float(rng.choice(min_trade_notional_choices)),
            "min_weight": float(rng.choice(min_weight_choices)),
        }
        candidate_pool = list(structural_candidates)
        if finalist.variant.temporal == "PatchTST":
            preferred_candidates: list[dict[str, Any]] = []
            legal_candidates: list[dict[str, Any]] = []
            for candidate in structural_candidates:
                valid, _, details = _phase3_validate_patchtst_trial_config(
                    lookback=int(env_override["lookback"]),
                    temporal_cfg=dict(candidate.get("temporal", {})),
                )
                if not valid:
                    continue
                legal_candidates.append(candidate)
                if bool(details.get("preferred", False)):
                    preferred_candidates.append(candidate)
            candidate_pool = preferred_candidates if preferred_candidates else legal_candidates
            if not candidate_pool:
                continue

        structural = copy.deepcopy(rng.choice(candidate_pool))
        mapping = dict(structural.get("mapping", {}))
        mapping.setdefault("logit_scale", base_mapping["logit_scale"])
        mapping.setdefault("cash_scale", base_mapping["cash_scale"])
        mapping.setdefault("topk", base_mapping["topk"])

        rl_override = copy.deepcopy(base_rl)
        for key, candidates in rl_choices.items():
            value = rng.choice(candidates)
            if key in {
                "batch_size",
                "n_steps",
                "n_epochs",
                "train_freq",
                "gradient_steps",
                "hidden_dim",
                "diffusion_steps",
            }:
                rl_override[key] = int(value)
            else:
                rl_override[key] = float(value)

        maybe_add_spec(
            {
                "temporal": copy.deepcopy(structural.get("temporal", base_temporal)),
                "mixer": copy.deepcopy(structural.get("mixer", base_mixer)),
                "mapping": mapping,
                "env": env_override,
                "rl": rl_override,
            },
            source="sampled",
        )

    if not specs:
        raise RuntimeError(
            "No valid final_optuna trial specs remain after PatchTST legality checks "
            f"for finalist={finalist.finalist_id}.",
        )
    return specs[:max_trials]


def _load_optuna_module() -> Any:
    try:
        import optuna  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - defensive import guard
        raise RuntimeError(
            "Phase3 final_optuna_tuning requires optuna. Install dependencies from requirements.txt.",
        ) from exc
    return optuna


def _resolve_scale_probe_winner(auto_report: dict[str, Any]) -> tuple[float | None, float | None]:
    payload = auto_report.get("scale_probe")
    if not isinstance(payload, dict):
        return None, None
    winner = payload.get("default_scale", payload.get("winner"))
    if not isinstance(winner, dict):
        return None, None
    logit = _to_optional_float(winner.get("logit_scale"))
    cash = _to_optional_float(winner.get("cash_scale"))
    if logit is not None and logit <= 0.0:
        logit = None
    if cash is not None and cash <= 0.0:
        cash = None
    return logit, cash


def _resolve_loguniform_bounds(
    *,
    center: float | None,
    fallback_values: list[float],
    range_ratio: float = 2.0,
) -> tuple[float, float]:
    positives = sorted({float(value) for value in fallback_values if float(value) > 0.0})
    safe_ratio = max(1.01, float(range_ratio))
    if center is not None and center > 0.0:
        return float(center / safe_ratio), float(center * safe_ratio)
    if positives:
        return float(min(positives)), float(max(positives))
    return 0.5, 2.0


def _phase3_optuna_categorical(
    trial: Any,
    *,
    param_name: str,
    choices: list[Any],
    default: Any,
    allow_default_outside_choices: bool = True,
) -> Any:
    resolved = list(choices)
    if allow_default_outside_choices and default is not None and default not in resolved:
        resolved = [default, *resolved]
    if not resolved:
        return default
    if len(resolved) == 1:
        return resolved[0]
    return trial.suggest_categorical(param_name, resolved)


def _phase3_patchtst_stride(
    *,
    patch_len: int,
    stride_ratio: float | None = None,
    stride: int | None = None,
) -> int:
    if stride is not None:
        return max(1, int(stride))
    resolved_ratio = 0.5 if stride_ratio is None else float(stride_ratio)
    return max(1, int(round(int(patch_len) * resolved_ratio)))


def _phase3_patchtst_patch_token_count(
    *,
    lookback: int,
    patch_len: int,
    stride: int,
) -> int:
    resolved_lookback = max(1, int(lookback))
    resolved_patch_len = max(1, int(patch_len))
    resolved_stride = max(1, int(stride))
    if resolved_patch_len > resolved_lookback:
        return 0
    return 1 + max(0, (resolved_lookback - resolved_patch_len) // resolved_stride)


def _phase3_validate_patchtst_trial_config(
    *,
    lookback: int,
    temporal_cfg: dict[str, Any],
) -> tuple[bool, str | None, dict[str, Any]]:
    resolved_lookback = int(lookback)
    patch_len = int(temporal_cfg.get("patch_len", 0))
    stride_ratio = _to_optional_float(temporal_cfg.get("stride_ratio"))
    stride = _phase3_patchtst_stride(
        patch_len=patch_len,
        stride_ratio=stride_ratio,
        stride=_to_optional_int(temporal_cfg.get("stride")),
    )
    details: dict[str, Any] = {
        "lookback": int(resolved_lookback),
        "patch_len": int(patch_len),
        "stride": int(stride),
        "stride_ratio": None if stride_ratio is None else float(stride_ratio),
        "preferred_min_patch_tokens": 3,
    }
    if patch_len < 1:
        details["patch_tokens"] = 0
        details["preferred"] = False
        return False, "patch_len_lt_1", details
    if patch_len > resolved_lookback:
        details["patch_tokens"] = 0
        details["preferred"] = False
        return False, "patch_len_gt_lookback", details
    patch_tokens = _phase3_patchtst_patch_token_count(
        lookback=resolved_lookback,
        patch_len=patch_len,
        stride=stride,
    )
    details["patch_tokens"] = int(patch_tokens)
    details["preferred"] = bool(patch_tokens >= 3)
    if patch_tokens < 2:
        return False, "patch_tokens_lt_2", details
    return True, None, details


def _phase3_repair_patchtst_trial_config(
    *,
    lookback: int,
    temporal_cfg: dict[str, Any],
    search_cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from src.pipeline.phase3.structural_helpers import (
        _phase3_repair_patchtst_trial_config as _phase3_repair_patchtst_trial_config_impl,
    )

    return _phase3_repair_patchtst_trial_config_impl(
        lookback=lookback,
        temporal_cfg=temporal_cfg,
        search_cfg=search_cfg,
    )


def _phase3_format_patchtst_validation_message(
    *,
    reason: str,
    details: dict[str, Any],
) -> str:
    fields: list[str] = []
    for key in (
        "lookback",
        "patch_len",
        "stride",
        "stride_ratio",
        "patch_tokens",
        "preferred",
        "d_model",
        "n_heads",
        "allowed_n_heads",
    ):
        value = details.get(key)
        if value is None:
            continue
        if isinstance(value, float):
            fields.append(f"{key}={value:.6f}")
        else:
            fields.append(f"{key}={value}")
    if fields:
        return f"{reason} " + " ".join(fields)
    return str(reason)


def _phase3_resolve_patchtst_legal_sampling_space(
    *,
    lookback: int,
    patch_cfg: dict[str, Any],
    default_temporal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_temporal = dict(default_temporal or {})
    patch_len_choices = [
        int(v)
        for v in _as_list(
            patch_cfg.get(
                "patch_len",
                [base_temporal.get("patch_len", 16), 4, 8, 12, 16],
            ),
        )
        if _to_optional_int(v) is not None and int(v) >= 1
    ]
    stride_ratio_choices = [
        float(v)
        for v in _as_list(
            patch_cfg.get(
                "stride_ratio",
                [base_temporal.get("stride_ratio", 0.5), 0.25, 0.5],
            ),
        )
        if _to_optional_float(v) is not None and float(v) > 0.0
    ]
    normalized_patch_len_choices = sorted(dict.fromkeys(patch_len_choices))
    normalized_stride_ratio_choices = list(dict.fromkeys(stride_ratio_choices))

    legal_pairs: list[tuple[int, float, dict[str, Any]]] = []
    preferred_pairs: list[tuple[int, float, dict[str, Any]]] = []
    for patch_len in normalized_patch_len_choices:
        for stride_ratio in normalized_stride_ratio_choices:
            valid, _, details = _phase3_validate_patchtst_trial_config(
                lookback=int(lookback),
                temporal_cfg={
                    "patch_len": int(patch_len),
                    "stride_ratio": float(stride_ratio),
                },
            )
            if not valid:
                continue
            pair = (int(patch_len), float(stride_ratio), copy.deepcopy(details))
            legal_pairs.append(pair)
            if bool(details.get("preferred", False)):
                preferred_pairs.append(pair)

    selected_pairs = preferred_pairs if preferred_pairs else legal_pairs
    if not selected_pairs:
        raise RuntimeError(
            "No legal PatchTST search-space choices remain for final_optuna_tuning "
            f"lookback={int(lookback)} patch_len_choices={normalized_patch_len_choices} "
            f"stride_ratio_choices={normalized_stride_ratio_choices}",
        )

    stride_ratio_choices_by_patch_len: dict[int, list[float]] = {}
    validation_details_by_pair: dict[tuple[int, float], dict[str, Any]] = {}
    for patch_len, stride_ratio, details in selected_pairs:
        stride_ratio_choices_by_patch_len.setdefault(int(patch_len), []).append(float(stride_ratio))
        validation_details_by_pair[(int(patch_len), float(stride_ratio))] = copy.deepcopy(details)

    return {
        "sampling_tier": "preferred" if preferred_pairs else "legal",
        "lookback": int(lookback),
        "patch_len_choices": sorted(stride_ratio_choices_by_patch_len),
        "stride_ratio_choices_by_patch_len": {
            int(patch_len): sorted(dict.fromkeys(ratios))
            for patch_len, ratios in stride_ratio_choices_by_patch_len.items()
        },
        "validation_details_by_pair": validation_details_by_pair,
    }


def _phase3_resolve_patchtst_static_sampling_space(
    *,
    patch_cfg: dict[str, Any],
    default_temporal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_temporal = dict(default_temporal or {})
    patch_len_choices = [
        int(v)
        for v in _as_list(
            patch_cfg.get(
                "patch_len",
                [base_temporal.get("patch_len", 16), 4, 8, 12, 16],
            ),
        )
        if _to_optional_int(v) is not None and int(v) >= 1
    ]
    stride_ratio_choices = [
        float(v)
        for v in _as_list(
            patch_cfg.get(
                "stride_ratio",
                [base_temporal.get("stride_ratio", 0.5), 0.25, 0.5],
            ),
        )
        if _to_optional_float(v) is not None and float(v) > 0.0
    ]
    d_model_choices = [
        int(v)
        for v in _as_list(
            patch_cfg.get(
                "d_model",
                [base_temporal.get("d_model", 128), 64, 128],
            ),
        )
        if _to_optional_int(v) is not None and int(v) >= 1
    ]
    n_layers_choices = [
        int(v)
        for v in _as_list(
            patch_cfg.get(
                "n_layers",
                [
                    base_temporal.get(
                        "n_layers",
                        base_temporal.get("num_layers", 3),
                    ),
                    2,
                    3,
                    4,
                ],
            ),
        )
        if _to_optional_int(v) is not None and int(v) >= 1
    ]
    normalized_patch_len_choices = sorted(dict.fromkeys(patch_len_choices))
    normalized_stride_ratio_choices = sorted(dict.fromkeys(stride_ratio_choices))
    normalized_d_model_choices = sorted(dict.fromkeys(d_model_choices))
    normalized_n_layers_choices = sorted(dict.fromkeys(n_layers_choices))

    n_heads_map_raw = patch_cfg.get("n_heads_by_d_model", {})
    n_heads_map = dict(n_heads_map_raw) if isinstance(n_heads_map_raw, dict) else {}
    static_n_heads_by_d_model: dict[int, list[int]] = {}
    for d_model in normalized_d_model_choices:
        base_n_heads: list[int] = []
        if _to_optional_int(base_temporal.get("d_model")) == int(d_model):
            resolved_base_n_heads = _to_optional_int(base_temporal.get("n_heads"))
            if resolved_base_n_heads is not None and int(resolved_base_n_heads) >= 1:
                base_n_heads.append(int(resolved_base_n_heads))
        configured_n_heads = [
            int(v)
            for v in _as_list(
                n_heads_map.get(
                    str(int(d_model)),
                    base_n_heads or [max(1, int(d_model) // 16)],
                ),
            )
            if _to_optional_int(v) is not None and int(v) >= 1
        ]
        if not configured_n_heads:
            configured_n_heads = base_n_heads or [max(1, int(d_model) // 16)]
        static_n_heads_by_d_model[int(d_model)] = sorted(dict.fromkeys(configured_n_heads))

    n_heads_choices = sorted(
        dict.fromkeys(
            int(value)
            for value in itertools.chain.from_iterable(static_n_heads_by_d_model.values())
            if int(value) >= 1
        ),
    )
    if not n_heads_choices:
        fallback_n_heads = _to_optional_int(base_temporal.get("n_heads"))
        if fallback_n_heads is not None and int(fallback_n_heads) >= 1:
            n_heads_choices = [int(fallback_n_heads)]
        else:
            n_heads_choices = [8]

    return {
        "patch_len_choices": normalized_patch_len_choices,
        "stride_ratio_choices": normalized_stride_ratio_choices,
        "d_model_choices": normalized_d_model_choices,
        "n_layers_choices": normalized_n_layers_choices,
        "n_heads_choices": n_heads_choices,
        "n_heads_choices_by_d_model": static_n_heads_by_d_model,
    }


def _phase3_validate_patchtst_optuna_sample(
    *,
    lookback: int,
    temporal_cfg: dict[str, Any],
    patch_cfg: dict[str, Any] | None = None,
    default_temporal: dict[str, Any] | None = None,
) -> tuple[bool, str | None, dict[str, Any]]:
    valid, reason, details = _phase3_validate_patchtst_trial_config(
        lookback=lookback,
        temporal_cfg=temporal_cfg,
    )
    enriched_details = copy.deepcopy(details)
    d_model = _to_optional_int(temporal_cfg.get("d_model"))
    n_heads = _to_optional_int(temporal_cfg.get("n_heads"))
    if d_model is not None:
        enriched_details["d_model"] = int(d_model)
    if n_heads is not None:
        enriched_details["n_heads"] = int(n_heads)
    if not valid:
        return False, reason, enriched_details
    if d_model is None:
        return False, "d_model_missing", enriched_details
    if n_heads is None:
        return False, "n_heads_missing", enriched_details

    static_space = _phase3_resolve_patchtst_static_sampling_space(
        patch_cfg=dict(patch_cfg or {}),
        default_temporal=default_temporal,
    )
    allowed_n_heads = list(
        static_space["n_heads_choices_by_d_model"].get(
            int(d_model),
            [max(1, int(d_model) // 16)],
        ),
    )
    enriched_details["allowed_n_heads"] = copy.deepcopy(allowed_n_heads)
    if int(n_heads) not in {int(value) for value in allowed_n_heads}:
        return False, "n_heads_not_supported_for_d_model", enriched_details
    return True, None, enriched_details


def _phase3_sample_temporal_override(
    *,
    trial: Any,
    finalist: FinalistCandidate,
    base_temporal: dict[str, Any],
    search_cfg: dict[str, Any],
    lookback: int | None = None,
) -> dict[str, Any]:
    temporal_override = copy.deepcopy(base_temporal)
    temporal = finalist.variant.temporal
    if temporal == "PatchTST":
        patch_cfg = dict(search_cfg.get("patchtst", {}))
        static_sampling_space = _phase3_resolve_patchtst_static_sampling_space(
            patch_cfg=patch_cfg,
            default_temporal=temporal_override,
        )
        patch_len_choices = [int(v) for v in static_sampling_space["patch_len_choices"]]
        stride_ratio_choices = [float(v) for v in static_sampling_space["stride_ratio_choices"]]
        d_model_choices = [int(v) for v in static_sampling_space["d_model_choices"]]
        n_layers_choices = [int(v) for v in static_sampling_space["n_layers_choices"]]
        n_heads_choices = [int(v) for v in static_sampling_space["n_heads_choices"]]

        patch_len = int(
            _phase3_optuna_categorical(
                trial,
                param_name="enc_patch_len",
                choices=patch_len_choices,
                default=int(temporal_override.get("patch_len", 16)),
                allow_default_outside_choices=False,
            ),
        )
        stride_ratio = float(
            _phase3_optuna_categorical(
                trial,
                param_name="enc_stride_ratio",
                choices=stride_ratio_choices,
                default=float(temporal_override.get("stride_ratio", 0.5)),
                allow_default_outside_choices=False,
            ),
        )
        d_model = int(
            _phase3_optuna_categorical(
                trial,
                param_name="enc_d_model",
                choices=d_model_choices,
                default=int(temporal_override.get("d_model", 128)),
                allow_default_outside_choices=False,
            ),
        )
        n_layers = int(
            _phase3_optuna_categorical(
                trial,
                param_name="enc_n_layers",
                choices=n_layers_choices,
                default=int(
                    temporal_override.get(
                        "n_layers",
                        temporal_override.get("num_layers", 3),
                    ),
                ),
                allow_default_outside_choices=False,
            ),
        )
        base_n_heads = int(temporal_override.get("n_heads", n_heads_choices[0]))
        n_heads = int(
            _phase3_optuna_categorical(
                trial,
                param_name="enc_n_heads",
                choices=n_heads_choices,
                default=base_n_heads,
                allow_default_outside_choices=False,
            ),
        )
        stride = _phase3_patchtst_stride(
            patch_len=patch_len,
            stride_ratio=stride_ratio,
        )
        temporal_override.update(
            {
                "patch_len": int(patch_len),
                "stride": int(stride),
                "d_model": int(d_model),
                "n_heads": int(n_heads),
                "n_layers": int(n_layers),
                "num_layers": int(n_layers),
                "stride_ratio": float(stride_ratio),
            },
        )
        return temporal_override

    if temporal == "TCN":
        tcn_cfg = dict(search_cfg.get("tcn", {}))
        kernel_choices = [int(v) for v in _as_list(tcn_cfg.get("kernel_size", [2, 3, 5]))]
        layer_choices = [int(v) for v in _as_list(tcn_cfg.get("num_layers", [4, 6, 8]))]
        channel_choices = [int(v) for v in _as_list(tcn_cfg.get("channels", [32, 64, 128]))]
        temporal_override.update(
            {
                "kernel_size": int(
                    _phase3_optuna_categorical(
                        trial,
                        param_name="enc_kernel_size",
                        choices=kernel_choices,
                        default=int(temporal_override.get("kernel_size", 3)),
                        allow_default_outside_choices=False,
                    ),
                ),
                "num_layers": int(
                    _phase3_optuna_categorical(
                        trial,
                        param_name="enc_num_layers",
                        choices=layer_choices,
                        default=int(temporal_override.get("num_layers", 6)),
                        allow_default_outside_choices=False,
                    ),
                ),
                "channel_width": int(
                    _phase3_optuna_categorical(
                        trial,
                        param_name="enc_channels",
                        choices=channel_choices,
                        default=int(temporal_override.get("channel_width", 64)),
                        allow_default_outside_choices=False,
                    ),
                ),
            },
        )
        return temporal_override

    if temporal == "Mamba":
        mamba_cfg = dict(search_cfg.get("mamba", {}))
        d_model_choices = [int(v) for v in _as_list(mamba_cfg.get("d_model", [64, 128]))]
        layer_choices = [int(v) for v in _as_list(mamba_cfg.get("n_layers", [2, 4, 6]))]
        d_conv_choices = [int(v) for v in _as_list(mamba_cfg.get("d_conv", [2, 4]))]
        temporal_override.update(
            {
                "d_model": int(
                    _phase3_optuna_categorical(
                        trial,
                        param_name="enc_d_model",
                        choices=d_model_choices,
                        default=int(temporal_override.get("d_model", 128)),
                        allow_default_outside_choices=False,
                    ),
                ),
                "n_layers": int(
                    _phase3_optuna_categorical(
                        trial,
                        param_name="enc_n_layers",
                        choices=layer_choices,
                        default=int(temporal_override.get("n_layers", 4)),
                        allow_default_outside_choices=False,
                    ),
                ),
                "d_conv": int(
                    _phase3_optuna_categorical(
                        trial,
                        param_name="enc_d_conv",
                        choices=d_conv_choices,
                        default=int(temporal_override.get("d_conv", 2)),
                        allow_default_outside_choices=False,
                    ),
                ),
            },
        )
        return temporal_override

    return temporal_override


def _phase3_final_optuna_fold_prune_decision(
    *,
    trial: Any,
    fold_index: int,
    fold_metrics: dict[str, Any],
    metrics_by_fold: list[dict[str, Any]],
    hard_filters: PromotionHardFilters,
    best_median_sharpe_so_far: float,
    min_completed_folds_before_prune: int = PHASE3_FINAL_OPTUNA_MIN_PRUNE_FOLDS,
) -> tuple[bool, str | None]:
    resolved_fold_index = max(1, int(fold_index))
    resolved_min_completed_folds = max(1, int(min_completed_folds_before_prune))
    sharpe_values = [float(item.get("val_sharpe", 0.0)) for item in metrics_by_fold]
    median_sharpe_so_far = float(np.median(np.asarray(sharpe_values, dtype=np.float64)))
    completed_total_returns = [
        float(item.get("total_return", 0.0))
        for item in metrics_by_fold
        if _to_optional_float(item.get("total_return")) is not None
    ]
    completed_folds = len(completed_total_returns)
    median_return_so_far = (
        float(np.median(np.asarray(completed_total_returns, dtype=np.float64)))
        if completed_total_returns
        else 0.0
    )
    max_drawdown_fold = _to_optional_float(fold_metrics.get("max_drawdown"))
    turnover_fold = _to_optional_float(fold_metrics.get("turnover"))
    trial.report(float(-median_sharpe_so_far), step=resolved_fold_index)

    if len(metrics_by_fold) < resolved_min_completed_folds:
        return False, None

    if (
        completed_folds >= 3
        and median_return_so_far < float(hard_filters.min_total_return)
    ):
        return (
            True,
            "hard_gate_return_median:"
            f"completed_folds={completed_folds} "
            f"observed_median_return={median_return_so_far:.6f} "
            f"gate_threshold={float(hard_filters.min_total_return):.6f}",
        )
    if (
        max_drawdown_fold is not None
        and max_drawdown_fold > float(hard_filters.max_drawdown_limit)
    ):
        return (
            True,
            "hard_gate_mdd:"
            f"observed_max_drawdown={float(max_drawdown_fold):.6f} "
            f"gate_threshold={float(hard_filters.max_drawdown_limit):.6f}",
        )
    if (
        turnover_fold is not None
        and turnover_fold > float(hard_filters.max_turnover_limit)
    ):
        return (
            True,
            "hard_gate_turnover:"
            f"observed_turnover={float(turnover_fold):.6f} "
            f"gate_threshold={float(hard_filters.max_turnover_limit):.6f}",
        )
    if trial.should_prune():
        return True, "hyperband:trial.should_prune"
    if (
        len(metrics_by_fold) >= resolved_min_completed_folds
        and np.isfinite(float(best_median_sharpe_so_far))
        and (median_sharpe_so_far < (float(best_median_sharpe_so_far) - 0.2))
    ):
        return True, f"gap_rule:median_sharpe<{float(best_median_sharpe_so_far) - 0.2:.6f}"
    return False, None


def _resolve_phase3_final_optuna_sampler_and_pruner(
    *,
    optuna: Any,
    sampler_seed: int,
    finalist_index: int,
    pruner_name: str,
) -> tuple[Any, Any]:
    sampler = optuna.samplers.TPESampler(
        multivariate=True,
        group=True,
        seed=int(sampler_seed + finalist_index),
    )
    if str(pruner_name).strip().lower() in {"successivehalving", "successive_halving", "sha"}:
        pruner = optuna.pruners.SuccessiveHalvingPruner()
    else:
        pruner = optuna.pruners.HyperbandPruner()
    return sampler, pruner


def _phase3_sample_mixer_override(
    *,
    trial: Any,
    finalist: FinalistCandidate,
    base_mixer: dict[str, Any],
    search_cfg: dict[str, Any],
) -> dict[str, Any]:
    mixer_override = copy.deepcopy(base_mixer)
    mixer = finalist.variant.mixer
    if mixer == "Attn":
        mixer_cfg = dict(search_cfg.get("mixer_attn", {}))
        head_choices = [int(v) for v in _as_list(mixer_cfg.get("n_heads", [4, 8, 16]))]
        layer_choices = [int(v) for v in _as_list(mixer_cfg.get("num_layers", [1, 2, 3]))]
        mixer_override.update(
            {
                "n_heads": int(
                    _phase3_optuna_categorical(
                        trial,
                        param_name="mix_n_heads",
                        choices=head_choices,
                        default=int(mixer_override.get("n_heads", 8)),
                        allow_default_outside_choices=False,
                    ),
                ),
                "num_layers": int(
                    _phase3_optuna_categorical(
                        trial,
                        param_name="mix_num_layers",
                        choices=layer_choices,
                        default=int(mixer_override.get("num_layers", 1)),
                        allow_default_outside_choices=False,
                    ),
                ),
            },
        )
        return mixer_override

    if mixer == "DeepSets":
        mixer_cfg = dict(search_cfg.get("mixer_deepsets", {}))
        hidden_choices = [int(v) for v in _as_list(mixer_cfg.get("hidden_dim", [64, 128]))]
        layer_choices = [int(v) for v in _as_list(mixer_cfg.get("num_layers", [1, 2, 3]))]
        mixer_override.update(
            {
                "hidden_dim": int(
                    _phase3_optuna_categorical(
                        trial,
                        param_name="mix_hidden_dim",
                        choices=hidden_choices,
                        default=int(mixer_override.get("hidden_dim", 128)),
                        allow_default_outside_choices=False,
                    ),
                ),
                "num_layers": int(
                    _phase3_optuna_categorical(
                        trial,
                        param_name="mix_num_layers",
                        choices=layer_choices,
                        default=int(mixer_override.get("num_layers", 2)),
                        allow_default_outside_choices=False,
                    ),
                ),
                "pool": "mean",
            },
        )
        return mixer_override

    return mixer_override


def _phase3_sample_rl_override(
    *,
    trial: Any,
    finalist: FinalistCandidate,
    base_rl: dict[str, Any],
    search_cfg: dict[str, Any],
    learning_rate: float,
) -> dict[str, Any]:
    algo = _normalize_algorithm_name(finalist.algorithm)
    algo_search = dict(dict(search_cfg.get("rl", {})).get(algo, {}))
    rl_override: dict[str, Any] = {"learning_rate": float(learning_rate)}
    if algo == "idql":
        rl_override["policy_lr"] = float(learning_rate)
        rl_override["critic_lr"] = float(learning_rate)
        rl_override["value_lr"] = float(learning_rate)

    def _int_choice(name: str, key: str, default: int) -> int:
        choices = [int(v) for v in _as_list(algo_search.get(key, [default]))]
        return int(_phase3_optuna_categorical(trial, param_name=name, choices=choices, default=int(base_rl.get(key, default))))

    def _float_choice(name: str, key: str, default: float) -> float:
        choices = [float(v) for v in _as_list(algo_search.get(key, [default]))]
        return float(
            _phase3_optuna_categorical(
                trial,
                param_name=name,
                choices=choices,
                default=float(base_rl.get(key, default)),
            ),
        )

    if algo == "sac":
        rl_override["batch_size"] = _int_choice("rl_batch_size", "batch_size", 16)
        rl_override["gamma"] = _float_choice("rl_gamma", "gamma", 0.99)
        rl_override["tau"] = _float_choice("rl_tau", "tau", 0.005)
        return rl_override
    if algo == "ppo":
        rl_override["clip_range"] = _float_choice("rl_clip_range", "clip_range", 0.2)
        rl_override["gae_lambda"] = _float_choice("rl_gae_lambda", "gae_lambda", 0.95)
        rl_override["ent_coef"] = _float_choice("rl_ent_coef", "ent_coef", 0.005)
        rl_override["n_steps"] = _int_choice("rl_n_steps", "n_steps", 128)
        return rl_override
    if algo == "idql":
        rl_override["diffusion_steps"] = _int_choice("rl_diffusion_steps", "diffusion_steps", 6)
        rl_override["expectile"] = _float_choice("rl_expectile", "expectile", 0.7)
        rl_override["temperature"] = _float_choice("rl_temperature", "temperature", 1.0)
        rl_override["weight_clip_max"] = _float_choice("rl_weight_clip_max", "weight_clip_max", 20.0)
        return rl_override
    if algo in {"diffusion_ql", "dtql"}:
        rl_override["diffusion_steps"] = _int_choice("rl_diffusion_steps", "diffusion_steps", 6)
        rl_override["hidden_dim"] = _int_choice("rl_hidden_dim", "hidden_dim", 128)
        rl_override["q_weight"] = _float_choice("rl_q_weight", "q_weight", 1.0)
        if algo == "dtql":
            rl_override["trust_region_weight"] = _float_choice(
                "rl_trust_region_weight",
                "trust_region_weight",
                0.5,
            )
        return rl_override
    return rl_override


def _phase3_fold_prune_bucket(reason: str) -> str:
    text = str(reason).strip().lower()
    if text.startswith("hard_gate_return_median"):
        return "hard_gate_return_median"
    if text.startswith("hard_gate_mdd"):
        return "hard_gate_mdd"
    if text.startswith("hard_gate_turnover"):
        return "hard_gate_turnover"
    if text.startswith("hard_gate"):
        return "hard_gate"
    if text.startswith("hyperband"):
        return "hyperband"
    if text.startswith("gap_rule"):
        return "gap_rule"
    return "other"


def _phase3_final_optuna_terminal_reason_label(failure_type: Any) -> str:
    normalized = str(failure_type).strip().lower()
    if normalized == "cuda_oom":
        return "oom"
    return "runtime_error"


def _suggest_trial_value(
    trial: Any,
    *,
    param_name: str,
    raw_space: Any,
    default: Any,
) -> Any:
    if isinstance(raw_space, dict):
        distribution = str(
            raw_space.get("distribution", raw_space.get("type", "categorical")),
        ).strip().lower()
        if distribution in {"loguniform", "log_uniform"}:
            low = float(raw_space["low"])
            high = float(raw_space["high"])
            return trial.suggest_float(param_name, low, high, log=True)
        if distribution in {"uniform", "float"}:
            low = float(raw_space["low"])
            high = float(raw_space["high"])
            return trial.suggest_float(param_name, low, high)
        if distribution in {"int", "integer"}:
            low = int(raw_space["low"])
            high = int(raw_space["high"])
            step = int(raw_space.get("step", 1))
            return trial.suggest_int(param_name, low, high, step=max(step, 1))
        choices = _as_list(raw_space.get("choices", raw_space.get("values", [])))
        if choices:
            return trial.suggest_categorical(param_name, choices)
        return default

    choices = _as_list(raw_space)
    if choices:
        if len(choices) == 1:
            return choices[0]
        return trial.suggest_categorical(param_name, choices)
    return default


def run_final_optuna_tuning(config: dict[str, Any], *, dry_run: bool) -> None:
    from src.pipeline.phase3.final_optuna import (
        run_final_optuna_tuning as _run_final_optuna_tuning,
    )

    _run_final_optuna_tuning(config=config, dry_run=dry_run)


def _load_calibration_model_profiles(
    report_path: Path,
    *,
    dry_run: bool,
    max_models: int,
) -> list[dict[str, Any]]:
    from src.pipeline.phase4.profile_loading import (
        _load_calibration_model_profiles as _load_calibration_model_profiles_impl,
    )

    return _load_calibration_model_profiles_impl(
        report_path,
        dry_run=dry_run,
        max_models=max_models,
    )


def _load_final_backtest_model_profiles(
    report_path: Path,
    *,
    dry_run: bool,
    max_tracks: int,
) -> list[dict[str, Any]]:
    from src.pipeline.phase4.profile_loading import (
        _load_final_backtest_model_profiles as _load_final_backtest_model_profiles_impl,
    )

    return _load_final_backtest_model_profiles_impl(
        report_path,
        dry_run=dry_run,
        max_tracks=max_tracks,
    )


def _build_phase2_baseline_promotion_report(
    *,
    manifest: dict[str, Any],
    source_matrix_report: str,
    dry_run: bool,
    required_variants: list[str],
    hard_filters_payload: dict[str, Any],
    promoted_records: list[dict[str, Any]],
) -> dict[str, Any]:
    return _payload_build_phase2_baseline_promotion_report(
        manifest=manifest,
        source_matrix_report=source_matrix_report,
        dry_run=dry_run,
        required_variants=required_variants,
        hard_filters_payload=hard_filters_payload,
        promoted_records=promoted_records,
    )


def _build_phase3_best_models_report(
    *,
    manifest: dict[str, Any],
    dry_run: bool,
    run_mode: str,
    real_mode_enabled: bool,
    formal_promotion_enabled: bool,
    report_runtime: dict[str, Any],
    alignment_registry_path: str,
    source_final_optuna_report: str,
    trial_registry_path: Any,
    selected_models: list[dict[str, Any]],
) -> dict[str, Any]:
    return _payload_build_phase3_best_models_report(
        manifest=manifest,
        dry_run=dry_run,
        run_mode=run_mode,
        real_mode_enabled=real_mode_enabled,
        formal_promotion_enabled=formal_promotion_enabled,
        report_runtime=report_runtime,
        alignment_registry_path=alignment_registry_path,
        source_final_optuna_report=source_final_optuna_report,
        trial_registry_path=trial_registry_path,
        selected_models=selected_models,
    )


def _run_single_final_backtest_track(
    *,
    track_id: str,
    profile: dict[str, Any],
    env_kwargs: dict[str, Any],
    fee_schedule: Any,
    start_idx: int,
    end_idx: int,
    max_steps: int | None,
    tracking_threshold_pct: float,
    track_dir: Path,
    manifest: dict[str, Any],
    lean_cfg: dict[str, Any] | None = None,
    lean_runtime_state: dict[str, Any] | None = None,
    use_true_lean: bool = False,
) -> FinalBacktestTrackResult:
    from src.pipeline.phase4.trial_runners import (
        _run_single_final_backtest_track as _run_single_final_backtest_track_impl,
    )

    return _run_single_final_backtest_track_impl(
        track_id=track_id,
        profile=profile,
        env_kwargs=env_kwargs,
        fee_schedule=fee_schedule,
        start_idx=start_idx,
        end_idx=end_idx,
        max_steps=max_steps,
        tracking_threshold_pct=tracking_threshold_pct,
        track_dir=track_dir,
        manifest=manifest,
        lean_cfg=lean_cfg,
        lean_runtime_state=lean_runtime_state,
        use_true_lean=use_true_lean,
    )


def _run_single_friction_trial(
    *,
    env_kwargs: dict[str, Any],
    profile: dict[str, Any],
    candidate: FrictionCandidate,
    start_idx: int,
    end_idx: int,
    max_steps: int | None,
    fold_id: str = "all",
) -> FrictionCalibrationResult:
    from src.pipeline.phase4.trial_runners import (
        _run_single_friction_trial as _run_single_friction_trial_impl,
    )

    return _run_single_friction_trial_impl(
        env_kwargs=env_kwargs,
        profile=profile,
        candidate=candidate,
        start_idx=start_idx,
        end_idx=end_idx,
        max_steps=max_steps,
        fold_id=fold_id,
    )


def run_physical_friction_calibration(config: dict[str, Any], *, dry_run: bool) -> None:
    # Compatibility surface: the canonical implementation now lives in
    # src/pipeline/phase4_physical_friction_calibration.py.
    from src.pipeline.phase4.physical_friction_calibration import (
        run_physical_friction_calibration as _run_physical_friction_calibration_impl,
    )

    _run_physical_friction_calibration_impl(config=config, dry_run=dry_run)


def _resolve_phase4_friction_real_folds(
    calibration_cfg: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    from src.pipeline.phase4.friction_real_helpers import (
        _resolve_phase4_friction_real_folds as _resolve_phase4_friction_real_folds_impl,
    )

    return _resolve_phase4_friction_real_folds_impl(calibration_cfg)


def _load_friction_grid_config(
    calibration_cfg: dict[str, Any],
) -> tuple[str, list[int], list[dict[str, Any]], list[float], list[float]]:
    from src.pipeline.phase4.friction_real_helpers import (
        _load_friction_grid_config as _load_friction_grid_config_impl,
    )

    return _load_friction_grid_config_impl(calibration_cfg)


def run_phase4_friction_calibration_real(config: dict[str, Any], *, dry_run: bool) -> None:
    # Compatibility surface: the canonical implementation now lives in
    # src/pipeline/phase4_friction_calibration_real.py.
    from src.pipeline.phase4.friction_calibration_real import (
        run_phase4_friction_calibration_real as _run_phase4_friction_calibration_real_impl,
    )

    _run_phase4_friction_calibration_real_impl(config=config, dry_run=dry_run)


def run_local_lean_sanity(config: dict[str, Any], *, dry_run: bool) -> None:
    # Compatibility surface: the canonical implementation now lives in
    # src/pipeline/phase4_local_lean_sanity.py.
    from src.pipeline.phase4.local_lean_sanity import (
        run_local_lean_sanity as _run_local_lean_sanity_impl,
    )

    _run_local_lean_sanity_impl(config=config, dry_run=dry_run)


def run_phase4_lean_sanity_real(config: dict[str, Any], *, dry_run: bool) -> None:
    # Compatibility surface: the canonical implementation now lives in
    # src/pipeline/phase4_lean_sanity_real.py.
    from src.pipeline.phase4.lean_sanity_real import (
        run_phase4_lean_sanity_real as _run_phase4_lean_sanity_real_impl,
    )

    _run_phase4_lean_sanity_real_impl(config=config, dry_run=dry_run)


def run_phase4_four_track_lean_final_real(config: dict[str, Any], *, dry_run: bool) -> None:
    # Compatibility surface: the canonical implementation now lives in
    # src/pipeline/phase4_four_track_final_real.py.
    from src.pipeline.phase4.four_track_final_real import (
        run_phase4_four_track_lean_final_real as _run_phase4_four_track_lean_final_real_impl,
    )

    _run_phase4_four_track_lean_final_real_impl(config=config, dry_run=dry_run)


def run_four_track_lean_final_backtest(config: dict[str, Any], *, dry_run: bool) -> None:
    # Compatibility surface: the canonical implementation now lives in
    # src/pipeline/phase4_four_track_backtest.py.
    from src.pipeline.phase4.four_track_backtest import (
        run_four_track_lean_final_backtest as _run_four_track_lean_final_backtest_impl,
    )

    _run_four_track_lean_final_backtest_impl(config=config, dry_run=dry_run)


def run_phase_b_paper_trading(config: dict[str, Any], *, dry_run: bool) -> None:
    # Compatibility surface: the canonical implementation now lives in
    # src/pipeline/phase4_paper_trading.py.
    from src.pipeline.phase4.paper_trading import (
        run_phase_b_paper_trading as _run_phase_b_paper_trading_impl,
    )

    _run_phase_b_paper_trading_impl(config=config, dry_run=dry_run)


def run_production_report(config: dict[str, Any], *, dry_run: bool) -> None:
    # Compatibility surface: the canonical implementation now lives in
    # src/pipeline/phase4_production_report.py.
    from src.pipeline.phase4.production_report import (
        run_production_report as _run_production_report_impl,
    )

    _run_production_report_impl(config=config, dry_run=dry_run)


def run_phase4_production_report_real(config: dict[str, Any], *, dry_run: bool) -> None:
    # Compatibility surface: the canonical implementation now lives in
    # src/pipeline/phase4_production_report_real.py.
    from src.pipeline.phase4.production_report_real import (
        run_phase4_production_report_real as _run_phase4_production_report_real_impl,
    )

    _run_phase4_production_report_real_impl(config=config, dry_run=dry_run)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Training entrypoint")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML config (example: conf/train/matrix_18_sac_real.yaml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the short smoke setting for sanity check.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    config = _load_config(args.config)
    _resolve_run_mode(config, dry_run=bool(args.dry_run))
    runner = str(config.get("runner", "tcn_sac_sanity")).strip().lower()
    if runner == "tcn_sac_sanity":
        run_tcn_sac_sanity(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "tcn_bc_pretrain":
        run_tcn_bc_pretrain(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "matrix_18_sac":
        run_matrix_18_sac(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "extract_baseline_models":
        run_extract_baseline_models(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "structural_auto_iteration":
        run_structural_auto_iteration(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "final_optuna_tuning":
        run_final_optuna_tuning(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "physical_friction_calibration":
        run_physical_friction_calibration(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "local_lean_sanity":
        run_local_lean_sanity(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "phase4_lean_sanity_real":
        run_phase4_lean_sanity_real(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "phase4_friction_calibration_real":
        run_phase4_friction_calibration_real(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "phase4_four_track_lean_final_real":
        run_phase4_four_track_lean_final_real(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "four_track_lean_final_backtest":
        run_four_track_lean_final_backtest(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "phase_b_paper_trading":
        run_phase_b_paper_trading(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "production_report":
        run_production_report(config=config, dry_run=bool(args.dry_run))
        return
    if runner == "phase4_production_report_real":
        run_phase4_production_report_real(config=config, dry_run=bool(args.dry_run))
        return
    raise ValueError(f"Unknown runner: {runner}")


if __name__ == "__main__":
    main()
