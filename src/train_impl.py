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
PHASE4_REAL_BLIND_START_DATE = "2024-01-01"
PHASE4_REAL_BLIND_END_DATE = "2026-02-20"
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
    normalized_status = _normalize_phase3_trial_status(status)
    if str(algorithm_group) != "diffusion":
        return normalized_status
    if normalized_status == "failed" and bool(retryable_failure):
        return "failed_retryable"
    if normalized_status in {"done", "failed", "pruned", "running"}:
        return normalized_status
    if schedule_disposition == "scheduled":
        return "pending_scheduled"
    if schedule_disposition == "unscheduled":
        return "pending_unscheduled"
    if schedule_disposition == "dropped":
        return "dropped_by_progressive_schedule"
    return normalized_status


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
    global _MODEL_ALIGNMENT_CACHE

    if _MODEL_ALIGNMENT_CACHE is not None and not force_reload:
        return _MODEL_ALIGNMENT_CACHE

    if not MODEL_ALIGNMENT_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Model alignment config does not exist: {MODEL_ALIGNMENT_CONFIG_PATH}")

    with MODEL_ALIGNMENT_CONFIG_PATH.open("r", encoding="utf-8") as fp:
        raw_payload = yaml.safe_load(fp) or {}
    if not isinstance(raw_payload, dict):
        raise ValueError(f"Invalid model alignment payload: {MODEL_ALIGNMENT_CONFIG_PATH}")

    normalized_payload: dict[str, Any] = {
        "_path": str(MODEL_ALIGNMENT_CONFIG_PATH),
        "encoders": {},
        "mixers": {},
        "rl_agents": {},
    }
    for section in ("encoders", "mixers", "rl_agents"):
        section_payload = raw_payload.get(section, {})
        if not isinstance(section_payload, dict):
            raise ValueError(f"model_alignment.{section} must be a mapping.")

        normalized_section: dict[str, dict[str, str]] = {}
        for raw_key, raw_value in section_payload.items():
            if not isinstance(raw_value, dict):
                raise ValueError(f"model_alignment.{section}.{raw_key} must be a mapping.")
            canonical_key = _resolve_alignment_key(section=section, key=raw_key)
            alignment_tier = str(raw_value.get("alignment_tier", "low")).strip().lower()
            if alignment_tier not in ALIGNMENT_TIER_VALUES:
                raise ValueError(
                    f"model_alignment.{section}.{raw_key}.alignment_tier must be one of "
                    f"{sorted(ALIGNMENT_TIER_VALUES)}, got {alignment_tier!r}.",
                )
            impl_mode = str(raw_value.get("impl_mode", "project-adapted")).strip().lower()
            if impl_mode not in IMPL_MODE_VALUES:
                raise ValueError(
                    f"model_alignment.{section}.{raw_key}.impl_mode must be one of "
                    f"{sorted(IMPL_MODE_VALUES)}, got {impl_mode!r}.",
                )
            impl_mode_version = str(raw_value.get("impl_mode_version", "unknown")).strip()
            if not impl_mode_version:
                impl_mode_version = "unknown"
            normalized_section[canonical_key] = {
                "alignment_tier": alignment_tier,
                "impl_mode": impl_mode,
                "impl_mode_version": impl_mode_version,
            }
        normalized_payload[section] = normalized_section

    _MODEL_ALIGNMENT_CACHE = normalized_payload
    return normalized_payload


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
    return {
        "data_mode": str(data_mode),
        "eval_protocol_id": str(eval_protocol_id),
        "seed": int(manifest.get("seed", 0)),
        "git_sha": str(manifest.get("git_sha", "unknown")),
        "config_hash": str(manifest.get("config_hash", "unknown")),
    }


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
    resolved_temporal, resolved_mixer = _resolve_temporal_mixer(
        variant=variant,
        temporal=temporal,
        mixer=mixer,
    )
    enriched = dict(payload)
    enriched.update(
        _build_alignment_metadata(
            algorithm=str(algorithm),
            temporal=resolved_temporal,
            mixer=resolved_mixer,
            alignment_registry=alignment_registry,
        ),
    )
    enriched.update(
        _build_report_runtime_metadata(
            manifest=manifest,
            data_mode=data_mode,
            eval_protocol_id=eval_protocol_id,
        ),
    )
    enriched.setdefault("algo_semantics_id", _resolve_algo_semantics_id(str(algorithm)))
    return enriched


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


@dataclass(frozen=True)
class MatrixVariant:
    temporal: str
    mixer: str
    execution_mapping: str

    @property
    def signature(self) -> str:
        return f"{self.temporal}-{self.mixer}-{self.execution_mapping}"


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


@dataclass(frozen=True)
class FrictionCandidate:
    k_live: int
    band_weight: float
    band_notional: float
    min_weight: float
    min_trade_notional: float


@dataclass
class FrictionCalibrationResult:
    model_id: str
    variant: str
    algorithm: str
    k_live: int
    band_weight: float
    band_notional: float
    min_weight: float
    min_trade_notional: float
    n_days: int
    avg_orders_per_day: float
    execution_failure_rate: float
    attempted_orders: int
    failed_orders: int
    mean_turnover_ratio: float
    val_sharpe: float
    total_return: float
    max_drawdown: float = 0.0
    fold_id: str = "all"


@dataclass
class FinalBacktestTrackResult:
    track_id: str
    model_id: str
    variant: str
    algorithm: str
    seed: int
    logit_scale: float
    cash_scale: float
    profile_topk: int | None
    k_live: int
    band_weight: float
    band_notional: float
    min_weight: float
    min_trade_notional: float
    n_days: int
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe: float
    max_drawdown: float
    avg_turnover_ratio: float
    avg_orders_per_day: float
    execution_failure_rate: float
    attempted_orders: int
    failed_orders: int
    tracking_error_pct: float
    tracking_passed: bool
    report_path: Path


def _append_local_deps() -> None:
    preferred = PROJECT_ROOT / ".depslite"
    if preferred.exists():
        preferred_str = str(preferred)
        if preferred_str not in sys.path:
            sys.path.insert(0, preferred_str)
        return

    fallback = PROJECT_ROOT / ".deps"
    if fallback.exists():
        fallback_str = str(fallback)
        if fallback_str not in sys.path:
            sys.path.insert(0, fallback_str)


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


def _resolve_bool_flag(
    raw: Any,
    *,
    stage_name: str,
    field_name: str,
    default: bool = False,
) -> bool:
    if raw is None:
        return bool(default)
    if isinstance(raw, bool):
        return raw
    token = str(raw).strip().lower()
    if token in {"1", "true", "yes", "y", "on"}:
        return True
    if token in {"0", "false", "no", "n", "off", ""}:
        return False
    raise ValueError(f"{stage_name} field '{field_name}' expects bool-like value, got {raw!r}")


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
    if not hard_filters.applies_to(runtime_mode):
        return True, None

    normalized_metrics = dict(metrics_agg or {})
    normalized_payload = dict(payload or {})
    resolved_total_return = _resolve_first_numeric(
        normalized_metrics.get("total_return_mean"),
        normalized_payload.get("total_return"),
        total_return,
    )
    resolved_max_drawdown = _resolve_first_numeric(
        normalized_metrics.get("max_drawdown_mean"),
        normalized_metrics.get("max_drawdown"),
        normalized_payload.get("max_drawdown"),
        normalized_payload.get("mdd"),
    )
    resolved_turnover = _resolve_first_numeric(
        normalized_metrics.get("turnover_mean"),
        normalized_metrics.get("turnover"),
        normalized_metrics.get("avg_turnover_ratio"),
        normalized_metrics.get("mean_turnover_ratio"),
        normalized_payload.get("turnover"),
        normalized_payload.get("avg_turnover_ratio"),
        normalized_payload.get("mean_turnover_ratio"),
    )

    violations: list[str] = []
    if resolved_total_return is None:
        violations.append("missing total_return")
    elif resolved_total_return < hard_filters.min_total_return:
        violations.append(
            f"total_return={resolved_total_return:.6f} < min_total_return={hard_filters.min_total_return:.6f}",
        )

    if resolved_max_drawdown is None:
        violations.append("missing max_drawdown")
    elif resolved_max_drawdown > hard_filters.max_drawdown_limit:
        violations.append(
            f"max_drawdown={resolved_max_drawdown:.6f} > max_drawdown_limit={hard_filters.max_drawdown_limit:.6f}",
        )

    if resolved_turnover is None:
        violations.append("missing turnover")
    elif resolved_turnover > hard_filters.max_turnover_limit:
        violations.append(
            f"turnover={resolved_turnover:.6f} > max_turnover_limit={hard_filters.max_turnover_limit:.6f}",
        )

    if not violations:
        return True, None
    return False, f"{identifier}: {'; '.join(violations)}"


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


def _create_tiny_dataset(
    root: Path,
    *,
    num_days: int,
    start_date: str = "2024-01-02",
) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range(start_date, periods=num_days)
    tickers = ["AAA", "BBB", "CCC"]

    constituents = pd.DataFrame(
        {
            "date": np.repeat(dates.values, len(tickers)),
            "ticker": np.tile(tickers, len(dates)),
        },
    )
    constituents_path = root / "constituents.csv"
    constituents.to_csv(constituents_path, index=False)

    universe_path = root / "universe.csv"
    pd.DataFrame({"symbol": tickers}).to_csv(universe_path, index=False)

    ohlcv_dir = root / "ohlcv"
    ohlcv_dir.mkdir(exist_ok=True)

    base_price = {"AAA": 100.0, "BBB": 70.0, "CCC": 40.0}
    drift = {"AAA": 0.40, "BBB": -0.15, "CCC": 0.25}

    snapshot_rows: list[dict[str, Any]] = []
    exec_rows: list[dict[str, Any]] = []

    for ticker in tickers:
        base = base_price[ticker]
        slope = drift[ticker]
        idx = np.arange(num_days, dtype=np.float64)
        close = base + slope * idx + 0.8 * np.sin(idx / 2.0)
        open_px = close * (1.0 + 0.001)
        high = close * (1.0 + 0.01)
        low = close * (1.0 - 0.01)
        volume = 500_000.0 + 10_000.0 * idx

        df = pd.DataFrame(
            {
                "date": dates,
                "adjOpen": open_px,
                "adjHigh": high,
                "adjLow": low,
                "adjClose": close,
                "adjVolume": volume,
            },
        )
        df.to_csv(ohlcv_dir / f"{ticker}.csv", index=False)

        for d, c, o, h, l, v in zip(dates, close, open_px, high, low, volume):
            snapshot_rows.append(
                {
                    "date": d,
                    "symbol": ticker,
                    "open_sofar": o,
                    "high_sofar": h,
                    "low_sofar": l,
                    "close_1545": c,
                    "volume_sofar": v,
                    "bars_count_sofar": 377,
                },
            )
            exec_rows.append(
                {
                    "date": d,
                    "symbol": ticker,
                    "timestamp": f"{d.date()} 20:59:00+00:00",
                    "close": c,
                },
            )

    macro = pd.DataFrame(
        {
            "date": dates,
            "VIX": np.linspace(12.0, 17.0, num_days),
            "T10Y2Y": np.linspace(1.2, 0.6, num_days),
            "oex_mom_20d": np.linspace(-0.02, 0.03, num_days),
        },
    )
    macro_path = root / "macro.csv"
    macro.to_csv(macro_path, index=False)

    snapshot_path = root / "snapshot_1545.csv"
    pd.DataFrame(snapshot_rows).to_csv(snapshot_path, index=False)

    exec_path = root / "exec_sequence.csv"
    pd.DataFrame(exec_rows).to_csv(exec_path, index=False)

    return {
        "constituents_path": constituents_path,
        "universe_path": universe_path,
        "ohlcv_dir": ohlcv_dir,
        "macro_path": macro_path,
        "snapshot_path": snapshot_path,
        "exec_path": exec_path,
    }


def _to_float(value: Any) -> float:
    if value is None:
        return float("nan")
    return float(value)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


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
    resolved_min_weight_values = (
        [0.0, 0.005, 0.01] if min_weight_values is None else [float(v) for v in min_weight_values]
    )
    resolved_min_trade_notional_values = (
        [0.0, 25.0, 50.0]
        if min_trade_notional_values is None
        else [float(v) for v in min_trade_notional_values]
    )
    if not resolved_min_weight_values:
        raise ValueError("min_weight_values cannot be empty.")
    if not resolved_min_trade_notional_values:
        raise ValueError("min_trade_notional_values cannot be empty.")

    candidates: list[FrictionCandidate] = []
    for raw_k in k_live_values:
        k_live = int(raw_k)
        if k_live < 1:
            raise ValueError(f"K_live must be >= 1, got {raw_k!r}")
        for band_cfg in rebalance_bands:
            band_weight = float(band_cfg.get("band_weight", 0.01))
            band_notional = float(band_cfg.get("band_notional", 50.0))
            if band_weight < 0.0:
                raise ValueError(f"band_weight must be >= 0, got {band_weight}")
            if band_notional < 0.0:
                raise ValueError(f"band_notional must be >= 0, got {band_notional}")
            for raw_min_weight in resolved_min_weight_values:
                min_weight = float(raw_min_weight)
                if min_weight < 0.0:
                    raise ValueError(f"min_weight must be >= 0, got {min_weight}")
                for raw_min_trade_notional in resolved_min_trade_notional_values:
                    min_trade_notional = float(raw_min_trade_notional)
                    if min_trade_notional < 0.0:
                        raise ValueError(
                            "min_trade_notional must be >= 0, "
                            f"got {min_trade_notional}",
                        )
                    candidates.append(
                        FrictionCandidate(
                            k_live=k_live,
                            band_weight=band_weight,
                            band_notional=band_notional,
                            min_weight=min_weight,
                            min_trade_notional=min_trade_notional,
                        ),
                    )
    return candidates


def select_friction_best_candidate(
    results: list[FrictionCalibrationResult],
    *,
    order_weight: float,
    failure_weight: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not results:
        raise ValueError("No friction calibration results to aggregate.")

    grouped: dict[tuple[int, float, float, float, float], dict[str, float]] = {}
    for item in results:
        key = (
            int(item.k_live),
            float(item.band_weight),
            float(item.band_notional),
            float(item.min_weight),
            float(item.min_trade_notional),
        )
        bucket = grouped.setdefault(
            key,
            {
                "k_live": float(item.k_live),
                "band_weight": float(item.band_weight),
                "band_notional": float(item.band_notional),
                "min_weight": float(item.min_weight),
                "min_trade_notional": float(item.min_trade_notional),
                "n_models": 0.0,
                "avg_orders_per_day": 0.0,
                "execution_failure_rate": 0.0,
                "mean_turnover_ratio": 0.0,
                "val_sharpe": 0.0,
                "total_return": 0.0,
                "max_drawdown": 0.0,
                "attempted_orders": 0.0,
                "failed_orders": 0.0,
            },
        )
        bucket["n_models"] += 1.0
        bucket["avg_orders_per_day"] += float(item.avg_orders_per_day)
        bucket["execution_failure_rate"] += float(item.execution_failure_rate)
        bucket["mean_turnover_ratio"] += float(item.mean_turnover_ratio)
        bucket["val_sharpe"] += float(item.val_sharpe)
        bucket["total_return"] += float(item.total_return)
        bucket["max_drawdown"] += float(item.max_drawdown)
        bucket["attempted_orders"] += float(item.attempted_orders)
        bucket["failed_orders"] += float(item.failed_orders)

    aggregates: list[dict[str, Any]] = []
    for bucket in grouped.values():
        n_models = max(int(bucket["n_models"]), 1)
        avg_orders_per_day = float(bucket["avg_orders_per_day"] / n_models)
        execution_failure_rate = float(bucket["execution_failure_rate"] / n_models)
        mean_turnover_ratio = float(bucket["mean_turnover_ratio"] / n_models)
        mean_val_sharpe = float(bucket["val_sharpe"] / n_models)
        mean_total_return = float(bucket["total_return"] / n_models)
        mean_max_drawdown = float(bucket["max_drawdown"] / n_models)
        score = float((order_weight * avg_orders_per_day) + (failure_weight * execution_failure_rate))
        aggregates.append(
            {
                "k_live": int(bucket["k_live"]),
                "band_weight": float(bucket["band_weight"]),
                "band_notional": float(bucket["band_notional"]),
                "min_weight": float(bucket["min_weight"]),
                "min_trade_notional": float(bucket["min_trade_notional"]),
                "n_models": n_models,
                "avg_orders_per_day": avg_orders_per_day,
                "execution_failure_rate": execution_failure_rate,
                "mean_turnover_ratio": mean_turnover_ratio,
                "mean_val_sharpe": mean_val_sharpe,
                "mean_total_return": mean_total_return,
                "mean_max_drawdown": mean_max_drawdown,
                "attempted_orders": int(round(bucket["attempted_orders"])),
                "failed_orders": int(round(bucket["failed_orders"])),
                "return": mean_total_return,
                "sharpe": mean_val_sharpe,
                "max_drawdown": mean_max_drawdown,
                "turnover": mean_turnover_ratio,
                "exec_fail_rate": execution_failure_rate,
                "score": score,
            },
        )

    aggregates.sort(
        key=lambda item: (
            float(item["score"]),
            float(item["execution_failure_rate"]),
            float(item["avg_orders_per_day"]),
            int(item["k_live"]),
            float(item["min_weight"]),
            float(item["min_trade_notional"]),
            -float(item["mean_val_sharpe"]),
        ),
    )
    return aggregates[0], aggregates


def extract_locked_friction_candidate(report_payload: dict[str, Any]) -> dict[str, Any]:
    candidate_raw = report_payload.get("best_candidate")
    if isinstance(candidate_raw, dict) and candidate_raw:
        candidate = candidate_raw
    else:
        aggregate = report_payload.get("aggregate_results", [])
        if not isinstance(aggregate, list) or not aggregate:
            raise ValueError("Friction calibration report does not contain best_candidate.")
        candidate = aggregate[0]

    required = ("k_live", "band_weight", "band_notional")
    missing = [key for key in required if key not in candidate]
    if missing:
        raise ValueError(
            "Friction calibration candidate is missing required fields: "
            f"{', '.join(missing)}",
        )

    min_weight_raw = candidate.get("min_weight")
    min_trade_notional_raw = candidate.get("min_trade_notional")

    return {
        "k_live": int(candidate["k_live"]),
        "band_weight": float(candidate["band_weight"]),
        "band_notional": float(candidate["band_notional"]),
        "min_weight": None if min_weight_raw is None else float(min_weight_raw),
        "min_trade_notional": (
            None if min_trade_notional_raw is None else float(min_trade_notional_raw)
        ),
        "avg_orders_per_day": float(candidate.get("avg_orders_per_day", float("nan"))),
        "execution_failure_rate": float(candidate.get("execution_failure_rate", float("nan"))),
        "score": float(candidate.get("score", float("nan"))),
    }


def validate_phase_b_price_table(price_cfg: dict[str, Any]) -> dict[str, str]:
    price_mode_train = str(price_cfg.get("price_mode_train", "adjusted")).strip().lower()
    price_mode_bt = str(price_cfg.get("price_mode_bt", "raw")).strip().lower()
    price_mode_exec = str(price_cfg.get("price_mode_exec", "raw")).strip().lower()
    price_regime = str(price_cfg.get("price_regime", "phase_b")).strip().lower()
    lean_norm_mode = str(
        price_cfg.get("lean_data_normalization_mode", price_mode_exec),
    ).strip().lower()

    if price_mode_bt != "raw":
        raise ValueError(
            "Phase 4.4 requires price_mode_bt=raw; "
            f"got price_mode_bt={price_mode_bt!r}",
        )
    if price_mode_exec != "raw":
        raise ValueError(
            "Phase 4.4 requires price_mode_exec=raw; "
            f"got price_mode_exec={price_mode_exec!r}",
        )

    return {
        "price_regime": price_regime,
        "price_mode_train": price_mode_train,
        "price_mode_bt": price_mode_bt,
        "price_mode_exec": price_mode_exec,
        "lean_data_normalization_mode": lean_norm_mode,
    }


def resolve_phase_b_execution_mode(mode: Any) -> str:
    normalized = str(mode if mode is not None else "PSEUDO_MOC_FRACTIONAL").strip().upper()
    if normalized in {"INTRADAY", "INTRADAY_1545_MOC"}:
        return "INTRADAY"
    if normalized in {"PSEUDO_MOC_FRACTIONAL", "PSEUDO_MOC_LIMIT_FRACTIONAL"}:
        return "PSEUDO_MOC_FRACTIONAL"
    raise ValueError(
        "Phase 4.4 execution_mode must be INTRADAY or PSEUDO_MOC_FRACTIONAL; "
        f"got {mode!r}",
    )


def extract_phase_b_paper_profile(report_payload: dict[str, Any]) -> dict[str, Any]:
    tracks_raw = report_payload.get("tracks", [])
    if not isinstance(tracks_raw, list) or not tracks_raw:
        raise ValueError("Four-track report does not contain tracks.")

    best_track = report_payload.get("best_track")
    best_track_id = None
    if isinstance(best_track, dict):
        best_track_id = best_track.get("track_id")

    if not best_track_id:
        leaderboard = report_payload.get("leaderboard", [])
        if isinstance(leaderboard, list) and leaderboard and isinstance(leaderboard[0], dict):
            best_track_id = leaderboard[0].get("track_id")

    selected_track = None
    if best_track_id:
        for track in tracks_raw:
            if str(track.get("track_id", "")) == str(best_track_id):
                selected_track = track
                break
    if selected_track is None:
        selected_track = tracks_raw[0]

    required = ("model_id", "variant", "algorithm")
    missing = [field for field in required if field not in selected_track]
    if missing:
        raise ValueError(
            "Selected track is missing required profile fields: "
            f"{', '.join(missing)}",
        )

    return {
        "track_id": str(selected_track.get("track_id", "track_01")),
        "model_id": str(selected_track["model_id"]),
        "variant": str(selected_track["variant"]),
        "algorithm": str(selected_track["algorithm"]),
        "seed": int(selected_track.get("seed", 20260303)),
        "logit_scale": float(selected_track.get("logit_scale", 5.0)),
        "cash_scale": float(selected_track.get("cash_scale", 1.0)),
        "profile_topk": (
            None if selected_track.get("profile_topk") is None else int(selected_track["profile_topk"])
        ),
        "best_model_path": (
            None if selected_track.get("best_model_path") in (None, "") else str(selected_track["best_model_path"])
        ),
        "source_checkpoint_path": (
            None
            if selected_track.get("source_checkpoint_path") in (None, "")
            else str(selected_track["source_checkpoint_path"])
        ),
        "track_report_path": (
            None if selected_track.get("track_report_path") in (None, "") else str(selected_track["track_report_path"])
        ),
    }


def rank_four_track_results(results: list[FinalBacktestTrackResult]) -> list[FinalBacktestTrackResult]:
    if not results:
        raise ValueError("No final backtest results available for ranking.")
    return sorted(
        results,
        key=lambda item: (
            float(item.sharpe),
            float(item.total_return),
            -float(item.max_drawdown),
            -float(item.execution_failure_rate),
        ),
        reverse=True,
    )


def select_final_backtest_winner(
    results: list[FinalBacktestTrackResult],
) -> tuple[FinalBacktestTrackResult, list[FinalBacktestTrackResult]]:
    leaderboard = rank_four_track_results(results)
    return leaderboard[0], leaderboard


def _parse_calendar_date(value: Any, *, field_name: str) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(value)
    except Exception as exc:
        raise ValueError(f"Invalid date for {field_name}: {value!r}") from exc
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts.normalize()


def _resolve_eval_window_indices(
    *,
    calendar: pd.DatetimeIndex,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> tuple[int, int]:
    if end_date < start_date:
        raise ValueError(f"Validation end date {end_date.date()} is before start date {start_date.date()}.")

    start_idx = int(calendar.searchsorted(start_date, side="left"))
    end_idx = int(calendar.searchsorted(end_date, side="right")) - 1
    if start_idx >= len(calendar) or end_idx < 0:
        raise ValueError(
            "Validation window has no overlap with env calendar: "
            f"{start_date.date()} -> {end_date.date()}",
        )

    start_idx = max(0, start_idx)
    end_idx = min(len(calendar) - 1, end_idx)
    if end_idx < start_idx:
        raise ValueError(
            "Resolved validation window is empty after clipping: "
            f"{start_date.date()} -> {end_date.date()}",
        )
    return start_idx, end_idx


def _build_calibration_action(
    observation: dict[str, np.ndarray],
    *,
    step: int,
    profile_key: str,
    cash_bias: float,
) -> np.ndarray:
    x_adj = np.asarray(observation["x_adj"], dtype=np.float64)
    mask = np.asarray(observation["tradeable_mask"], dtype=np.float64) > 0.5
    macro = np.asarray(observation["macro"], dtype=np.float64)
    w_prev = np.asarray(observation["w_prev"], dtype=np.float64)

    profile_hash = int(hashlib.sha256(profile_key.encode("utf-8")).hexdigest()[:8], 16)
    phase = float((profile_hash % 360) * np.pi / 180.0)
    inertia = 0.12 + 0.03 * float((profile_hash >> 4) % 5)
    micro_wave = 0.06 + 0.02 * float((profile_hash >> 9) % 4)

    close_feature = x_adj[:, -1, 3]
    mean_feature = x_adj[:, :, 3].mean(axis=1)
    macro_bias = 0.0 if macro.size == 0 else float(np.clip(np.nanmean(macro), -3.0, 3.0))

    score = close_feature + 0.35 * mean_feature - inertia * w_prev[:-1]
    score = score + micro_wave * np.sin((step / 4.0) + phase)
    score = score + 0.03 * np.cos(np.arange(score.shape[0], dtype=np.float64) * 0.17 + phase)

    centered = score - float(np.nanmean(score)) if score.size > 0 else score
    scale = float(np.nanstd(centered))
    if scale > 1e-12:
        centered = centered / scale
    centered = np.clip(centered, -4.0, 4.0)

    stock_action = np.tanh(centered + 0.1 * np.sin(step / 3.0 + phase))
    stock_action = np.where(mask, stock_action, -1.0)

    cash_action = float(
        np.tanh((-0.20 * macro_bias) + (0.10 * np.cos(step / 5.0 + phase)) + cash_bias),
    )
    action = np.concatenate([stock_action, np.array([cash_action], dtype=np.float64)])
    return np.clip(action, -1.0, 1.0).astype(np.float32)


def _resolve_profile_best_model_path(profile: dict[str, Any]) -> Path:
    best_model_path_raw = profile.get("best_model_path")
    if best_model_path_raw in (None, ""):
        raise ValueError(
            "Formal Phase4/PhaseB chain requires profile.best_model_path for model inference.",
        )

    best_model_path = Path(str(best_model_path_raw))
    if not best_model_path.is_absolute():
        best_model_path = PROJECT_ROOT / best_model_path
    if not best_model_path.exists():
        raise FileNotFoundError(f"best_model_path does not exist: {best_model_path}")
    return best_model_path


def _hydrate_phase_b_profile_paths(
    profile: dict[str, Any],
    *,
    report_base_dir: Path,
) -> dict[str, Any]:
    hydrated = dict(profile)
    if hydrated.get("best_model_path") not in (None, ""):
        return hydrated

    track_report_raw = hydrated.get("track_report_path")
    if track_report_raw in (None, ""):
        raise ValueError(
            "Selected Phase-B track is missing best_model_path and track_report_path; "
            "cannot load model checkpoint.",
        )

    track_report_path = Path(str(track_report_raw))
    if not track_report_path.is_absolute():
        track_report_path = report_base_dir / track_report_path
    if not track_report_path.exists():
        raise FileNotFoundError(f"Phase-B track report does not exist: {track_report_path}")

    with track_report_path.open("r", encoding="utf-8") as fp:
        track_payload = json.load(fp) or {}
    track_profile = track_payload.get("profile", {})
    if not isinstance(track_profile, dict):
        track_profile = {}

    for field in ("best_model_path", "source_checkpoint_path"):
        if hydrated.get(field) in (None, "") and track_profile.get(field) not in (None, ""):
            hydrated[field] = str(track_profile[field])

    return hydrated


def _build_structural_sb3_policy_from_checkpoint(
    *,
    algorithm: str,
    checkpoint_path: Path,
    profile: dict[str, Any],
    env: Any,
) -> Any:
    _append_local_deps()
    import torch
    from gymnasium import spaces
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    from src.policies import load_policy

    payload = torch.load(checkpoint_path, map_location=_preferred_torch_device())
    if not isinstance(payload, dict):
        raise RuntimeError(f"Invalid checkpoint payload at {checkpoint_path}: expected dict.")

    state_dict = payload.get("policy_state_dict")
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Checkpoint does not contain policy_state_dict: {checkpoint_path}")

    variant_signature = str(payload.get("variant", profile.get("variant", ""))).strip()
    temporal_name, mixer_name, _ = _parse_variant_signature(variant_signature)
    model_cfg = payload.get("model_cfg", {})
    if not isinstance(model_cfg, dict):
        model_cfg = {}

    input_features = int(env.observation_space.spaces["x_adj"].shape[-1])

    class _CheckpointFeatureExtractor(BaseFeaturesExtractor):
        def __init__(
            self,
            observation_space: spaces.Dict,
            *,
            temporal_name_local: str,
            mixer_name_local: str,
            model_cfg_local: dict[str, Any],
        ) -> None:
            macro_dim = int(observation_space.spaces["macro"].shape[0])
            w_prev_dim = int(observation_space.spaces["w_prev"].shape[0])
            temporal = _build_temporal_encoder(
                temporal_name=temporal_name_local,
                input_features=input_features,
                model_cfg=model_cfg_local,
            )
            d_model = int(temporal.output_dim)
            features_dim = int((2 * d_model) + macro_dim + w_prev_dim + w_prev_dim)
            super().__init__(observation_space, features_dim=features_dim)
            self.temporal = temporal
            self.mixer = _build_cross_asset_mixer(
                mixer_name=mixer_name_local,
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

    policy_kwargs = {
        "features_extractor_class": _CheckpointFeatureExtractor,
        "features_extractor_kwargs": {
            "temporal_name_local": temporal_name,
            "mixer_name_local": mixer_name,
            "model_cfg_local": model_cfg,
        },
        "net_arch": [128, 128],
    }

    seed = int(payload.get("seed", profile.get("seed", 0)))
    runtime_mode = str(payload.get("run_mode", profile.get("run_mode", "REAL"))).strip().upper()
    sb3_device = _resolve_torch_device(
        runtime_mode=runtime_mode,
        rl_cfg={},
        stage_name="checkpoint_policy_restore",
    )
    if algorithm == "sac":
        model = SAC(
            policy="MultiInputPolicy",
            env=env,
            learning_rate=3e-4,
            buffer_size=32,
            learning_starts=0,
            batch_size=1,
            tau=0.005,
            gamma=0.99,
            train_freq=(1, "step"),
            gradient_steps=1,
            policy_kwargs=policy_kwargs,
            seed=seed,
            device=sb3_device,
            verbose=0,
        )
    elif algorithm == "ppo":
        model = PPO(
            policy="MultiInputPolicy",
            env=env,
            learning_rate=3e-4,
            n_steps=8,
            batch_size=8,
            n_epochs=1,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.0,
            clip_range=0.2,
            policy_kwargs=policy_kwargs,
            seed=seed,
            device=sb3_device,
            verbose=0,
        )
    else:
        raise ValueError(f"Unsupported SB3 algorithm for checkpoint restore: {algorithm}")

    model.policy.load_state_dict(state_dict, strict=True)
    return load_policy(algorithm, checkpoint_path=None, meta={"model": model})


def _build_offline_diffusion_policy_from_checkpoint(
    *,
    algorithm: str,
    checkpoint_path: Path,
    profile: dict[str, Any],
    env: Any,
) -> Any:
    import torch

    from src.rl_agents import get_rl_agent_class

    payload = torch.load(checkpoint_path, map_location=_preferred_torch_device())
    if not isinstance(payload, dict):
        raise RuntimeError(f"Invalid checkpoint payload at {checkpoint_path}: expected dict.")

    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Checkpoint does not contain model_state_dict: {checkpoint_path}")

    variant_signature = str(payload.get("variant", profile.get("variant", ""))).strip()
    temporal_name, mixer_name, _ = _parse_variant_signature(variant_signature)
    model_cfg = payload.get("model_cfg", {})
    if not isinstance(model_cfg, dict):
        model_cfg = {}

    input_features = int(env.observation_space.spaces["x_adj"].shape[-1])
    macro_dim = int(env.observation_space.spaces["macro"].shape[0])
    w_prev_dim = int(env.observation_space.spaces["w_prev"].shape[0])
    action_dim = int(env.action_space.shape[0])

    config = payload.get("config", {})
    if not isinstance(config, dict):
        config = {}

    state_for_shape = state_dict
    nested_policy = state_dict.get("policy_network")
    if isinstance(nested_policy, dict):
        state_for_shape = nested_policy

    hidden_shape = state_for_shape.get("obs_proj.0.weight")
    if hidden_shape is None or hidden_shape.ndim != 2:
        hidden_dim = int(config.get("hidden_dim", 128))
    else:
        hidden_dim = int(hidden_shape.shape[0])

    timestep_embed = state_for_shape.get("timestep_embed.weight")
    if timestep_embed is None or timestep_embed.ndim != 2:
        diffusion_steps = int(config.get("diffusion_steps", 6))
    else:
        diffusion_steps = int(timestep_embed.shape[0] - 1)

    temporal = _build_temporal_encoder(
        temporal_name=temporal_name,
        input_features=input_features,
        model_cfg=model_cfg,
    )
    mixer = _build_cross_asset_mixer(
        mixer_name=mixer_name,
        d_model=int(temporal.output_dim),
        model_cfg=model_cfg,
    )
    normalized_algorithm = _normalize_algorithm_name(algorithm)
    agent_cls = get_rl_agent_class(normalized_algorithm, allow_planned=False)
    init_kwargs: dict[str, Any] = {
        "temporal": temporal,
        "mixer": mixer,
        "macro_dim": macro_dim,
        "w_prev_dim": w_prev_dim,
        "action_dim": action_dim,
        "hidden_dim": hidden_dim,
        "diffusion_steps": diffusion_steps,
        "reward_weight": float(config.get("reward_weight", 1.0)),
        "learning_rate": float(config.get("learning_rate", 1e-3)),
        "weight_decay": float(config.get("weight_decay", 0.0)),
        "device": _preferred_torch_device(),
    }
    if normalized_algorithm in {"diffusion_ql", "dtql"}:
        init_kwargs["gamma"] = float(config.get("gamma", 0.99))
        init_kwargs["tau"] = float(config.get("tau", 0.01))
        init_kwargs["q_weight"] = float(config.get("q_weight", 1.0))
        init_kwargs["bc_weight"] = float(config.get("bc_weight", 1.0))
    if normalized_algorithm == "idql":
        init_kwargs["gamma"] = float(config.get("gamma", 0.99))
        init_kwargs["tau"] = float(config.get("tau", 0.01))
        init_kwargs["expectile"] = float(config.get("expectile", 0.7))
        init_kwargs["temperature"] = float(config.get("temperature", 1.0))
        if config.get("beta") is not None:
            init_kwargs["beta"] = float(config["beta"])
        init_kwargs["weight_clip_enabled"] = bool(config.get("weight_clip_enabled", True))
        init_kwargs["weight_clip_max"] = float(config.get("weight_clip_max", 20.0))
        init_kwargs["utd_ratio"] = int(config.get("utd_ratio", 1))
        if config.get("policy_lr") is not None:
            init_kwargs["policy_lr"] = float(config["policy_lr"])
        if config.get("critic_lr") is not None:
            init_kwargs["critic_lr"] = float(config["critic_lr"])
        if config.get("value_lr") is not None:
            init_kwargs["value_lr"] = float(config["value_lr"])
        if config.get("awr_temperature") is not None:
            init_kwargs["awr_temperature"] = float(config["awr_temperature"])
        if config.get("max_adv_weight") is not None:
            init_kwargs["max_adv_weight"] = float(config["max_adv_weight"])
    if normalized_algorithm == "idql_mid":
        init_kwargs["gamma"] = float(config.get("gamma", 0.99))
        init_kwargs["expectile"] = float(config.get("expectile", 0.7))
        init_kwargs["awr_temperature"] = float(config.get("awr_temperature", 3.0))
        init_kwargs["max_adv_weight"] = float(config.get("max_adv_weight", 100.0))
    if normalized_algorithm == "dtql":
        init_kwargs["trust_region_weight"] = float(config.get("trust_region_weight", 0.5))
        init_kwargs["trust_noise_std"] = float(config.get("trust_noise_std", 0.05))

    agent = agent_cls(**init_kwargs)
    agent.load_state_dict(state_dict)
    return agent


def _load_phase4_track_policy(
    profile: dict[str, Any],
    *,
    env: Any,
) -> tuple[Any, Path]:
    from src.policies import load_policy

    checkpoint_path = _resolve_profile_best_model_path(profile)
    algorithm = _normalize_algorithm_name(str(profile.get("algorithm", "")))
    meta = {
        "env": env,
        "device": "auto",
    }
    try:
        return load_policy(algorithm, checkpoint_path=checkpoint_path, meta=meta), checkpoint_path
    except Exception as exc:
        if algorithm in {"sac", "ppo"}:
            policy = _build_structural_sb3_policy_from_checkpoint(
                algorithm=algorithm,
                checkpoint_path=checkpoint_path,
                profile=profile,
                env=env,
            )
            return policy, checkpoint_path
        if _is_diffusion_algorithm(algorithm):
            policy = _build_offline_diffusion_policy_from_checkpoint(
                algorithm=algorithm,
                checkpoint_path=checkpoint_path,
                profile=profile,
                env=env,
            )
            return policy, checkpoint_path
        raise RuntimeError(
            f"Failed to load policy for algorithm={algorithm!r} checkpoint={checkpoint_path}",
        ) from exc


def _resolve_dataset_paths(
    env_cfg: dict[str, Any],
    *,
    prefix: str,
) -> tuple[dict[str, Path], tempfile.TemporaryDirectory[str] | None]:
    lookback = int(env_cfg.get("lookback", 8))
    tiny_days = int(env_cfg.get("tiny_days", max(lookback + 4, 12)))
    tiny_start_date = str(env_cfg.get("tiny_start_date", "2024-01-02"))

    if bool(env_cfg.get("use_tiny_data", True)):
        holder = tempfile.TemporaryDirectory(prefix=prefix)
        tiny_paths = _create_tiny_dataset(
            Path(holder.name),
            num_days=tiny_days,
            start_date=tiny_start_date,
        )
        return tiny_paths, holder

    paths = {
        "constituents_path": Path(env_cfg["constituents_path"]),
        "universe_path": Path(env_cfg["universe_path"]),
        "ohlcv_dir": Path(env_cfg["ohlcv_dir"]),
        "macro_path": Path(env_cfg["macro_path"]),
        "snapshot_path": Path(env_cfg["intraday_snapshot_path"]),
        "exec_path": Path(env_cfg["intraday_exec_path"]),
    }
    return paths, None


def _build_fee_schedule_from_env_cfg(env_cfg: dict[str, Any]) -> Any:
    from src.envs import FeeSchedule

    return FeeSchedule(
        commission_bps=float(env_cfg.get("commission_bps", 0.0)),
        slippage_bps=float(env_cfg.get("slippage_bps", 5.0)),
        sec_fee_rate=float(env_cfg.get("sec_fee_rate", 0.0)),
        sec_fee_min=float(env_cfg.get("sec_fee_min", 0.0)),
        taf_per_share=float(env_cfg.get("taf_per_share", 0.0)),
        taf_min=float(env_cfg.get("taf_min", 0.0)),
        taf_max=float(env_cfg.get("taf_max", 0.0)),
    )


def _build_env_kwargs(
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    *,
    logit_scale: float,
    cash_scale: float,
    topk: int | None,
) -> dict[str, Any]:
    return {
        "execution_mode": env_cfg.get("execution_mode", "EOD"),
        "lookback": int(env_cfg.get("lookback", 8)),
        "initial_cash": float(env_cfg.get("initial_cash", 4_000.0)),
        "ohlcv_dir": tiny_paths["ohlcv_dir"],
        "intraday_snapshot_path": tiny_paths["snapshot_path"],
        "intraday_exec_path": tiny_paths["exec_path"],
        "macro_path": tiny_paths["macro_path"],
        "constituents_path": tiny_paths["constituents_path"],
        "universe_path": tiny_paths["universe_path"],
        "universe_col": env_cfg.get("universe_col", "symbol"),
        "fee_schedule": fee_schedule,
        "logit_scale": float(logit_scale),
        "cash_scale": float(cash_scale),
        "simplex_mode": env_cfg.get("simplex_mode", "entmax15"),
        "topk": topk,
        "min_weight": float(env_cfg.get("min_weight", 0.0)),
        "band_weight": float(env_cfg.get("band_weight", 0.0)),
        "band_notional": float(env_cfg.get("band_notional", 0.0)),
        "min_trade_notional": float(env_cfg.get("min_trade_notional", 0.0)),
        "force_stock_exposure": env_cfg.get("force_stock_exposure"),
        "enable_data_cache": _resolve_bool_flag(
            env_cfg.get("enable_data_cache", True),
            stage_name="env",
            field_name="enable_data_cache",
            default=True,
        ),
        "enable_disk_cache": _resolve_bool_flag(
            env_cfg.get("enable_disk_cache", False),
            stage_name="env",
            field_name="enable_disk_cache",
            default=False,
        ),
        "disk_cache_dir": str(env_cfg.get("disk_cache_dir", "runs/cache/env_prepared")),
        "disk_cache_lock_timeout_sec": float(env_cfg.get("disk_cache_lock_timeout_sec", 180.0)),
        "skip_data_valid_mask": _resolve_bool_flag(
            env_cfg.get("skip_data_valid_mask", False),
            stage_name="env",
            field_name="skip_data_valid_mask",
            default=False,
        ),
        "episode_start_date": env_cfg.get("episode_start_date"),
        "episode_end_date": env_cfg.get("episode_end_date"),
    }


MANIFEST_REQUIRED_FIELDS = (
    "run_mode",
    "dry_run",
    "data_version",
    "start_date",
    "end_date",
    "lookback",
    "trading_days_per_year",
    "seed",
    "git_sha",
)


def _normalize_manifest_date(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "none":
        return None
    try:
        return str(pd.Timestamp(text).date())
    except Exception:
        return text


def _extract_first_config_value(
    config: dict[str, Any],
    *,
    sections: tuple[str, ...],
    keys: tuple[str, ...],
) -> Any:
    for section in sections:
        section_cfg = config.get(section, {})
        if not isinstance(section_cfg, dict):
            continue
        for key in keys:
            if key in section_cfg and section_cfg[key] is not None:
                return section_cfg[key]
    return None


def _infer_manifest_window(config: dict[str, Any], *, dry_run: bool) -> tuple[str | None, str | None]:
    sections = ("paper", "backtest", "calibration", "lean_sanity", "run", "env")
    if dry_run:
        start_keys = (
            "dry_run_start_date",
            "dry_run_tiny_start_date",
            "tiny_start_date",
            "start_date",
            "val_start_date",
            "test_start_date",
        )
        end_keys = ("dry_run_end_date", "end_date", "val_end_date", "test_end_date")
        tiny_days_keys = ("dry_run_tiny_days", "tiny_days")
    else:
        start_keys = ("start_date", "val_start_date", "test_start_date", "tiny_start_date")
        end_keys = ("end_date", "val_end_date", "test_end_date")
        tiny_days_keys = ("tiny_days",)

    resolved_start = _normalize_manifest_date(
        _extract_first_config_value(config, sections=sections, keys=start_keys),
    )
    resolved_end = _normalize_manifest_date(
        _extract_first_config_value(config, sections=sections, keys=end_keys),
    )
    if resolved_start is not None and resolved_end is None:
        tiny_days_raw = _extract_first_config_value(config, sections=sections, keys=tiny_days_keys)
        if tiny_days_raw is not None:
            tiny_days = int(tiny_days_raw)
            if tiny_days > 0:
                timeline = pd.bdate_range(start=resolved_start, periods=tiny_days)
                if len(timeline) > 0:
                    resolved_end = str(pd.Timestamp(timeline[-1]).date())
    return resolved_start, resolved_end


def _resolve_run_mode(config: dict[str, Any], *, dry_run: bool) -> str:
    run_cfg = dict(config.get("run", {}))
    env_cfg = dict(config.get("env", {}))
    use_tiny_data = bool(env_cfg.get("use_tiny_data", False))

    explicit_mode = run_cfg.get("run_mode")
    if explicit_mode is not None:
        mode = str(explicit_mode).strip().upper()
        if mode not in {"SMOKE", "REAL"}:
            raise ValueError(f"Unsupported run mode: {explicit_mode}")
        if mode == "REAL" and use_tiny_data:
            raise ValueError("REAL mode forbids env.use_tiny_data=true")
        return mode

    return "SMOKE" if dry_run or use_tiny_data else "REAL"


def _resolve_phase3_mode_flags(config: dict[str, Any], *, dry_run: bool) -> tuple[str, bool]:
    run_mode = _resolve_run_mode(config, dry_run=False)
    real_mode_enabled = bool(run_mode == "REAL" and not dry_run)
    return run_mode, real_mode_enabled


def _hydrate_manifest(
    *,
    manifest: dict[str, Any],
    config: dict[str, Any],
    dry_run: bool,
    start_date: Any = None,
    end_date: Any = None,
    lookback: int | None = None,
    trading_days_per_year: int | None = None,
    run_mode: str | None = None,
) -> dict[str, Any]:
    hydrated = dict(manifest)
    env_cfg = dict(config.get("env", {}))
    run_cfg = dict(config.get("run", {}))

    resolved_mode = str(
        run_mode if run_mode is not None else hydrated.get("run_mode", _resolve_run_mode(config, dry_run=dry_run)),
    ).strip().upper()
    if resolved_mode not in {"SMOKE", "REAL"}:
        raise ValueError(f"Unsupported run mode: {resolved_mode}")
    if resolved_mode == "REAL" and bool(env_cfg.get("use_tiny_data", False)):
        raise ValueError("REAL mode forbids env.use_tiny_data=true")
    hydrated["run_mode"] = resolved_mode
    hydrated["dry_run"] = bool(hydrated.get("dry_run", dry_run))

    git_sha = str(hydrated.get("git_sha", hydrated.get("git_hash", "unknown")))
    hydrated["git_sha"] = git_sha
    hydrated["git_hash"] = str(hydrated.get("git_hash", git_sha))

    if hydrated.get("data_version") in (None, ""):
        hydrated["data_version"] = str(run_cfg.get("data_version", "unknown"))

    seed_value = hydrated.get("seed", config.get("seed", 0))
    hydrated["seed"] = int(seed_value)

    resolved_lookback = lookback if lookback is not None else hydrated.get("lookback", env_cfg.get("lookback"))
    hydrated["lookback"] = None if resolved_lookback is None else int(resolved_lookback)

    resolved_trading_days = (
        trading_days_per_year
        if trading_days_per_year is not None
        else hydrated.get("trading_days_per_year", run_cfg.get("trading_days_per_year", 252))
    )
    hydrated["trading_days_per_year"] = (
        None if resolved_trading_days is None else int(resolved_trading_days)
    )

    resolved_start = _normalize_manifest_date(start_date if start_date is not None else hydrated.get("start_date"))
    resolved_end = _normalize_manifest_date(end_date if end_date is not None else hydrated.get("end_date"))
    if resolved_start is None or resolved_end is None:
        inferred_start, inferred_end = _infer_manifest_window(config, dry_run=dry_run)
        if resolved_start is None:
            resolved_start = inferred_start
        if resolved_end is None:
            resolved_end = inferred_end
    hydrated["start_date"] = resolved_start
    hydrated["end_date"] = resolved_end

    for key in MANIFEST_REQUIRED_FIELDS:
        hydrated.setdefault(key, None)

    return hydrated


def _build_run_manifest(
    *,
    run_id: str,
    seed: int,
    data_version: str,
    model_signature: str,
    fee_schedule_id: str,
    config: dict[str, Any],
    dry_run: bool,
    start_date: Any = None,
    end_date: Any = None,
    lookback: int | None = None,
    trading_days_per_year: int | None = None,
    run_mode: str | None = None,
) -> dict[str, Any]:
    try:
        git_sha = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=PROJECT_ROOT,
                text=True,
            )
            .strip()
        )
    except Exception:
        git_sha = "unknown"

    config_blob = json.dumps(config, sort_keys=True, ensure_ascii=True).encode("utf-8")
    config_hash = hashlib.sha256(config_blob).hexdigest()[:16]
    raw_manifest = {
        "run_id": run_id,
        "seed": int(seed),
        "git_sha": git_sha,
        "git_hash": git_sha,
        "data_version": data_version,
        "config_hash": config_hash,
        "model_signature": model_signature,
        "fee_schedule_id": fee_schedule_id,
    }
    return _hydrate_manifest(
        manifest=raw_manifest,
        config=config,
        dry_run=dry_run,
        start_date=start_date,
        end_date=end_date,
        lookback=lookback,
        trading_days_per_year=trading_days_per_year,
        run_mode=run_mode,
    )


def _compute_val_sharpe(log_returns: np.ndarray) -> float:
    if log_returns.size < 2:
        return 0.0
    sigma = float(log_returns.std(ddof=1))
    if sigma <= 1e-12:
        return 0.0
    return float(np.sqrt(252.0) * float(log_returns.mean()) / sigma)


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
            {
                "variant": item.variant.signature,
                "seed": item.seed,
                "logit_scale": item.logit_scale,
                "cash_scale": item.cash_scale,
                "val_sharpe": item.val_sharpe,
                "total_return": item.total_return,
                "metrics_by_fold": item.metrics_by_fold,
                "metrics_agg": item.metrics_agg,
                "val_score": item.val_score,
                "deploy_trained": bool(item.deploy_trained),
                "checkpoint_path": str(item.checkpoint_path),
            },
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

    report_payload = {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "report_runtime": _build_report_runtime_metadata(manifest=manifest),
        "alignment_registry_path": str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH)),
        "n_variants": len(variants),
        "n_trials": len(ranking_results),
        "n_trials_total": len(all_results),
        "n_trials_pilot": len(pilot_stage_results),
        "n_trials_matrix_stage": len(matrix_stage_results),
        "cv_folds_path": cv_folds_path,
        "validation_folds": validation_folds,
        "trial_grid": {
            "seeds": seed_grid,
            "logit_scales": logit_scales,
            "cash_scales": cash_scales,
            "planned_trials": planned_trials,
            "executed_trials": len(ranking_results),
            "executed_trials_total": len(all_results),
            "executed_trials_pilot": len(pilot_stage_results),
            "executed_trials_matrix_stage": len(matrix_stage_results),
            "parallel_trials": int(parallel_trial_workers),
            "parallel_trials_pilot": int(pilot_parallel_workers),
            "parallel_trials_matrix": int(matrix_parallel_workers),
            "parallel_trials_full_grid": int(full_grid_parallel_workers),
            "phase2_deploy_train_enabled": bool(phase2_deploy_train_enabled),
        },
        "phase2_structure": {
            "mode": "two_stage_reduction" if reduction_enabled else "full_grid",
            "reduction": reduction_details,
        },
        "phase2_search_profile": phase2_search_profile,
        "checkpoint_metric": "val_sharpe",
        "best_overall": {
            "variant": best_overall.variant.signature,
            "seed": best_overall.seed,
            "logit_scale": best_overall.logit_scale,
            "cash_scale": best_overall.cash_scale,
            "val_sharpe": best_overall.val_sharpe,
            "total_return": best_overall.total_return,
            "metrics_by_fold": best_overall.metrics_by_fold,
            "metrics_agg": best_overall.metrics_agg,
            "val_score": best_overall.val_score,
            "deploy_trained": bool(best_overall.deploy_trained),
            "checkpoint_path": str(best_overall.checkpoint_path),
        },
        "leaderboard": leaderboard,
    }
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


def _resolve_matrix_report_path(promotion_cfg: dict[str, Any]) -> Path:
    report_path_cfg = promotion_cfg.get("matrix_report_path")
    if report_path_cfg:
        report_path = Path(report_path_cfg)
        if not report_path.is_absolute():
            report_path = PROJECT_ROOT / report_path
        if report_path.is_dir():
            report_path = report_path / "matrix_report.json"
        if report_path.exists():
            return report_path
        raise FileNotFoundError(f"Matrix report does not exist: {report_path}")

    matrix_root = Path(promotion_cfg.get("matrix_root", "runs/matrix"))
    if not matrix_root.is_absolute():
        matrix_root = PROJECT_ROOT / matrix_root
    candidates = sorted(matrix_root.glob("*/matrix_report.json"))
    if not candidates:
        raise FileNotFoundError(f"No matrix_report.json found under: {matrix_root}")
    return candidates[-1]


def _parse_variant_signature(signature: str) -> tuple[str, str, str]:
    parts = signature.split("-")
    if len(parts) != 3:
        raise ValueError(f"Invalid variant signature: {signature}")
    temporal, mixer, execution_mapping = parts
    return temporal, mixer, execution_mapping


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
            {
                "group_key": item["group_key"],
                "group_rank": item["group_rank"],
                "variant": item["variant"],
                "seed": item["seed"],
                "logit_scale": item["logit_scale"],
                "cash_scale": item["cash_scale"],
                "val_sharpe": item["val_sharpe"],
                "total_return": item["total_return"],
                "source_checkpoint_path": str(item["checkpoint_path"]),
                "baseline_checkpoint_path": str(destination_path),
            },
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

    report = {
        "manifest": manifest,
        "source_matrix_report": str(report_path),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(dry_run),
        "selection_rule": {
            "rule_name": "archive_all_matrix_18_variants_hardcoded",
            "required_variant_count": len(required_signatures),
            "required_variants": required_signatures,
            "checkpoint_metric": "val_sharpe",
            "hard_filters": _hard_filter_rule_payload(hard_filters),
            "hard_filters_applied": False,
            "hard_filters_note": "Phase 5.6.1 requires full 18-variant baseline archiving without shrinkage.",
        },
        "selected_models": promoted_records,
    }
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


def _resolve_baseline_report_path(auto_cfg: dict[str, Any]) -> Path:
    report_cfg = auto_cfg.get("baseline_report_path")
    if report_cfg:
        report_path = Path(str(report_cfg))
    else:
        report_path = Path("baseline_models/baseline_report.json")
    if not report_path.is_absolute():
        report_path = PROJECT_ROOT / report_path
    if report_path.is_dir():
        report_path = report_path / "baseline_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Baseline report does not exist: {report_path}")
    return report_path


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
    normalized = str(name).strip().lower().replace("-", "_")
    aliases = {
        "diffusion_q1": "diffusion_ql",
        "diffusionql": "diffusion_ql",
        "diffusion_ql_proxy": "diffusion_bc_proxy",
        "diffusionbcproxy": "diffusion_bc_proxy",
        "diffusion_bc": "diffusion_bc_proxy",
        "idql_project": "idql_mid",
    }
    canonical = aliases.get(normalized, normalized)
    return RL_AGENT_REGISTRY.get(canonical, canonical)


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
    temporal_space = _build_temporal_trial_space(
        variant.temporal,
        search_cfg=search_cfg,
    )
    mapping_space = _build_mapping_trial_space(
        variant,
        search_cfg=search_cfg,
    )
    combined: list[dict[str, Any]] = []
    for temporal_trial in temporal_space:
        d_model = _infer_temporal_output_dim(
            variant.temporal,
            temporal_cfg=temporal_trial,
            model_cfg=model_cfg,
        )
        mixer_space = _build_mixer_trial_space(
            variant.mixer,
            d_model=d_model,
            search_cfg=search_cfg,
        )
        for mixer_trial, mapping_trial in itertools.product(mixer_space, mapping_space):
            combined.append(
                {
                    "temporal": temporal_trial,
                    "mixer": mixer_trial,
                    "mapping": mapping_trial,
                },
            )

    if not combined:
        raise RuntimeError(f"No structural candidates generated for {variant.signature}")

    rng = random.Random(seed)
    rng.shuffle(combined)
    max_key = "dry_run_max_structural_trials_per_arch" if dry_run else "max_structural_trials_per_arch"
    max_trials = int(search_cfg.get(max_key, 2 if dry_run else 12))
    if max_trials > 0:
        combined = combined[:max_trials]
    return combined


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


def _load_or_create_phase3_stage1_structural_specs(
    *,
    run_dir: Path,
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
        if (
            existing_scale_source
            and existing_scale_source != str(scale_source)
        ) or _resolve_first_numeric(existing_default_scale.get("logit_scale")) != _resolve_first_numeric(default_logit_scale) or _resolve_first_numeric(existing_default_scale.get("cash_scale")) != _resolve_first_numeric(default_cash_scale):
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
    diffusion_schedule = dict(diffusion_schedule_state or {})
    schedule_disposition_by_trial_key = {
        str(key): str(value)
        for key, value in dict(diffusion_schedule.get("trial_schedule_disposition_by_key", {})).items()
        if str(key).strip()
    }
    schedule_reason_by_trial_key = {
        str(key): str(value)
        for key, value in dict(diffusion_schedule.get("trial_schedule_reason_by_key", {})).items()
        if str(key).strip()
    }
    retryable_failed_trial_keys = {
        str(key)
        for key in _as_list(diffusion_schedule.get("retryable_failed_trial_keys", []))
        if str(key).strip()
    }
    records: list[dict[str, Any]] = []
    status_summary: dict[str, int] = {}
    status_summary_by_algorithm_group: dict[str, dict[str, int]] = {
        "sb3": {},
        "diffusion": {},
    }
    for item in planned_trials:
        trial_dir = Path(str(item["trial_dir"]))
        state = _load_json_payload(_phase3_trial_state_path(trial_dir))
        state_payload = dict(state) if isinstance(state, dict) else {}
        trial_key = str(item["trial_key"])
        algorithm_group = str(item["algorithm_group"])
        schedule_disposition = schedule_disposition_by_trial_key.get(
            trial_key,
            _to_optional_str(dict(state_payload.get("progressive_schedule", {}) or {}).get("disposition")),
        )
        retryable_failure = bool(
            trial_key in retryable_failed_trial_keys
            or dict(state_payload.get("progressive_schedule", {}) or {}).get("retryable_failure", False)
        )
        status_semantic = str(
            state_payload.get(
                "status_semantic",
                _resolve_phase3_trial_status_semantic(
                    status=state_payload.get("status", "pending"),
                    algorithm_group=algorithm_group,
                    schedule_disposition=schedule_disposition,
                    retryable_failure=retryable_failure,
                ),
            ),
        )
        record = {
            "trial_key": trial_key,
            "baseline_variant": str(item["variant"]),
            "algorithm": str(item["algorithm"]),
            "algorithm_group": algorithm_group,
            "seed": int(item["seed"]),
            "structural_id": int(item["structural_id"]),
            "logit_scale": float(item["logit_scale"]),
            "cash_scale": float(item["cash_scale"]),
            "topk": item["topk"],
            "scale_source": str(item.get("scale_source", scale_source or "unknown")),
            "default_scale_center": copy.deepcopy(
                item.get(
                    "default_scale_center",
                    _phase3_default_scale_center_payload(
                        logit_scale=default_logit_scale,
                        cash_scale=default_cash_scale,
                    ),
                ),
            ),
            "temporal": copy.deepcopy(dict(item["temporal"])),
            "mixer": copy.deepcopy(dict(item["mixer"])),
            "mapping": copy.deepcopy(dict(item["mapping"])),
            "env": copy.deepcopy(dict(item["env"])),
            "trial_dir": str(trial_dir),
            "trial_spec_path": str(_phase3_trial_spec_path(trial_dir)),
            "trial_state_path": str(_phase3_trial_state_path(trial_dir)),
            "trial_summary_path": str(_phase3_trial_summary_path(trial_dir)),
            "checkpoint_path": state_payload.get("checkpoint_path"),
            "deploy_status": dict(state_payload.get("deploy", {}) or {}).get("status"),
            "checkpoint_expected": bool(
                dict(state_payload.get("artifact_policy", {}) or {}).get("checkpoint_expected", True)
            ),
            "checkpoint_generated": bool(
                dict(state_payload.get("artifact_policy", {}) or {}).get("checkpoint_generated", False)
            ),
            "artifact_policy": copy.deepcopy(dict(state_payload.get("artifact_policy", {}) or {})),
            "group_key": state_payload.get(
                "group_key",
                f"{item['variant']}::{_normalize_algorithm_name(str(item['algorithm']))}",
            ),
            "status": str(state_payload.get("status", "pending")),
            "status_semantic": status_semantic,
            "last_error": state_payload.get("last_error"),
            "failure_type": state_payload.get("failure_type"),
            "failure_stage": state_payload.get("failure_stage"),
            "failure_context": copy.deepcopy(dict(state_payload.get("failure_context", {}) or {})),
            "retry": copy.deepcopy(dict(state_payload.get("retry", {}) or {})),
            "repair": copy.deepcopy(dict(state_payload.get("repair", {}) or {})),
            "oom_fallback": copy.deepcopy(dict(state_payload.get("oom_fallback", {}) or {})),
            "progressive_schedule": {
                **copy.deepcopy(dict(state_payload.get("progressive_schedule", {}) or {})),
                "disposition": schedule_disposition,
                "reason": schedule_reason_by_trial_key.get(
                    trial_key,
                    _to_optional_str(dict(state_payload.get("progressive_schedule", {}) or {}).get("reason")),
                ),
                "retryable_failure": bool(retryable_failure),
                "status_semantic": status_semantic,
            },
            "folds": copy.deepcopy(dict(state_payload.get("folds", {}))),
        }
        records.append(record)
        status_summary[status_semantic] = int(status_summary.get(status_semantic, 0) + 1)
        group_summary = status_summary_by_algorithm_group.setdefault(algorithm_group, {})
        group_summary[status_semantic] = int(group_summary.get(status_semantic, 0) + 1)
    return {
        "manifest_version": 1,
        "run_id": str(run_id),
        "stage_name": str(stage_name),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "trial_parallel": {
            "sb3": int(trial_parallel["sb3"]),
            "diffusion": int(trial_parallel["diffusion"]),
        },
        "scale_source": None if scale_source is None else str(scale_source),
        "default_scale_center": _phase3_default_scale_center_payload(
            logit_scale=default_logit_scale,
            cash_scale=default_cash_scale,
        ),
        "status_summary": status_summary,
        "status_summary_by_algorithm_group": status_summary_by_algorithm_group,
        "records": records,
    }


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
    rows: list[dict[str, Any]] = []
    group_counts: dict[str, int] = {"diffusion": 0, "non_diffusion": 0}

    for overall_rank, item in enumerate(report_trials, start=1):
        algorithm = str(item["algorithm"])
        group = "diffusion" if _is_diffusion_algorithm(algorithm) else "non_diffusion"
        group_counts[group] = int(group_counts.get(group, 0)) + 1
        metrics_agg = dict(item.get("metrics_agg", {}))
        total_return = float(item.get("total_return", metrics_agg.get("total_return_mean", 0.0)))
        passed_stage1, stage1_reason = _passes_promotion_hard_filters(
            identifier=(
                f"{item.get('variant', '')}/{algorithm}/"
                f"seed{int(item.get('seed', 0))}/sid{int(item.get('structural_id', 0))}"
            ),
            runtime_mode=runtime_mode,
            hard_filters=stage1_hard_filters,
            total_return=total_return,
            metrics_agg=metrics_agg,
            payload=item,
        )
        passed_real, real_reason = _passes_promotion_hard_filters(
            identifier=(
                f"{item.get('variant', '')}/{algorithm}/"
                f"seed{int(item.get('seed', 0))}/sid{int(item.get('structural_id', 0))}"
            ),
            runtime_mode=runtime_mode,
            hard_filters=real_hard_filters,
            total_return=total_return,
            metrics_agg=metrics_agg,
            payload=item,
        )
        rows.append(
            {
                "overall_rank": overall_rank,
                "group_rank": group_counts[group],
                "group": group,
                "variant": str(item["variant"]),
                "algorithm": algorithm,
                "seed": int(item["seed"]),
                "structural_id": int(item["structural_id"]),
                "val_score": float(item.get("val_score", math.inf)),
                "val_sharpe": float(item.get("val_sharpe", 0.0)),
                "total_return": total_return,
                "max_drawdown_mean": _resolve_first_numeric(
                    metrics_agg.get("max_drawdown_mean"),
                    metrics_agg.get("max_drawdown"),
                ),
                "turnover_mean": _resolve_first_numeric(
                    metrics_agg.get("turnover_mean"),
                    metrics_agg.get("turnover"),
                    metrics_agg.get("avg_turnover_ratio"),
                    metrics_agg.get("mean_turnover_ratio"),
                ),
                "n_folds": _to_optional_int(metrics_agg.get("n_folds")),
                "logit_scale": float(item.get("logit_scale", 5.0)),
                "cash_scale": float(item.get("cash_scale", 1.0)),
                "topk": _to_optional_int(item.get("topk")),
                "encoder_key": str(item.get("encoder_key", "")),
                "mixer_key": str(item.get("mixer_key", "")),
                "algo_key": str(item.get("algo_key", "")),
                "alignment_tier": str(item.get("alignment_tier", "")),
                "passes_stage1_hard_filters": bool(passed_stage1),
                "passes_real_hard_filters": bool(passed_real),
                "stage1_rejection_reason": stage1_reason,
                "real_rejection_reason": real_reason,
                "checkpoint_path": _serialize_optional_path(item.get("checkpoint_path")),
            },
        )
    return rows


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
    normalized = _normalize_algorithm_name(name)
    return normalized in DIFFUSION_ALGORITHM_KEYS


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
    if not baseline_ranked:
        raise ValueError("baseline_ranked cannot be empty.")

    max_pick = max(1, min(int(top_architectures), len(baseline_ranked)))
    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()
    family_to_idx: dict[str, int] = {}

    for idx, item in enumerate(baseline_ranked):
        variant_name = str(item.get("variant", ""))
        temporal, _, _ = _parse_variant_signature(variant_name)
        if temporal in family_to_idx:
            continue
        family_to_idx[temporal] = idx

    required_families = sorted(family_to_idx.keys())
    if max_pick < len(required_families):
        raise ValueError(
            "auto_iteration.top_architectures is smaller than the number of temporal families; "
            f"need >= {len(required_families)} to ensure family coverage, got {max_pick}.",
        )

    for temporal in required_families:
        idx = int(family_to_idx[temporal])
        selected.append(baseline_ranked[idx])
        selected_ids.add(idx)

    for idx, item in enumerate(baseline_ranked):
        if len(selected) >= max_pick:
            break
        if idx in selected_ids:
            continue
        selected.append(item)

    return selected[:max_pick]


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
    return {
        "logit_scale": None if logit_scale is None else float(logit_scale),
        "cash_scale": None if cash_scale is None else float(cash_scale),
    }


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

    def _trial_fold_sharpe_median(item: AutoIterationTrialResult) -> float:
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
            trial_env_cfg = copy.deepcopy(env_cfg)
            spec_env_cfg = dict(spec.get("env", {}))
            trial_lookback = int(spec_env_cfg.get("lookback", env_cfg.get("lookback", 8)))
            trial_env_cfg["lookback"] = int(trial_lookback)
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
                trial_model_cfg = _apply_structural_overrides(
                    base_model_cfg=model_cfg,
                    variant=variant,
                    temporal_override=effective_temporal_override,
                    mixer_override=base_mixer_override,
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
                {
                    "variant": item.variant.signature,
                    "algorithm": item.algorithm,
                    "seed": item.seed,
                    "structural_id": item.structural_id,
                    "logit_scale": item.logit_scale,
                    "cash_scale": item.cash_scale,
                    "topk": item.topk,
                    "val_sharpe": item.val_sharpe,
                    "total_return": item.total_return,
                    "metrics_by_fold": item.metrics_by_fold,
                    "metrics_agg": item.metrics_agg,
                    "val_score": item.val_score,
                    "checkpoint_path": _serialize_optional_path(item.checkpoint_path),
                    "model_overrides": item.model_overrides,
                },
                manifest=manifest,
                algorithm=item.algorithm,
                variant=item.variant,
                alignment_registry=alignment_registry,
            ),
        )

    def _champion_item_payload(item: AutoIterationTrialResult, *, group: str) -> dict[str, Any]:
        return _with_report_identity(
            {
                "group": group,
                "variant": item.variant.signature,
                "algorithm": item.algorithm,
                "seed": item.seed,
                "structural_id": item.structural_id,
                "val_sharpe": item.val_sharpe,
                "total_return": item.total_return,
                "metrics_by_fold": item.metrics_by_fold,
                "metrics_agg": item.metrics_agg,
                "val_score": item.val_score,
                "checkpoint_path": _serialize_optional_path(item.checkpoint_path),
            },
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
    champion_payload = {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "run_mode": run_mode,
        "real_mode_enabled": bool(real_mode_enabled),
        "formal_promotion_enabled": bool(formal_promotion_enabled),
        "report_runtime": _build_report_runtime_metadata(manifest=manifest),
        "alignment_registry_path": str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH)),
        "phase3_scale_handoff": copy.deepcopy(dict(manifest.get("phase3_scale_handoff", {}))),
        "champions": champions_payload,
        "promotion_meta": promotion_meta,
        "tentative_champions": {
            "diffusion": [
                _champion_item_payload(item, group="diffusion")
                for item in champions["diffusion"]
            ],
            "non_diffusion": [
                _champion_item_payload(item, group="non_diffusion")
                for item in champions["non_diffusion"]
            ],
        },
    }
    report_payload = {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "run_mode": run_mode,
        "real_mode_enabled": bool(real_mode_enabled),
        "formal_promotion_enabled": bool(formal_promotion_enabled),
        "report_runtime": _build_report_runtime_metadata(manifest=manifest),
        "alignment_registry_path": str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH)),
        "source_baseline_report": str(baseline_report_path),
        "cv_folds_path": cv_folds_path,
        "validation_folds": validation_folds,
        "selected_baselines": selected_baselines,
        "structural_specs_manifest_path": manifest.get("structural_specs_manifest_path"),
        "trial_registry_path": manifest.get("trial_registry_path"),
        "phase3_scale_handoff": copy.deepcopy(dict(manifest.get("phase3_scale_handoff", {}))),
        "trial_parallel": {
            "sb3": int(trial_parallel["sb3"]),
            "diffusion": int(trial_parallel["diffusion"]),
        },
        "rl_candidates": {
            "config_path": rl_candidates["config_path"],
            "enabled_statuses": rl_candidates["enabled_statuses"],
            "diffusion_candidates": rl_candidates["diffusion_candidates"],
            "non_diffusion_candidates": rl_candidates["non_diffusion_candidates"],
            "alignment_registry_path": str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH)),
        },
        "selection_rule": {
            "top_k_diffusion": top_k_diffusion,
            "top_k_non_diffusion": top_k_non_diffusion,
            "rule_name": "target_top2_diffusion_with_min1_and_non_diffusion_fallback",
            "stage1_hard_filters": _hard_filter_rule_payload(hard_filters_stage1),
            "real_hard_filters": _hard_filter_rule_payload(hard_filters_real),
            "soft_score": _phase3_soft_score_payload(
                weights=score_weights,
                promotion_rules_path=promotion_rules_path,
            ),
            "ranking_direction": RANKING_DIRECTION,
        },
        "algorithms": algorithm_names,
        "scale_probe": scale_probe_summary,
        "n_scale_probe_trials": len(scale_probe_results),
        "n_trials": len(results),
        "best_overall": {
            "variant": best_overall.variant.signature,
            "algorithm": best_overall.algorithm,
            "seed": best_overall.seed,
            "structural_id": best_overall.structural_id,
            "val_sharpe": best_overall.val_sharpe,
            "total_return": best_overall.total_return,
            "metrics_by_fold": best_overall.metrics_by_fold,
            "metrics_agg": best_overall.metrics_agg,
            "val_score": best_overall.val_score,
            "checkpoint_path": _serialize_optional_path(best_overall.checkpoint_path),
        },
        "champions": champions_payload,
        "tentative_champions": {
            "diffusion": [
                _champion_item_payload(item, group="diffusion")
                for item in champions["diffusion"]
            ],
            "non_diffusion": [
                _champion_item_payload(item, group="non_diffusion")
                for item in champions["non_diffusion"]
            ],
        },
        "promotion_meta": promotion_meta,
        "trials": report_trials,
    }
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


def _resolve_auto_iteration_report_path(final_cfg: dict[str, Any]) -> Path:
    report_cfg = final_cfg.get("auto_iteration_report_path")
    if report_cfg:
        report_path = Path(str(report_cfg))
        if not report_path.is_absolute():
            report_path = PROJECT_ROOT / report_path
        if report_path.is_dir():
            report_path = report_path / "auto_iteration_report.json"
        if report_path.exists():
            return report_path
        raise FileNotFoundError(f"Auto-iteration report does not exist: {report_path}")

    if bool(final_cfg.get("use_pinned_default_scale", False)):
        raise FileNotFoundError(
            "Phase3 final_optuna_tuning requires explicit final_optuna.auto_iteration_report_path when "
            "use_pinned_default_scale=true; latest auto_iteration_root fallback is disabled.",
        )

    auto_root = Path(final_cfg.get("auto_iteration_root", "runs/auto_iteration"))
    if not auto_root.is_absolute():
        auto_root = PROJECT_ROOT / auto_root
    candidates = sorted(auto_root.glob("*/auto_iteration_report.json"))
    if not candidates:
        raise FileNotFoundError(f"No auto_iteration_report.json found under: {auto_root}")
    return candidates[-1]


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
    repaired_cfg = copy.deepcopy(dict(temporal_cfg))
    valid, reason, details = _phase3_validate_patchtst_trial_config(
        lookback=lookback,
        temporal_cfg=repaired_cfg,
    )
    if valid:
        return repaired_cfg, {
            **details,
            "repair_applied": False,
            "repair_reason": None,
        }

    resolved_lookback = max(1, int(lookback))
    original_patch_len = max(1, int(repaired_cfg.get("patch_len", 1)))
    original_stride = _phase3_patchtst_stride(
        patch_len=original_patch_len,
        stride_ratio=_to_optional_float(repaired_cfg.get("stride_ratio")),
        stride=_to_optional_int(repaired_cfg.get("stride")),
    )
    search_patch_cfg = dict((search_cfg or {}).get("patchtst", {}) or {})
    configured_patch_lens = sorted(
        {
            int(value)
            for value in _as_list(search_patch_cfg.get("patch_len", []))
            if _to_optional_int(value) is not None and int(value) >= 1 and int(value) < resolved_lookback
        },
    )
    if configured_patch_lens:
        target_patch_len = min(
            configured_patch_lens,
            key=lambda value: (
                abs(int(value) - min(original_patch_len, max(1, resolved_lookback - 1))),
                -int(value),
            ),
        )
    else:
        target_patch_len = max(1, resolved_lookback // 2)
        if resolved_lookback > 1:
            target_patch_len = min(int(target_patch_len), int(resolved_lookback - 1))
        target_patch_len = max(1, int(target_patch_len))

    original_stride_ratio = float(original_stride) / max(1.0, float(original_patch_len))
    max_stride_for_min_two_tokens = max(1, int(resolved_lookback - target_patch_len))
    target_stride = max(1, int(round(float(target_patch_len) * original_stride_ratio)))
    target_stride = min(int(target_stride), int(max_stride_for_min_two_tokens))
    if _phase3_patchtst_patch_token_count(
        lookback=resolved_lookback,
        patch_len=int(target_patch_len),
        stride=int(target_stride),
    ) < 2:
        target_stride = 1

    repaired_cfg["patch_len"] = int(target_patch_len)
    repaired_cfg["stride"] = int(target_stride)
    repaired_cfg.pop("stride_ratio", None)

    _, repaired_reason, repaired_details = _phase3_validate_patchtst_trial_config(
        lookback=resolved_lookback,
        temporal_cfg=repaired_cfg,
    )
    if repaired_reason is not None:
        raise RuntimeError(
            "PatchTST structural spec repair failed to produce a legal configuration "
            f"lookback={resolved_lookback} original_patch_len={original_patch_len} "
            f"repaired_patch_len={target_patch_len} repaired_stride={target_stride} "
            f"reason={repaired_reason}",
        )
    return repaired_cfg, {
        **repaired_details,
        "repair_applied": True,
        "repair_reason": str(reason or "patchtst_structural_legality_repair"),
        "original_patch_len": int(original_patch_len),
        "original_stride": int(original_stride),
    }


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
                {
                    "finalist_id": finalist.finalist_id,
                    "group": finalist.group,
                    "group_rank": finalist.rank,
                    "variant": finalist.variant.signature,
                    "encoder": finalist.variant.temporal,
                    "mixer": finalist.variant.mixer,
                    "mapping": finalist.variant.execution_mapping,
                    "algorithm": finalist.algorithm,
                    "source_metrics_by_fold": finalist.metrics_by_fold,
                    "source_metrics_agg": finalist.metrics_agg,
                    "source_val_score": finalist.val_score,
                    "metrics_by_fold": best_item.metrics_by_fold,
                    "metrics_agg": best_item.metrics_agg,
                    "val_score": best_item.val_score,
                    "seed": best_item.seed,
                    "trial_id": best_item.trial_id,
                    "val_sharpe": best_item.val_sharpe,
                    "total_return": best_item.total_return,
                    "logit_scale": best_item.logit_scale,
                    "cash_scale": best_item.cash_scale,
                    "topk": best_item.topk,
                    "lookback": best_item.lookback,
                    "band_weight": best_item.band_weight,
                    "band_notional": best_item.band_notional,
                    "min_trade_notional": best_item.min_trade_notional,
                    "min_weight": best_item.min_weight,
                    "rl_overrides": best_item.rl_overrides,
                    "source_checkpoint_path": str(best_item.checkpoint_path),
                    "checkpoint_path": str(destination),
                    "best_model_path": str(destination),
                },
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
                {
                    "finalist_id": item.finalist.finalist_id,
                    "group": item.finalist.group,
                    "variant": item.finalist.variant.signature,
                    "algorithm": item.finalist.algorithm,
                    "trial_id": item.trial_id,
                    "seed": item.seed,
                    "logit_scale": item.logit_scale,
                    "cash_scale": item.cash_scale,
                    "topk": item.topk,
                    "scale_source": str(pinned_scale_cfg["scale_source"]),
                    "default_scale_center": _phase3_default_scale_center_payload(
                        logit_scale=phase3_1_logit_scale,
                        cash_scale=phase3_1_cash_scale,
                    ),
                    "lookback": item.lookback,
                    "band_weight": item.band_weight,
                    "band_notional": item.band_notional,
                    "min_trade_notional": item.min_trade_notional,
                    "min_weight": item.min_weight,
                    "rl_overrides": item.rl_overrides,
                    "temporal_override": item.temporal_override,
                    "mixer_override": item.mixer_override,
                    "val_sharpe": item.val_sharpe,
                    "total_return": item.total_return,
                    "metrics_by_fold": item.metrics_by_fold,
                    "metrics_agg": item.metrics_agg,
                    "val_score": item.val_score,
                    "checkpoint_path": _serialize_optional_path(item.checkpoint_path),
                },
                manifest=manifest,
                algorithm=item.finalist.algorithm,
                variant=item.finalist.variant,
                alignment_registry=alignment_registry,
            ),
        )
    report_payload = {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "run_mode": run_mode,
        "real_mode_enabled": bool(real_mode_enabled),
        "formal_promotion_enabled": bool(formal_promotion_enabled),
        "report_runtime": _build_report_runtime_metadata(manifest=manifest),
        "alignment_registry_path": str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH)),
        "source_auto_iteration_report": str(report_path),
        "trial_registry_path": manifest.get("trial_registry_path"),
        "phase3_scale_handoff": copy.deepcopy(dict(manifest.get("phase3_scale_handoff", {}))),
        "trial_parallel": {
            "sb3": int(trial_parallel["sb3"]),
            "diffusion": int(trial_parallel["diffusion"]),
        },
        "cv_folds_path": cv_folds_path,
        "validation_folds": validation_folds,
        "selection_rule": {
            "top_k_diffusion": top_k_diffusion,
            "top_k_non_diffusion": top_k_non_diffusion,
            "rule_name": "target_top2_diffusion_with_min1_and_non_diffusion_fallback",
            "hard_filters": _hard_filter_rule_payload(hard_filters),
            "soft_score": _phase3_soft_score_payload(
                weights=score_weights,
                promotion_rules_path=promotion_rules_path,
            ),
            "ranking_direction": RANKING_DIRECTION,
            "roster_config_path": rl_candidates["config_path"],
            "enabled_diffusion": rl_candidates["enabled_diffusion"],
            "enabled_non_diffusion": rl_candidates["enabled_non_diffusion"],
            "alignment_registry_path": str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH)),
        },
        "phase3_1_scale_probe_winner": {
            "logit_scale": phase3_1_logit_scale,
            "cash_scale": phase3_1_cash_scale,
            "scale_source": str(pinned_scale_cfg["scale_source"]),
        },
        "optuna": {
            "enabled": bool(use_real_optuna),
            "sampler": "TPESampler(multivariate=True, group=True)",
            "pruner": str(optuna_cfg.get("pruner", "hyperband")),
            "scale_range_ratio": float(scale_range_ratio),
            "objective": {
                "direction": "minimize",
                "score_field": "val_score",
                "formula": _phase3_final_optuna_objective_formula(
                    aggregate_method=aggregate_method,
                    aggregate_std_penalty=aggregate_std_penalty,
                ),
                "aggregate_method": aggregate_method,
                "std_penalty": float(aggregate_std_penalty),
                "hard_filter_failure_penalty": float(
                    PHASE3_FINAL_OPTUNA_HARD_FILTER_OBJECTIVE_PENALTY
                ),
                "sort_key": [
                    "val_score:asc",
                    "val_sharpe:desc",
                    "total_return:desc",
                    "seed:asc",
                    "trial_id:asc",
                ],
            },
            "seed_aggregation": {
                "method": aggregate_method,
                "n_seeds": int(n_seed_aggregate),
                "std_penalty": float(aggregate_std_penalty),
            },
            "fold_pruning": {
                "enabled": bool(use_real_optuna),
                "warmup_folds": int(min_prune_folds),
                "threshold_gap": 0.2,
                "hard_gate": {
                    "return_rule": {
                        "gate_type": "median_total_return",
                        "min_completed_folds": 3,
                        "gate_threshold": float(hard_filters.min_total_return),
                    },
                    "max_drawdown": float(hard_filters.max_drawdown_limit),
                    "max_turnover": float(hard_filters.max_turnover_limit),
                },
                "counts_by_finalist": final_optuna_fold_prune_counts,
                "total_counts": total_fold_prune_counts,
            },
        },
        "finalists": [
            _with_report_identity(
                {
                    "finalist_id": finalist.finalist_id,
                    "group": finalist.group,
                    "group_rank": finalist.rank,
                    "variant": finalist.variant.signature,
                    "algorithm": finalist.algorithm,
                    "seed": finalist.seed,
                    "structural_id": finalist.structural_id,
                    "source_val_sharpe": finalist.val_sharpe,
                    "source_total_return": finalist.total_return,
                    "metrics_by_fold": finalist.metrics_by_fold,
                    "metrics_agg": finalist.metrics_agg,
                    "val_score": finalist.val_score,
                    "source_checkpoint_path": _serialize_optional_path(finalist.checkpoint_path),
                },
                manifest=manifest,
                algorithm=finalist.algorithm,
                variant=finalist.variant,
                alignment_registry=alignment_registry,
            )
            for finalist in finalists
        ],
        "n_trials": len(results),
        "best_overall": {
            "finalist_id": best_overall.finalist.finalist_id,
            "variant": best_overall.finalist.variant.signature,
            "algorithm": best_overall.finalist.algorithm,
            "trial_id": best_overall.trial_id,
            "seed": best_overall.seed,
            "val_sharpe": best_overall.val_sharpe,
            "total_return": best_overall.total_return,
            "metrics_by_fold": best_overall.metrics_by_fold,
            "metrics_agg": best_overall.metrics_agg,
            "val_score": best_overall.val_score,
            "checkpoint_path": _serialize_optional_path(best_overall.checkpoint_path),
        },
        "best_by_finalist": promoted_models,
        "trials": report_trials,
    }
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
    best_models_report = {
        "manifest": manifest,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(dry_run),
        "run_mode": run_mode,
        "real_mode_enabled": bool(real_mode_enabled),
        "formal_promotion_enabled": bool(formal_promotion_enabled),
        "report_runtime": _build_report_runtime_metadata(manifest=manifest),
        "alignment_registry_path": str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH)),
        "source_final_optuna_report": str(report_path),
        "trial_registry_path": manifest.get("trial_registry_path"),
        "selected_models": promoted_models if formal_promotion_enabled else [],
    }
    best_models_report_path = best_models_dir / "best_models_report.json"
    with best_models_report_path.open("w", encoding="utf-8") as fp:
        json.dump(best_models_report, fp, ensure_ascii=True, indent=2)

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


def _load_calibration_model_profiles(
    report_path: Path,
    *,
    dry_run: bool,
    max_models: int,
) -> list[dict[str, Any]]:
    if not report_path.exists():
        raise FileNotFoundError(f"best_models report not found: {report_path}")

    with report_path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp) or {}
    selected_models = payload.get("selected_models", [])
    if not isinstance(selected_models, list) or not selected_models:
        raise RuntimeError(f"No selected_models found in {report_path}")

    profiles: list[dict[str, Any]] = []
    for item in selected_models:
        variant = str(item.get("variant", "unknown"))
        algorithm = str(item.get("algorithm", "unknown"))
        group_rank = int(item.get("group_rank", len(profiles) + 1))
        model_id = str(item.get("finalist_id", f"{variant}_{algorithm}_r{group_rank}"))
        profile = {
            "model_id": model_id,
            "variant": variant,
            "algorithm": algorithm,
            "seed": int(item.get("seed", 20260303 + len(profiles))),
            "logit_scale": float(item.get("logit_scale", 5.0)),
            "cash_scale": float(item.get("cash_scale", 1.0)),
        }
        profiles.append(profile)

    if dry_run:
        limit = max(1, int(max_models))
        profiles = profiles[:limit]
    return profiles


def _load_final_backtest_model_profiles(
    report_path: Path,
    *,
    dry_run: bool,
    max_tracks: int,
) -> list[dict[str, Any]]:
    if not report_path.exists():
        raise FileNotFoundError(f"best_models report not found: {report_path}")

    with report_path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp) or {}
    selected_models = payload.get("selected_models", [])
    if not isinstance(selected_models, list) or not selected_models:
        raise RuntimeError(f"No selected_models found in {report_path}")

    profiles: list[dict[str, Any]] = []
    for item in selected_models:
        variant = str(item.get("variant", "unknown"))
        algorithm = str(item.get("algorithm", "unknown"))
        group_rank = int(item.get("group_rank", len(profiles) + 1))
        model_id = str(item.get("finalist_id", f"{variant}_{algorithm}_r{group_rank}"))

        best_model_path_raw = item.get("best_model_path")
        best_model_path = None
        if best_model_path_raw:
            best_model_path = Path(str(best_model_path_raw))
            if not best_model_path.is_absolute():
                best_model_path = PROJECT_ROOT / best_model_path

        source_checkpoint_raw = item.get("source_checkpoint_path")
        source_checkpoint_path = None
        if source_checkpoint_raw:
            source_checkpoint_path = Path(str(source_checkpoint_raw))
            if not source_checkpoint_path.is_absolute():
                source_checkpoint_path = PROJECT_ROOT / source_checkpoint_path

        profiles.append(
            {
                "model_id": model_id,
                "variant": variant,
                "algorithm": algorithm,
                "seed": int(item.get("seed", 20260303 + len(profiles))),
                "logit_scale": float(item.get("logit_scale", 5.0)),
                "cash_scale": float(item.get("cash_scale", 1.0)),
                "profile_topk": None if item.get("topk") is None else int(item.get("topk")),
                "best_model_path": None if best_model_path is None else str(best_model_path),
                "source_checkpoint_path": (
                    None if source_checkpoint_path is None else str(source_checkpoint_path)
                ),
            },
        )

    if dry_run:
        limit = max(1, int(max_tracks))
        profiles = profiles[:limit]
    return profiles


def _resolve_friction_report_path(input_cfg: dict[str, Any]) -> Path:
    report_cfg = input_cfg.get("friction_report")
    if report_cfg:
        report_path = Path(str(report_cfg))
        if not report_path.is_absolute():
            report_path = PROJECT_ROOT / report_path
        if report_path.is_dir():
            preferred = report_path / "friction_report.json"
            legacy = report_path / "friction_calibration_report.json"
            report_path = preferred if preferred.exists() else legacy
        if not report_path.exists():
            raise FileNotFoundError(f"Friction calibration report does not exist: {report_path}")
        return report_path

    root_cfg = input_cfg.get("friction_root", "runs/friction_calibration")
    root = Path(str(root_cfg))
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    candidates = sorted(
        set(root.glob("*/friction_report.json")) | set(root.glob("*/friction_calibration_report.json")),
    )
    if not candidates:
        raise FileNotFoundError(f"No friction report found under: {root}")
    return candidates[-1]


def _resolve_four_track_report_path(input_cfg: dict[str, Any]) -> Path:
    report_cfg = input_cfg.get("four_track_report")
    if report_cfg:
        report_path = Path(str(report_cfg))
        if not report_path.is_absolute():
            report_path = PROJECT_ROOT / report_path
        if report_path.is_dir():
            preferred = report_path / "track_report.json"
            legacy = report_path / "four_track_final_backtest_report.json"
            report_path = preferred if preferred.exists() else legacy
        if not report_path.exists():
            raise FileNotFoundError(f"Four-track report does not exist: {report_path}")
        return report_path

    root_cfg = input_cfg.get("four_track_root", "runs/reports")
    root = Path(str(root_cfg))
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    candidates = sorted(
        list(root.glob("*/track_report.json")) + list(root.glob("*/four_track_final_backtest_report.json")),
    )
    if not candidates:
        raise FileNotFoundError(f"No track_report.json found under: {root}")
    return candidates[-1]


def _canonicalize_model_ids(model_ids: list[Any]) -> list[str]:
    return sorted({str(item).strip() for item in model_ids if str(item).strip()})


def _find_existing_phase4_final_lock(
    *,
    reports_root: Path,
    start_date: str,
    end_date: str,
    model_ids: list[str],
) -> tuple[Path, dict[str, Any]] | None:
    if not reports_root.exists():
        return None

    expected_models = _canonicalize_model_ids(model_ids)
    for lock_path in sorted(reports_root.glob("*/FINAL_LOCK.json")):
        try:
            with lock_path.open("r", encoding="utf-8") as fp:
                payload = json.load(fp) or {}
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue

        lock_window = payload.get("blind_window", {})
        if isinstance(lock_window, dict):
            lock_start = str(lock_window.get("start_date", "")).strip()
            lock_end = str(lock_window.get("end_date", "")).strip()
        else:
            lock_start = ""
            lock_end = ""

        lock_models_raw = payload.get("model_ids", [])
        if not isinstance(lock_models_raw, list):
            continue
        locked_models = _canonicalize_model_ids(lock_models_raw)
        if lock_start == start_date and lock_end == end_date and locked_models == expected_models:
            return lock_path, payload
    return None


def _enforce_phase4_single_run_lock(
    *,
    reports_root: Path,
    start_date: str,
    end_date: str,
    model_ids: list[str],
    current_git_sha: str,
    current_data_version: str,
    rerun_reason: str,
) -> None:
    existing = _find_existing_phase4_final_lock(
        reports_root=reports_root,
        start_date=start_date,
        end_date=end_date,
        model_ids=model_ids,
    )
    if existing is None:
        return

    lock_path, lock_payload = existing
    reason = str(rerun_reason).strip()
    if not reason:
        raise RuntimeError(
            "Phase 5.8.3 FINAL_LOCK already exists for the same blind window and model_ids: "
            f"{lock_path}. Provide four_track_final_real.rerun_reason and change git_sha/data_version.",
        )

    lock_manifest = lock_payload.get("manifest", {})
    if not isinstance(lock_manifest, dict):
        lock_manifest = {}
    locked_git_sha = str(
        lock_payload.get("git_sha", lock_manifest.get("git_sha", "")),
    ).strip()
    locked_data_version = str(
        lock_payload.get("data_version", lock_manifest.get("data_version", "")),
    ).strip()
    git_unchanged = bool(locked_git_sha) and locked_git_sha == str(current_git_sha).strip()
    data_version_unchanged = (
        bool(locked_data_version) and locked_data_version == str(current_data_version).strip()
    )
    if git_unchanged and data_version_unchanged:
        raise RuntimeError(
            "Phase 5.8.3 rerun was requested, but git_sha/data_version are unchanged: "
            f"lock={lock_path} git_sha={locked_git_sha} data_version={locked_data_version}.",
        )


def _resolve_phase_b_report_path(input_cfg: dict[str, Any]) -> Path:
    report_cfg = input_cfg.get("phase_b_report")
    if report_cfg:
        report_path = Path(str(report_cfg))
        if not report_path.is_absolute():
            report_path = PROJECT_ROOT / report_path
        if report_path.is_dir():
            report_path = report_path / "phase_b_paper_trading_report.json"
        if not report_path.exists():
            raise FileNotFoundError(f"Phase-B paper report does not exist: {report_path}")
        return report_path

    root_cfg = input_cfg.get("phase_b_root", "runs/paper_trading")
    root = Path(str(root_cfg))
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    candidates = sorted(root.glob("*/phase_b_paper_trading_report.json"))
    if not candidates:
        raise FileNotFoundError(f"No phase_b_paper_trading_report.json found under: {root}")
    return candidates[-1]


def _resolve_optional_lean_result_path(input_cfg: dict[str, Any]) -> Path | None:
    lean_cfg = input_cfg.get("lean_result_json")
    if not lean_cfg:
        return None
    lean_path = Path(str(lean_cfg))
    if not lean_path.is_absolute():
        lean_path = PROJECT_ROOT / lean_path
    if not lean_path.exists():
        raise FileNotFoundError(f"LEAN result JSON does not exist: {lean_path}")
    return lean_path


def _resolve_artifact_path(raw_path: Any, *, base_dir: Path, label: str) -> Path:
    if raw_path is None:
        raise ValueError(f"Artifact path is missing for {label}.")
    artifact_path = Path(str(raw_path))
    if not artifact_path.is_absolute():
        artifact_path = base_dir / artifact_path
    if not artifact_path.exists():
        raise FileNotFoundError(f"Artifact for {label} does not exist: {artifact_path}")
    return artifact_path


def _parse_lean_point_timestamp(raw_x: Any) -> pd.Timestamp | None:
    try:
        value = float(raw_x)
    except (TypeError, ValueError):
        return None

    abs_value = abs(value)
    unit = "s"
    if abs_value > 1e14:
        unit = "ns"
    elif abs_value > 1e11:
        unit = "ms"

    try:
        ts = pd.to_datetime(value, unit=unit, utc=True)
    except Exception:
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts.normalize()


def _extract_lean_series_dataframe(
    charts: dict[str, Any],
    *,
    chart_candidates: tuple[str, ...],
    series_candidates: tuple[str, ...],
) -> pd.DataFrame:
    chart_lookup = {str(key).strip().lower(): value for key, value in charts.items()}
    values: list[Any] = []

    for chart_name in chart_candidates:
        chart_obj = chart_lookup.get(chart_name.lower())
        if not isinstance(chart_obj, dict):
            continue
        series_obj = chart_obj.get("Series", chart_obj.get("series", {}))
        if not isinstance(series_obj, dict):
            continue
        series_lookup = {str(key).strip().lower(): value for key, value in series_obj.items()}
        for series_name in series_candidates:
            candidate = series_lookup.get(series_name.lower())
            if not isinstance(candidate, dict):
                continue
            points = candidate.get("Values", candidate.get("values", []))
            if isinstance(points, list) and points:
                values = points
                break
        if values:
            break

    rows: list[dict[str, Any]] = []
    for point in values:
        if isinstance(point, (list, tuple)):
            if not point:
                continue
            ts = _parse_lean_point_timestamp(point[0])
            if ts is None:
                continue
            raw_y = point[-1] if len(point) > 1 else None
            try:
                value = float(raw_y)
            except (TypeError, ValueError):
                continue
            rows.append({"date": ts, "value": value})
            continue
        if not isinstance(point, dict):
            continue
        raw_x = point.get("x", point.get("X"))
        ts = _parse_lean_point_timestamp(raw_x)
        if ts is None:
            continue
        raw_y = point.get("y", point.get("Y"))
        if raw_y is None:
            raw_y = point.get("close", point.get("Close"))
        if raw_y is None:
            raw_y = point.get("value", point.get("Value"))
        try:
            value = float(raw_y)
        except (TypeError, ValueError):
            continue
        rows.append({"date": ts, "value": value})

    if not rows:
        return pd.DataFrame(columns=["date", "value"])
    frame = pd.DataFrame(rows)
    frame = frame.sort_values("date", kind="mergesort")
    frame = frame.groupby("date", as_index=False)["value"].last()
    return frame.reset_index(drop=True)


def parse_lean_chart_series(result_payload: dict[str, Any]) -> dict[str, pd.DataFrame]:
    charts_raw = result_payload.get("Charts", result_payload.get("charts", {}))
    if not isinstance(charts_raw, dict):
        empty = pd.DataFrame(columns=["date", "value"])
        return {"strategy": empty.copy(), "benchmark": empty.copy()}

    strategy_series = _extract_lean_series_dataframe(
        charts_raw,
        chart_candidates=("Strategy Equity", "Equity", "Portfolio Equity"),
        series_candidates=("Equity", "Strategy Equity", "Performance"),
    )
    benchmark_series = _extract_lean_series_dataframe(
        charts_raw,
        chart_candidates=("Benchmark",),
        series_candidates=("Benchmark", "Benchmark Performance"),
    )
    return {
        "strategy": strategy_series,
        "benchmark": benchmark_series,
    }


def _slice_period_frame(curve_df: pd.DataFrame, token: Any) -> tuple[str, pd.DataFrame]:
    if isinstance(token, (int, np.integer)):
        window = max(int(token), 1)
        label = f"{window}D"
        return label, curve_df.iloc[max(0, len(curve_df) - window) :].copy()

    normalized = str(token).strip().upper()
    if normalized == "ALL":
        return "ALL", curve_df.copy()

    end_date = pd.Timestamp(curve_df["date"].iloc[-1])
    if normalized == "YTD":
        start_date = pd.Timestamp(year=end_date.year, month=1, day=1)
    elif normalized == "QTD":
        quarter_month = ((end_date.month - 1) // 3) * 3 + 1
        start_date = pd.Timestamp(year=end_date.year, month=quarter_month, day=1)
    elif normalized == "MTD":
        start_date = pd.Timestamp(year=end_date.year, month=end_date.month, day=1)
    else:
        raise ValueError(f"Unsupported period token: {token!r}")

    sliced = curve_df[curve_df["date"] >= start_date].copy()
    if sliced.empty:
        sliced = curve_df.copy()
    return normalized, sliced


def build_period_return_comparison(
    curve_df: pd.DataFrame,
    *,
    periods: list[Any] | tuple[Any, ...],
) -> list[dict[str, Any]]:
    if curve_df.empty:
        return []
    required = {"date", "strategy_index", "benchmark_index"}
    missing = sorted(required.difference(curve_df.columns))
    if missing:
        raise ValueError(f"Curve frame is missing required columns: {', '.join(missing)}")

    base = curve_df.copy()
    base["date"] = pd.to_datetime(base["date"]).dt.normalize()
    base = base.sort_values("date", kind="mergesort").drop_duplicates("date", keep="last")
    base = base.reset_index(drop=True)

    period_tokens: list[Any] = list(periods) if periods else [5, 20, 60, "YTD", "ALL"]
    rows: list[dict[str, Any]] = []
    for token in period_tokens:
        label, sliced = _slice_period_frame(base, token)
        if sliced.empty:
            continue

        strategy_start = float(sliced["strategy_index"].iloc[0])
        strategy_end = float(sliced["strategy_index"].iloc[-1])
        benchmark_start = float(sliced["benchmark_index"].iloc[0])
        benchmark_end = float(sliced["benchmark_index"].iloc[-1])

        strategy_return = strategy_end / max(strategy_start, 1e-12) - 1.0
        benchmark_return = benchmark_end / max(benchmark_start, 1e-12) - 1.0
        rows.append(
            {
                "period": label,
                "start_date": str(pd.Timestamp(sliced["date"].iloc[0]).date()),
                "end_date": str(pd.Timestamp(sliced["date"].iloc[-1]).date()),
                "n_obs": int(len(sliced)),
                "strategy_return": float(strategy_return),
                "benchmark_return": float(benchmark_return),
                "excess_return": float(strategy_return - benchmark_return),
            },
        )
    return rows


def _prepare_ledger_frame(ledger_df: pd.DataFrame) -> pd.DataFrame:
    from src.metrics import normalize_ledger_frame

    return normalize_ledger_frame(ledger_df)


def _read_ledger_artifact(path: Path) -> pd.DataFrame:
    from src.metrics import read_ledger

    return read_ledger(path)


def _escape_svg_text(value: str) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _write_line_chart_svg(
    *,
    path: Path,
    title: str,
    x_labels: list[str],
    series_payload: list[tuple[str, np.ndarray, str]],
) -> None:
    width = 980
    height = 520
    margin_left = 80
    margin_right = 24
    margin_top = 56
    margin_bottom = 64

    plot_left = float(margin_left)
    plot_right = float(width - margin_right)
    plot_top = float(margin_top)
    plot_bottom = float(height - margin_bottom)
    plot_width = max(plot_right - plot_left, 1.0)
    plot_height = max(plot_bottom - plot_top, 1.0)

    all_values: list[float] = []
    sanitized_series: list[tuple[str, np.ndarray, str]] = []
    for name, raw_values, color in series_payload:
        values = np.asarray(raw_values, dtype=np.float64)
        if values.size == 0:
            continue
        valid_values = values[np.isfinite(values)]
        if valid_values.size == 0:
            continue
        all_values.extend(valid_values.tolist())
        sanitized_series.append((name, values, color))

    if not sanitized_series:
        raise ValueError("Cannot draw line chart without valid series.")

    y_min = float(min(all_values))
    y_max = float(max(all_values))
    if abs(y_max - y_min) < 1e-12:
        y_min -= 0.5
        y_max += 0.5
    if y_min > 0.0:
        y_min = 0.0

    n_points = max(max(values.size for _, values, _ in sanitized_series), 1)

    def to_x(index: int) -> float:
        if n_points <= 1:
            return plot_left + plot_width / 2.0
        ratio = float(index) / float(n_points - 1)
        return plot_left + ratio * plot_width

    def to_y(value: float) -> float:
        ratio = (float(value) - y_min) / (y_max - y_min)
        return plot_bottom - ratio * plot_height

    grid_lines: list[str] = []
    for idx in range(6):
        frac = idx / 5.0
        y_val = y_min + (y_max - y_min) * frac
        y = to_y(y_val)
        grid_lines.append(
            f'<line x1="{plot_left:.2f}" y1="{y:.2f}" x2="{plot_right:.2f}" y2="{y:.2f}" '
            'stroke="#d7dde5" stroke-width="1" />',
        )
        grid_lines.append(
            f'<text x="{plot_left - 8:.2f}" y="{y + 4:.2f}" text-anchor="end" '
            'font-size="11" fill="#374151">'
            f"{y_val:.2f}</text>",
        )

    line_paths: list[str] = []
    for idx, (name, values, color) in enumerate(sanitized_series):
        coords = [f"{to_x(i):.2f},{to_y(v):.2f}" for i, v in enumerate(values)]
        line_paths.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(coords)}" />',
        )
        legend_y = plot_top + 16.0 + idx * 18.0
        line_paths.append(
            f'<line x1="{plot_left + 8:.2f}" y1="{legend_y:.2f}" x2="{plot_left + 30:.2f}" '
            f'y2="{legend_y:.2f}" stroke="{color}" stroke-width="2.5" />',
        )
        line_paths.append(
            f'<text x="{plot_left + 36:.2f}" y="{legend_y + 4:.2f}" font-size="12" fill="#111827">'
            f"{_escape_svg_text(name)}</text>",
        )

    x_tick_specs = [
        (0, x_labels[0] if x_labels else ""),
        (max((n_points - 1) // 2, 0), x_labels[max((len(x_labels) - 1) // 2, 0)] if x_labels else ""),
        (n_points - 1, x_labels[-1] if x_labels else ""),
    ]
    x_ticks: list[str] = []
    for x_idx, label in x_tick_specs:
        x = to_x(x_idx)
        x_ticks.append(
            f'<line x1="{x:.2f}" y1="{plot_bottom:.2f}" x2="{x:.2f}" y2="{plot_bottom + 6:.2f}" '
            'stroke="#9ca3af" stroke-width="1" />',
        )
        x_ticks.append(
            f'<text x="{x:.2f}" y="{plot_bottom + 22:.2f}" text-anchor="middle" '
            'font-size="11" fill="#374151">'
            f"{_escape_svg_text(label)}</text>",
        )

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" />',
        f'<text x="{width / 2:.2f}" y="30" text-anchor="middle" font-size="18" fill="#111827">'
        f"{_escape_svg_text(title)}</text>",
        f'<line x1="{plot_left:.2f}" y1="{plot_top:.2f}" x2="{plot_left:.2f}" y2="{plot_bottom:.2f}" '
        'stroke="#111827" stroke-width="1.2" />',
        f'<line x1="{plot_left:.2f}" y1="{plot_bottom:.2f}" x2="{plot_right:.2f}" y2="{plot_bottom:.2f}" '
        'stroke="#111827" stroke-width="1.2" />',
        *grid_lines,
        *line_paths,
        *x_ticks,
        '</svg>',
    ]
    path.write_text("\n".join(svg_parts) + "\n", encoding="utf-8")


def _write_grouped_bar_chart_svg(
    *,
    path: Path,
    title: str,
    labels: list[str],
    strategy_values: np.ndarray,
    benchmark_values: np.ndarray,
) -> None:
    width = 980
    height = 520
    margin_left = 90
    margin_right = 24
    margin_top = 56
    margin_bottom = 80

    plot_left = float(margin_left)
    plot_right = float(width - margin_right)
    plot_top = float(margin_top)
    plot_bottom = float(height - margin_bottom)
    plot_width = max(plot_right - plot_left, 1.0)
    plot_height = max(plot_bottom - plot_top, 1.0)

    strategy_values = np.asarray(strategy_values, dtype=np.float64)
    benchmark_values = np.asarray(benchmark_values, dtype=np.float64)
    if strategy_values.size == 0 or benchmark_values.size == 0:
        raise ValueError("Bar chart requires at least one value in each series.")

    all_values = np.concatenate([strategy_values, benchmark_values, np.array([0.0], dtype=np.float64)])
    y_min = float(np.nanmin(all_values))
    y_max = float(np.nanmax(all_values))
    if abs(y_max - y_min) < 1e-12:
        y_min -= 1.0
        y_max += 1.0

    def to_y(value: float) -> float:
        ratio = (float(value) - y_min) / (y_max - y_min)
        return plot_bottom - ratio * plot_height

    zero_y = to_y(0.0)
    n = max(len(labels), 1)
    group_width = plot_width / n
    bar_width = group_width * 0.28

    bars: list[str] = []
    for idx, label in enumerate(labels):
        center_x = plot_left + group_width * (idx + 0.5)
        s_val = float(strategy_values[idx])
        b_val = float(benchmark_values[idx])

        s_top = to_y(max(s_val, 0.0))
        s_bottom = to_y(min(s_val, 0.0))
        b_top = to_y(max(b_val, 0.0))
        b_bottom = to_y(min(b_val, 0.0))

        bars.append(
            f'<rect x="{center_x - bar_width - 2:.2f}" y="{s_top:.2f}" width="{bar_width:.2f}" '
            f'height="{max(s_bottom - s_top, 1.0):.2f}" fill="#1f77b4" />',
        )
        bars.append(
            f'<rect x="{center_x + 2:.2f}" y="{b_top:.2f}" width="{bar_width:.2f}" '
            f'height="{max(b_bottom - b_top, 1.0):.2f}" fill="#ff7f0e" />',
        )
        bars.append(
            f'<text x="{center_x:.2f}" y="{plot_bottom + 20:.2f}" text-anchor="middle" '
            'font-size="11" fill="#374151">'
            f"{_escape_svg_text(label)}</text>",
        )

    grid: list[str] = []
    for idx in range(6):
        frac = idx / 5.0
        y_val = y_min + (y_max - y_min) * frac
        y = to_y(y_val)
        grid.append(
            f'<line x1="{plot_left:.2f}" y1="{y:.2f}" x2="{plot_right:.2f}" y2="{y:.2f}" '
            'stroke="#d7dde5" stroke-width="1" />',
        )
        grid.append(
            f'<text x="{plot_left - 10:.2f}" y="{y + 4:.2f}" text-anchor="end" '
            'font-size="11" fill="#374151">'
            f"{y_val:.2f}%</text>",
        )

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" />',
        f'<text x="{width / 2:.2f}" y="30" text-anchor="middle" font-size="18" fill="#111827">'
        f"{_escape_svg_text(title)}</text>",
        f'<line x1="{plot_left:.2f}" y1="{plot_top:.2f}" x2="{plot_left:.2f}" y2="{plot_bottom:.2f}" '
        'stroke="#111827" stroke-width="1.2" />',
        f'<line x1="{plot_left:.2f}" y1="{zero_y:.2f}" x2="{plot_right:.2f}" y2="{zero_y:.2f}" '
        'stroke="#111827" stroke-width="1.2" />',
        *grid,
        *bars,
        f'<rect x="{plot_left + 8:.2f}" y="{plot_top + 8:.2f}" width="10" height="10" fill="#1f77b4" />',
        f'<text x="{plot_left + 24:.2f}" y="{plot_top + 17:.2f}" font-size="12" fill="#111827">Strategy</text>',
        f'<rect x="{plot_left + 102:.2f}" y="{plot_top + 8:.2f}" width="10" height="10" fill="#ff7f0e" />',
        f'<text x="{plot_left + 118:.2f}" y="{plot_top + 17:.2f}" font-size="12" fill="#111827">Benchmark</text>',
        '</svg>',
    ]
    path.write_text("\n".join(svg_parts) + "\n", encoding="utf-8")


def _compute_max_drawdown(nav_series: np.ndarray) -> float:
    series = np.asarray(nav_series, dtype=np.float64)
    if series.size == 0:
        return 0.0
    running_max = np.maximum.accumulate(series)
    running_max = np.maximum(running_max, 1e-12)
    drawdown = 1.0 - (series / running_max)
    return float(np.nanmax(np.clip(drawdown, 0.0, 1.0)))


def _sanitize_track_token(value: str) -> str:
    sanitized = "".join(ch if ch.isalnum() else "_" for ch in str(value))
    sanitized = sanitized.strip("_")
    return sanitized or "track"


def _write_phase4_target_weights_csv(
    *,
    path: Path,
    local_steps: list[Any],
    tickers: list[str],
) -> None:
    rows: list[dict[str, Any]] = []
    for record in local_steps:
        for idx, ticker in enumerate(tickers):
            rows.append(
                {
                    "step": int(record.step),
                    "date": str(record.date),
                    "ticker": str(ticker),
                    "target_weight": float(np.asarray(record.w_target, dtype=np.float64)[idx]),
                },
            )
        rows.append(
            {
                "step": int(record.step),
                "date": str(record.date),
                "ticker": "CASH",
                "target_weight": float(np.asarray(record.w_target, dtype=np.float64)[-1]),
            },
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def _build_phase4_weights_replay_algorithm_source() -> str:
    return (
        "from AlgorithmImports import *\n"
        "import csv\n"
        "import math\n"
        "from datetime import datetime\n"
        "\n"
        "\n"
        "class Phase4WeightsReplayAlgorithm(QCAlgorithm):\n"
        "    def initialize(self):\n"
        "        start_raw = str(self.get_parameter('start_date')).strip()\n"
        "        end_raw = str(self.get_parameter('end_date')).strip()\n"
        "        if not start_raw or not end_raw:\n"
        "            raise ValueError('start_date/end_date parameters are required')\n"
        "        start_parts = [int(x) for x in start_raw.split('-')]\n"
        "        end_parts = [int(x) for x in end_raw.split('-')]\n"
        "        self.set_start_date(start_parts[0], start_parts[1], start_parts[2])\n"
        "        self.set_end_date(end_parts[0], end_parts[1], end_parts[2])\n"
        "\n"
        "        initial_cash_raw = str(self.get_parameter('initial_cash')).strip()\n"
        "        initial_cash = float(initial_cash_raw) if initial_cash_raw else 100000.0\n"
        "        self.set_cash(initial_cash)\n"
        "\n"
        "        benchmark = str(self.get_parameter('benchmark')).strip().upper()\n"
        "        if benchmark:\n"
        "            self.set_benchmark(benchmark)\n"
        "\n"
        "        tickers_csv = str(self.get_parameter('tickers')).strip()\n"
        "        tickers = [token.strip().upper() for token in tickers_csv.split(',') if token.strip()]\n"
        "        if not tickers:\n"
        "            raise ValueError('No tickers were provided in tickers parameter')\n"
        "\n"
        "        self._symbols = {}\n"
        "        for ticker in tickers:\n"
        "            security = self.add_equity(\n"
        "                ticker,\n"
        "                Resolution.DAILY,\n"
        "                data_normalization_mode=DataNormalizationMode.RAW,\n"
        "            )\n"
        "            self._symbols[ticker] = security.symbol\n"
        "\n"
        "        self._weights_by_date = {}\n"
        "        weights_path = str(self.get_parameter('weights_path')).strip()\n"
        "        if not weights_path:\n"
        "            raise ValueError('weights_path parameter is required')\n"
        "\n"
        "        with open(weights_path, 'r', newline='') as csv_file:\n"
        "            reader = csv.DictReader(csv_file)\n"
        "            for row in reader:\n"
        "                ticker = str(row.get('ticker', '')).strip().upper()\n"
        "                if not ticker or ticker == 'CASH':\n"
        "                    continue\n"
        "                date_raw = str(row.get('date', '')).strip()\n"
        "                if not date_raw:\n"
        "                    continue\n"
        "                try:\n"
        "                    date_key = datetime.strptime(date_raw, '%Y-%m-%d').date()\n"
        "                except Exception:\n"
        "                    continue\n"
        "                try:\n"
        "                    weight = float(row.get('target_weight', row.get('w_target', '0')))\n"
        "                except Exception:\n"
        "                    weight = 0.0\n"
        "                if not math.isfinite(weight):\n"
        "                    weight = 0.0\n"
        "                if date_key not in self._weights_by_date:\n"
        "                    self._weights_by_date[date_key] = {}\n"
        "                self._weights_by_date[date_key][ticker] = weight\n"
        "\n"
        "        self._last_rebalance_date = None\n"
        "\n"
        "    def on_data(self, slice):\n"
        "        current_date = self.time.date()\n"
        "        if current_date == self._last_rebalance_date:\n"
        "            return\n"
        "        weights = self._weights_by_date.get(current_date)\n"
        "        if weights is None:\n"
        "            return\n"
        "        self._last_rebalance_date = current_date\n"
        "\n"
        "        targets = []\n"
        "        for ticker, symbol in self._symbols.items():\n"
        "            security = self.Securities[symbol]\n"
        "            if (not security.HasData) or (security.Price is None) or (security.Price <= 0):\n"
        "                continue\n"
        "            weight = float(weights.get(ticker, 0.0))\n"
        "            targets.append(PortfolioTarget(symbol, weight))\n"
        "        if targets:\n"
        "            self.set_holdings(targets, liquidate_existing_holdings=True)\n"
    )


def _resolve_lean_results_dir(
    *,
    runtime_state: dict[str, Any],
    track_dir: Path,
) -> Path:
    explicit_results_dir = runtime_state.get("results_dir")
    if explicit_results_dir:
        results_dir = Path(str(explicit_results_dir))
    else:
        results_dir = track_dir / "lean_launcher_results"
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def _resolve_lean_data_dir(
    *,
    runtime_state: dict[str, Any],
    lean_cfg: dict[str, Any],
) -> Path:
    explicit_data_dir = lean_cfg.get("data_dir")
    if explicit_data_dir:
        data_dir = Path(str(explicit_data_dir))
        if not data_dir.is_absolute():
            data_dir = PROJECT_ROOT / data_dir
        return data_dir
    lean_root = Path(str(runtime_state["lean_root"]))
    return lean_root / "Data"


def _build_phase4_lean_launcher_config_payload(
    *,
    algorithm_id: str,
    algorithm_path: Path,
    data_dir: Path,
    results_dir: Path,
    weights_path: Path,
    tickers: list[str],
    start_date: str,
    end_date: str,
    initial_cash: float,
    benchmark: str,
    python_venv: str | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "environment": "backtesting",
        "algorithm-type-name": "Phase4WeightsReplayAlgorithm",
        "algorithm-language": "Python",
        "algorithm-location": str(algorithm_path),
        "algorithm-id": algorithm_id,
        "backtest-name": algorithm_id,
        "results-destination-folder": str(results_dir),
        "data-folder": str(data_dir),
        "log-handler": "QuantConnect.Logging.CompositeLogHandler",
        "messaging-handler": "QuantConnect.Messaging.Messaging",
        "job-queue-handler": "QuantConnect.Queues.JobQueue",
        "api-handler": "QuantConnect.Api.Api",
        "map-file-provider": "QuantConnect.Data.Auxiliary.LocalDiskMapFileProvider",
        "factor-file-provider": "QuantConnect.Data.Auxiliary.LocalDiskFactorFileProvider",
        "data-provider": "QuantConnect.Lean.Engine.DataFeeds.DefaultDataProvider",
        "data-channel-provider": "DataChannelProvider",
        "object-store": "QuantConnect.Lean.Engine.Storage.LocalObjectStore",
        "data-aggregator": "QuantConnect.Lean.Engine.DataFeeds.AggregationManager",
        "python-additional-paths": [str(PROJECT_ROOT)],
        "parameters": {
            "weights_path": str(weights_path),
            "tickers": ",".join(tickers),
            "start_date": str(start_date),
            "end_date": str(end_date),
            "initial_cash": f"{float(initial_cash):.6f}",
            "benchmark": str(benchmark),
        },
        "environments": {
            "backtesting": {
                "live-mode": False,
                "setup-handler": "QuantConnect.Lean.Engine.Setup.BacktestingSetupHandler",
                "result-handler": "QuantConnect.Lean.Engine.Results.BacktestingResultHandler",
                "data-feed-handler": "QuantConnect.Lean.Engine.DataFeeds.FileSystemDataFeed",
                "real-time-handler": "QuantConnect.Lean.Engine.RealTime.BacktestingRealTimeHandler",
                "history-provider": [
                    "QuantConnect.Lean.Engine.HistoricalData.SubscriptionDataReaderHistoryProvider",
                ],
                "transaction-handler": "QuantConnect.Lean.Engine.TransactionHandlers.BacktestingTransactionHandler",
            },
        },
    }
    if python_venv:
        payload["python-venv"] = python_venv
    return payload


def _load_lean_result_payload(
    *,
    results_dir: Path,
    algorithm_id: str,
) -> tuple[Path, dict[str, Any]]:
    expected = results_dir / f"{algorithm_id}.json"
    candidates: list[Path] = []
    if expected.exists():
        candidates.append(expected)
    candidates.extend(
        sorted(
            [path for path in results_dir.glob("*.json") if path not in candidates],
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        ),
    )
    for candidate in candidates:
        try:
            with candidate.open("r", encoding="utf-8") as fp:
                payload = json.load(fp) or {}
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        charts = payload.get("Charts", payload.get("charts"))
        if isinstance(charts, dict) and charts:
            return candidate, payload
    raise RuntimeError(
        "LEAN launcher completed but no usable result JSON with charts was found under "
        f"{results_dir}.",
    )


def _load_lean_order_events(
    *,
    results_dir: Path,
    algorithm_id: str,
) -> list[dict[str, Any]]:
    expected = results_dir / f"{algorithm_id}-order-events.json"
    candidates: list[Path] = []
    if expected.exists():
        candidates.append(expected)
    candidates.extend(
        sorted(
            [path for path in results_dir.glob("*-order-events.json") if path not in candidates],
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        ),
    )
    for candidate in candidates:
        try:
            with candidate.open("r", encoding="utf-8") as fp:
                payload = json.load(fp) or []
        except Exception:
            continue
        if isinstance(payload, list):
            return payload
    return []


def _summarize_lean_order_events(
    order_events: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for event in order_events:
        if not isinstance(event, dict):
            continue
        try:
            fill_qty = float(event.get("fillQuantity", 0.0))
        except (TypeError, ValueError):
            fill_qty = 0.0
        try:
            fill_price = float(event.get("fillPrice", 0.0))
        except (TypeError, ValueError):
            fill_price = 0.0
        if fill_qty == 0.0 or fill_price <= 0.0:
            continue

        notional = abs(fill_qty * fill_price)
        if notional <= 0.0:
            continue

        fee_raw = event.get("orderFeeAmount", 0.0)
        try:
            fee = float(fee_raw)
        except (TypeError, ValueError):
            fee = 0.0

        ts = _parse_lean_point_timestamp(event.get("time"))
        if ts is None:
            continue
        date_key = str(pd.Timestamp(ts).date())
        bucket = summary.setdefault(date_key, {"turnover_dollar": 0.0, "fees_dollar": 0.0})
        bucket["turnover_dollar"] += float(notional)
        bucket["fees_dollar"] += float(abs(fee))
    return summary


def _build_lean_rows_from_result_payload(
    *,
    local_steps: list[Any],
    result_payload: dict[str, Any],
    initial_cash: float,
    order_event_summary: dict[str, dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    parsed = parse_lean_chart_series(result_payload)
    strategy_series = parsed["strategy"].copy()
    if strategy_series.empty:
        raise RuntimeError("LEAN result JSON does not contain Strategy Equity chart data.")

    strategy_series["date"] = pd.to_datetime(strategy_series["date"]).dt.normalize()
    strategy_series["date"] = strategy_series["date"].astype("datetime64[ns]")
    strategy_series = (
        strategy_series.sort_values("date", kind="mergesort")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    strategy_series = strategy_series.rename(columns={"value": "nav_after_trade"})
    strategy_series["nav_after_trade"] = strategy_series["nav_after_trade"].astype(float)

    local_dates = pd.DataFrame(
        {
            "date": pd.to_datetime([str(step.date) for step in local_steps]),
        },
    )
    local_dates["date"] = local_dates["date"].dt.normalize().astype("datetime64[ns]")
    local_dates = local_dates.sort_values("date", kind="mergesort")
    aligned = pd.merge_asof(
        local_dates,
        strategy_series[["date", "nav_after_trade"]].sort_values("date", kind="mergesort"),
        on="date",
        direction="backward",
    )
    aligned["nav_after_trade"] = aligned["nav_after_trade"].ffill().bfill()
    if aligned["nav_after_trade"].isna().any():
        raise RuntimeError(
            "LEAN strategy equity cannot be aligned to local ledger dates for Phase4 tracking.",
        )

    nav_values = aligned["nav_after_trade"].to_numpy(dtype=np.float64)
    if nav_values.size != len(local_steps):
        raise RuntimeError("LEAN/local alignment produced mismatched number of rows.")

    lean_rows: list[dict[str, Any]] = []
    prev_nav = float(initial_cash)
    order_summary = order_event_summary or {}
    for record, nav_after in zip(local_steps, nav_values):
        nav_after_value = float(nav_after)
        date_key = str(record.date)
        date_summary = order_summary.get(date_key, {})
        lean_rows.append(
            {
                "step": int(record.step),
                "date": str(record.date),
                "nav_before_trade": float(prev_nav),
                "nav_after_trade": nav_after_value,
                "turnover_dollar": float(date_summary.get("turnover_dollar", 0.0)),
                "fees_dollar": float(date_summary.get("fees_dollar", 0.0)),
                "w_hard": np.asarray(record.w_hard, dtype=np.float64),
            },
        )
        prev_nav = nav_after_value
    return lean_rows


def _run_true_lean_launcher_backtest(
    *,
    track_id: str,
    track_dir: Path,
    runtime_state: dict[str, Any],
    lean_cfg: dict[str, Any],
    local_steps: list[Any],
    tickers: list[str],
    initial_cash: float,
) -> tuple[list[dict[str, Any]], Path]:
    launcher_dll = Path(str(runtime_state["launcher_dll"]))
    launcher_dir = launcher_dll.parent
    dotnet_exec = str(runtime_state.get("dotnet_path") or "dotnet")

    results_dir = _resolve_lean_results_dir(runtime_state=runtime_state, track_dir=track_dir)
    data_dir = _resolve_lean_data_dir(runtime_state=runtime_state, lean_cfg=lean_cfg)
    if not data_dir.exists():
        raise FileNotFoundError(f"LEAN data directory does not exist: {data_dir}")

    weights_path = track_dir / "lean_target_weights.csv"
    _write_phase4_target_weights_csv(
        path=weights_path,
        local_steps=local_steps,
        tickers=tickers,
    )

    algorithm_path = track_dir / "phase4_weights_replay_algorithm.py"
    algorithm_path.write_text(_build_phase4_weights_replay_algorithm_source(), encoding="utf-8")

    run_token = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    algorithm_id = f"{_sanitize_track_token(track_id)}_{run_token}"
    benchmark = str(lean_cfg.get("benchmark", "SPY")).strip().upper()
    if not benchmark:
        benchmark = "SPY"
    python_venv_raw = lean_cfg.get("python_venv")
    python_venv = None if python_venv_raw is None else str(python_venv_raw).strip()
    start_date = str(local_steps[0].date)
    end_date = str(local_steps[-1].date)

    launcher_cfg_path = track_dir / "lean_launcher_config.json"
    launcher_payload = _build_phase4_lean_launcher_config_payload(
        algorithm_id=algorithm_id,
        algorithm_path=algorithm_path,
        data_dir=data_dir,
        results_dir=results_dir,
        weights_path=weights_path,
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        initial_cash=float(initial_cash),
        benchmark=benchmark,
        python_venv=python_venv,
    )
    with launcher_cfg_path.open("w", encoding="utf-8") as fp:
        json.dump(launcher_payload, fp, ensure_ascii=True, indent=2)

    timeout_seconds = int(lean_cfg.get("launcher_timeout_seconds", 1800))
    cmd = [
        dotnet_exec,
        str(launcher_dll),
        "--config",
        str(launcher_cfg_path),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(launcher_dir),
        capture_output=True,
        text=True,
        check=False,
        timeout=max(timeout_seconds, 1),
    )
    if proc.returncode != 0:
        stdout_tail = "\n".join(str(proc.stdout or "").splitlines()[-40:])
        stderr_tail = "\n".join(str(proc.stderr or "").splitlines()[-40:])
        try:
            lean_result_path, result_payload = _load_lean_result_payload(
                results_dir=results_dir,
                algorithm_id=algorithm_id,
            )
        except Exception as exc:
            raise RuntimeError(
                "LEAN launcher failed for Phase4 REAL "
                f"(track_id={track_id}, returncode={proc.returncode}). "
                f"stdout_tail={stdout_tail!r} stderr_tail={stderr_tail!r} config={launcher_cfg_path}",
            ) from exc

        print(
            "LEAN launcher returned non-zero exit code but produced results; "
            f"returncode={proc.returncode} track_id={track_id} result={lean_result_path}",
        )
        order_events = _load_lean_order_events(results_dir=results_dir, algorithm_id=algorithm_id)
        order_summary = _summarize_lean_order_events(order_events)
        lean_rows = _build_lean_rows_from_result_payload(
            local_steps=local_steps,
            result_payload=result_payload,
            initial_cash=float(initial_cash),
            order_event_summary=order_summary,
        )
        return lean_rows, lean_result_path

    lean_result_path, result_payload = _load_lean_result_payload(
        results_dir=results_dir,
        algorithm_id=algorithm_id,
    )
    order_events = _load_lean_order_events(results_dir=results_dir, algorithm_id=algorithm_id)
    order_summary = _summarize_lean_order_events(order_events)
    lean_rows = _build_lean_rows_from_result_payload(
        local_steps=local_steps,
        result_payload=result_payload,
        initial_cash=float(initial_cash),
        order_event_summary=order_summary,
    )
    return lean_rows, lean_result_path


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
    from src.backtest.quantconnect import (
        LedgerStep,
        compute_tracking_metrics,
        export_reconciliation_artifacts,
        replay_lean_ledger,
    )
    from src.envs import StockEnv

    env = StockEnv(**env_kwargs)
    try:
        policy, checkpoint_path = _load_phase4_track_policy(profile, env=env)
        observation, _ = env.reset(seed=int(profile["seed"]), options={"start_index": int(start_idx)})
        prev_w_hard = np.asarray(observation["w_prev"], dtype=np.float64)
        expected_action_dim = int(np.prod(env.action_space.shape))

        total_steps = int(end_idx - start_idx + 1)
        if max_steps is not None:
            total_steps = max(0, min(total_steps, int(max_steps)))

        local_steps: list[LedgerStep] = []
        returns: list[float] = []
        nav_series: list[float] = []
        turnover_ratios: list[float] = []
        attempted_orders = 0
        failed_orders = 0
        executed_orders = 0
        steps_done = 0

        while steps_done < total_steps:
            action_raw, _ = policy.predict(observation, deterministic=True)
            action = np.asarray(action_raw, dtype=np.float32).reshape(-1)
            if action.shape[0] != expected_action_dim:
                raise RuntimeError(
                    "Policy action dimension mismatch: "
                    f"expected {expected_action_dim}, got {action.shape[0]} "
                    f"(track_id={track_id}, model_id={profile.get('model_id')})",
                )
            action = np.clip(action, -1.0, 1.0).astype(np.float32)

            next_obs, reward, terminated, truncated, info = env.step(action)

            nav_before = float(info["nav_before_trade"])
            min_trade_notional = float(env.min_trade_notional)
            w_target = np.asarray(info["w_target"], dtype=np.float64)
            w_hard = np.asarray(info["w_hard"], dtype=np.float64)

            desired_notional = np.abs(w_target[:-1] - prev_w_hard[:-1]) * nav_before
            executed_notional = np.abs(w_hard[:-1] - prev_w_hard[:-1]) * nav_before
            attempt_mask = desired_notional >= min_trade_notional
            fail_mask = attempt_mask & (executed_notional + 1e-9 < desired_notional * 0.95)
            executed_mask = executed_notional >= min_trade_notional * 0.5

            attempted_orders += int(attempt_mask.sum())
            failed_orders += int(fail_mask.sum())
            executed_orders += int(executed_mask.sum())

            local_steps.append(
                LedgerStep(
                    step=steps_done,
                    date=str(pd.Timestamp(info["date"]).date()),
                    nav_before_trade=float(info["nav_before_trade"]),
                    nav_after_trade=float(info["nav"]),
                    turnover_dollar=float(info["turnover_dollar"]),
                    fees_dollar=float(info["fees_dollar"]),
                    w_target=np.asarray(info["w_target"], dtype=np.float64),
                    w_hard=np.asarray(info["w_hard"], dtype=np.float64),
                    fill_prices=np.asarray(info["fill_prices"], dtype=np.float64),
                    tradeable_mask=np.asarray(info["tradeable_mask"], dtype=bool),
                    action=np.asarray(action, dtype=np.float64),
                ),
            )

            returns.append(float(reward))
            nav_series.append(float(info["nav"]))
            turnover_ratios.append(float(info["turnover_ratio"]))

            steps_done += 1
            prev_w_hard = w_hard
            observation = next_obs
            if terminated or truncated:
                break

        if not local_steps:
            raise RuntimeError(f"Final backtest track {track_id} generated no ledger rows.")

        lean_result_path: Path | None = None
        if use_true_lean:
            if lean_cfg is None or lean_runtime_state is None:
                raise ValueError(
                    "_run_single_final_backtest_track(use_true_lean=True) requires lean_cfg and "
                    "lean_runtime_state.",
                )
            lean_rows, lean_result_path = _run_true_lean_launcher_backtest(
                track_id=track_id,
                track_dir=track_dir,
                runtime_state=lean_runtime_state,
                lean_cfg=lean_cfg,
                local_steps=local_steps,
                tickers=list(env.tickers),
                initial_cash=float(env.initial_cash),
            )
        else:
            lean_rows = replay_lean_ledger(
                local_steps,
                initial_cash=float(env.initial_cash),
                fee_schedule=fee_schedule,
                min_trade_notional=float(env.min_trade_notional),
                num_assets=int(env.num_assets),
            )
        tracking_metrics = compute_tracking_metrics(local_steps, lean_rows)
        artifacts = export_reconciliation_artifacts(
            run_dir=track_dir,
            tickers=env.tickers,
            local_steps=local_steps,
            lean_rows=lean_rows,
            metrics=tracking_metrics,
        )
        if lean_result_path is not None:
            artifacts["lean_result_json"] = str(lean_result_path)

        log_returns = np.asarray(returns, dtype=np.float64)
        n_days = max(int(len(local_steps)), 1)
        total_return = float(nav_series[-1] / max(float(env.initial_cash), 1e-12) - 1.0)
        annualized_volatility = (
            float(np.sqrt(252.0) * float(log_returns.std(ddof=1))) if log_returns.size >= 2 else 0.0
        )
        cagr = float(np.exp(float(log_returns.sum()) * (252.0 / n_days)) - 1.0)
        sharpe = _compute_val_sharpe(log_returns)
        max_drawdown = _compute_max_drawdown(np.asarray(nav_series, dtype=np.float64))
        avg_turnover_ratio = float(np.mean(turnover_ratios)) if turnover_ratios else 0.0
        avg_orders_per_day = float(executed_orders / n_days)
        execution_failure_rate = float(failed_orders / max(attempted_orders, 1))
        tracking_error_pct = float(tracking_metrics["max_abs_tracking_error_pct"])
        tracking_passed = tracking_error_pct <= float(tracking_threshold_pct)
    finally:
        env.close()

    track_report = {
        "manifest": manifest,
        "track_id": track_id,
        "profile": profile,
        "policy": {
            "loader": "PolicyLoader",
            "checkpoint_path": str(checkpoint_path),
        },
        "execution": {
            "k_live": int(env_kwargs.get("topk")) if env_kwargs.get("topk") is not None else None,
            "band_weight": float(env_kwargs.get("band_weight", 0.0)),
            "band_notional": float(env_kwargs.get("band_notional", 0.0)),
            "min_weight": float(env_kwargs.get("min_weight", 0.0)),
            "min_trade_notional": float(env_kwargs.get("min_trade_notional", 0.0)),
            "execution_mode": str(env_kwargs.get("execution_mode", "EOD")),
            "lean_backend": "lean_launcher" if use_true_lean else "proxy_ledger_replay",
        },
        "metrics": {
            "n_days": n_days,
            "total_return": total_return,
            "cagr": cagr,
            "annualized_volatility": annualized_volatility,
            "sharpe": sharpe,
            "max_drawdown": max_drawdown,
            "avg_turnover_ratio": avg_turnover_ratio,
            "avg_orders_per_day": avg_orders_per_day,
            "execution_failure_rate": execution_failure_rate,
            "attempted_orders": int(attempted_orders),
            "failed_orders": int(failed_orders),
        },
        "tracking": {
            "threshold_pct": float(tracking_threshold_pct),
            "passed": bool(tracking_passed),
            "metrics": tracking_metrics,
        },
        "artifacts": artifacts,
    }
    if use_true_lean and lean_runtime_state is not None:
        track_report["lean_runtime"] = {
            **lean_runtime_state,
            "execution_mode": "lean_launcher",
        }
    report_path = track_dir / "track_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(track_report, fp, ensure_ascii=True, indent=2)

    return FinalBacktestTrackResult(
        track_id=track_id,
        model_id=str(profile["model_id"]),
        variant=str(profile["variant"]),
        algorithm=str(profile["algorithm"]),
        seed=int(profile["seed"]),
        logit_scale=float(profile["logit_scale"]),
        cash_scale=float(profile["cash_scale"]),
        profile_topk=None if profile.get("profile_topk") is None else int(profile["profile_topk"]),
        k_live=int(env_kwargs.get("topk")) if env_kwargs.get("topk") is not None else -1,
        band_weight=float(env_kwargs.get("band_weight", 0.0)),
        band_notional=float(env_kwargs.get("band_notional", 0.0)),
        min_weight=float(env_kwargs.get("min_weight", 0.0)),
        min_trade_notional=float(env_kwargs.get("min_trade_notional", 0.0)),
        n_days=n_days,
        total_return=total_return,
        cagr=cagr,
        annualized_volatility=annualized_volatility,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        avg_turnover_ratio=avg_turnover_ratio,
        avg_orders_per_day=avg_orders_per_day,
        execution_failure_rate=execution_failure_rate,
        attempted_orders=int(attempted_orders),
        failed_orders=int(failed_orders),
        tracking_error_pct=tracking_error_pct,
        tracking_passed=bool(tracking_passed),
        report_path=report_path,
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
    from src.envs import StockEnv

    env = StockEnv(**env_kwargs)
    try:
        observation, _ = env.reset(seed=int(profile["seed"]), options={"start_index": int(start_idx)})
        prev_w_hard = np.asarray(observation["w_prev"], dtype=np.float64)

        total_steps = int(end_idx - start_idx + 1)
        if max_steps is not None:
            total_steps = max(0, min(total_steps, int(max_steps)))

        returns: list[float] = []
        nav_series: list[float] = [float(env.initial_cash)]
        attempted_orders = 0
        failed_orders = 0
        executed_orders = 0
        turnover_ratio_sum = 0.0
        nav_end = float(env.initial_cash)
        steps_done = 0

        profile_key = f"{profile['variant']}|{profile['algorithm']}|{profile['model_id']}"
        cash_bias = float(np.tanh((profile["cash_scale"] - 1.0) * 0.3))

        while steps_done < total_steps:
            action = _build_calibration_action(
                observation,
                step=steps_done,
                profile_key=profile_key,
                cash_bias=cash_bias,
            )
            observation, reward, terminated, truncated, info = env.step(action)

            nav_before = float(info["nav_before_trade"])
            min_trade_notional = float(env.min_trade_notional)
            w_target = np.asarray(info["w_target"], dtype=np.float64)
            w_hard = np.asarray(info["w_hard"], dtype=np.float64)

            desired_notional = np.abs(w_target[:-1] - prev_w_hard[:-1]) * nav_before
            executed_notional = np.abs(w_hard[:-1] - prev_w_hard[:-1]) * nav_before
            attempt_mask = desired_notional >= min_trade_notional
            fail_mask = attempt_mask & (executed_notional + 1e-9 < desired_notional * 0.95)
            executed_mask = executed_notional >= min_trade_notional * 0.5

            attempted_orders += int(attempt_mask.sum())
            failed_orders += int(fail_mask.sum())
            executed_orders += int(executed_mask.sum())

            turnover_ratio_sum += float(info["turnover_ratio"])
            returns.append(float(reward))
            nav_end = float(info["nav"])
            nav_series.append(nav_end)
            prev_w_hard = w_hard
            steps_done += 1

            if terminated or truncated:
                break

        n_days = max(steps_done, 1)
        avg_orders_per_day = float(executed_orders / n_days)
        execution_failure_rate = float(failed_orders / max(attempted_orders, 1))
        mean_turnover_ratio = float(turnover_ratio_sum / n_days)
        val_sharpe = _compute_val_sharpe(np.asarray(returns, dtype=np.float64))
        total_return = float(nav_end / max(float(env.initial_cash), 1e-12) - 1.0)
        max_drawdown = _compute_max_drawdown(np.asarray(nav_series, dtype=np.float64))
    finally:
        env.close()

    return FrictionCalibrationResult(
        model_id=str(profile["model_id"]),
        variant=str(profile["variant"]),
        algorithm=str(profile["algorithm"]),
        k_live=int(candidate.k_live),
        band_weight=float(candidate.band_weight),
        band_notional=float(candidate.band_notional),
        min_weight=float(candidate.min_weight),
        min_trade_notional=float(candidate.min_trade_notional),
        n_days=int(n_days),
        avg_orders_per_day=avg_orders_per_day,
        execution_failure_rate=execution_failure_rate,
        attempted_orders=int(attempted_orders),
        failed_orders=int(failed_orders),
        mean_turnover_ratio=mean_turnover_ratio,
        val_sharpe=val_sharpe,
        total_return=total_return,
        max_drawdown=max_drawdown,
        fold_id=str(fold_id),
    )


def run_physical_friction_calibration(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.envs import StockEnv

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)

    env_cfg = dict(config.get("env", {}))
    calib_cfg = dict(config.get("calibration", {}))
    run_cfg = dict(config.get("run", {}))
    input_cfg = dict(config.get("input", {}))

    if dry_run and bool(calib_cfg.get("dry_run_use_tiny_data", True)):
        env_cfg["use_tiny_data"] = True
        env_cfg["tiny_days"] = int(calib_cfg.get("dry_run_tiny_days", env_cfg.get("tiny_days", 120)))
        env_cfg["tiny_start_date"] = str(calib_cfg.get("dry_run_tiny_start_date", "2023-01-03"))

    start_date = _parse_calendar_date(
        calib_cfg.get("val_start_date", "2023-01-03"),
        field_name="calibration.val_start_date",
    )
    end_date = _parse_calendar_date(
        calib_cfg.get("val_end_date", "2023-12-29"),
        field_name="calibration.val_end_date",
    )
    if end_date >= pd.Timestamp("2024-01-01"):
        raise ValueError(
            "Phase 4.2 calibration must use a pre-2024 validation window; "
            f"got val_end_date={end_date.date()}",
        )

    k_live_values = [int(v) for v in calib_cfg.get("k_live_grid", [8, 10, 12, 15, 18])]
    rebalance_bands = list(
        calib_cfg.get(
            "rebalance_band_grid",
            [
                {"band_weight": 0.005, "band_notional": 25.0},
                {"band_weight": 0.01, "band_notional": 50.0},
                {"band_weight": 0.015, "band_notional": 75.0},
            ],
        ),
    )
    min_weight_values = [float(v) for v in calib_cfg.get("min_weight_grid", [0.0, 0.005, 0.01])]
    min_trade_notional_values = [
        float(v) for v in calib_cfg.get("min_trade_notional_grid", [0.0, 25.0, 50.0])
    ]
    candidates = build_friction_candidates(
        k_live_values=k_live_values,
        rebalance_bands=rebalance_bands,
        min_weight_values=min_weight_values,
        min_trade_notional_values=min_trade_notional_values,
    )
    if dry_run:
        max_candidates = max(1, int(calib_cfg.get("dry_run_max_candidates", 4)))
        candidates = candidates[:max_candidates]
    if not candidates:
        raise ValueError("No friction candidates were generated from calibration grid.")

    report_path_raw = input_cfg.get("best_models_report", "best_models/best_models_report.json")
    report_path = Path(report_path_raw)
    if not report_path.is_absolute():
        report_path = PROJECT_ROOT / report_path
    profiles = _load_calibration_model_profiles(
        report_path,
        dry_run=dry_run,
        max_models=int(calib_cfg.get("dry_run_max_models", 2)),
    )

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="friction_calibration_",
    )
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)

    probe_env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profiles[0]["logit_scale"]),
        cash_scale=float(profiles[0]["cash_scale"]),
        topk=int(candidates[0].k_live),
    )

    probe_env = StockEnv(**probe_env_kwargs)
    try:
        calendar = probe_env.calendar
        start_idx, end_idx = _resolve_eval_window_indices(
            calendar=calendar,
            start_date=start_date,
            end_date=end_date,
        )
    finally:
        probe_env.close()

    max_steps = None
    if dry_run:
        max_steps = int(calib_cfg.get("dry_run_max_steps", 40))

    results: list[FrictionCalibrationResult] = []
    try:
        for candidate in candidates:
            for profile in profiles:
                env_kwargs = _build_env_kwargs(
                    env_cfg,
                    tiny_paths,
                    fee_schedule,
                    logit_scale=float(profile["logit_scale"]),
                    cash_scale=float(profile["cash_scale"]),
                    topk=int(candidate.k_live),
                )
                env_kwargs["band_weight"] = float(candidate.band_weight)
                env_kwargs["band_notional"] = float(candidate.band_notional)
                env_kwargs["min_weight"] = float(candidate.min_weight)
                env_kwargs["min_trade_notional"] = float(candidate.min_trade_notional)

                trial = _run_single_friction_trial(
                    env_kwargs=env_kwargs,
                    profile=profile,
                    candidate=candidate,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    max_steps=max_steps,
                )
                results.append(trial)
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    objective_cfg = dict(calib_cfg.get("objective", {}))
    order_weight = float(objective_cfg.get("order_weight", 0.05))
    failure_weight = float(objective_cfg.get("failure_weight", 1.0))
    best_candidate, aggregate_results = select_friction_best_candidate(
        results,
        order_weight=order_weight,
        failure_weight=failure_weight,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/friction_calibration")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    data_version = str(run_cfg.get("data_version", "sp100_adj_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_friction_calibration",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
        start_date=start_date,
        end_date=end_date,
    )

    per_model_payload = [
        {
            "model_id": item.model_id,
            "variant": item.variant,
            "algorithm": item.algorithm,
            "k_live": item.k_live,
            "band_weight": item.band_weight,
            "band_notional": item.band_notional,
            "min_weight": item.min_weight,
            "min_trade_notional": item.min_trade_notional,
            "n_days": item.n_days,
            "avg_orders_per_day": item.avg_orders_per_day,
            "execution_failure_rate": item.execution_failure_rate,
            "attempted_orders": item.attempted_orders,
            "failed_orders": item.failed_orders,
            "mean_turnover_ratio": item.mean_turnover_ratio,
            "val_sharpe": item.val_sharpe,
            "total_return": item.total_return,
            "max_drawdown": item.max_drawdown,
            "fold_id": item.fold_id,
        }
        for item in results
    ]

    report_payload = {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "source_best_models_report": str(report_path),
        "validation_window": {
            "start_date": str(start_date.date()),
            "end_date": str(end_date.date()),
            "start_index": int(start_idx),
            "end_index": int(end_idx),
            "n_calendar_days": int(end_idx - start_idx + 1),
            "forced_max_steps": None if max_steps is None else int(max_steps),
        },
        "objective": {
            "order_weight": order_weight,
            "failure_weight": failure_weight,
            "score_formula": "score = order_weight * avg_orders_per_day + failure_weight * execution_failure_rate",
        },
        "candidate_grid_size": int(len(candidates)),
        "model_profiles": profiles,
        "best_candidate": best_candidate,
        "aggregate_results": aggregate_results,
        "per_model_results": per_model_payload,
    }

    report_file = run_dir / "friction_calibration_report.json"
    with report_file.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    pd.DataFrame(aggregate_results).to_csv(run_dir / "friction_calibration_aggregate.csv", index=False)
    pd.DataFrame(per_model_payload).to_csv(run_dir / "friction_calibration_per_model.csv", index=False)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    print(
        "FRICTION_CALIBRATION "
        f"candidates={len(candidates)} "
        f"models={len(profiles)} "
        f"best_k_live={int(best_candidate['k_live'])} "
        f"best_band_weight={float(best_candidate['band_weight']):.6f} "
        f"best_band_notional={float(best_candidate['band_notional']):.2f} "
        f"best_min_weight={float(best_candidate.get('min_weight', 0.0)):.6f} "
        f"best_min_trade_notional={float(best_candidate.get('min_trade_notional', 0.0)):.2f} "
        f"avg_orders_per_day={float(best_candidate['avg_orders_per_day']):.4f} "
        f"execution_failure_rate={float(best_candidate['execution_failure_rate']):.6f} "
        f"score={float(best_candidate['score']):.6f} "
        f"report={report_file}",
    )


def _resolve_phase4_friction_real_folds(
    calibration_cfg: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    fold_path_raw = calibration_cfg.get("cv_folds_path", "conf/exec/cv_folds.yaml")
    folds_path = _resolve_project_path(Path(str(fold_path_raw)))
    if not folds_path.exists():
        raise FileNotFoundError(f"phase4_friction_calibration_real requires folds config: {folds_path}")

    payload = _load_config(folds_path)
    folds_raw = payload.get("folds")
    if not isinstance(folds_raw, list) or not folds_raw:
        raise ValueError(f"phase4_friction_calibration_real requires non-empty folds in {folds_path}.")

    pre_2024_cutoff = pd.Timestamp("2024-01-01")
    resolved: list[dict[str, Any]] = []
    for idx, fold in enumerate(folds_raw, start=1):
        if not isinstance(fold, dict):
            raise ValueError(f"Fold entry #{idx} must be a mapping/dict.")
        fold_id = str(fold.get("fold_id", f"fold_{idx}"))
        val_start = _parse_calendar_date(fold.get("val_start"), field_name=f"{fold_id}.val_start")
        val_end = _parse_calendar_date(fold.get("val_end"), field_name=f"{fold_id}.val_end")
        if val_end < val_start:
            raise ValueError(
                f"Fold {fold_id} has val_end before val_start: "
                f"{val_start.date()} -> {val_end.date()}",
            )
        if val_end >= pre_2024_cutoff:
            raise ValueError(
                "phase4_friction_calibration_real detected validation window leakage into "
                "2024-2026 blind test range; calibration must stay strictly pre-2024. "
                f"offending fold={fold_id}, val_end={val_end.date()}",
            )
        resolved.append(
            {
                "fold_id": fold_id,
                "val_start": str(val_start.date()),
                "val_end": str(val_end.date()),
                "val_start_ts": val_start,
                "val_end_ts": val_end,
            },
        )
    return str(folds_path), resolved


def _load_friction_grid_config(
    calibration_cfg: dict[str, Any],
) -> tuple[str, list[int], list[dict[str, Any]], list[float], list[float]]:
    grid_path_raw = calibration_cfg.get("friction_grid_path", "conf/exec/friction_grid.yaml")
    grid_path = _resolve_project_path(Path(str(grid_path_raw)))
    if not grid_path.exists():
        raise FileNotFoundError(f"phase4_friction_calibration_real requires friction grid: {grid_path}")

    payload = _load_config(grid_path)
    k_live_values = [int(v) for v in payload.get("k_live_grid", [8, 10, 12, 15, 18])]
    rebalance_bands_raw = payload.get("rebalance_band_grid")
    if not isinstance(rebalance_bands_raw, list) or not rebalance_bands_raw:
        raise ValueError(f"friction grid must define non-empty rebalance_band_grid in {grid_path}.")
    min_weight_values = [float(v) for v in payload.get("min_weight_grid", [0.0, 0.005, 0.01])]
    min_trade_notional_values = [
        float(v) for v in payload.get("min_trade_notional_grid", [0.0, 25.0, 50.0])
    ]

    rebalance_bands: list[dict[str, Any]] = []
    for idx, item in enumerate(rebalance_bands_raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"rebalance_band_grid entry #{idx} in {grid_path} must be a mapping/dict.")
        rebalance_bands.append(item)
    return str(grid_path), k_live_values, rebalance_bands, min_weight_values, min_trade_notional_values


def run_phase4_friction_calibration_real(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.envs import StockEnv

    if dry_run:
        raise ValueError("phase4_friction_calibration_real forbids --dry-run; run REAL only.")

    runtime_mode = _resolve_run_mode(config, dry_run=bool(dry_run))
    if runtime_mode != "REAL":
        raise ValueError("phase4_friction_calibration_real requires run_mode=REAL and env.use_tiny_data=false.")

    seed = int(config.get("seed", 20260304))
    _set_seed(seed)

    env_cfg = dict(config.get("env", {}))
    input_cfg = dict(config.get("input", {}))
    calibration_cfg = dict(config.get("friction_calibration_real", {}))
    run_cfg = dict(config.get("run", {}))

    folds_path, fold_windows_raw = _resolve_phase4_friction_real_folds(calibration_cfg)
    (
        friction_grid_path,
        k_live_values,
        rebalance_bands,
        min_weight_values,
        min_trade_notional_values,
    ) = _load_friction_grid_config(calibration_cfg)
    candidates = build_friction_candidates(
        k_live_values=k_live_values,
        rebalance_bands=rebalance_bands,
        min_weight_values=min_weight_values,
        min_trade_notional_values=min_trade_notional_values,
    )
    if not candidates:
        raise ValueError("No friction candidates were generated from conf/exec/friction_grid.yaml.")

    report_path_raw = input_cfg.get("best_models_report", "best_models/best_models_report.json")
    report_path = Path(report_path_raw)
    if not report_path.is_absolute():
        report_path = PROJECT_ROOT / report_path
    if not report_path.exists():
        raise FileNotFoundError(f"best_models report not found: {report_path}")

    with report_path.open("r", encoding="utf-8") as fp:
        best_models_payload = json.load(fp) or {}
    source_manifest = best_models_payload.get("manifest", {})
    source_run_mode = str(source_manifest.get("run_mode", "")).strip().upper()
    if source_run_mode != "REAL":
        raise ValueError(
            "phase4_friction_calibration_real requires best_models_report manifest.run_mode=REAL; "
            f"got {source_run_mode or '<missing>'}.",
        )
    selected_models = best_models_payload.get("selected_models", [])
    if not isinstance(selected_models, list) or len(selected_models) != 4:
        raise RuntimeError(
            "phase4_friction_calibration_real requires exactly 4 selected models from best_models_report; "
            f"got {len(selected_models) if isinstance(selected_models, list) else '<invalid>'}.",
        )

    profiles = _load_calibration_model_profiles(
        report_path,
        dry_run=False,
        max_models=4,
    )
    if len(profiles) != 4:
        raise RuntimeError(
            "phase4_friction_calibration_real requires 4 calibration model profiles; "
            f"got {len(profiles)}.",
        )

    max_steps_raw = calibration_cfg.get("max_steps")
    max_steps = None if max_steps_raw is None else int(max_steps_raw)
    if max_steps is not None and max_steps <= 0:
        raise ValueError(
            f"phase4_friction_calibration_real.max_steps must be positive when set, got {max_steps}.",
        )

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="phase4_friction_calibration_real_",
    )
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)

    probe_env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profiles[0]["logit_scale"]),
        cash_scale=float(profiles[0]["cash_scale"]),
        topk=int(candidates[0].k_live),
    )

    probe_env = StockEnv(**probe_env_kwargs)
    try:
        calendar = probe_env.calendar
        fold_windows: list[dict[str, Any]] = []
        for fold in fold_windows_raw:
            start_idx, end_idx = _resolve_eval_window_indices(
                calendar=calendar,
                start_date=pd.Timestamp(fold["val_start_ts"]),
                end_date=pd.Timestamp(fold["val_end_ts"]),
            )
            resolved_start = pd.Timestamp(calendar[start_idx]).date()
            resolved_end = pd.Timestamp(calendar[end_idx]).date()
            if pd.Timestamp(resolved_end) >= pd.Timestamp("2024-01-01"):
                raise ValueError(
                    "phase4_friction_calibration_real resolved fold into 2024+ interval; "
                    "strictly forbidden for calibration. "
                    f"fold={fold['fold_id']}, resolved_end={resolved_end}",
                )
            fold_windows.append(
                {
                    "fold_id": str(fold["fold_id"]),
                    "val_start": str(resolved_start),
                    "val_end": str(resolved_end),
                    "start_index": int(start_idx),
                    "end_index": int(end_idx),
                    "n_calendar_days": int(end_idx - start_idx + 1),
                },
            )
    finally:
        probe_env.close()

    results: list[FrictionCalibrationResult] = []
    try:
        for candidate in candidates:
            for fold in fold_windows:
                for profile in profiles:
                    env_kwargs = _build_env_kwargs(
                        env_cfg,
                        tiny_paths,
                        fee_schedule,
                        logit_scale=float(profile["logit_scale"]),
                        cash_scale=float(profile["cash_scale"]),
                        topk=int(candidate.k_live),
                    )
                    env_kwargs["band_weight"] = float(candidate.band_weight)
                    env_kwargs["band_notional"] = float(candidate.band_notional)
                    env_kwargs["min_weight"] = float(candidate.min_weight)
                    env_kwargs["min_trade_notional"] = float(candidate.min_trade_notional)

                    trial = _run_single_friction_trial(
                        env_kwargs=env_kwargs,
                        profile=profile,
                        candidate=candidate,
                        start_idx=int(fold["start_index"]),
                        end_idx=int(fold["end_index"]),
                        max_steps=max_steps,
                        fold_id=str(fold["fold_id"]),
                    )
                    results.append(trial)
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    objective_cfg = dict(calibration_cfg.get("objective", {}))
    order_weight = float(objective_cfg.get("order_weight", 0.05))
    failure_weight = float(objective_cfg.get("failure_weight", 1.0))
    best_candidate, aggregate_results = select_friction_best_candidate(
        results,
        order_weight=order_weight,
        failure_weight=failure_weight,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/friction_calibration")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    start_date = min(pd.Timestamp(item["val_start"]).date() for item in fold_windows)
    end_date = max(pd.Timestamp(item["val_end"]).date() for item in fold_windows)
    data_version = str(run_cfg.get("data_version", "sp100_adj_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_friction_calibration_real",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=False,
        start_date=start_date,
        end_date=end_date,
        run_mode="REAL",
    )
    alignment_registry = _load_model_alignment_registry()

    per_trial_payload = [
        _with_report_identity(
            {
                "model_id": item.model_id,
                "variant": item.variant,
                "algorithm": item.algorithm,
                "fold_id": item.fold_id,
                "k_live": item.k_live,
                "band_weight": item.band_weight,
                "band_notional": item.band_notional,
                "min_weight": item.min_weight,
                "min_trade_notional": item.min_trade_notional,
                "n_days": item.n_days,
                "return": item.total_return,
                "sharpe": item.val_sharpe,
                "max_drawdown": item.max_drawdown,
                "turnover": item.mean_turnover_ratio,
                "exec_fail_rate": item.execution_failure_rate,
                "avg_orders_per_day": item.avg_orders_per_day,
                "attempted_orders": item.attempted_orders,
                "failed_orders": item.failed_orders,
            },
            manifest=manifest,
            algorithm=item.algorithm,
            variant=item.variant,
            alignment_registry=alignment_registry,
        )
        for item in results
    ]

    report_payload = {
        "manifest": manifest,
        "run_mode": "REAL",
        "dry_run": False,
        "report_runtime": _build_report_runtime_metadata(manifest=manifest),
        "alignment_registry_path": str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH)),
        "source_best_models_report": str(report_path),
        "source_best_models_run_mode": source_run_mode,
        "cv_folds_path": folds_path,
        "friction_grid_path": friction_grid_path,
        "validation_folds": fold_windows,
        "guardrails": {
            "strict_pre_2024_only": True,
            "max_allowed_end_date": "2023-12-31",
            "hard_error_on_2024_plus": True,
            "message": "严禁在 2024-2026 测试区间拟合，检测到越界将直接报错。",
        },
        "objective": {
            "order_weight": order_weight,
            "failure_weight": failure_weight,
            "score_formula": "score = order_weight * avg_orders_per_day + failure_weight * execution_failure_rate",
        },
        "candidate_grid_size": int(len(candidates)),
        "model_profiles": profiles,
        "best_candidate": best_candidate,
        "selected_friction_params": {
            "K_live": int(best_candidate["k_live"]),
            "rebalance_band": {
                "band_weight": float(best_candidate["band_weight"]),
                "band_notional": float(best_candidate["band_notional"]),
            },
            "execution_thresholds": {
                "min_weight": float(best_candidate.get("min_weight", 0.0)),
                "min_trade_notional": float(best_candidate.get("min_trade_notional", 0.0)),
            },
        },
        "aggregate_results": aggregate_results,
        "per_trial_results": per_trial_payload,
    }

    report_file = run_dir / "friction_report.json"
    with report_file.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    legacy_report_file = run_dir / "friction_calibration_report.json"
    with legacy_report_file.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    pd.DataFrame(aggregate_results).to_csv(run_dir / "friction_aggregate.csv", index=False)
    pd.DataFrame(per_trial_payload).to_csv(run_dir / "friction_per_trial.csv", index=False)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    print(
        "FRICTION_CALIBRATION_REAL "
        f"models={len(profiles)} "
        f"folds={len(fold_windows)} "
        f"candidates={len(candidates)} "
        f"best_k_live={int(best_candidate['k_live'])} "
        f"best_band_weight={float(best_candidate['band_weight']):.6f} "
        f"best_band_notional={float(best_candidate['band_notional']):.2f} "
        f"best_min_weight={float(best_candidate.get('min_weight', 0.0)):.6f} "
        f"best_min_trade_notional={float(best_candidate.get('min_trade_notional', 0.0)):.2f} "
        f"score={float(best_candidate['score']):.6f} "
        f"report={report_file}",
    )


def run_local_lean_sanity(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.backtest.quantconnect import (
        compute_tracking_metrics,
        export_reconciliation_artifacts,
        replay_lean_ledger,
        rollout_local_env,
    )
    from src.envs import StockEnv

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)

    env_cfg = dict(config.get("env", {}))
    sanity_cfg = dict(config.get("lean_sanity", {}))
    lean_cfg = dict(config.get("lean", {}))
    run_cfg = dict(config.get("run", {}))

    topk_raw = env_cfg.get("topk", 15)
    topk = None if topk_raw is None else int(topk_raw)

    logit_scale = float(sanity_cfg.get("logit_scale", env_cfg.get("logit_scale", 5.0)))
    cash_scale = float(sanity_cfg.get("cash_scale", env_cfg.get("cash_scale", 1.0)))

    max_steps_key = "dry_run_steps" if dry_run else "max_steps"
    max_steps_raw = sanity_cfg.get(max_steps_key, sanity_cfg.get("max_steps"))
    max_steps = None if max_steps_raw is None else int(max_steps_raw)

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="lean_local_sanity_",
    )
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)
    env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        topk=topk,
    )

    env = StockEnv(**env_kwargs)
    try:
        local_steps = rollout_local_env(
            env,
            seed=seed,
            max_steps=max_steps,
        )
        lean_rows = replay_lean_ledger(
            local_steps,
            initial_cash=float(env.initial_cash),
            fee_schedule=fee_schedule,
            min_trade_notional=float(env.min_trade_notional),
            num_assets=int(env.num_assets),
        )
        tickers = env.tickers
    finally:
        env.close()
        if dataset_holder is not None:
            dataset_holder.cleanup()

    metrics = compute_tracking_metrics(local_steps, lean_rows)
    threshold_raw = float(sanity_cfg.get("max_tracking_error_pct", 10.0))
    threshold_pct = threshold_raw * 100.0 if threshold_raw <= 1.0 else threshold_raw
    passed = float(metrics["max_abs_tracking_error_pct"]) <= float(threshold_pct)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/lean_sanity")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    artifacts = export_reconciliation_artifacts(
        run_dir=run_dir,
        tickers=tickers,
        local_steps=local_steps,
        lean_rows=lean_rows,
        metrics=metrics,
    )

    lean_root = Path(lean_cfg.get("root_dir", "Lean"))
    if not lean_root.is_absolute():
        lean_root = PROJECT_ROOT / lean_root
    launcher_config = lean_root / "Launcher" / "config.json"
    launcher_dll = lean_root / "Launcher" / "bin" / "Release" / "QuantConnect.Lean.Launcher.dll"

    runtime_state = {
        "lean_root": str(lean_root),
        "launcher_config": str(launcher_config),
        "launcher_config_exists": bool(launcher_config.exists()),
        "launcher_dll": str(launcher_dll),
        "launcher_dll_exists": bool(launcher_dll.exists()),
        "dotnet_available": bool(shutil.which("dotnet")),
        "execution_mode": "proxy_ledger_replay",
    }

    data_version = str(run_cfg.get("data_version", "tiny_synth_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_local_lean_sanity",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
        start_date=None if not local_steps else local_steps[0].date,
        end_date=None if not local_steps else local_steps[-1].date,
    )

    report_payload = {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "threshold_pct": float(threshold_pct),
        "passed": bool(passed),
        "metrics": metrics,
        "artifacts": artifacts,
        "lean_runtime": runtime_state,
    }

    report_path = run_dir / "lean_sanity_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    instructions_path = run_dir / "lean_bridge_instructions.txt"
    instructions_path.write_text(
        "\n".join(
            [
                "LEAN parity bridge package generated.",
                f"LEAN root: {lean_root}",
                f"Launcher config template: {launcher_config}",
                "Use weights_bridge.csv as the deterministic target-weight feed in Algorithm.Python.",
                "When dotnet + launcher are available, run QuantConnect.Lean.Launcher.dll with an algorithm",
                "that replays weights_bridge.csv and compare its equity curve against local_ledger.csv.",
            ],
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "LEAN_SANITY "
        f"steps={int(metrics['n_steps'])} "
        f"local_final_nav={float(metrics['local_final_nav']):.6f} "
        f"lean_final_nav={float(metrics['lean_final_nav']):.6f} "
        f"max_tracking_error_pct={float(metrics['max_abs_tracking_error_pct']):.6f} "
        f"threshold_pct={float(threshold_pct):.6f} "
        f"passed={passed} "
        f"report={report_path}",
    )

    if not passed:
        raise RuntimeError(
            "LEAN sanity check failed: "
            f"max_tracking_error_pct={float(metrics['max_abs_tracking_error_pct']):.6f} "
            f"threshold_pct={float(threshold_pct):.6f}",
        )


def _build_lean_runtime_state(
    lean_cfg: dict[str, Any],
    *,
    execution_mode: str,
) -> dict[str, Any]:
    lean_root = Path(lean_cfg.get("root_dir", "Lean"))
    if not lean_root.is_absolute():
        lean_root = PROJECT_ROOT / lean_root
    launcher_config = lean_root / "Launcher" / "config.json"
    launcher_dll = lean_root / "Launcher" / "bin" / "Release" / "QuantConnect.Lean.Launcher.dll"
    dotnet_cfg_raw = lean_cfg.get("dotnet_path")
    dotnet_path = str(dotnet_cfg_raw).strip() if dotnet_cfg_raw is not None else ""
    if dotnet_path:
        dotnet_path = str(_resolve_project_path(Path(dotnet_path)))
    else:
        discovered = shutil.which("dotnet")
        dotnet_path = "" if discovered is None else str(discovered)
    dotnet_available = bool(dotnet_path and Path(dotnet_path).exists())
    return {
        "lean_root": str(lean_root),
        "launcher_config": str(launcher_config),
        "launcher_config_exists": bool(launcher_config.exists()),
        "launcher_dll": str(launcher_dll),
        "launcher_dll_exists": bool(launcher_dll.exists()),
        "dotnet_available": dotnet_available,
        "dotnet_path": (dotnet_path or None),
        "execution_mode": str(execution_mode),
    }


def _assert_real_lean_runtime_available(
    *,
    lean_cfg: dict[str, Any],
    stage_name: str,
) -> dict[str, Any]:
    runtime_state = _build_lean_runtime_state(
        lean_cfg,
        execution_mode="lean_launcher",
    )
    missing: list[str] = []
    if not bool(runtime_state["launcher_config_exists"]):
        missing.append("Lean/Launcher/config.json")
    if not bool(runtime_state["launcher_dll_exists"]):
        missing.append("Lean/Launcher/bin/Release/QuantConnect.Lean.Launcher.dll")
    if not bool(runtime_state["dotnet_available"]):
        missing.append("dotnet")
    if missing:
        raise RuntimeError(
            f"{stage_name} REAL requires runnable LEAN launcher runtime and forbids proxy_ledger_replay; "
            f"missing={missing}",
        )
    return runtime_state


def _assert_real_stage_no_proxy_backend(
    *,
    stage_name: str,
    execution_mode: str,
) -> None:
    mode = str(execution_mode).strip().lower()
    if mode == "proxy_ledger_replay":
        raise RuntimeError(
            f"{stage_name} REAL forbids proxy_ledger_replay backend; got execution_mode={execution_mode!r}.",
        )


def _relative_error(*, observed: float, reference: float) -> float:
    denominator = max(abs(float(reference)), 1e-12)
    return float(abs(float(observed) - float(reference)) / denominator)


def _compute_lean_sanity_real_metrics(
    *,
    local_ledger: pd.DataFrame,
    lean_ledger: pd.DataFrame,
) -> dict[str, float]:
    local = local_ledger.copy()
    lean = lean_ledger.copy()
    local["date"] = pd.to_datetime(local["date"]).dt.normalize()
    lean["date"] = pd.to_datetime(lean["date"]).dt.normalize()

    merged = local[
        [
            "date",
            "nav",
            "turnover",
            "costs_total",
        ]
    ].merge(
        lean[
            [
                "date",
                "nav",
                "turnover",
                "costs_total",
            ]
        ],
        on="date",
        how="inner",
        suffixes=("_local", "_lean"),
    )
    if merged.empty:
        raise ValueError("LEAN sanity real metrics require overlapping local/lean ledger dates.")

    nav_local = merged["nav_local"].to_numpy(dtype=np.float64)
    nav_lean = merged["nav_lean"].to_numpy(dtype=np.float64)
    equity_tracking_error = float(
        np.mean(np.abs(nav_local - nav_lean) / np.maximum(np.abs(nav_lean), 1e-12)),
    )

    turnover_local_total = float(np.abs(merged["turnover_local"].to_numpy(dtype=np.float64)).sum())
    turnover_lean_total = float(np.abs(merged["turnover_lean"].to_numpy(dtype=np.float64)).sum())
    cost_local_total = float(np.abs(merged["costs_total_local"].to_numpy(dtype=np.float64)).sum())
    cost_lean_total = float(np.abs(merged["costs_total_lean"].to_numpy(dtype=np.float64)).sum())

    return {
        "n_overlap_days": int(len(merged)),
        "equity_tracking_error": equity_tracking_error,
        "equity_tracking_error_pct": float(equity_tracking_error * 100.0),
        "turnover_local_total": turnover_local_total,
        "turnover_lean_total": turnover_lean_total,
        "turnover_diff": _relative_error(observed=turnover_local_total, reference=turnover_lean_total),
        "cost_local_total": cost_local_total,
        "cost_lean_total": cost_lean_total,
        "cost_diff": _relative_error(observed=cost_local_total, reference=cost_lean_total),
    }


def _compute_lean_track_metrics(
    *,
    lean_ledger_path: Path,
    trading_days_per_year: float,
    risk_free_rate: float,
    min_trade_notional: float,
) -> dict[str, float]:
    from src.metrics import compute_portfolio_metrics, compute_trading_metrics

    lean_ledger = _read_ledger_artifact(lean_ledger_path)
    if lean_ledger.empty:
        raise RuntimeError(f"LEAN ledger is empty: {lean_ledger_path}")

    nav = lean_ledger["nav"].to_numpy(dtype=np.float64)
    log_returns = lean_ledger["log_return"].to_numpy(dtype=np.float64)
    portfolio = compute_portfolio_metrics(
        nav_series=nav,
        log_returns=log_returns,
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
    )
    volatility = (
        float(np.sqrt(trading_days_per_year) * float(np.std(log_returns, ddof=1)))
        if len(log_returns) >= 2
        else 0.0
    )
    trading = compute_trading_metrics(
        turnover_dollar=lean_ledger["turnover"].to_numpy(dtype=np.float64),
        weights_cash=lean_ledger["weights_cash"].to_numpy(dtype=np.float64),
        costs_total=lean_ledger["costs_total"].to_numpy(dtype=np.float64),
        nav_before_trade=lean_ledger["nav_before_trade"].to_numpy(dtype=np.float64),
        min_trade_notional=float(min_trade_notional),
    )
    costs_summary = dict(trading.get("costs_summary", {}))

    return {
        "n_days": float(len(lean_ledger)),
        "total_return": float(portfolio["total_return"]),
        "cagr": float(portfolio["cagr"]),
        "sharpe": float(portfolio["sharpe"]),
        "sortino": float(portfolio["sortino"]),
        "max_drawdown": float(portfolio["max_drawdown"]),
        "volatility": float(volatility),
        "turnover": float(trading["turnover"]),
        "total_fees_dollar": float(costs_summary.get("total_costs", 0.0)),
    }


def run_phase4_lean_sanity_real(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.envs import StockEnv
    from src.metrics import read_ledger

    if dry_run:
        raise ValueError("phase4_lean_sanity_real forbids --dry-run; run REAL only.")

    runtime_mode = _resolve_run_mode(config, dry_run=bool(dry_run))
    if runtime_mode != "REAL":
        raise ValueError("phase4_lean_sanity_real requires run_mode=REAL and env.use_tiny_data=false.")

    seed = int(config.get("seed", 20260304))
    _set_seed(seed)

    input_cfg = dict(config.get("input", {}))
    env_cfg = dict(config.get("env", {}))
    sanity_cfg = dict(config.get("lean_sanity_real", {}))
    lean_cfg = dict(config.get("lean", {}))
    run_cfg = dict(config.get("run", {}))

    start_date = _parse_calendar_date(
        sanity_cfg.get("start_date", "2024-01-01"),
        field_name="lean_sanity_real.start_date",
    )
    end_date = _parse_calendar_date(
        sanity_cfg.get("end_date", "2024-03-29"),
        field_name="lean_sanity_real.end_date",
    )
    if end_date < start_date:
        raise ValueError(
            "lean_sanity_real.end_date must be >= lean_sanity_real.start_date; "
            f"got start={start_date.date()} end={end_date.date()}",
        )

    max_steps_raw = sanity_cfg.get("max_steps")
    max_steps = None if max_steps_raw is None else int(max_steps_raw)
    if max_steps is not None and max_steps <= 0:
        raise ValueError(f"lean_sanity_real.max_steps must be positive when set, got {max_steps}.")

    threshold_raw = float(
        sanity_cfg.get(
            "max_equity_tracking_error_pct",
            sanity_cfg.get("max_tracking_error_pct", 10.0),
        ),
    )
    threshold_ratio = threshold_raw / 100.0 if threshold_raw > 1.0 else threshold_raw
    threshold_pct = float(threshold_ratio * 100.0)
    if threshold_ratio <= 0.0:
        raise ValueError(
            "lean_sanity_real.max_equity_tracking_error_pct must be > 0 "
            f"(or ratio > 0), got {threshold_raw}.",
        )

    report_path_raw = input_cfg.get("best_models_report", "best_models/best_models_report.json")
    best_models_report = Path(str(report_path_raw))
    if not best_models_report.is_absolute():
        best_models_report = PROJECT_ROOT / best_models_report
    if not best_models_report.exists():
        raise FileNotFoundError(f"best_models report not found: {best_models_report}")

    with best_models_report.open("r", encoding="utf-8") as fp:
        best_models_payload = json.load(fp) or {}
    selected_models = best_models_payload.get("selected_models", [])
    if not isinstance(selected_models, list):
        raise RuntimeError(f"Invalid selected_models in {best_models_report}; expected list.")
    if len(selected_models) != 4:
        raise RuntimeError(
            "Phase 5.8.1 requires exactly 4 selected models "
            f"(Top-2 diffusion + Top-2 non-diffusion), got {len(selected_models)}.",
        )

    source_manifest = best_models_payload.get("manifest", {})
    source_run_mode = str(
        source_manifest.get("run_mode", ""),
    ).strip().upper()
    if source_run_mode != "REAL":
        raise ValueError(
            "phase4_lean_sanity_real requires best_models_report manifest.run_mode=REAL; "
            f"got {source_run_mode or '<missing>'}.",
        )

    group_counts = {"diffusion": 0, "non_diffusion": 0}
    for item in selected_models:
        group = str(item.get("group", "")).strip().lower()
        if group in group_counts:
            group_counts[group] += 1
    if group_counts["diffusion"] != 2 or group_counts["non_diffusion"] != 2:
        raise RuntimeError(
            "Phase 5.8.1 requires Top-2 diffusion + Top-2 non-diffusion; "
            f"got diffusion={group_counts['diffusion']}, "
            f"non_diffusion={group_counts['non_diffusion']}.",
        )

    profiles = _load_final_backtest_model_profiles(
        best_models_report,
        dry_run=False,
        max_tracks=4,
    )
    if len(profiles) != 4:
        raise RuntimeError(
            "Phase 5.8.1 requires 4 model profiles from best_models_report; "
            f"got {len(profiles)}.",
        )

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="phase4_lean_sanity_real_",
    )
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)

    probe_topk_raw = profiles[0].get("profile_topk", env_cfg.get("topk", 15))
    probe_topk = None if probe_topk_raw is None else int(probe_topk_raw)
    probe_env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profiles[0]["logit_scale"]),
        cash_scale=float(profiles[0]["cash_scale"]),
        topk=probe_topk,
    )

    probe_env = StockEnv(**probe_env_kwargs)
    try:
        calendar = probe_env.calendar
        start_idx, end_idx = _resolve_eval_window_indices(
            calendar=calendar,
            start_date=start_date,
            end_date=end_date,
        )
        resolved_start_date = pd.Timestamp(calendar[start_idx]).date()
        resolved_end_date = pd.Timestamp(calendar[end_idx]).date()
    finally:
        probe_env.close()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/reports")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    data_version = str(run_cfg.get("data_version", "sp100_adj_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_lean_sanity_real",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=False,
        start_date=resolved_start_date,
        end_date=resolved_end_date,
        run_mode="REAL",
    )

    runtime_state = _assert_real_lean_runtime_available(
        lean_cfg=lean_cfg,
        stage_name="phase4_lean_sanity_real",
    )
    _assert_real_stage_no_proxy_backend(
        stage_name="phase4_lean_sanity_real",
        execution_mode=str(runtime_state.get("execution_mode", "")),
    )

    model_results: list[dict[str, Any]] = []
    failed_models: list[dict[str, Any]] = []
    try:
        for idx, profile in enumerate(profiles, start=1):
            profile_topk_raw = profile.get("profile_topk", env_cfg.get("topk", 15))
            profile_topk = None if profile_topk_raw is None else int(profile_topk_raw)
            env_kwargs = _build_env_kwargs(
                env_cfg,
                tiny_paths,
                fee_schedule,
                logit_scale=float(profile["logit_scale"]),
                cash_scale=float(profile["cash_scale"]),
                topk=profile_topk,
            )

            track_id = f"model_{idx:02d}"
            track_slug = _sanitize_track_token(str(profile["model_id"]))
            track_dir = run_dir / f"{track_id}_{track_slug}"
            track_dir.mkdir(parents=True, exist_ok=True)

            result = _run_single_final_backtest_track(
                track_id=track_id,
                profile=profile,
                env_kwargs=env_kwargs,
                fee_schedule=fee_schedule,
                start_idx=start_idx,
                end_idx=end_idx,
                max_steps=max_steps,
                tracking_threshold_pct=threshold_pct,
                track_dir=track_dir,
                manifest=manifest,
                lean_cfg=lean_cfg,
                lean_runtime_state=runtime_state,
                use_true_lean=True,
            )

            with result.report_path.open("r", encoding="utf-8") as fp:
                track_payload = json.load(fp) or {}
            artifacts = dict(track_payload.get("artifacts", {}))

            local_ledger_path = Path(str(artifacts.get("local_ledger", "")))
            lean_ledger_path = Path(str(artifacts.get("lean_ledger", "")))
            if not local_ledger_path.exists() or not lean_ledger_path.exists():
                raise RuntimeError(
                    "LEAN sanity REAL missing ledger artifacts for "
                    f"{profile['model_id']}: local={local_ledger_path}, lean={lean_ledger_path}",
                )

            local_ledger = read_ledger(local_ledger_path)
            lean_ledger = read_ledger(lean_ledger_path)
            sanity_metrics = _compute_lean_sanity_real_metrics(
                local_ledger=local_ledger,
                lean_ledger=lean_ledger,
            )
            equity_tracking_error = float(sanity_metrics["equity_tracking_error"])
            passed = bool(equity_tracking_error < threshold_ratio)

            best_model_path = _resolve_profile_best_model_path(profile)
            sanity_report_payload = {
                "manifest": manifest,
                "model_id": str(profile["model_id"]),
                "best_model_path": str(best_model_path),
                "source_checkpoint_path": profile.get("source_checkpoint_path"),
                "git_sha": str(manifest.get("git_sha", "unknown")),
                "run_mode": "REAL",
                "thresholds": {
                    "max_equity_tracking_error": float(threshold_ratio),
                    "max_equity_tracking_error_pct": float(threshold_pct),
                    "failure_condition": "equity_tracking_error >= max_equity_tracking_error",
                },
                "metrics": {
                    **sanity_metrics,
                    "legacy_max_abs_tracking_error_pct": float(result.tracking_error_pct),
                },
                "passed": bool(passed),
                "artifacts": artifacts,
                "track_report_path": str(result.report_path),
            }
            sanity_report_path = track_dir / "sanity_report.json"
            with sanity_report_path.open("w", encoding="utf-8") as fp:
                json.dump(sanity_report_payload, fp, ensure_ascii=True, indent=2)

            model_result = {
                "track_id": track_id,
                "model_id": str(profile["model_id"]),
                "variant": str(profile["variant"]),
                "algorithm": str(profile["algorithm"]),
                "best_model_path": str(best_model_path),
                "source_checkpoint_path": profile.get("source_checkpoint_path"),
                "equity_tracking_error": float(equity_tracking_error),
                "equity_tracking_error_pct": float(sanity_metrics["equity_tracking_error_pct"]),
                "turnover_diff": float(sanity_metrics["turnover_diff"]),
                "cost_diff": float(sanity_metrics["cost_diff"]),
                "passed": bool(passed),
                "sanity_report_path": str(sanity_report_path),
                "artifacts": artifacts,
            }
            model_results.append(model_result)

            if not passed:
                failed_models.append(model_result)

            print(
                "LEAN_SANITY_REAL_MODEL "
                f"model_id={profile['model_id']} "
                f"equity_tracking_error_pct={float(sanity_metrics['equity_tracking_error_pct']):.6f} "
                f"turnover_diff={float(sanity_metrics['turnover_diff']):.6f} "
                f"cost_diff={float(sanity_metrics['cost_diff']):.6f} "
                f"passed={passed} "
                f"report={sanity_report_path}",
            )
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    report_payload = {
        "manifest": manifest,
        "run_mode": "REAL",
        "dry_run": False,
        "source_best_models_report": str(best_models_report),
        "source_best_models_run_mode": source_run_mode,
        "selection_rule": "target_top2_diffusion_with_min1_and_non_diffusion_fallback",
        "validation_window": {
            "start_date": str(resolved_start_date),
            "end_date": str(resolved_end_date),
            "start_index": int(start_idx),
            "end_index": int(end_idx),
            "n_calendar_days": int(end_idx - start_idx + 1),
            "max_steps": None if max_steps is None else int(max_steps),
        },
        "thresholds": {
            "max_equity_tracking_error": float(threshold_ratio),
            "max_equity_tracking_error_pct": float(threshold_pct),
            "failure_condition": "equity_tracking_error >= max_equity_tracking_error",
        },
        "lean_runtime": runtime_state,
        "models": model_results,
        "passed": bool(not failed_models),
    }

    report_path = run_dir / "lean_sanity_real_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    print(
        "LEAN_SANITY_REAL "
        f"models={len(model_results)} "
        f"failed={len(failed_models)} "
        f"threshold_pct={threshold_pct:.6f} "
        f"report={report_path}",
    )

    if failed_models:
        failed_repr = ", ".join(
            f"{item['model_id']}:{item['equity_tracking_error_pct']:.4f}%"
            for item in failed_models
        )
        raise RuntimeError(
            "LEAN sanity REAL gate failed: "
            f"{failed_repr} (threshold={threshold_pct:.4f}%).",
        )


def _build_phase4_four_track_blind_artifacts(
    *,
    run_dir: Path,
    best_track_report_path: Path,
    periods: list[Any] | tuple[Any, ...],
) -> dict[str, Any]:
    with best_track_report_path.open("r", encoding="utf-8") as fp:
        track_payload = json.load(fp) or {}
    artifacts = dict(track_payload.get("artifacts", {}))

    lean_ledger_path = _resolve_artifact_path(
        artifacts.get("lean_ledger"),
        base_dir=best_track_report_path.parent,
        label="lean_ledger",
    )
    local_ledger_path = _resolve_artifact_path(
        artifacts.get("local_ledger"),
        base_dir=best_track_report_path.parent,
        label="local_ledger",
    )

    strategy_frame = _read_ledger_artifact(lean_ledger_path)
    benchmark_frame = _read_ledger_artifact(local_ledger_path)
    strategy_frame["date"] = pd.to_datetime(strategy_frame["date"]).dt.normalize()
    benchmark_frame["date"] = pd.to_datetime(benchmark_frame["date"]).dt.normalize()
    strategy_frame = (
        strategy_frame.sort_values("date", kind="mergesort")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    benchmark_frame = (
        benchmark_frame.sort_values("date", kind="mergesort")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    if strategy_frame.empty or benchmark_frame.empty:
        raise RuntimeError("Cannot build Phase 5.8.3 artifacts with empty ledger frame.")

    benchmark_by_date = benchmark_frame.set_index("date")
    benchmark_nav = strategy_frame["date"].map(benchmark_by_date["nav_after_trade"])
    benchmark_nav = benchmark_nav.astype(float).ffill().bfill()
    if benchmark_nav.isna().all():
        raise RuntimeError("Cannot align benchmark NAV for Phase 5.8.3 artifact export.")

    curve_df = pd.DataFrame(
        {
            "date": strategy_frame["date"],
            "strategy_nav": strategy_frame["nav_after_trade"].astype(float),
            "benchmark_nav": benchmark_nav.astype(float),
        },
    )
    curve_df = curve_df.sort_values("date", kind="mergesort").reset_index(drop=True)
    curve_df["benchmark_nav"] = curve_df["benchmark_nav"].ffill().bfill()
    strategy_start_nav = max(float(curve_df["strategy_nav"].iloc[0]), 1e-12)
    benchmark_start_nav = max(float(curve_df["benchmark_nav"].iloc[0]), 1e-12)
    curve_df["strategy_index"] = curve_df["strategy_nav"] / strategy_start_nav
    curve_df["benchmark_index"] = curve_df["benchmark_nav"] / benchmark_start_nav
    curve_df["excess_index"] = curve_df["strategy_index"] - curve_df["benchmark_index"]

    period_comparison = build_period_return_comparison(curve_df, periods=list(periods))
    if not period_comparison:
        period_comparison = build_period_return_comparison(curve_df, periods=["ALL"])

    equity_curve_csv = run_dir / "production_equity_curve.csv"
    curve_output = curve_df.copy()
    curve_output["date"] = curve_output["date"].dt.strftime("%Y-%m-%d")
    curve_output.to_csv(equity_curve_csv, index=False)

    period_csv = run_dir / "production_period_comparison.csv"
    pd.DataFrame(period_comparison).to_csv(period_csv, index=False)

    equity_curve_svg = run_dir / "equity_curve.svg"
    _write_line_chart_svg(
        path=equity_curve_svg,
        title="Phase 4 REAL Blind Equity Curve (LEAN vs Local)",
        x_labels=curve_output["date"].tolist(),
        series_payload=[
            ("LEAN", curve_df["strategy_index"].to_numpy(dtype=np.float64), "#1f77b4"),
            ("Local", curve_df["benchmark_index"].to_numpy(dtype=np.float64), "#ff7f0e"),
        ],
    )

    period_svg = run_dir / "period_benchmark_comparison.svg"
    labels = [str(item["period"]) for item in period_comparison]
    strategy_vals = np.asarray([float(item["strategy_return"]) * 100.0 for item in period_comparison])
    benchmark_vals = np.asarray([float(item["benchmark_return"]) * 100.0 for item in period_comparison])
    _write_grouped_bar_chart_svg(
        path=period_svg,
        title="Phase 4 REAL Blind Period Return Comparison (%)",
        labels=labels,
        strategy_values=strategy_vals,
        benchmark_values=benchmark_vals,
    )

    return {
        "source_lean_ledger": str(lean_ledger_path),
        "source_local_ledger": str(local_ledger_path),
        "period_comparison": period_comparison,
        "artifacts": {
            "equity_curve_svg": str(equity_curve_svg),
            "period_benchmark_comparison_svg": str(period_svg),
            "production_equity_curve_csv": str(equity_curve_csv),
            "production_period_comparison_csv": str(period_csv),
        },
    }


def run_phase4_four_track_lean_final_real(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.envs import StockEnv

    if dry_run:
        raise ValueError("phase4_four_track_lean_final_real forbids --dry-run; run REAL only.")

    runtime_mode = _resolve_run_mode(config, dry_run=bool(dry_run))
    if runtime_mode != "REAL":
        raise ValueError(
            "phase4_four_track_lean_final_real requires run_mode=REAL and env.use_tiny_data=false.",
        )

    seed = int(config.get("seed", 20260304))
    _set_seed(seed)

    input_cfg = dict(config.get("input", {}))
    env_cfg = dict(config.get("env", {}))
    lean_cfg = dict(config.get("lean", {}))
    run_cfg = dict(config.get("run", {}))
    phase_cfg = dict(config.get("four_track_final_real", {}))

    blind_start = _parse_calendar_date(
        phase_cfg.get("blind_start_date", PHASE4_REAL_BLIND_START_DATE),
        field_name="four_track_final_real.blind_start_date",
    )
    blind_end = _parse_calendar_date(
        phase_cfg.get("blind_end_date", PHASE4_REAL_BLIND_END_DATE),
        field_name="four_track_final_real.blind_end_date",
    )
    expected_start = _parse_calendar_date(
        PHASE4_REAL_BLIND_START_DATE,
        field_name="phase4_fixed_blind_start",
    )
    expected_end = _parse_calendar_date(
        PHASE4_REAL_BLIND_END_DATE,
        field_name="phase4_fixed_blind_end",
    )
    if blind_start != expected_start or blind_end != expected_end:
        raise ValueError(
            "phase4_four_track_lean_final_real requires fixed blind window "
            f"{PHASE4_REAL_BLIND_START_DATE}~{PHASE4_REAL_BLIND_END_DATE}.",
        )

    max_steps_raw = phase_cfg.get("max_steps")
    max_steps = None if max_steps_raw is None else int(max_steps_raw)
    if max_steps is not None and max_steps <= 0:
        raise ValueError(
            f"four_track_final_real.max_steps must be positive when set, got {max_steps}.",
        )

    warning_raw = float(
        phase_cfg.get(
            "tracking_error_warning_pct",
            phase_cfg.get("max_tracking_error_pct", 10.0),
        ),
    )
    warning_threshold_pct = warning_raw * 100.0 if warning_raw <= 1.0 else warning_raw
    veto_raw = float(phase_cfg.get("tracking_error_veto_pct", 25.0))
    veto_threshold_pct = veto_raw * 100.0 if veto_raw <= 1.0 else veto_raw
    if warning_threshold_pct <= 0.0 or veto_threshold_pct <= 0.0:
        raise ValueError(
            "four_track_final_real tracking_error thresholds must be > 0; "
            f"warning={warning_threshold_pct} veto={veto_threshold_pct}.",
        )
    if veto_threshold_pct < warning_threshold_pct:
        raise ValueError(
            "four_track_final_real veto threshold must be >= warning threshold; "
            f"warning={warning_threshold_pct} veto={veto_threshold_pct}.",
        )

    best_models_report_raw = input_cfg.get("best_models_report", "best_models/best_models_report.json")
    best_models_report = Path(str(best_models_report_raw))
    if not best_models_report.is_absolute():
        best_models_report = PROJECT_ROOT / best_models_report
    if not best_models_report.exists():
        raise FileNotFoundError(f"best_models report not found: {best_models_report}")

    with best_models_report.open("r", encoding="utf-8") as fp:
        best_models_payload = json.load(fp) or {}
    selected_models = best_models_payload.get("selected_models", [])
    if not isinstance(selected_models, list):
        raise RuntimeError(f"Invalid selected_models in {best_models_report}; expected list.")
    if len(selected_models) != 4:
        raise RuntimeError(
            "phase4_four_track_lean_final_real requires exactly 4 selected models "
            f"(Top-2 diffusion + Top-2 non-diffusion), got {len(selected_models)}.",
        )
    source_manifest = best_models_payload.get("manifest", {})
    source_run_mode = str(source_manifest.get("run_mode", "")).strip().upper()
    if source_run_mode != "REAL":
        raise ValueError(
            "phase4_four_track_lean_final_real requires best_models_report manifest.run_mode=REAL; "
            f"got {source_run_mode or '<missing>'}.",
        )
    group_counts = {"diffusion": 0, "non_diffusion": 0}
    for item in selected_models:
        group = str(item.get("group", "")).strip().lower()
        if group in group_counts:
            group_counts[group] += 1
    if group_counts["diffusion"] != 2 or group_counts["non_diffusion"] != 2:
        raise RuntimeError(
            "phase4_four_track_lean_final_real requires Top-2 diffusion + Top-2 non-diffusion; "
            f"got diffusion={group_counts['diffusion']}, "
            f"non_diffusion={group_counts['non_diffusion']}.",
        )

    profiles = _load_final_backtest_model_profiles(
        best_models_report,
        dry_run=False,
        max_tracks=4,
    )
    if len(profiles) != 4:
        raise RuntimeError(
            "phase4_four_track_lean_final_real requires 4 model profiles from best_models_report; "
            f"got {len(profiles)}.",
        )
    model_ids = _canonicalize_model_ids([profile["model_id"] for profile in profiles])

    friction_report_path = _resolve_friction_report_path(input_cfg)
    with friction_report_path.open("r", encoding="utf-8") as fp:
        friction_payload = json.load(fp) or {}
    friction_manifest = friction_payload.get("manifest", {})
    if not isinstance(friction_manifest, dict):
        friction_manifest = {}
    friction_run_mode = str(friction_manifest.get("run_mode", "")).strip().upper()
    if friction_run_mode != "REAL":
        raise ValueError(
            "phase4_four_track_lean_final_real requires friction report manifest.run_mode=REAL; "
            f"got {friction_run_mode or '<missing>'}.",
        )
    locked_candidate = extract_locked_friction_candidate(friction_payload)
    k_live = int(locked_candidate["k_live"])
    band_weight = float(locked_candidate["band_weight"])
    band_notional = float(locked_candidate["band_notional"])
    min_weight_locked = locked_candidate.get("min_weight")
    min_trade_notional_locked = locked_candidate.get("min_trade_notional")
    min_weight = (
        float(env_cfg.get("min_weight", 0.0))
        if min_weight_locked is None
        else float(min_weight_locked)
    )
    min_trade_notional = (
        float(env_cfg.get("min_trade_notional", 0.0))
        if min_trade_notional_locked is None
        else float(min_trade_notional_locked)
    )

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="phase4_four_track_lean_final_real_",
    )
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)

    probe_env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profiles[0]["logit_scale"]),
        cash_scale=float(profiles[0]["cash_scale"]),
        topk=k_live,
    )
    probe_env_kwargs["band_weight"] = band_weight
    probe_env_kwargs["band_notional"] = band_notional
    probe_env_kwargs["min_weight"] = min_weight
    probe_env_kwargs["min_trade_notional"] = min_trade_notional

    probe_env = StockEnv(**probe_env_kwargs)
    try:
        calendar = probe_env.calendar
        start_idx, end_idx = _resolve_eval_window_indices(
            calendar=calendar,
            start_date=blind_start,
            end_date=blind_end,
        )
        resolved_start_date = pd.Timestamp(calendar[start_idx]).date()
        resolved_end_date = pd.Timestamp(calendar[end_idx]).date()
    finally:
        probe_env.close()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_root = Path(run_cfg.get("output_dir", "runs/reports"))
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    data_version = str(run_cfg.get("data_version", "sp100_adj_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_four_track_lean_final_real",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=False,
        start_date=resolved_start_date,
        end_date=resolved_end_date,
        run_mode="REAL",
    )

    runtime_state = _assert_real_lean_runtime_available(
        lean_cfg=lean_cfg,
        stage_name="phase4_four_track_lean_final_real",
    )
    _assert_real_stage_no_proxy_backend(
        stage_name="phase4_four_track_lean_final_real",
        execution_mode=str(runtime_state.get("execution_mode", "")),
    )

    _enforce_phase4_single_run_lock(
        reports_root=output_root,
        start_date=str(expected_start.date()),
        end_date=str(expected_end.date()),
        model_ids=model_ids,
        current_git_sha=str(manifest.get("git_sha", "unknown")),
        current_data_version=str(manifest.get("data_version", data_version)),
        rerun_reason=str(phase_cfg.get("rerun_reason", "")),
    )

    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    results: list[FinalBacktestTrackResult] = []
    track_profiles: dict[str, dict[str, Any]] = {}
    try:
        for idx, profile in enumerate(profiles, start=1):
            env_kwargs = _build_env_kwargs(
                env_cfg,
                tiny_paths,
                fee_schedule,
                logit_scale=float(profile["logit_scale"]),
                cash_scale=float(profile["cash_scale"]),
                topk=k_live,
            )
            env_kwargs["band_weight"] = band_weight
            env_kwargs["band_notional"] = band_notional
            env_kwargs["min_weight"] = min_weight
            env_kwargs["min_trade_notional"] = min_trade_notional

            track_id = f"track_{idx:02d}"
            track_slug = _sanitize_track_token(profile["model_id"])
            track_dir = run_dir / f"{track_id}_{track_slug}"
            track_dir.mkdir(parents=True, exist_ok=True)

            result = _run_single_final_backtest_track(
                track_id=track_id,
                profile=profile,
                env_kwargs=env_kwargs,
                fee_schedule=fee_schedule,
                start_idx=start_idx,
                end_idx=end_idx,
                max_steps=max_steps,
                tracking_threshold_pct=float(warning_threshold_pct),
                track_dir=track_dir,
                manifest=manifest,
                lean_cfg=lean_cfg,
                lean_runtime_state=runtime_state,
                use_true_lean=True,
            )
            results.append(result)
            track_profiles[result.track_id] = dict(profile)
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    trading_days_per_year = float(phase_cfg.get("trading_days_per_year", 252.0))
    risk_free_rate = float(phase_cfg.get("risk_free_rate", 0.0))
    lean_metrics_by_track: dict[str, dict[str, float]] = {}
    tracking_error_rows: list[dict[str, Any]] = []
    warning_tracks: list[str] = []
    veto_tracks: list[str] = []

    for item in results:
        with item.report_path.open("r", encoding="utf-8") as fp:
            track_payload = json.load(fp) or {}
        artifacts = dict(track_payload.get("artifacts", {}))
        lean_ledger_path = _resolve_artifact_path(
            artifacts.get("lean_ledger"),
            base_dir=item.report_path.parent,
            label="lean_ledger",
        )
        lean_metrics = _compute_lean_track_metrics(
            lean_ledger_path=lean_ledger_path,
            trading_days_per_year=trading_days_per_year,
            risk_free_rate=risk_free_rate,
            min_trade_notional=min_trade_notional,
        )
        lean_metrics_by_track[item.track_id] = lean_metrics

        tracking_error_pct = float(item.tracking_error_pct)
        if tracking_error_pct > veto_threshold_pct:
            flag = "veto"
            veto_tracks.append(item.track_id)
        elif tracking_error_pct > warning_threshold_pct:
            flag = "warning"
            warning_tracks.append(item.track_id)
        else:
            flag = "ok"

        tracking_error_rows.append(
            {
                "track_id": item.track_id,
                "model_id": item.model_id,
                "tracking_error_pct": tracking_error_pct,
                "flag": flag,
            },
        )

        print(
            "FOUR_TRACK_REAL_TRIAL "
            f"track={item.track_id} "
            f"model={item.model_id} "
            f"variant={item.variant} "
            f"algorithm={item.algorithm} "
            f"lean_sharpe={lean_metrics['sharpe']:.6f} "
            f"lean_total_return={lean_metrics['total_return']:.6f} "
            f"tracking_error_pct={tracking_error_pct:.6f} "
            f"flag={flag} "
            f"report={item.report_path}",
        )

    if veto_tracks:
        veto_list = ", ".join(veto_tracks)
        raise RuntimeError(
            "Phase 5.8.3 tracking veto triggered (tracking_error_pct > veto_threshold): "
            f"{veto_list} (warning={warning_threshold_pct:.2f} veto={veto_threshold_pct:.2f}).",
        )

    tracking_error_flags = {row["track_id"]: row["flag"] for row in tracking_error_rows}

    lean_rank_rows: list[dict[str, Any]] = []
    for item in results:
        metrics = lean_metrics_by_track.get(item.track_id, {})
        lean_rank_rows.append(
            {
                "track_id": item.track_id,
                "model_id": item.model_id,
                "variant": item.variant,
                "algorithm": item.algorithm,
                "lean_total_return": float(metrics.get("total_return", 0.0)),
                "lean_cagr": float(metrics.get("cagr", 0.0)),
                "lean_sharpe": float(metrics.get("sharpe", 0.0)),
                "lean_sortino": float(metrics.get("sortino", 0.0)),
                "lean_max_drawdown": float(metrics.get("max_drawdown", 0.0)),
                "lean_volatility": float(metrics.get("volatility", 0.0)),
                "lean_turnover": float(metrics.get("turnover", 0.0)),
                "lean_total_fees_dollar": float(metrics.get("total_fees_dollar", 0.0)),
                "execution_failure_rate": float(item.execution_failure_rate),
                "tracking_error_pct": float(item.tracking_error_pct),
            },
        )

    lean_rank_rows.sort(
        key=lambda row: (
            float(row["lean_sharpe"]),
            float(row["lean_total_return"]),
            -float(row["lean_max_drawdown"]),
            -float(row["execution_failure_rate"]),
        ),
        reverse=True,
    )
    best_track_id = lean_rank_rows[0]["track_id"]
    best_track = next(item for item in results if item.track_id == best_track_id)
    periods_cfg = phase_cfg.get("periods", [5, 20, 60, "YTD", "ALL"])
    periods = list(periods_cfg) if isinstance(periods_cfg, (list, tuple)) else [periods_cfg]
    artifact_payload = _build_phase4_four_track_blind_artifacts(
        run_dir=run_dir,
        best_track_report_path=best_track.report_path,
        periods=periods,
    )

    tracks_payload = []
    for item in results:
        profile = track_profiles.get(item.track_id, {})
        lean_metrics = lean_metrics_by_track.get(item.track_id, {})
        tracks_payload.append(
            {
                "track_id": item.track_id,
                "model_id": item.model_id,
                "variant": item.variant,
                "algorithm": item.algorithm,
                "seed": item.seed,
                "logit_scale": item.logit_scale,
                "cash_scale": item.cash_scale,
                "profile_topk": item.profile_topk,
                "best_model_path": profile.get("best_model_path"),
                "source_checkpoint_path": profile.get("source_checkpoint_path"),
                "k_live": item.k_live,
                "band_weight": item.band_weight,
                "band_notional": item.band_notional,
                "min_weight": item.min_weight,
                "min_trade_notional": item.min_trade_notional,
                "n_days": item.n_days,
                "total_return": item.total_return,
                "cagr": item.cagr,
                "annualized_volatility": item.annualized_volatility,
                "sharpe": item.sharpe,
                "sortino": None,
                "max_drawdown": item.max_drawdown,
                "avg_turnover_ratio": item.avg_turnover_ratio,
                "avg_orders_per_day": item.avg_orders_per_day,
                "execution_failure_rate": item.execution_failure_rate,
                "attempted_orders": item.attempted_orders,
                "failed_orders": item.failed_orders,
                "tracking_error_pct": item.tracking_error_pct,
                "tracking_passed": item.tracking_passed,
                "lean_total_return": float(lean_metrics.get("total_return", 0.0)),
                "lean_cagr": float(lean_metrics.get("cagr", 0.0)),
                "lean_sharpe": float(lean_metrics.get("sharpe", 0.0)),
                "lean_sortino": float(lean_metrics.get("sortino", 0.0)),
                "lean_max_drawdown": float(lean_metrics.get("max_drawdown", 0.0)),
                "lean_volatility": float(lean_metrics.get("volatility", 0.0)),
                "lean_turnover": float(lean_metrics.get("turnover", 0.0)),
                "lean_total_fees_dollar": float(lean_metrics.get("total_fees_dollar", 0.0)),
                "track_report_path": str(item.report_path),
            },
        )

    leaderboard_payload = [
        {
            "rank": rank,
            **row,
        }
        for rank, row in enumerate(lean_rank_rows, start=1)
    ]

    tracking_error_diagnostics = tracking_error_rows

    blind_report = {
        "manifest": manifest,
        "run_mode": "REAL",
        "dry_run": False,
        "source_best_models_report": str(best_models_report),
        "source_best_models_run_mode": source_run_mode,
        "source_friction_report": str(friction_report_path),
        "source_friction_run_mode": friction_run_mode,
        "blind_window": {
            "requested_start_date": str(expected_start.date()),
            "requested_end_date": str(expected_end.date()),
            "resolved_start_date": str(resolved_start_date),
            "resolved_end_date": str(resolved_end_date),
            "start_index": int(start_idx),
            "end_index": int(end_idx),
            "n_calendar_days": int(end_idx - start_idx + 1),
            "max_steps": None if max_steps is None else int(max_steps),
        },
        "tracking_threshold_pct": float(warning_threshold_pct),
        "tracking_error_thresholds": {
            "warning_pct": float(warning_threshold_pct),
            "veto_pct": float(veto_threshold_pct),
        },
        "model_ids": model_ids,
        "git_sha": str(manifest.get("git_sha", "unknown")),
        "friction_params": {
            "k_live": int(k_live),
            "band_weight": float(band_weight),
            "band_notional": float(band_notional),
            "min_weight": float(min_weight),
            "min_trade_notional": float(min_trade_notional),
        },
        "locked_execution_params": locked_candidate,
        "lean_runtime": runtime_state,
        "tracks": tracks_payload,
        "lean_ranking": leaderboard_payload,
        "leaderboard": leaderboard_payload,
        "tracking_error_diagnostics": tracking_error_diagnostics,
        "best_track": leaderboard_payload[0],
        "winner_reason": (
            "Winner selected by LEAN performance ranking "
            "(primary: sharpe, then total_return, then max_drawdown). "
            f"tracking_error_flag={tracking_error_flags.get(best_track_id, 'unknown')} "
            f"(warning>{warning_threshold_pct:.2f}%, veto>{veto_threshold_pct:.2f}%)."
        ),
        "period_comparison": artifact_payload.get("period_comparison", []),
        "artifacts": artifact_payload["artifacts"],
        "source_lean_ledger": artifact_payload["source_lean_ledger"],
        "source_local_ledger": artifact_payload["source_local_ledger"],
    }

    track_report_path = run_dir / "track_report.json"
    with track_report_path.open("w", encoding="utf-8") as fp:
        json.dump(blind_report, fp, ensure_ascii=True, indent=2)

    legacy_report_path = run_dir / "four_track_final_backtest_report.json"
    with legacy_report_path.open("w", encoding="utf-8") as fp:
        json.dump(blind_report, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    print(
        "FOUR_TRACK_REAL_DONE "
        f"tracks={len(results)} "
        f"best_track={best_track.track_id} "
        f"best_model={best_track.model_id} "
        f"best_lean_sharpe={leaderboard_payload[0]['lean_sharpe']:.6f} "
        f"best_lean_total_return={leaderboard_payload[0]['lean_total_return']:.6f} "
        f"warnings={len(warning_tracks)} "
        f"report={track_report_path}",
    )

    final_lock_payload = {
        "lock_type": "phase4_four_track_lean_final_real",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "run_dir": str(run_dir),
        "track_report_path": str(track_report_path),
        "run_mode": "REAL",
        "blind_window": {
            "start_date": str(expected_start.date()),
            "end_date": str(expected_end.date()),
        },
        "model_ids": model_ids,
        "git_sha": str(manifest.get("git_sha", "unknown")),
        "data_version": str(manifest.get("data_version", data_version)),
        "friction_params": {
            "k_live": int(k_live),
            "band_weight": float(band_weight),
            "band_notional": float(band_notional),
            "min_weight": float(min_weight),
            "min_trade_notional": float(min_trade_notional),
        },
        "rerun_reason": str(phase_cfg.get("rerun_reason", "")).strip(),
    }
    final_lock_path = run_dir / "FINAL_LOCK.json"
    with final_lock_path.open("w", encoding="utf-8") as fp:
        json.dump(final_lock_payload, fp, ensure_ascii=True, indent=2)


def run_four_track_lean_final_backtest(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.envs import StockEnv

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)

    input_cfg = dict(config.get("input", {}))
    backtest_cfg = dict(config.get("backtest", {}))
    env_cfg = dict(config.get("env", {}))
    lean_cfg = dict(config.get("lean", {}))
    run_cfg = dict(config.get("run", {}))

    if dry_run and bool(backtest_cfg.get("dry_run_use_tiny_data", True)):
        env_cfg["use_tiny_data"] = True
        env_cfg["tiny_start_date"] = str(
            backtest_cfg.get("dry_run_tiny_start_date", env_cfg.get("tiny_start_date", "2023-01-03")),
        )
        env_cfg["tiny_days"] = int(backtest_cfg.get("dry_run_tiny_days", env_cfg.get("tiny_days", 320)))

    start_date = _parse_calendar_date(
        backtest_cfg.get("test_start_date", "2024-01-01"),
        field_name="backtest.test_start_date",
    )
    end_date = _parse_calendar_date(
        backtest_cfg.get("test_end_date", "2026-02-20"),
        field_name="backtest.test_end_date",
    )

    best_models_report_raw = input_cfg.get("best_models_report", "best_models/best_models_report.json")
    best_models_report = Path(str(best_models_report_raw))
    if not best_models_report.is_absolute():
        best_models_report = PROJECT_ROOT / best_models_report
    profiles = _load_final_backtest_model_profiles(
        best_models_report,
        dry_run=dry_run,
        max_tracks=int(backtest_cfg.get("dry_run_max_tracks", 2)),
    )
    if not dry_run and len(profiles) > 4:
        profiles = profiles[:4]
    if not dry_run and len(profiles) < 4:
        raise RuntimeError(
            "Phase 4.3 requires four finalist models; "
            f"got {len(profiles)} model(s) from {best_models_report}",
        )

    friction_report_path = _resolve_friction_report_path(input_cfg)
    with friction_report_path.open("r", encoding="utf-8") as fp:
        friction_payload = json.load(fp) or {}
    locked_candidate = extract_locked_friction_candidate(friction_payload)
    k_live = int(locked_candidate["k_live"])
    band_weight = float(locked_candidate["band_weight"])
    band_notional = float(locked_candidate["band_notional"])
    min_weight_locked = locked_candidate.get("min_weight")
    min_trade_notional_locked = locked_candidate.get("min_trade_notional")
    min_weight = (
        float(env_cfg.get("min_weight", 0.0))
        if min_weight_locked is None
        else float(min_weight_locked)
    )
    min_trade_notional = (
        float(env_cfg.get("min_trade_notional", 0.0))
        if min_trade_notional_locked is None
        else float(min_trade_notional_locked)
    )

    threshold_raw = float(backtest_cfg.get("max_tracking_error_pct", 10.0))
    tracking_threshold_pct = threshold_raw * 100.0 if threshold_raw <= 1.0 else threshold_raw

    max_steps = backtest_cfg.get("max_steps")
    if dry_run:
        max_steps = int(backtest_cfg.get("dry_run_max_steps", 40))
    elif max_steps is not None:
        max_steps = int(max_steps)

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="four_track_lean_final_",
    )
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)

    probe_env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profiles[0]["logit_scale"]),
        cash_scale=float(profiles[0]["cash_scale"]),
        topk=k_live,
    )
    probe_env_kwargs["band_weight"] = band_weight
    probe_env_kwargs["band_notional"] = band_notional
    probe_env_kwargs["min_weight"] = min_weight
    probe_env_kwargs["min_trade_notional"] = min_trade_notional

    probe_env = StockEnv(**probe_env_kwargs)
    try:
        calendar = probe_env.calendar
        start_idx, end_idx = _resolve_eval_window_indices(
            calendar=calendar,
            start_date=start_date,
            end_date=end_date,
        )
        resolved_start_date = pd.Timestamp(calendar[start_idx]).date()
        resolved_end_date = pd.Timestamp(calendar[end_idx]).date()
    finally:
        probe_env.close()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/reports")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    data_version = str(run_cfg.get("data_version", "sp100_adj_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_four_track_lean_final_backtest",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
        start_date=resolved_start_date,
        end_date=resolved_end_date,
    )

    results: list[FinalBacktestTrackResult] = []
    track_profiles: dict[str, dict[str, Any]] = {}
    try:
        for idx, profile in enumerate(profiles, start=1):
            env_kwargs = _build_env_kwargs(
                env_cfg,
                tiny_paths,
                fee_schedule,
                logit_scale=float(profile["logit_scale"]),
                cash_scale=float(profile["cash_scale"]),
                topk=k_live,
            )
            env_kwargs["band_weight"] = band_weight
            env_kwargs["band_notional"] = band_notional
            env_kwargs["min_weight"] = min_weight
            env_kwargs["min_trade_notional"] = min_trade_notional

            track_id = f"track_{idx:02d}"
            track_slug = _sanitize_track_token(profile["model_id"])
            track_dir = run_dir / f"{track_id}_{track_slug}"
            track_dir.mkdir(parents=True, exist_ok=True)

            result = _run_single_final_backtest_track(
                track_id=track_id,
                profile=profile,
                env_kwargs=env_kwargs,
                fee_schedule=fee_schedule,
                start_idx=start_idx,
                end_idx=end_idx,
                max_steps=max_steps,
                tracking_threshold_pct=float(tracking_threshold_pct),
                track_dir=track_dir,
                manifest=manifest,
            )
            results.append(result)
            track_profiles[result.track_id] = dict(profile)
            print(
                "FOUR_TRACK_TRIAL "
                f"track={result.track_id} "
                f"model={result.model_id} "
                f"variant={result.variant} "
                f"algorithm={result.algorithm} "
                f"sharpe={result.sharpe:.6f} "
                f"total_return={result.total_return:.6f} "
                f"tracking_error_pct={result.tracking_error_pct:.6f} "
                f"report={result.report_path}",
            )
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    best_track, leaderboard = select_final_backtest_winner(results)

    lean_root = Path(lean_cfg.get("root_dir", "Lean"))
    if not lean_root.is_absolute():
        lean_root = PROJECT_ROOT / lean_root
    launcher_config = lean_root / "Launcher" / "config.json"
    launcher_dll = lean_root / "Launcher" / "bin" / "Release" / "QuantConnect.Lean.Launcher.dll"
    runtime_state = {
        "lean_root": str(lean_root),
        "launcher_config": str(launcher_config),
        "launcher_config_exists": bool(launcher_config.exists()),
        "launcher_dll": str(launcher_dll),
        "launcher_dll_exists": bool(launcher_dll.exists()),
        "dotnet_available": bool(shutil.which("dotnet")),
        "execution_mode": "proxy_ledger_replay",
    }

    tracks_payload = []
    for item in results:
        profile = track_profiles.get(item.track_id, {})
        tracks_payload.append(
            {
                "track_id": item.track_id,
                "model_id": item.model_id,
                "variant": item.variant,
                "algorithm": item.algorithm,
                "seed": item.seed,
                "logit_scale": item.logit_scale,
                "cash_scale": item.cash_scale,
                "profile_topk": item.profile_topk,
                "best_model_path": profile.get("best_model_path"),
                "source_checkpoint_path": profile.get("source_checkpoint_path"),
                "k_live": item.k_live,
                "band_weight": item.band_weight,
                "band_notional": item.band_notional,
                "min_weight": item.min_weight,
                "min_trade_notional": item.min_trade_notional,
                "n_days": item.n_days,
                "total_return": item.total_return,
                "cagr": item.cagr,
                "annualized_volatility": item.annualized_volatility,
                "sharpe": item.sharpe,
                "max_drawdown": item.max_drawdown,
                "avg_turnover_ratio": item.avg_turnover_ratio,
                "avg_orders_per_day": item.avg_orders_per_day,
                "execution_failure_rate": item.execution_failure_rate,
                "attempted_orders": item.attempted_orders,
                "failed_orders": item.failed_orders,
                "tracking_error_pct": item.tracking_error_pct,
                "tracking_passed": item.tracking_passed,
                "track_report_path": str(item.report_path),
            },
        )

    leaderboard_payload = [
        {
            "rank": rank,
            "track_id": item.track_id,
            "model_id": item.model_id,
            "variant": item.variant,
            "algorithm": item.algorithm,
            "sharpe": item.sharpe,
            "total_return": item.total_return,
            "max_drawdown": item.max_drawdown,
            "tracking_error_pct": item.tracking_error_pct,
            "track_report_path": str(item.report_path),
        }
        for rank, item in enumerate(leaderboard, start=1)
    ]

    report_payload = {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "source_best_models_report": str(best_models_report),
        "source_friction_report": str(friction_report_path),
        "blind_window": {
            "requested_start_date": str(start_date.date()),
            "requested_end_date": str(end_date.date()),
            "resolved_start_date": str(resolved_start_date),
            "resolved_end_date": str(resolved_end_date),
            "start_index": int(start_idx),
            "end_index": int(end_idx),
            "n_calendar_days": int(end_idx - start_idx + 1),
            "forced_max_steps": None if max_steps is None else int(max_steps),
        },
        "locked_execution_params": locked_candidate,
        "tracking_threshold_pct": float(tracking_threshold_pct),
        "lean_runtime": runtime_state,
        "tracks": tracks_payload,
        "leaderboard": leaderboard_payload,
        "best_track": leaderboard_payload[0],
    }

    report_path = run_dir / "four_track_final_backtest_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    pd.DataFrame(leaderboard_payload).to_csv(run_dir / "four_track_leaderboard.csv", index=False)
    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    failed_tracking = [item for item in results if not item.tracking_passed]
    print(
        "FOUR_TRACK_DONE "
        f"tracks={len(results)} "
        f"best_track={best_track.track_id} "
        f"best_model={best_track.model_id} "
        f"best_sharpe={best_track.sharpe:.6f} "
        f"best_total_return={best_track.total_return:.6f} "
        f"report={report_path}",
    )

    if failed_tracking:
        failed_ids = ", ".join(item.track_id for item in failed_tracking)
        raise RuntimeError(
            "Final four-track backtest tracking check failed for: "
            f"{failed_ids} (threshold_pct={tracking_threshold_pct:.6f})",
        )


def run_phase_b_paper_trading(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.envs import StockEnv

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)

    input_cfg = dict(config.get("input", {}))
    paper_cfg = dict(config.get("paper", {}))
    env_cfg = dict(config.get("env", {}))
    price_cfg = dict(config.get("price", {}))
    lean_cfg = dict(config.get("lean", {}))
    run_cfg = dict(config.get("run", {}))

    phase_b_price_table = validate_phase_b_price_table(price_cfg)
    env_cfg["execution_mode"] = resolve_phase_b_execution_mode(
        env_cfg.get("execution_mode", "PSEUDO_MOC_FRACTIONAL"),
    )

    if dry_run and bool(paper_cfg.get("dry_run_use_tiny_data", True)):
        env_cfg["use_tiny_data"] = True
        env_cfg["tiny_start_date"] = str(
            paper_cfg.get("dry_run_tiny_start_date", env_cfg.get("tiny_start_date", "2023-01-03")),
        )
        env_cfg["tiny_days"] = int(paper_cfg.get("dry_run_tiny_days", env_cfg.get("tiny_days", 320)))

    start_key = "dry_run_start_date" if dry_run else "start_date"
    end_key = "dry_run_end_date" if dry_run else "end_date"
    start_date = _parse_calendar_date(
        paper_cfg.get(start_key, paper_cfg.get("start_date", "2025-01-02")),
        field_name=f"paper.{start_key}",
    )
    end_date = _parse_calendar_date(
        paper_cfg.get(end_key, paper_cfg.get("end_date", "2026-02-20")),
        field_name=f"paper.{end_key}",
    )

    max_steps_key = "dry_run_max_steps" if dry_run else "max_steps"
    max_steps_raw = paper_cfg.get(max_steps_key, paper_cfg.get("max_steps"))
    max_steps = None if max_steps_raw is None else int(max_steps_raw)

    threshold_raw = float(paper_cfg.get("max_tracking_error_pct", 10.0))
    tracking_threshold_pct = threshold_raw * 100.0 if threshold_raw <= 1.0 else threshold_raw

    four_track_report = _resolve_four_track_report_path(input_cfg)
    with four_track_report.open("r", encoding="utf-8") as fp:
        four_track_payload = json.load(fp) or {}
    profile = extract_phase_b_paper_profile(four_track_payload)
    profile = _hydrate_phase_b_profile_paths(profile, report_base_dir=four_track_report.parent)

    friction_report_path = _resolve_friction_report_path(input_cfg)
    with friction_report_path.open("r", encoding="utf-8") as fp:
        friction_payload = json.load(fp) or {}
    locked_candidate = extract_locked_friction_candidate(friction_payload)
    k_live = int(locked_candidate["k_live"])
    band_weight = float(locked_candidate["band_weight"])
    band_notional = float(locked_candidate["band_notional"])
    min_weight_locked = locked_candidate.get("min_weight")
    min_trade_notional_locked = locked_candidate.get("min_trade_notional")
    min_weight = (
        float(env_cfg.get("min_weight", 0.0))
        if min_weight_locked is None
        else float(min_weight_locked)
    )
    min_trade_notional = (
        float(env_cfg.get("min_trade_notional", 0.0))
        if min_trade_notional_locked is None
        else float(min_trade_notional_locked)
    )

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="phase_b_paper_",
    )
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)

    env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profile["logit_scale"]),
        cash_scale=float(profile["cash_scale"]),
        topk=k_live,
    )
    env_kwargs["band_weight"] = band_weight
    env_kwargs["band_notional"] = band_notional
    env_kwargs["min_weight"] = min_weight
    env_kwargs["min_trade_notional"] = min_trade_notional

    probe_env = StockEnv(**env_kwargs)
    try:
        calendar = probe_env.calendar
        start_idx, end_idx = _resolve_eval_window_indices(
            calendar=calendar,
            start_date=start_date,
            end_date=end_date,
        )
        resolved_start_date = pd.Timestamp(calendar[start_idx]).date()
        resolved_end_date = pd.Timestamp(calendar[end_idx]).date()
    finally:
        probe_env.close()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/paper_trading")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    data_version = str(run_cfg.get("data_version", "sp100_phase_b_raw_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_phase_b_paper_trading",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
        start_date=resolved_start_date,
        end_date=resolved_end_date,
    )
    manifest.update(phase_b_price_table)

    paper_track_dir = run_dir / "paper_track"
    paper_track_dir.mkdir(parents=True, exist_ok=True)

    try:
        paper_result = _run_single_final_backtest_track(
            track_id="paper_track",
            profile=profile,
            env_kwargs=env_kwargs,
            fee_schedule=fee_schedule,
            start_idx=start_idx,
            end_idx=end_idx,
            max_steps=max_steps,
            tracking_threshold_pct=float(tracking_threshold_pct),
            track_dir=paper_track_dir,
            manifest=manifest,
        )
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    lean_root = Path(lean_cfg.get("root_dir", "Lean"))
    if not lean_root.is_absolute():
        lean_root = PROJECT_ROOT / lean_root
    launcher_config = lean_root / "Launcher" / "config.json"
    launcher_dll = lean_root / "Launcher" / "bin" / "Release" / "QuantConnect.Lean.Launcher.dll"
    runtime_state = {
        "lean_root": str(lean_root),
        "launcher_config": str(launcher_config),
        "launcher_config_exists": bool(launcher_config.exists()),
        "launcher_dll": str(launcher_dll),
        "launcher_dll_exists": bool(launcher_dll.exists()),
        "dotnet_available": bool(shutil.which("dotnet")),
        "execution_mode": str(env_cfg["execution_mode"]),
        "exec_mode": (
            "PSEUDO_MOC_LIMIT_FRACTIONAL"
            if str(env_cfg["execution_mode"]).upper().startswith("PSEUDO_MOC")
            else "INTRADAY"
        ),
    }

    report_payload = {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "phase_b_price_table": phase_b_price_table,
        "source_four_track_report": str(four_track_report),
        "source_friction_report": str(friction_report_path),
        "selected_profile": profile,
        "locked_execution_params": {
            "k_live": k_live,
            "band_weight": band_weight,
            "band_notional": band_notional,
            "min_weight": min_weight,
            "min_trade_notional": min_trade_notional,
        },
        "paper_window": {
            "requested_start_date": str(start_date.date()),
            "requested_end_date": str(end_date.date()),
            "resolved_start_date": str(resolved_start_date),
            "resolved_end_date": str(resolved_end_date),
            "start_index": int(start_idx),
            "end_index": int(end_idx),
            "n_calendar_days": int(end_idx - start_idx + 1),
            "forced_max_steps": None if max_steps is None else int(max_steps),
        },
        "tracking_threshold_pct": float(tracking_threshold_pct),
        "paper_metrics": {
            "n_days": int(paper_result.n_days),
            "total_return": float(paper_result.total_return),
            "cagr": float(paper_result.cagr),
            "annualized_volatility": float(paper_result.annualized_volatility),
            "sharpe": float(paper_result.sharpe),
            "max_drawdown": float(paper_result.max_drawdown),
            "avg_turnover_ratio": float(paper_result.avg_turnover_ratio),
            "avg_orders_per_day": float(paper_result.avg_orders_per_day),
            "execution_failure_rate": float(paper_result.execution_failure_rate),
            "attempted_orders": int(paper_result.attempted_orders),
            "failed_orders": int(paper_result.failed_orders),
            "tracking_error_pct": float(paper_result.tracking_error_pct),
            "tracking_passed": bool(paper_result.tracking_passed),
        },
        "track_report_path": str(paper_result.report_path),
        "lean_runtime": runtime_state,
    }

    report_path = run_dir / "phase_b_paper_trading_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    instructions_path = run_dir / "paper_trading_instructions.txt"
    instructions_path.write_text(
        "\n".join(
            [
                "Phase B paper-trading package generated.",
                "price_mode_bt=raw, price_mode_exec=raw, DataNormalizationMode=Raw.",
                f"execution_mode={env_cfg['execution_mode']} (LEAN exec_mode={runtime_state['exec_mode']}).",
                f"Use the selected profile {profile['model_id']} and keep locked K_live={k_live}.",
                "Replay paper_track/weights_bridge.csv in LEAN Algorithm.Python for pseudo-MOC fractional paper runs.",
            ],
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "PHASE_B_PAPER "
        f"model={profile['model_id']} "
        f"exec_mode={runtime_state['exec_mode']} "
        f"price_mode_bt={phase_b_price_table['price_mode_bt']} "
        f"price_mode_exec={phase_b_price_table['price_mode_exec']} "
        f"n_days={paper_result.n_days} "
        f"sharpe={paper_result.sharpe:.6f} "
        f"total_return={paper_result.total_return:.6f} "
        f"tracking_error_pct={paper_result.tracking_error_pct:.6f} "
        f"report={report_path}",
    )


def run_production_report(config: dict[str, Any], *, dry_run: bool) -> None:
    seed = int(config.get("seed", 20260303))
    input_cfg = dict(config.get("input", {}))
    report_cfg = dict(config.get("report", {}))
    run_cfg = dict(config.get("run", {}))

    phase_b_report_path = _resolve_phase_b_report_path(input_cfg)
    with phase_b_report_path.open("r", encoding="utf-8") as fp:
        phase_b_payload = json.load(fp) or {}

    track_report_raw = phase_b_payload.get("track_report_path")
    if not track_report_raw:
        raise ValueError(f"Phase-B report does not contain track_report_path: {phase_b_report_path}")
    track_report_path = Path(str(track_report_raw))
    if not track_report_path.is_absolute():
        track_report_path = phase_b_report_path.parent / track_report_path
    if not track_report_path.exists():
        raise FileNotFoundError(f"Phase-B track report does not exist: {track_report_path}")

    with track_report_path.open("r", encoding="utf-8") as fp:
        track_payload = json.load(fp) or {}
    artifacts = dict(track_payload.get("artifacts", {}))

    lean_ledger_path = _resolve_artifact_path(
        artifacts.get("lean_ledger"),
        base_dir=track_report_path.parent,
        label="lean_ledger",
    )
    local_ledger_path = _resolve_artifact_path(
        artifacts.get("local_ledger"),
        base_dir=track_report_path.parent,
        label="local_ledger",
    )

    lean_ledger = _read_ledger_artifact(lean_ledger_path)
    local_ledger = _read_ledger_artifact(local_ledger_path)

    strategy_source = str(report_cfg.get("strategy_source", "lean_ledger")).strip().lower()
    if strategy_source == "local_ledger":
        strategy_frame = local_ledger.copy()
    else:
        strategy_source = "lean_ledger"
        strategy_frame = lean_ledger.copy()

    benchmark_mode = str(report_cfg.get("benchmark_mode", "local_ledger")).strip().lower()
    benchmark_source = "cash"
    benchmark_nav = pd.Series(
        np.full(len(strategy_frame), float(strategy_frame["nav_after_trade"].iloc[0]), dtype=np.float64),
        index=strategy_frame.index,
    )
    optional_lean_benchmark = pd.DataFrame(columns=["date", "value"])
    optional_lean_strategy = pd.DataFrame(columns=["date", "value"])
    lean_result_path: Path | None = None

    if benchmark_mode == "local_ledger":
        benchmark_source = "local_ledger"
        local_by_date = local_ledger.set_index("date")
        benchmark_nav = strategy_frame["date"].map(local_by_date["nav_after_trade"])
        benchmark_nav = benchmark_nav.astype(float).ffill().bfill()
    elif benchmark_mode == "lean_json":
        lean_result_path = _resolve_optional_lean_result_path(input_cfg)
        if lean_result_path is not None:
            with lean_result_path.open("r", encoding="utf-8") as fp:
                lean_result_payload = json.load(fp) or {}
            parsed_series = parse_lean_chart_series(lean_result_payload)
            optional_lean_strategy = parsed_series["strategy"]
            optional_lean_benchmark = parsed_series["benchmark"]
            if not optional_lean_benchmark.empty:
                benchmark_series = optional_lean_benchmark.copy()
                benchmark_series["benchmark_index"] = (
                    benchmark_series["value"] / max(float(benchmark_series["value"].iloc[0]), 1e-12)
                )
                strategy_dates = strategy_frame[["date"]].sort_values("date")
                benchmark_aligned = pd.merge_asof(
                    strategy_dates,
                    benchmark_series[["date", "benchmark_index"]].sort_values("date"),
                    on="date",
                    direction="backward",
                )
                benchmark_aligned["benchmark_index"] = benchmark_aligned["benchmark_index"].ffill().fillna(1.0)
                benchmark_nav = (
                    benchmark_aligned["benchmark_index"]
                    * float(strategy_frame["nav_after_trade"].iloc[0])
                )
                benchmark_source = "lean_json_benchmark"
            else:
                benchmark_source = "cash"
                benchmark_nav = pd.Series(
                    np.full(len(strategy_frame), float(strategy_frame["nav_after_trade"].iloc[0]), dtype=np.float64),
                    index=strategy_frame.index,
                )
        else:
            benchmark_source = "cash"
    else:
        benchmark_mode = "cash"

    curve_df = pd.DataFrame(
        {
            "date": strategy_frame["date"],
            "strategy_nav": strategy_frame["nav_after_trade"].astype(float),
            "benchmark_nav": benchmark_nav.astype(float),
        },
    )
    curve_df = curve_df.sort_values("date", kind="mergesort").reset_index(drop=True)
    curve_df["benchmark_nav"] = curve_df["benchmark_nav"].ffill().bfill()
    strategy_start_nav = max(float(curve_df["strategy_nav"].iloc[0]), 1e-12)
    benchmark_start_nav = max(float(curve_df["benchmark_nav"].iloc[0]), 1e-12)
    curve_df["strategy_index"] = curve_df["strategy_nav"] / strategy_start_nav
    curve_df["benchmark_index"] = curve_df["benchmark_nav"] / benchmark_start_nav
    curve_df["excess_index"] = curve_df["strategy_index"] - curve_df["benchmark_index"]

    periods_cfg = report_cfg.get("periods", [5, 20, 60, "YTD", "ALL"])
    periods = list(periods_cfg) if isinstance(periods_cfg, (list, tuple)) else [periods_cfg]
    period_comparison = build_period_return_comparison(curve_df, periods=periods)
    if not period_comparison:
        period_comparison = build_period_return_comparison(curve_df, periods=["ALL"])

    strategy_nav = curve_df["strategy_nav"].to_numpy(dtype=np.float64)
    benchmark_nav_array = curve_df["benchmark_nav"].to_numpy(dtype=np.float64)
    if strategy_nav.size >= 2:
        strategy_log_returns = np.log(
            np.maximum(strategy_nav[1:], 1e-12) / np.maximum(strategy_nav[:-1], 1e-12),
        )
        benchmark_log_returns = np.log(
            np.maximum(benchmark_nav_array[1:], 1e-12) / np.maximum(benchmark_nav_array[:-1], 1e-12),
        )
    else:
        strategy_log_returns = np.asarray([], dtype=np.float64)
        benchmark_log_returns = np.asarray([], dtype=np.float64)

    n_days = int(len(curve_df))
    initial_nav = float(strategy_frame["nav_before_trade"].iloc[0])
    final_nav = float(strategy_nav[-1])
    total_return = final_nav / max(initial_nav, 1e-12) - 1.0
    benchmark_final_nav = float(benchmark_nav_array[-1])
    benchmark_total_return = benchmark_final_nav / max(float(curve_df["benchmark_nav"].iloc[0]), 1e-12) - 1.0
    cagr = float(np.exp(float(strategy_log_returns.sum()) * (252.0 / max(n_days, 1))) - 1.0)
    annualized_volatility = (
        float(np.sqrt(252.0) * float(strategy_log_returns.std(ddof=1)))
        if strategy_log_returns.size >= 2
        else 0.0
    )
    sharpe = _compute_val_sharpe(strategy_log_returns)
    max_drawdown = _compute_max_drawdown(strategy_nav)

    turnover_ratio = strategy_frame["turnover_ratio"].to_numpy(dtype=np.float64)
    fee_ratio = strategy_frame["fee_ratio"].to_numpy(dtype=np.float64)
    total_turnover_dollar = float(strategy_frame["turnover_dollar"].sum())
    total_fees_dollar = float(strategy_frame["fees_dollar"].sum())
    avg_turnover_ratio = float(np.mean(turnover_ratio)) if turnover_ratio.size > 0 else 0.0
    p95_turnover_ratio = float(np.percentile(turnover_ratio, 95)) if turnover_ratio.size > 0 else 0.0
    avg_fee_bps = float(np.mean(fee_ratio) * 10_000.0) if fee_ratio.size > 0 else 0.0
    friction_loss_pct_nav = float(total_fees_dollar / max(initial_nav, 1e-12) * 100.0)
    execution_drag_dollar = float(benchmark_final_nav - final_nav)
    execution_drag_pct = float((benchmark_total_return - total_return) * 100.0)

    turnover_monthly = strategy_frame.copy()
    turnover_monthly["month"] = turnover_monthly["date"].dt.to_period("M").astype(str)
    turnover_monthly_summary = (
        turnover_monthly.groupby("month", as_index=False)
        .agg(
            days=("date", "count"),
            turnover_dollar=("turnover_dollar", "sum"),
            fees_dollar=("fees_dollar", "sum"),
            avg_turnover_ratio=("turnover_ratio", "mean"),
            avg_fee_bps=("fee_ratio", lambda s: float(np.mean(s) * 10_000.0)),
        )
        .sort_values("month", kind="mergesort")
        .reset_index(drop=True)
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/reports")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    equity_curve_csv = run_dir / "production_equity_curve.csv"
    curve_output = curve_df.copy()
    curve_output["date"] = curve_output["date"].dt.strftime("%Y-%m-%d")
    curve_output.to_csv(equity_curve_csv, index=False)

    period_csv = run_dir / "production_period_comparison.csv"
    pd.DataFrame(period_comparison).to_csv(period_csv, index=False)

    turnover_csv = run_dir / "production_turnover_summary.csv"
    turnover_monthly_summary.to_csv(turnover_csv, index=False)

    equity_curve_svg = run_dir / "equity_curve.svg"
    x_labels = curve_df["date"].dt.strftime("%Y-%m-%d").tolist()
    _write_line_chart_svg(
        path=equity_curve_svg,
        title="Production Equity Curve (Strategy vs Benchmark)",
        x_labels=x_labels,
        series_payload=[
            ("Strategy", curve_df["strategy_index"].to_numpy(dtype=np.float64), "#1f77b4"),
            ("Benchmark", curve_df["benchmark_index"].to_numpy(dtype=np.float64), "#ff7f0e"),
        ],
    )

    period_svg = run_dir / "period_benchmark_comparison.svg"
    labels = [str(item["period"]) for item in period_comparison]
    strategy_vals = np.asarray([float(item["strategy_return"]) * 100.0 for item in period_comparison])
    benchmark_vals = np.asarray([float(item["benchmark_return"]) * 100.0 for item in period_comparison])
    _write_grouped_bar_chart_svg(
        path=period_svg,
        title="Period Return Comparison (%)",
        labels=labels,
        strategy_values=strategy_vals,
        benchmark_values=benchmark_vals,
    )

    source_manifest = phase_b_payload.get("manifest", {})
    data_version = str(
        run_cfg.get("data_version", source_manifest.get("data_version", "sp100_phase_b_raw_v1")),
    )
    fee_schedule_id = str(
        run_cfg.get("fee_schedule_id", source_manifest.get("fee_schedule_id", "Moomoo_US_2025_08")),
    )
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_production_report",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
        start_date=curve_df["date"].iloc[0],
        end_date=curve_df["date"].iloc[-1],
    )

    summary_metrics = {
        "n_days": n_days,
        "initial_nav": float(initial_nav),
        "final_nav": float(final_nav),
        "total_return": float(total_return),
        "benchmark_total_return": float(benchmark_total_return),
        "excess_return": float(total_return - benchmark_total_return),
        "cagr": float(cagr),
        "annualized_volatility": float(annualized_volatility),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown),
    }

    turnover_stats = {
        "total_turnover_dollar": float(total_turnover_dollar),
        "total_fees_dollar": float(total_fees_dollar),
        "avg_turnover_ratio": float(avg_turnover_ratio),
        "p95_turnover_ratio": float(p95_turnover_ratio),
        "avg_daily_fee_bps": float(avg_fee_bps),
        "friction_loss_pct_nav": float(friction_loss_pct_nav),
        "execution_drag_dollar": float(execution_drag_dollar),
        "execution_drag_pct": float(execution_drag_pct),
    }

    report_payload = {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "source_phase_b_report": str(phase_b_report_path),
        "source_track_report": str(track_report_path),
        "source_lean_ledger": str(lean_ledger_path),
        "source_local_ledger": str(local_ledger_path),
        "source_lean_result_json": None if lean_result_path is None else str(lean_result_path),
        "strategy_source": strategy_source,
        "benchmark_mode": benchmark_mode,
        "benchmark_source": benchmark_source,
        "summary_metrics": summary_metrics,
        "turnover_stats": turnover_stats,
        "period_comparison": period_comparison,
        "artifacts": {
            "equity_curve_csv": str(equity_curve_csv),
            "period_comparison_csv": str(period_csv),
            "turnover_summary_csv": str(turnover_csv),
            "equity_curve_svg": str(equity_curve_svg),
            "period_comparison_svg": str(period_svg),
        },
        "phase_b_metrics": phase_b_payload.get("paper_metrics", {}),
        "track_metrics": track_payload.get("metrics", {}),
        "lean_chart_points": {
            "strategy": int(len(optional_lean_strategy)),
            "benchmark": int(len(optional_lean_benchmark)),
        },
    }

    report_path = run_dir / "production_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    markdown_path = run_dir / "production_report.md"
    markdown_lines = [
        "# Production Report",
        "",
        f"- source_phase_b_report: `{phase_b_report_path}`",
        f"- source_track_report: `{track_report_path}`",
        f"- strategy_source: `{strategy_source}`",
        f"- benchmark_source: `{benchmark_source}`",
        "",
        "## Metrics",
        "",
        "| metric | value |",
        "| --- | ---: |",
        f"| total_return | {summary_metrics['total_return']:.6f} |",
        f"| benchmark_total_return | {summary_metrics['benchmark_total_return']:.6f} |",
        f"| excess_return | {summary_metrics['excess_return']:.6f} |",
        f"| sharpe | {summary_metrics['sharpe']:.6f} |",
        f"| max_drawdown | {summary_metrics['max_drawdown']:.6f} |",
        f"| total_fees_dollar | {turnover_stats['total_fees_dollar']:.6f} |",
        f"| avg_turnover_ratio | {turnover_stats['avg_turnover_ratio']:.6f} |",
        "",
        "## Artifacts",
        "",
        f"- equity curve: `{equity_curve_svg}`",
        f"- period comparison: `{period_svg}`",
        f"- equity curve csv: `{equity_curve_csv}`",
        f"- turnover summary csv: `{turnover_csv}`",
        "",
    ]
    markdown_path.write_text("\n".join(markdown_lines), encoding="utf-8")

    print(
        "PRODUCTION_REPORT "
        f"n_days={n_days} "
        f"strategy_total_return={total_return:.6f} "
        f"benchmark_total_return={benchmark_total_return:.6f} "
        f"total_fees_dollar={total_fees_dollar:.6f} "
        f"report={report_path}",
    )


def run_phase4_production_report_real(config: dict[str, Any], *, dry_run: bool) -> None:
    if dry_run:
        raise ValueError("phase4_production_report_real forbids --dry-run; run REAL only.")

    runtime_mode = _resolve_run_mode(config, dry_run=bool(dry_run))
    if runtime_mode != "REAL":
        raise ValueError(
            "phase4_production_report_real requires run_mode=REAL and env.use_tiny_data=false.",
        )

    from src.metrics import compute_portfolio_metrics, compute_trading_metrics

    seed = int(config.get("seed", 20260304))
    input_cfg = dict(config.get("input", {}))
    report_cfg = dict(config.get("report", {}))
    run_cfg = dict(config.get("run", {}))

    four_track_report_path = _resolve_four_track_report_path(input_cfg)
    with four_track_report_path.open("r", encoding="utf-8") as fp:
        track_payload = json.load(fp) or {}

    source_manifest = track_payload.get("manifest", {})
    if not isinstance(source_manifest, dict):
        source_manifest = {}
    source_run_mode = str(
        source_manifest.get("run_mode", track_payload.get("run_mode", "")),
    ).strip().upper()
    if source_run_mode != "REAL":
        raise ValueError(
            "phase4_production_report_real requires four_track report manifest.run_mode=REAL; "
            f"got {source_run_mode or '<missing>'}.",
        )
    lean_runtime_payload = track_payload.get("lean_runtime", {})
    if not isinstance(lean_runtime_payload, dict):
        lean_runtime_payload = {}
    source_execution_mode = str(lean_runtime_payload.get("execution_mode", "")).strip().lower()
    if source_execution_mode == "proxy_ledger_replay":
        raise ValueError(
            "phase4_production_report_real forbids source four_track report generated with "
            "lean_runtime.execution_mode=proxy_ledger_replay.",
        )

    lean_ledger_raw = track_payload.get("source_lean_ledger")
    if lean_ledger_raw is None:
        artifacts = track_payload.get("artifacts", {})
        if isinstance(artifacts, dict):
            lean_ledger_raw = artifacts.get("source_lean_ledger", artifacts.get("lean_ledger"))
    lean_ledger_path = _resolve_artifact_path(
        lean_ledger_raw,
        base_dir=four_track_report_path.parent,
        label="source_lean_ledger",
    )
    lean_ledger = _read_ledger_artifact(lean_ledger_path)
    if lean_ledger.empty:
        raise RuntimeError(f"LEAN ledger is empty: {lean_ledger_path}")

    strategy_frame = lean_ledger.copy()
    strategy_frame["date"] = pd.to_datetime(strategy_frame["date"]).dt.normalize()
    strategy_frame = strategy_frame.sort_values("date", kind="mergesort")
    strategy_frame = strategy_frame.drop_duplicates("date", keep="last").reset_index(drop=True)
    if strategy_frame.empty:
        raise RuntimeError(f"LEAN ledger has no usable rows after normalization: {lean_ledger_path}")

    strategy_nav = strategy_frame["nav"].astype(float)
    benchmark_nav = strategy_nav.copy()
    benchmark_source = "lean_ledger_strategy"
    optional_lean_strategy = pd.DataFrame(columns=["date", "value"])
    optional_lean_benchmark = pd.DataFrame(columns=["date", "value"])
    lean_result_path = _resolve_optional_lean_result_path(input_cfg)

    if lean_result_path is not None:
        with lean_result_path.open("r", encoding="utf-8") as fp:
            lean_result_payload = json.load(fp) or {}
        parsed_series = parse_lean_chart_series(lean_result_payload)
        optional_lean_strategy = parsed_series["strategy"]
        optional_lean_benchmark = parsed_series["benchmark"]
        if not optional_lean_benchmark.empty:
            benchmark_series = optional_lean_benchmark.copy()
            benchmark_series["date"] = (
                pd.to_datetime(benchmark_series["date"]).dt.normalize().astype("datetime64[ns]")
            )
            benchmark_series["benchmark_index"] = (
                benchmark_series["value"] / max(float(benchmark_series["value"].iloc[0]), 1e-12)
            )
            strategy_dates = strategy_frame[["date"]].sort_values("date")
            strategy_dates["date"] = (
                pd.to_datetime(strategy_dates["date"]).dt.normalize().astype("datetime64[ns]")
            )
            benchmark_aligned = pd.merge_asof(
                strategy_dates,
                benchmark_series[["date", "benchmark_index"]].sort_values("date"),
                on="date",
                direction="backward",
            )
            benchmark_aligned["benchmark_index"] = benchmark_aligned["benchmark_index"].ffill().fillna(1.0)
            benchmark_nav = benchmark_aligned["benchmark_index"] * max(float(strategy_nav.iloc[0]), 1e-12)
            benchmark_source = "lean_json_benchmark"

    curve_df = pd.DataFrame(
        {
            "date": strategy_frame["date"],
            "strategy_nav": strategy_nav.astype(float),
            "benchmark_nav": benchmark_nav.astype(float),
        },
    )
    curve_df = curve_df.sort_values("date", kind="mergesort").reset_index(drop=True)
    curve_df["benchmark_nav"] = curve_df["benchmark_nav"].ffill().bfill()

    strategy_start_nav = max(float(curve_df["strategy_nav"].iloc[0]), 1e-12)
    benchmark_start_nav = max(float(curve_df["benchmark_nav"].iloc[0]), 1e-12)
    curve_df["strategy_index"] = curve_df["strategy_nav"] / strategy_start_nav
    curve_df["benchmark_index"] = curve_df["benchmark_nav"] / benchmark_start_nav
    curve_df["excess_index"] = curve_df["strategy_index"] - curve_df["benchmark_index"]

    periods_cfg = report_cfg.get("periods", [5, 20, 60, "YTD", "ALL"])
    periods = list(periods_cfg) if isinstance(periods_cfg, (list, tuple)) else [periods_cfg]
    period_comparison = build_period_return_comparison(curve_df, periods=periods)
    if not period_comparison:
        period_comparison = build_period_return_comparison(curve_df, periods=["ALL"])

    trading_days_per_year = float(
        report_cfg.get("trading_days_per_year", source_manifest.get("trading_days_per_year", 252.0)),
    )
    risk_free_rate = float(report_cfg.get("risk_free_rate", 0.0))
    portfolio_metrics = compute_portfolio_metrics(
        nav_series=strategy_frame["nav"].to_numpy(dtype=np.float64),
        log_returns=strategy_frame["log_return"].to_numpy(dtype=np.float64),
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
    )
    trading_metrics = compute_trading_metrics(
        turnover_dollar=strategy_frame["turnover"].to_numpy(dtype=np.float64),
        weights_cash=strategy_frame["weights_cash"].to_numpy(dtype=np.float64),
        costs_total=strategy_frame["costs_total"].to_numpy(dtype=np.float64),
        nav_before_trade=strategy_frame["nav_before_trade"].to_numpy(dtype=np.float64),
        min_trade_notional=float(report_cfg.get("min_trade_notional", 1e-12)),
    )
    costs_summary = dict(trading_metrics.get("costs_summary", {}))

    n_days = int(len(strategy_frame))
    initial_nav = float(strategy_frame["nav_before_trade"].iloc[0])
    final_nav = float(strategy_frame["nav"].iloc[-1])
    benchmark_total_return = (
        float(curve_df["benchmark_nav"].iloc[-1]) / max(float(curve_df["benchmark_nav"].iloc[0]), 1e-12) - 1.0
    )

    turnover_monthly = strategy_frame.copy()
    turnover_monthly["month"] = turnover_monthly["date"].dt.to_period("M").astype(str)
    turnover_monthly_summary = (
        turnover_monthly.groupby("month", as_index=False)
        .agg(
            days=("date", "count"),
            turnover_dollar=("turnover_dollar", "sum"),
            fees_dollar=("fees_dollar", "sum"),
            avg_turnover_ratio=("turnover_ratio", "mean"),
            avg_fee_bps=("fee_ratio", lambda s: float(np.mean(s) * 10_000.0)),
        )
        .sort_values("month", kind="mergesort")
        .reset_index(drop=True)
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/reports")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    equity_curve_csv = run_dir / "production_equity_curve.csv"
    curve_output = curve_df.copy()
    curve_output["date"] = curve_output["date"].dt.strftime("%Y-%m-%d")
    curve_output.to_csv(equity_curve_csv, index=False)

    period_csv = run_dir / "production_period_comparison.csv"
    pd.DataFrame(period_comparison).to_csv(period_csv, index=False)

    turnover_csv = run_dir / "production_turnover_summary.csv"
    turnover_monthly_summary.to_csv(turnover_csv, index=False)

    equity_curve_svg = run_dir / "equity_curve.svg"
    x_labels = curve_df["date"].dt.strftime("%Y-%m-%d").tolist()
    _write_line_chart_svg(
        path=equity_curve_svg,
        title="Phase 4 REAL Production Equity Curve (LEAN)",
        x_labels=x_labels,
        series_payload=[
            ("Strategy (LEAN)", curve_df["strategy_index"].to_numpy(dtype=np.float64), "#1f77b4"),
            ("Benchmark", curve_df["benchmark_index"].to_numpy(dtype=np.float64), "#ff7f0e"),
        ],
    )

    period_svg = run_dir / "period_benchmark_comparison.svg"
    labels = [str(item["period"]) for item in period_comparison]
    strategy_vals = np.asarray([float(item["strategy_return"]) * 100.0 for item in period_comparison])
    benchmark_vals = np.asarray([float(item["benchmark_return"]) * 100.0 for item in period_comparison])
    _write_grouped_bar_chart_svg(
        path=period_svg,
        title="Phase 4 REAL Period Return Comparison (%)",
        labels=labels,
        strategy_values=strategy_vals,
        benchmark_values=benchmark_vals,
    )

    data_version = str(run_cfg.get("data_version", source_manifest.get("data_version", "sp100_adj_v1")))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", source_manifest.get("fee_schedule_id", "Moomoo_US_2025_08")))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_production_report_real",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=False,
        start_date=curve_df["date"].iloc[0],
        end_date=curve_df["date"].iloc[-1],
        run_mode="REAL",
    )

    summary_metrics = {
        "n_days": n_days,
        "initial_nav": float(initial_nav),
        "final_nav": float(final_nav),
        "total_return": float(portfolio_metrics["total_return"]),
        "cagr": float(portfolio_metrics["cagr"]),
        "sharpe": float(portfolio_metrics["sharpe"]),
        "max_drawdown": float(portfolio_metrics["max_drawdown"]),
        "turnover": float(trading_metrics["turnover"]),
        "total_fees_dollar": float(costs_summary.get("total_costs", 0.0)),
        "benchmark_total_return": float(benchmark_total_return),
        "excess_return": float(portfolio_metrics["total_return"] - benchmark_total_return),
    }

    turnover_stats = {
        "trade_count": int(trading_metrics["trade_count"]),
        "avg_cash_weight": float(trading_metrics["avg_cash_weight"]),
        "costs_summary": costs_summary,
        "benchmark_source": benchmark_source,
    }

    report_payload = {
        "manifest": manifest,
        "run_mode": "REAL",
        "dry_run": False,
        "source_four_track_report": str(four_track_report_path),
        "source_lean_ledger": str(lean_ledger_path),
        "source_lean_result_json": None if lean_result_path is None else str(lean_result_path),
        "strategy_source": "lean_ledger",
        "benchmark_source": benchmark_source,
        "source_lean_execution_mode": source_execution_mode or None,
        "summary_metrics": summary_metrics,
        "turnover_stats": turnover_stats,
        "period_comparison": period_comparison,
        "artifacts": {
            "equity_curve_csv": str(equity_curve_csv),
            "period_comparison_csv": str(period_csv),
            "turnover_summary_csv": str(turnover_csv),
            "equity_curve_svg": str(equity_curve_svg),
            "period_comparison_svg": str(period_svg),
        },
        "lean_chart_points": {
            "strategy": int(len(optional_lean_strategy)),
            "benchmark": int(len(optional_lean_benchmark)),
        },
    }

    report_path = run_dir / "production_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    markdown_path = run_dir / "production_report.md"
    markdown_lines = [
        "# Phase 4 REAL Production Report",
        "",
        f"- run_mode: `REAL`",
        f"- source_four_track_report: `{four_track_report_path}`",
        f"- source_lean_ledger: `{lean_ledger_path}`",
        f"- source_lean_result_json: `{lean_result_path}`" if lean_result_path is not None else "- source_lean_result_json: `None`",
        f"- strategy_source: `lean_ledger`",
        f"- benchmark_source: `{benchmark_source}`",
        "",
        "## Summary Metrics",
        "",
        "| metric | value |",
        "| --- | ---: |",
        f"| total_return | {summary_metrics['total_return']:.6f} |",
        f"| cagr | {summary_metrics['cagr']:.6f} |",
        f"| sharpe | {summary_metrics['sharpe']:.6f} |",
        f"| max_drawdown | {summary_metrics['max_drawdown']:.6f} |",
        f"| turnover | {summary_metrics['turnover']:.6f} |",
        f"| total_fees_dollar | {summary_metrics['total_fees_dollar']:.6f} |",
        "",
        "## Artifacts",
        "",
        f"- equity curve: `{equity_curve_svg}`",
        f"- period comparison: `{period_svg}`",
        f"- equity curve csv: `{equity_curve_csv}`",
        f"- turnover summary csv: `{turnover_csv}`",
        "",
    ]
    markdown_path.write_text("\n".join(markdown_lines), encoding="utf-8")

    print(
        "PHASE4_PRODUCTION_REPORT_REAL "
        f"n_days={n_days} "
        f"total_return={summary_metrics['total_return']:.6f} "
        f"cagr={summary_metrics['cagr']:.6f} "
        f"sharpe={summary_metrics['sharpe']:.6f} "
        f"max_drawdown={summary_metrics['max_drawdown']:.6f} "
        f"turnover={summary_metrics['turnover']:.6f} "
        f"total_fees_dollar={summary_metrics['total_fees_dollar']:.6f} "
        f"report={report_path}",
    )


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
