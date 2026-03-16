from __future__ import annotations

"""Shared Phase 4 profile/report loading helpers."""

import json
from pathlib import Path
from typing import Any

from src.artifact_resolver import resolve_phase3_best_models_report_path
from src.pipeline.phase4.runtime_helpers import PROJECT_ROOT


def _resolve_best_models_report_path(input_cfg: dict[str, Any]) -> Path:
    return resolve_phase3_best_models_report_path(
        PROJECT_ROOT,
        input_cfg.get("best_models_report"),
    )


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
