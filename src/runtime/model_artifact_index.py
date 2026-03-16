from __future__ import annotations

"""Build a compact lineage/spec index for promoted model artifacts."""

import json
from pathlib import Path
from typing import Any

from src.pipeline.model_runtime_helpers import _normalize_algorithm_name, _parse_variant_signature


PHASE2_BASELINES_POINTER = "artifacts/promoted/phase2_baselines/current/pointer_manifest.json"
PHASE2_BASELINES_FALLBACK = "baseline_models/baseline_report.json"
PHASE3_WINNERS_POINTER = "artifacts/promoted/phase3_winners/current/pointer_manifest.json"
PHASE3_WINNERS_FALLBACK = "best_models/best_models_report.json"
CURRENT_MATRIX_TRAIN_CONFIG = "conf/train/matrix_18_sac_real.yaml"
CURRENT_MATRIX_MODEL_CONFIG = "conf/model/matrix_core.yaml"


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as fp:
            payload = json.load(fp)
    except Exception:
        return None
    if isinstance(payload, (dict, list)):
        return payload
    return None


def _resolve_non_strict(path: Path) -> Path:
    return path.resolve(strict=False)


def _is_under(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _try_relocate_to_repo(project_root: Path, path: Path) -> Path | None:
    project_root_resolved = _resolve_non_strict(project_root)
    path_resolved = _resolve_non_strict(path)
    if _is_under(project_root_resolved, path_resolved):
        return path_resolved

    project_name = project_root_resolved.name
    parts = path_resolved.parts
    for idx, part in enumerate(parts):
        if part != project_name:
            continue
        candidate = project_root_resolved.joinpath(*parts[idx + 1 :])
        if candidate.exists():
            return candidate
    return None


def _resolve_path(project_root: Path, raw_path: Any) -> Path | None:
    if raw_path in (None, ""):
        return None
    text = str(raw_path).strip()
    if not text:
        return None
    path = Path(text)
    if not path.is_absolute():
        return project_root / path
    return _try_relocate_to_repo(project_root, path) or path


def _rel(project_root: Path, path: Path | None) -> str | None:
    if path is None:
        return None
    resolved = _resolve_non_strict(path)
    project_root_resolved = _resolve_non_strict(project_root)
    if _is_under(project_root_resolved, resolved):
        return str(resolved.relative_to(project_root_resolved))
    return str(path)


def _path_payload(project_root: Path, path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return {
        "path": _rel(project_root, path),
        "exists": bool(path.exists()),
    }


def _resolve_report_from_pointer(
    project_root: Path,
    *,
    pointer_relative_path: str,
    fallback_relative_path: str,
) -> tuple[Path, dict[str, Any] | None]:
    pointer_path = project_root / pointer_relative_path
    pointer_payload = _load_json(pointer_path)
    if isinstance(pointer_payload, dict):
        report_path = _resolve_path(project_root, pointer_payload.get("canonical_report_path"))
        if report_path is not None:
            return report_path, pointer_payload
    return project_root / fallback_relative_path, pointer_payload if isinstance(pointer_payload, dict) else None


def _find_ancestor_named(path: Path | None, *, prefix: str) -> Path | None:
    if path is None:
        return None
    for parent in path.parents:
        if parent.name.startswith(prefix):
            return parent
    return None


def _baseline_entry(
    project_root: Path,
    *,
    item: dict[str, Any],
    report_path: Path,
    source_matrix_report_path: Path | None,
) -> dict[str, Any]:
    variant = str(item.get("variant", ""))
    temporal, mixer, execution_mapping = _parse_variant_signature(variant)
    artifact_path = _resolve_path(project_root, item.get("baseline_checkpoint_path"))
    spec_sidecar_path = artifact_path.with_suffix(".spec.json") if artifact_path is not None else None
    source_checkpoint_path = _resolve_path(project_root, item.get("source_checkpoint_path"))
    source_run_dir = source_checkpoint_path.parent.parent if source_checkpoint_path is not None and source_checkpoint_path.parent.name == "checkpoints" else None
    source_run_manifest_path = source_run_dir / "run_manifest.json" if source_run_dir is not None else None

    return {
        "artifact_kind": "baseline_model",
        "artifact_path": _rel(project_root, artifact_path),
        "artifact_exists": bool(artifact_path and artifact_path.exists()),
        "spec_sidecar_path": _rel(project_root, spec_sidecar_path),
        "spec_sidecar_exists": bool(spec_sidecar_path and spec_sidecar_path.exists()),
        "variant": variant,
        "encoder": temporal,
        "mixer": mixer,
        "mapping": execution_mapping,
        "algorithm": "sac",
        "group_key": item.get("group_key"),
        "group_rank": item.get("group_rank"),
        "seed": item.get("seed"),
        "logit_scale": item.get("logit_scale"),
        "cash_scale": item.get("cash_scale"),
        "val_sharpe": item.get("val_sharpe"),
        "total_return": item.get("total_return"),
        "source_checkpoint_path": _rel(project_root, source_checkpoint_path),
        "source_checkpoint_exists": bool(source_checkpoint_path and source_checkpoint_path.exists()),
        "source_run_dir": _rel(project_root, source_run_dir),
        "architecture_source_type": "variant_plus_matrix_defaults",
        "architecture_source_note": (
            "Baseline promotion stores variant identity and scale/seed metadata, "
            "but not a per-artifact trial_spec snapshot. Reconstruct exact shape from "
            "the variant name plus the Phase 2 matrix config family."
        ),
        "detail_paths": {
            "promotion_report_path": _path_payload(project_root, report_path),
            "source_matrix_report_path": _path_payload(project_root, source_matrix_report_path),
            "source_run_manifest_path": _path_payload(project_root, source_run_manifest_path),
            "current_matrix_train_config_path": _path_payload(project_root, project_root / CURRENT_MATRIX_TRAIN_CONFIG),
            "current_matrix_model_config_path": _path_payload(project_root, project_root / CURRENT_MATRIX_MODEL_CONFIG),
            "spec_sidecar_path": _path_payload(project_root, spec_sidecar_path),
        },
    }


def _best_entry(
    project_root: Path,
    *,
    item: dict[str, Any],
    report_path: Path,
    source_final_optuna_report_path: Path | None,
    trial_registry_path: Path | None,
) -> dict[str, Any]:
    artifact_path = _resolve_path(project_root, item.get("best_model_path"))
    spec_sidecar_path = artifact_path.with_suffix(".spec.json") if artifact_path is not None else None
    source_checkpoint_path = _resolve_path(project_root, item.get("source_checkpoint_path"))
    source_trial_dir = _find_ancestor_named(source_checkpoint_path, prefix="trial_")
    trial_spec_path = source_trial_dir / "trial_spec.json" if source_trial_dir is not None else None
    trial_summary_path = source_trial_dir / "trial_summary.json" if source_trial_dir is not None else None
    trial_state_path = source_trial_dir / "trial_state.json" if source_trial_dir is not None else None

    return {
        "artifact_kind": "best_model",
        "artifact_path": _rel(project_root, artifact_path),
        "artifact_exists": bool(artifact_path and artifact_path.exists()),
        "spec_sidecar_path": _rel(project_root, spec_sidecar_path),
        "spec_sidecar_exists": bool(spec_sidecar_path and spec_sidecar_path.exists()),
        "variant": item.get("variant"),
        "encoder": item.get("encoder"),
        "mixer": item.get("mixer"),
        "mapping": item.get("mapping"),
        "algorithm": _normalize_algorithm_name(str(item.get("algorithm", ""))),
        "group": item.get("group"),
        "group_rank": item.get("group_rank"),
        "lookback": item.get("lookback"),
        "topk": item.get("topk"),
        "logit_scale": item.get("logit_scale"),
        "cash_scale": item.get("cash_scale"),
        "seed": item.get("seed"),
        "trial_id": item.get("trial_id"),
        "val_sharpe": item.get("val_sharpe"),
        "total_return": item.get("total_return"),
        "rl_overrides": item.get("rl_overrides"),
        "source_checkpoint_path": _rel(project_root, source_checkpoint_path),
        "source_checkpoint_exists": bool(source_checkpoint_path and source_checkpoint_path.exists()),
        "source_trial_dir": _rel(project_root, source_trial_dir),
        "architecture_source_type": "per_trial_spec",
        "architecture_source_note": (
            "Best-model promotion keeps compact architecture fields in best_models_report.json "
            "and the exact per-trial spec in the source trial directory."
        ),
        "detail_paths": {
            "promotion_report_path": _path_payload(project_root, report_path),
            "source_final_optuna_report_path": _path_payload(project_root, source_final_optuna_report_path),
            "trial_registry_path": _path_payload(project_root, trial_registry_path),
            "trial_spec_path": _path_payload(project_root, trial_spec_path),
            "trial_summary_path": _path_payload(project_root, trial_summary_path),
            "trial_state_path": _path_payload(project_root, trial_state_path),
            "spec_sidecar_path": _path_payload(project_root, spec_sidecar_path),
        },
    }


def _build_baseline_models_index(project_root: Path) -> dict[str, Any]:
    report_path, pointer_payload = _resolve_report_from_pointer(
        project_root,
        pointer_relative_path=PHASE2_BASELINES_POINTER,
        fallback_relative_path=PHASE2_BASELINES_FALLBACK,
    )
    report = _load_json(report_path)
    payload = report if isinstance(report, dict) else {}
    source_matrix_report_path = _resolve_path(project_root, payload.get("source_matrix_report"))
    selected_models = list(payload.get("selected_models", []))

    return {
        "pointer_path": PHASE2_BASELINES_POINTER,
        "pointer_payload": pointer_payload,
        "report_path": _rel(project_root, report_path),
        "report_exists": bool(report_path.exists()),
        "selected_count": len(selected_models),
        "architecture_source_type": "variant_plus_matrix_defaults",
        "selected_models": [
            _baseline_entry(
                project_root,
                item=dict(item),
                report_path=report_path,
                source_matrix_report_path=source_matrix_report_path,
            )
            for item in selected_models
            if isinstance(item, dict)
        ],
    }


def _build_best_models_index(project_root: Path) -> dict[str, Any]:
    report_path, pointer_payload = _resolve_report_from_pointer(
        project_root,
        pointer_relative_path=PHASE3_WINNERS_POINTER,
        fallback_relative_path=PHASE3_WINNERS_FALLBACK,
    )
    report = _load_json(report_path)
    payload = report if isinstance(report, dict) else {}
    source_final_optuna_report_path = _resolve_path(project_root, payload.get("source_final_optuna_report"))
    trial_registry_path = _resolve_path(project_root, payload.get("trial_registry_path"))
    selected_models = list(payload.get("selected_models", []))

    return {
        "pointer_path": PHASE3_WINNERS_POINTER,
        "pointer_payload": pointer_payload,
        "report_path": _rel(project_root, report_path),
        "report_exists": bool(report_path.exists()),
        "selected_count": len(selected_models),
        "architecture_source_type": "per_trial_spec",
        "selected_models": [
            _best_entry(
                project_root,
                item=dict(item),
                report_path=report_path,
                source_final_optuna_report_path=source_final_optuna_report_path,
                trial_registry_path=trial_registry_path,
            )
            for item in selected_models
            if isinstance(item, dict)
        ],
    }


def build_model_artifact_index(project_root: Path) -> dict[str, Any]:
    return {
        "baseline_models": _build_baseline_models_index(project_root),
        "best_models": _build_best_models_index(project_root),
    }
