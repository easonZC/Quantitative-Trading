from __future__ import annotations

"""Materialize self-contained spec sidecars for promoted model artifacts."""

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.pipeline.config_loading_helpers import _load_config
from src.pipeline.model_runtime_helpers import _normalize_algorithm_name, _parse_variant_signature


CURRENT_MATRIX_TRAIN_CONFIG = "conf/train/matrix_18_sac_real.yaml"
CURRENT_MATRIX_MODEL_CONFIG = "conf/model/matrix_core.yaml"
BEST_MODELS_FALLBACK_REPORT = "best_models/best_models_report.json"
BASELINE_MODELS_FALLBACK_REPORT = "baseline_models/baseline_report.json"

_SOURCE_RUN_MANIFEST_KEYS = (
    "run_id",
    "seed",
    "model_signature",
    "run_mode",
    "start_date",
    "end_date",
    "lookback",
    "data_version",
    "config_hash",
    "fee_schedule_id",
)
_PATHISH_SUFFIXES = (
    ".json",
    ".pt",
    ".pth",
    ".parquet",
    ".csv",
    ".yaml",
    ".yml",
    ".txt",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    project_root_resolved = _resolve_non_strict(project_root)
    resolved = _resolve_non_strict(path)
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


def _looks_like_path_text(value: str) -> bool:
    text = value.strip()
    if not text:
        return False
    if "/" in text or "\\" in text:
        return True
    return text.lower().endswith(_PATHISH_SUFFIXES)


def _normalize_payload_paths(project_root: Path, payload: Any) -> Any:
    if isinstance(payload, Path):
        return _rel(project_root, payload)
    if isinstance(payload, str):
        if not _looks_like_path_text(payload):
            return payload
        resolved = _resolve_path(project_root, payload)
        if resolved is None:
            return payload
        normalized = _rel(project_root, resolved)
        return payload if normalized is None else normalized
    if isinstance(payload, dict):
        return {key: _normalize_payload_paths(project_root, value) for key, value in payload.items()}
    if isinstance(payload, list):
        return [_normalize_payload_paths(project_root, value) for value in payload]
    if isinstance(payload, tuple):
        return tuple(_normalize_payload_paths(project_root, value) for value in payload)
    return payload


def normalize_repo_payload_paths(project_root: Path, payload: Any) -> Any:
    return _normalize_payload_paths(project_root, payload)


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=True, indent=2)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _spec_sidecar_path(artifact_path: Path) -> Path:
    if artifact_path.suffix:
        return artifact_path.with_suffix(".spec.json")
    return artifact_path.parent / f"{artifact_path.name}.spec.json"


def _load_report_payload(report_path: Path) -> dict[str, Any]:
    payload = _load_json(report_path)
    if not isinstance(payload, dict):
        raise FileNotFoundError(f"Promoted artifact report is missing or unreadable: {report_path}")
    return payload


def _load_current_matrix_config_snapshot(project_root: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        payload = _load_config(project_root / CURRENT_MATRIX_TRAIN_CONFIG)
    except Exception as exc:
        return None, str(exc)
    return payload, None


def _source_run_manifest_snapshot(source_run_manifest: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(source_run_manifest, dict):
        return None
    return {
        key: source_run_manifest.get(key)
        for key in _SOURCE_RUN_MANIFEST_KEYS
        if key in source_run_manifest
    }


def _baseline_model_spec_snapshot(
    *,
    matrix_cfg: dict[str, Any] | None,
    variant: str,
    logit_scale: Any,
    cash_scale: Any,
) -> dict[str, Any]:
    temporal, mixer, execution_mapping = _parse_variant_signature(variant)
    if not isinstance(matrix_cfg, dict):
        return {
            "reconstruction_kind": "unavailable",
            "note": "Current matrix config could not be loaded; see lineage paths for the source run and config roots.",
        }

    env_cfg = dict(matrix_cfg.get("env", {}))
    model_cfg = dict(matrix_cfg.get("model", {}))
    rl_cfg = dict(matrix_cfg.get("rl", {}))

    temporal_key = {
        "TCN": "tcn",
        "Mamba": "mamba",
        "PatchTST": "patchtst",
    }[temporal]
    mixer_key = {
        "None": None,
        "Attn": "mixer_attn",
        "DeepSets": "mixer_deepsets",
    }[mixer]
    mixer_snapshot = None if mixer_key is None else copy_jsonable(model_cfg.get(mixer_key, {}))

    rl_global = {
        key: value
        for key, value in rl_cfg.items()
        if key not in {"sac", "ppo", "diffusion_ql", "idql"}
    }

    return {
        "reconstruction_kind": "reconstructed_from_phase2_matrix_defaults",
        "variant": variant,
        "encoder": {
            "family": temporal,
            "config": copy_jsonable(model_cfg.get(temporal_key, {})),
        },
        "mixer": {
            "family": mixer,
            "config": mixer_snapshot,
        },
        "mapping": {
            "family": execution_mapping,
            "logit_scale": logit_scale,
            "cash_scale": cash_scale,
            "topk": env_cfg.get("topk"),
            "simplex_mode": env_cfg.get("simplex_mode"),
        },
        "env": copy_jsonable(env_cfg),
        "rl": {
            "algorithm": "sac",
            "shared": copy_jsonable(rl_global),
            "algorithm_config": copy_jsonable(dict(rl_cfg.get("sac", {}))),
        },
    }


def _best_model_spec_snapshot(
    *,
    item: dict[str, Any],
    trial_spec_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    payload = dict(trial_spec_payload or {})
    mapping_cfg = dict(payload.get("mapping", {}))
    return {
        "reconstruction_kind": "copied_from_phase3_final_optuna_trial_spec",
        "variant": item.get("variant"),
        "encoder": {
            "family": item.get("encoder"),
            "config": copy_jsonable(dict(payload.get("temporal", {}))),
        },
        "mixer": {
            "family": item.get("mixer"),
            "config": copy_jsonable(dict(payload.get("mixer", {}))),
        },
        "mapping": {
            "family": item.get("mapping"),
            **copy_jsonable(mapping_cfg),
        },
        "algorithm": _normalize_algorithm_name(str(item.get("algorithm", ""))),
        "env": copy_jsonable(dict(payload.get("env", {}))),
        "rl": {
            "algorithm": _normalize_algorithm_name(str(item.get("algorithm", ""))),
            "config": copy_jsonable(dict(payload.get("rl", {}))),
            "trial_params": copy_jsonable(dict(payload.get("trial_params", {}))),
        },
    }


def copy_jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=True))


def materialize_baseline_model_spec_sidecars(
    project_root: Path,
    *,
    baseline_report_path: Path | None = None,
) -> dict[str, Any]:
    report_path = baseline_report_path or (project_root / BASELINE_MODELS_FALLBACK_REPORT)
    report_payload = _load_report_payload(report_path)
    source_matrix_report_path = _resolve_path(project_root, report_payload.get("source_matrix_report"))
    source_run_manifest_path = (
        source_matrix_report_path.parent / "run_manifest.json"
        if source_matrix_report_path is not None
        else None
    )
    source_run_manifest = _load_json(source_run_manifest_path) if source_run_manifest_path is not None else None
    matrix_cfg, matrix_cfg_error = _load_current_matrix_config_snapshot(project_root)

    written_paths: list[str] = []
    for raw_item in list(report_payload.get("selected_models", [])):
        if not isinstance(raw_item, dict):
            continue
        item = dict(raw_item)
        artifact_path = _resolve_path(project_root, item.get("baseline_checkpoint_path"))
        if artifact_path is None:
            continue
        variant = str(item.get("variant", ""))
        sidecar_payload = {
            "schema_version": 1,
            "sidecar_kind": "promoted_model_spec",
            "artifact_kind": "baseline_model",
            "spec_source_type": "reconstructed_from_matrix_defaults",
            "generated_at_utc": _utc_now(),
            "artifact_path": _rel(project_root, artifact_path),
            "artifact_exists": bool(artifact_path.exists()),
            "artifact_sha256": _sha256_file(artifact_path),
            "promotion_report_path": _rel(project_root, report_path),
            "promotion_manifest": _normalize_payload_paths(
                project_root,
                copy_jsonable(dict(report_payload.get("manifest", {}))),
            ),
            "promotion_record": _normalize_payload_paths(project_root, copy_jsonable(item)),
            "source_run_manifest": _source_run_manifest_snapshot(
                source_run_manifest if isinstance(source_run_manifest, dict) else None
            ),
            "lineage": {
                "source_matrix_report_path": _path_payload(project_root, source_matrix_report_path),
                "source_run_manifest_path": _path_payload(project_root, source_run_manifest_path),
                "source_checkpoint_path": _path_payload(project_root, _resolve_path(project_root, item.get("source_checkpoint_path"))),
                "current_matrix_train_config_path": _path_payload(project_root, project_root / CURRENT_MATRIX_TRAIN_CONFIG),
                "current_matrix_model_config_path": _path_payload(project_root, project_root / CURRENT_MATRIX_MODEL_CONFIG),
            },
            "model_spec": _baseline_model_spec_snapshot(
                matrix_cfg=matrix_cfg,
                variant=variant,
                logit_scale=item.get("logit_scale"),
                cash_scale=item.get("cash_scale"),
            ),
            "normalized_model_spec": _baseline_model_spec_snapshot(
                matrix_cfg=matrix_cfg,
                variant=variant,
                logit_scale=item.get("logit_scale"),
                cash_scale=item.get("cash_scale"),
            ),
        }
        if matrix_cfg_error:
            sidecar_payload["model_spec_error"] = matrix_cfg_error
        sidecar_path = _spec_sidecar_path(artifact_path)
        _write_json_atomic(sidecar_path, sidecar_payload)
        written_paths.append(_rel(project_root, sidecar_path) or str(sidecar_path))

    return {
        "artifact_kind": "baseline_model",
        "report_path": _rel(project_root, report_path),
        "written_count": len(written_paths),
        "written_paths": written_paths,
    }


def materialize_best_model_spec_sidecars(
    project_root: Path,
    *,
    best_models_report_path: Path | None = None,
) -> dict[str, Any]:
    report_path = best_models_report_path or (project_root / BEST_MODELS_FALLBACK_REPORT)
    report_payload = _load_report_payload(report_path)
    source_final_optuna_report_path = _resolve_path(project_root, report_payload.get("source_final_optuna_report"))
    source_run_manifest_path = (
        source_final_optuna_report_path.parent / "run_manifest.json"
        if source_final_optuna_report_path is not None
        else None
    )
    source_run_manifest = _load_json(source_run_manifest_path) if source_run_manifest_path is not None else None
    trial_registry_path = _resolve_path(project_root, report_payload.get("trial_registry_path"))

    written_paths: list[str] = []
    for raw_item in list(report_payload.get("selected_models", [])):
        if not isinstance(raw_item, dict):
            continue
        item = dict(raw_item)
        artifact_path = _resolve_path(project_root, item.get("best_model_path"))
        if artifact_path is None:
            continue
        source_checkpoint_path = _resolve_path(project_root, item.get("source_checkpoint_path"))
        source_trial_dir = None
        if source_checkpoint_path is not None:
            for parent in source_checkpoint_path.parents:
                if parent.name.startswith("trial_"):
                    source_trial_dir = parent
                    break
        trial_spec_path = source_trial_dir / "trial_spec.json" if source_trial_dir is not None else None
        trial_summary_path = source_trial_dir / "trial_summary.json" if source_trial_dir is not None else None
        trial_state_path = source_trial_dir / "trial_state.json" if source_trial_dir is not None else None
        trial_spec_payload = _load_json(trial_spec_path) if trial_spec_path is not None else None

        sidecar_payload = {
            "schema_version": 1,
            "sidecar_kind": "promoted_model_spec",
            "artifact_kind": "best_model",
            "spec_source_type": "copied_from_final_optuna_trial_spec",
            "generated_at_utc": _utc_now(),
            "artifact_path": _rel(project_root, artifact_path),
            "artifact_exists": bool(artifact_path.exists()),
            "artifact_sha256": _sha256_file(artifact_path),
            "promotion_report_path": _rel(project_root, report_path),
            "promotion_manifest": _normalize_payload_paths(
                project_root,
                copy_jsonable(dict(report_payload.get("manifest", {}))),
            ),
            "promotion_record": _normalize_payload_paths(project_root, copy_jsonable(item)),
            "source_run_manifest": _source_run_manifest_snapshot(
                source_run_manifest if isinstance(source_run_manifest, dict) else None
            ),
            "lineage": {
                "source_final_optuna_report_path": _path_payload(project_root, source_final_optuna_report_path),
                "source_run_manifest_path": _path_payload(project_root, source_run_manifest_path),
                "trial_registry_path": _path_payload(project_root, trial_registry_path),
                "source_checkpoint_path": _path_payload(project_root, source_checkpoint_path),
                "source_trial_dir": _path_payload(project_root, source_trial_dir),
                "source_trial_spec_path": _path_payload(project_root, trial_spec_path),
                "source_trial_summary_path": _path_payload(project_root, trial_summary_path),
                "source_trial_state_path": _path_payload(project_root, trial_state_path),
            },
            "model_spec": copy_jsonable(trial_spec_payload) if isinstance(trial_spec_payload, dict) else None,
            "normalized_model_spec": _best_model_spec_snapshot(
                item=item,
                trial_spec_payload=trial_spec_payload if isinstance(trial_spec_payload, dict) else None,
            ),
            "normalized_identity": {
                "variant": item.get("variant"),
                "encoder": item.get("encoder"),
                "mixer": item.get("mixer"),
                "mapping": item.get("mapping"),
                "algorithm": _normalize_algorithm_name(str(item.get("algorithm", ""))),
                "lookback": item.get("lookback"),
                "topk": item.get("topk"),
                "logit_scale": item.get("logit_scale"),
                "cash_scale": item.get("cash_scale"),
                "trial_id": item.get("trial_id"),
                "seed": item.get("seed"),
                "rl_overrides": copy_jsonable(item.get("rl_overrides", {})),
            },
        }
        sidecar_path = _spec_sidecar_path(artifact_path)
        _write_json_atomic(sidecar_path, sidecar_payload)
        written_paths.append(_rel(project_root, sidecar_path) or str(sidecar_path))

    return {
        "artifact_kind": "best_model",
        "report_path": _rel(project_root, report_path),
        "written_count": len(written_paths),
        "written_paths": written_paths,
    }


def materialize_promoted_model_spec_sidecars(
    project_root: Path,
    *,
    baseline_report_path: Path | None = None,
    best_models_report_path: Path | None = None,
    kind: str = "all",
) -> dict[str, Any]:
    normalized_kind = str(kind).strip().lower()
    if normalized_kind not in {"all", "baseline", "best"}:
        raise ValueError(f"Unsupported sidecar materialization kind: {kind!r}")

    results: dict[str, Any] = {}
    if normalized_kind in {"all", "baseline"}:
        baseline_path = baseline_report_path
        if baseline_path is None and (project_root / BASELINE_MODELS_FALLBACK_REPORT).exists():
            baseline_path = project_root / BASELINE_MODELS_FALLBACK_REPORT
        if baseline_path is not None and baseline_path.exists():
            results["baseline_models"] = materialize_baseline_model_spec_sidecars(
                project_root,
                baseline_report_path=baseline_path,
            )

    if normalized_kind in {"all", "best"}:
        best_path = best_models_report_path
        if best_path is None and (project_root / BEST_MODELS_FALLBACK_REPORT).exists():
            best_path = project_root / BEST_MODELS_FALLBACK_REPORT
        if best_path is not None and best_path.exists():
            results["best_models"] = materialize_best_model_spec_sidecars(
                project_root,
                best_models_report_path=best_path,
            )

    return results


__all__ = [
    "materialize_baseline_model_spec_sidecars",
    "materialize_best_model_spec_sidecars",
    "materialize_promoted_model_spec_sidecars",
    "normalize_repo_payload_paths",
]
