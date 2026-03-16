from __future__ import annotations

"""Shared helper logic for Phase 4 REAL friction calibration reporting/config loading."""

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.pipeline.config_loading_helpers import (
    ALIGNMENT_TIER_VALUES,
    DEFAULT_DATA_MODE,
    DEFAULT_EVAL_PROTOCOL_ID,
    IMPL_MODE_VALUES,
    MODEL_ALIGNMENT_CONFIG_PATH,
    _ALIGNMENT_KEY_ALIASES,
    _load_config,
    _resolve_project_path,
)
from src.pipeline.model_runtime_helpers import (
    MatrixVariant,
    _normalize_algorithm_name,
    _parse_variant_signature,
)
from src.pipeline.phase4.runtime_helpers import _parse_calendar_date

_MODEL_ALIGNMENT_CACHE: dict[str, Any] | None = None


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
