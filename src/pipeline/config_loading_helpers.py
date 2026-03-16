from __future__ import annotations

"""Shared config/path helpers used by pipeline modules outside train_impl."""

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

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
        "idql_project": "idql_mid",
        "diffusion_bc_proxy": "diffusion_bc_proxy",
    },
}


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


def _resolve_project_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return _relocate_project_path(path)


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
