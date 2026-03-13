from __future__ import annotations

"""Common Phase 2/3 runtime helpers shared across payload/report modules."""

import json
from pathlib import Path
from typing import Any

import numpy as np


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _load_json_payload(path: Path) -> Any | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _phase3_trial_spec_path(run_dir: Path) -> Path:
    return run_dir / "trial_spec.json"


def _phase3_trial_state_path(run_dir: Path) -> Path:
    return run_dir / "trial_state.json"


def _phase3_trial_summary_path(run_dir: Path) -> Path:
    return run_dir / "trial_summary.json"


def _serialize_optional_path(path_like: Path | str | None) -> str | None:
    if path_like is None:
        return None
    return str(path_like)


def _to_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _to_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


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


def _normalize_phase3_trial_status(status: Any) -> str:
    value = str(status).strip().lower()
    return value if value else "pending"
