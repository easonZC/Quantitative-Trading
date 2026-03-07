from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import Policy
from .sb3_ppo import SB3PPOPolicy
from .sb3_sac import SB3SACPolicy

ONLINE_POLICY_REGISTRY: dict[str, type[Policy]] = {
    "sac": SB3SACPolicy,
    "ppo": SB3PPOPolicy,
}


def get_online_policy_keys() -> tuple[str, ...]:
    return tuple(sorted(ONLINE_POLICY_REGISTRY))


def _normalize_policy_key(algorithm: str) -> str:
    return str(algorithm).strip().lower().replace("-", "_")


def load_policy(
    algorithm: str,
    checkpoint_path: str | Path | None,
    meta: dict[str, Any] | None = None,
) -> Policy:
    key = _normalize_policy_key(algorithm)
    policy_cls = ONLINE_POLICY_REGISTRY.get(key)
    if policy_cls is None:
        raise ValueError(f"Unsupported online RL policy key: {algorithm}")
    resolved_path = None if checkpoint_path is None else Path(str(checkpoint_path))
    return policy_cls.load(checkpoint_path=resolved_path, meta=meta)


def wrap_online_policy(algorithm: str, model: Any) -> Policy:
    key = str(algorithm).strip().lower().replace("-", "_")
    return load_policy(key, checkpoint_path=None, meta={"model": model})
