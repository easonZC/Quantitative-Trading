from __future__ import annotations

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


def wrap_online_policy(algorithm: str, model: Any) -> Policy:
    key = str(algorithm).strip().lower().replace("-", "_")
    policy_cls = ONLINE_POLICY_REGISTRY.get(key)
    if policy_cls is None:
        raise ValueError(f"Unsupported online RL policy key: {algorithm}")
    return policy_cls(model)
