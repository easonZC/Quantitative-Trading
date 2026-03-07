from .base import OfflineRLAgent
from .diffusion_bc_proxy import DiffusionBCProxyAgent
from .diffusion_ql import DiffusionQLAgent
from .diffusion_ql_proxy import DiffusionQLProxyAgent
from .dtql import DTQLAgent
from .edp import EDPAgent
from .idql import IDQLAgent
from .idql_mid import IDQLMidAgent

IMPLEMENTED_RL_AGENT_KEYS: tuple[str, ...] = (
    "diffusion_ql",
    "dtql",
    "idql",
    "idql_mid",
    "diffusion_bc_proxy",
)
PLANNED_RL_AGENT_KEYS: tuple[str, ...] = (
    "edp",
)

RL_AGENT_ALIASES: dict[str, str] = {
    "diffusion_q1": "diffusion_ql",
    "diffusion_ql_proxy": "diffusion_bc_proxy",
    "idql_project": "idql_mid",
}

RL_AGENT_CLASS_REGISTRY: dict[str, type[OfflineRLAgent]] = {
    "diffusion_ql": DiffusionQLAgent,
    "dtql": DTQLAgent,
    "diffusion_bc_proxy": DiffusionBCProxyAgent,
    "idql": IDQLAgent,
    "idql_mid": IDQLMidAgent,
    "edp": EDPAgent,
}


def get_implemented_rl_agent_keys() -> tuple[str, ...]:
    return IMPLEMENTED_RL_AGENT_KEYS


def get_planned_rl_agent_keys() -> tuple[str, ...]:
    return PLANNED_RL_AGENT_KEYS


def normalize_rl_agent_key(key: str) -> str:
    normalized = str(key).strip().lower().replace("-", "_")
    return RL_AGENT_ALIASES.get(normalized, normalized)


def get_rl_agent_class(key: str, *, allow_planned: bool = False) -> type[OfflineRLAgent]:
    normalized = normalize_rl_agent_key(key)
    if not allow_planned and normalized in PLANNED_RL_AGENT_KEYS:
        raise ValueError(f"RL agent is planned but not implemented: {normalized}")
    agent_cls = RL_AGENT_CLASS_REGISTRY.get(normalized)
    if agent_cls is None:
        raise ValueError(f"Unsupported RL agent key: {key}")
    return agent_cls


__all__ = [
    "OfflineRLAgent",
    "DiffusionQLAgent",
    "DTQLAgent",
    "DiffusionBCProxyAgent",
    "DiffusionQLProxyAgent",
    "IDQLAgent",
    "IDQLMidAgent",
    "IMPLEMENTED_RL_AGENT_KEYS",
    "PLANNED_RL_AGENT_KEYS",
    "RL_AGENT_ALIASES",
    "RL_AGENT_CLASS_REGISTRY",
    "get_implemented_rl_agent_keys",
    "get_planned_rl_agent_keys",
    "normalize_rl_agent_key",
    "get_rl_agent_class",
]
