from .base import OfflineRLAgent
from .diffusion_ql_proxy import DiffusionQLProxyAgent

IMPLEMENTED_RL_AGENT_KEYS: tuple[str, ...] = ("diffusion_ql_proxy",)


def get_implemented_rl_agent_keys() -> tuple[str, ...]:
    return IMPLEMENTED_RL_AGENT_KEYS


__all__ = [
    "OfflineRLAgent",
    "DiffusionQLProxyAgent",
    "IMPLEMENTED_RL_AGENT_KEYS",
    "get_implemented_rl_agent_keys",
]
