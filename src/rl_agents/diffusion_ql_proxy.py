from __future__ import annotations

from .diffusion_bc_proxy import DiffusionBCProxyAgent


class DiffusionQLProxyAgent(DiffusionBCProxyAgent):
    key = "diffusion_ql_proxy"
