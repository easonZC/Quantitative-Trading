from __future__ import annotations

import numpy as np

from src.policies import get_online_policy_keys, load_policy
from src.rl_agents import get_implemented_rl_agent_keys
from src.train import get_runtime_registry_ids


class _DummySB3Model:
    def __init__(self, action: np.ndarray) -> None:
        self._action = action

    def predict(
        self,
        observation: dict[str, np.ndarray],
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        _ = observation, deterministic
        return self._action, None


def test_rl_agents_init_lists_implemented_keys_that_exist_in_runtime_registry() -> None:
    implemented = set(get_implemented_rl_agent_keys())
    runtime_keys = get_runtime_registry_ids()["rl_agent"]
    assert implemented == {"diffusion_ql", "dtql", "idql", "idql_mid", "diffusion_bc_proxy"}
    assert implemented.issubset(runtime_keys)


def test_online_policy_registry_contains_supported_online_algorithms() -> None:
    assert set(get_online_policy_keys()) == {"ppo", "sac"}


def test_load_policy_normalizes_sb3_output_shape_for_in_memory_model() -> None:
    model = _DummySB3Model(action=np.asarray([[0.1, -0.2, 0.3]], dtype=np.float32))
    policy = load_policy("sac", checkpoint_path=None, meta={"model": model})
    action, _ = policy.predict({"x_adj": np.zeros((1,), dtype=np.float32)}, deterministic=True)
    assert action.shape == (3,)
