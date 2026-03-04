from __future__ import annotations

import pytest

from src.train import _resolve_run_mode, _validate_diffusion_algorithm_mode


def test_real_mode_forbids_tiny_data() -> None:
    config = {
        "run": {"run_mode": "REAL"},
        "env": {"use_tiny_data": True},
    }

    with pytest.raises(ValueError, match="REAL mode forbids env.use_tiny_data=true"):
        _resolve_run_mode(config, dry_run=False)


def test_real_mode_forbids_smoke_only_diffusion_proxy() -> None:
    with pytest.raises(ValueError, match="REAL mode forbids smoke-only diffusion algorithm"):
        _validate_diffusion_algorithm_mode(
            algorithm="diffusion_bc_proxy",
            runtime_mode="REAL",
        )
