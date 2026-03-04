from __future__ import annotations

import pytest

from src.train import _resolve_run_mode


def test_real_mode_forbids_tiny_data() -> None:
    config = {
        "run": {"run_mode": "REAL"},
        "env": {"use_tiny_data": True},
    }

    with pytest.raises(ValueError, match="REAL mode forbids env.use_tiny_data=true"):
        _resolve_run_mode(config, dry_run=False)
