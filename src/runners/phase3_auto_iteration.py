from __future__ import annotations

from typing import Any

from src.train_impl import run_structural_auto_iteration as _run_structural_auto_iteration


def run_structural_auto_iteration(config: dict[str, Any], *, dry_run: bool) -> None:
    _run_structural_auto_iteration(config=config, dry_run=dry_run)
