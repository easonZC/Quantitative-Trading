from __future__ import annotations

from typing import Any

from src.pipeline.phase2.matrix_18_sac import run_matrix_18_sac as _run_matrix_18_sac


def run_matrix_18_sac(config: dict[str, Any], *, dry_run: bool) -> None:
    _run_matrix_18_sac(config=config, dry_run=dry_run)
