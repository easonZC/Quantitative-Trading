from __future__ import annotations

from typing import Any

from src.pipeline.phase3.final_optuna import (
    run_final_optuna_tuning as _run_final_optuna_tuning,
)


def run_final_optuna_tuning(config: dict[str, Any], *, dry_run: bool) -> None:
    _run_final_optuna_tuning(config=config, dry_run=dry_run)
