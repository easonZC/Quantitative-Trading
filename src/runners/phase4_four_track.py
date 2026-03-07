from __future__ import annotations

from typing import Any

from src.train_impl import (
    run_four_track_lean_final_backtest as _run_four_track_lean_final_backtest,
)


def run_four_track_lean_final_backtest(config: dict[str, Any], *, dry_run: bool) -> None:
    _run_four_track_lean_final_backtest(config=config, dry_run=dry_run)
