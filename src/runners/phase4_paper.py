from __future__ import annotations

from typing import Any

from src.pipeline.phase4.paper_trading import (
    run_phase_b_paper_trading as _run_phase_b_paper_trading,
)


def run_phase_b_paper_trading(config: dict[str, Any], *, dry_run: bool) -> None:
    _run_phase_b_paper_trading(config=config, dry_run=dry_run)
