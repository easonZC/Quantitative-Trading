from __future__ import annotations

from typing import Any

from src.train_impl import run_phase4_production_report_real as _run_phase4_production_report_real


def run_phase4_production_report_real(config: dict[str, Any], *, dry_run: bool) -> None:
    _run_phase4_production_report_real(config=config, dry_run=dry_run)
