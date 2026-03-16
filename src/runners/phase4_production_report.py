from __future__ import annotations

from typing import Any

from src.pipeline.phase4.production_report import run_production_report as _run_production_report


def run_production_report(config: dict[str, Any], *, dry_run: bool) -> None:
    _run_production_report(config=config, dry_run=dry_run)
