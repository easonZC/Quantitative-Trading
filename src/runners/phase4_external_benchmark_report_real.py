from __future__ import annotations

from typing import Any

from src.pipeline.phase4.external_benchmark_report_real import (
    run_phase4_external_benchmark_report_real as _run_phase4_external_benchmark_report_real,
)


def run_phase4_external_benchmark_report_real(config: dict[str, Any], *, dry_run: bool) -> None:
    _run_phase4_external_benchmark_report_real(config=config, dry_run=dry_run)
