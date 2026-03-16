from __future__ import annotations

from typing import Any

from src.pipeline.phase4.friction_calibration_real import (
    run_phase4_friction_calibration_real as _run_phase4_friction_calibration_real,
)


def run_phase4_friction_calibration_real(config: dict[str, Any], *, dry_run: bool) -> None:
    _run_phase4_friction_calibration_real(config=config, dry_run=dry_run)
