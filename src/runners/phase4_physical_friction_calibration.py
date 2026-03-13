from __future__ import annotations

from typing import Any

from src.pipeline.phase4.physical_friction_calibration import (
    run_physical_friction_calibration as _run_physical_friction_calibration,
)


def run_physical_friction_calibration(config: dict[str, Any], *, dry_run: bool) -> None:
    _run_physical_friction_calibration(config=config, dry_run=dry_run)
