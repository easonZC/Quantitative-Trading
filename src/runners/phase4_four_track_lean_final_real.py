from __future__ import annotations

from typing import Any

from src.pipeline.phase4.four_track_final_real import (
    run_phase4_four_track_lean_final_real as _run_phase4_four_track_lean_final_real,
)


def run_phase4_four_track_lean_final_real(config: dict[str, Any], *, dry_run: bool) -> None:
    _run_phase4_four_track_lean_final_real(config=config, dry_run=dry_run)
