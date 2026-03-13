from __future__ import annotations

from typing import Any

from src.pipeline.phase4.local_lean_sanity import run_local_lean_sanity as _run_local_lean_sanity


def run_local_lean_sanity(config: dict[str, Any], *, dry_run: bool) -> None:
    _run_local_lean_sanity(config=config, dry_run=dry_run)
