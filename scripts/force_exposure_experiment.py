#!/usr/bin/env python3
from __future__ import annotations

"""Compatibility wrapper. Prefer scripts/experiments/force_exposure_experiment.py."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    runpy.run_path(str(project_root / "scripts/experiments/force_exposure_experiment.py"), run_name="__main__")
