#!/usr/bin/env python3
from __future__ import annotations

"""Compatibility wrapper. Prefer scripts/maintenance/convert_intraday_raw_to_qc_daily.py."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    runpy.run_path(str(project_root / "scripts/maintenance/convert_intraday_raw_to_qc_daily.py"), run_name="__main__")
