#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments.execution_tuning_true_lean_shared import run_execution_tuning_true_lean_resume


def main() -> None:
    run_execution_tuning_true_lean_resume()


if __name__ == "__main__":
    main()
