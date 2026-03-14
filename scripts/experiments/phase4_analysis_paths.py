from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE4_ANALYSIS_ROOT = Path("analysis/phase4")
PHASE4_SENSITIVITY_ROOT = PHASE4_ANALYSIS_ROOT / "sensitivity"
LEGACY_SENSITIVITY_ROOT = Path("runs/sensitivity")


def resolve_phase4_sensitivity_run_dir(run_name: str) -> Path:
    return (PROJECT_ROOT / PHASE4_SENSITIVITY_ROOT / run_name).resolve()


def resolve_latest_exec_tuning_grid_root() -> Path:
    for relative_root in (PHASE4_SENSITIVITY_ROOT, LEGACY_SENSITIVITY_ROOT):
        root = (PROJECT_ROOT / relative_root).resolve()
        candidates = sorted(root.glob("exec_tuning_grid_*"))
        if candidates:
            return candidates[-1]
    raise FileNotFoundError(
        "No exec_tuning_grid_* directory found under analysis/phase4/sensitivity or runs/sensitivity.",
    )
