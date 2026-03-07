from __future__ import annotations

import pytest

from src.train import (
    _resolve_phase4_friction_real_folds,
    run_phase4_friction_calibration_real,
)


def test_phase4_friction_calibration_real_forbids_dry_run() -> None:
    with pytest.raises(ValueError, match="forbids --dry-run"):
        run_phase4_friction_calibration_real(config={}, dry_run=True)


def test_phase4_friction_calibration_real_requires_real_mode() -> None:
    config = {
        "run": {"run_mode": "SMOKE"},
        "env": {"use_tiny_data": False},
    }
    with pytest.raises(ValueError, match="requires run_mode=REAL"):
        run_phase4_friction_calibration_real(config=config, dry_run=False)


def test_resolve_phase4_friction_real_folds_rejects_2024plus_window(tmp_path) -> None:
    folds_path = tmp_path / "cv_folds.yaml"
    folds_path.write_text(
        "\n".join(
            [
                "folds:",
                "  - fold_id: fold_1",
                "    val_start: '2023-01-03'",
                "    val_end: '2024-01-02'",
            ],
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="2024-2026"):
        _resolve_phase4_friction_real_folds({"cv_folds_path": str(folds_path)})
