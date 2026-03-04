from __future__ import annotations

import json

import pytest

from src.train import (
    _enforce_phase4_single_run_lock,
    run_phase4_four_track_lean_final_real,
)


def test_phase4_four_track_lean_final_real_forbids_dry_run() -> None:
    with pytest.raises(ValueError, match="forbids --dry-run"):
        run_phase4_four_track_lean_final_real(config={}, dry_run=True)


def test_phase4_four_track_lean_final_real_requires_real_mode() -> None:
    config = {
        "run": {"run_mode": "SMOKE"},
        "env": {"use_tiny_data": False},
    }
    with pytest.raises(ValueError, match="requires run_mode=REAL"):
        run_phase4_four_track_lean_final_real(config=config, dry_run=False)


def test_enforce_phase4_single_run_lock_requires_reason_and_change(tmp_path) -> None:
    run_dir = tmp_path / "20260304-000000"
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / "FINAL_LOCK.json"
    lock_path.write_text(
        json.dumps(
            {
                "blind_window": {"start_date": "2024-01-01", "end_date": "2026-02-20"},
                "model_ids": ["a", "b", "c", "d"],
                "git_sha": "abc",
                "data_version": "v1",
            },
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="FINAL_LOCK already exists"):
        _enforce_phase4_single_run_lock(
            reports_root=tmp_path,
            start_date="2024-01-01",
            end_date="2026-02-20",
            model_ids=["a", "b", "c", "d"],
            current_git_sha="abc",
            current_data_version="v1",
            rerun_reason="",
        )

    with pytest.raises(RuntimeError, match="unchanged"):
        _enforce_phase4_single_run_lock(
            reports_root=tmp_path,
            start_date="2024-01-01",
            end_date="2026-02-20",
            model_ids=["a", "b", "c", "d"],
            current_git_sha="abc",
            current_data_version="v1",
            rerun_reason="patch runner",
        )
