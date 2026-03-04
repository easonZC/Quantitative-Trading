from __future__ import annotations

import json

import pandas as pd
import pytest

from src.train import (
    _assert_real_lean_runtime_available,
    _assert_real_stage_no_proxy_backend,
    _compute_lean_sanity_real_metrics,
    run_phase4_lean_sanity_real,
)


def test_compute_lean_sanity_real_metrics_uses_lean_denominator() -> None:
    local = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03"],
            "nav": [100.0, 120.0],
            "turnover": [10.0, 30.0],
            "costs_total": [1.0, 2.0],
        },
    )
    lean = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03"],
            "nav": [100.0, 100.0],
            "turnover": [20.0, 20.0],
            "costs_total": [1.0, 3.0],
        },
    )

    metrics = _compute_lean_sanity_real_metrics(
        local_ledger=local,
        lean_ledger=lean,
    )
    assert metrics["equity_tracking_error"] == pytest.approx(0.1)
    assert metrics["turnover_diff"] == pytest.approx(0.0)
    assert metrics["cost_diff"] == pytest.approx(0.25)


def test_phase4_lean_sanity_real_forbids_dry_run() -> None:
    with pytest.raises(ValueError, match="forbids --dry-run"):
        run_phase4_lean_sanity_real(config={}, dry_run=True)


def test_phase4_lean_sanity_real_requires_four_selected_models(tmp_path) -> None:
    report_path = tmp_path / "best_models_report.json"
    payload = {
        "manifest": {"run_mode": "REAL"},
        "selected_models": [
            {"group": "diffusion"},
            {"group": "non_diffusion"},
            {"group": "non_diffusion"},
        ],
    }
    report_path.write_text(json.dumps(payload), encoding="utf-8")

    config = {
        "seed": 1,
        "run": {"run_mode": "REAL"},
        "env": {"use_tiny_data": False},
        "input": {"best_models_report": str(report_path)},
    }

    with pytest.raises(RuntimeError, match="requires exactly 4 selected models"):
        run_phase4_lean_sanity_real(config=config, dry_run=False)


def test_assert_real_lean_runtime_available_requires_launcher_runtime(tmp_path) -> None:
    lean_root = tmp_path / "Lean"
    lean_root.mkdir(parents=True, exist_ok=True)

    with pytest.raises(RuntimeError, match="requires runnable LEAN launcher runtime"):
        _assert_real_lean_runtime_available(
            lean_cfg={"root_dir": str(lean_root)},
            stage_name="phase4_lean_sanity_real",
        )


def test_assert_real_stage_no_proxy_backend_blocks_real_proxy_path() -> None:
    with pytest.raises(RuntimeError, match="forbids proxy_ledger_replay"):
        _assert_real_stage_no_proxy_backend(
            stage_name="phase4_lean_sanity_real",
            execution_mode="proxy_ledger_replay",
        )
