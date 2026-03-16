from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.train import run_production_report


def test_run_production_report_emits_expected_local_report(tmp_path: Path) -> None:
    lean_ledger_path = tmp_path / "lean_ledger.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "nav_before_trade": [100.0, 100.0, 110.0],
            "nav_after_trade": [100.0, 110.0, 121.0],
            "turnover_dollar": [10.0, 20.0, 30.0],
            "fees_dollar": [1.0, 1.5, 2.0],
        },
    ).to_csv(lean_ledger_path, index=False)

    local_ledger_path = tmp_path / "local_ledger.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "nav_before_trade": [100.0, 100.0, 101.0],
            "nav_after_trade": [100.0, 101.0, 102.0],
            "turnover_dollar": [5.0, 6.0, 7.0],
            "fees_dollar": [0.5, 0.6, 0.7],
        },
    ).to_csv(local_ledger_path, index=False)

    track_report_path = tmp_path / "track_report.json"
    track_report_path.write_text(
        json.dumps(
            {
                "artifacts": {
                    "lean_ledger": str(lean_ledger_path),
                    "local_ledger": str(local_ledger_path),
                },
                "metrics": {
                    "tracking_error_pct": 0.0,
                },
            },
        ),
        encoding="utf-8",
    )

    phase_b_report_path = tmp_path / "phase_b_report.json"
    phase_b_report_path.write_text(
        json.dumps(
            {
                "track_report_path": str(track_report_path),
                "paper_metrics": {
                    "tracking_passed": True,
                },
                "manifest": {
                    "data_version": "sp100_phase_b_raw_v1",
                    "fee_schedule_id": "Moomoo_US_2025_08",
                },
            },
        ),
        encoding="utf-8",
    )

    output_dir = tmp_path / "reports"
    config = {
        "seed": 1,
        "run": {
            "output_dir": str(output_dir),
        },
        "input": {
            "phase_b_report": str(phase_b_report_path),
        },
        "report": {
            "periods": [2, "ALL"],
        },
    }

    run_production_report(config=config, dry_run=False)

    run_dirs = sorted(output_dir.iterdir())
    assert len(run_dirs) == 1
    report_path = run_dirs[0] / "production_report.json"
    markdown_path = run_dirs[0] / "production_report.md"
    assert report_path.exists()
    assert markdown_path.exists()

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    summary = dict(payload["summary_metrics"])
    turnover_stats = dict(payload["turnover_stats"])

    assert payload["source_phase_b_report"] == str(phase_b_report_path)
    assert payload["source_track_report"] == str(track_report_path)
    assert payload["source_lean_ledger"] == str(lean_ledger_path)
    assert payload["source_local_ledger"] == str(local_ledger_path)
    assert payload["strategy_source"] == "lean_ledger"
    assert payload["benchmark_mode"] == "local_ledger"
    assert payload["benchmark_source"] == "local_ledger"
    assert summary["total_return"] == pytest.approx(0.21, rel=1e-6)
    assert summary["benchmark_total_return"] == pytest.approx(0.02, rel=1e-6)
    assert summary["sharpe"] >= 0.0
    assert turnover_stats["total_fees_dollar"] == pytest.approx(4.5, rel=1e-6)
