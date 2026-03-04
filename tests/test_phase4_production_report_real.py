from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.train import run_phase4_production_report_real


def test_phase4_production_report_real_forbids_dry_run() -> None:
    with pytest.raises(ValueError, match="forbids --dry-run"):
        run_phase4_production_report_real(config={}, dry_run=True)


def test_phase4_production_report_real_requires_real_mode() -> None:
    config = {
        "run": {"run_mode": "SMOKE"},
        "env": {"use_tiny_data": False},
    }
    with pytest.raises(ValueError, match="requires run_mode=REAL"):
        run_phase4_production_report_real(config=config, dry_run=False)


def test_phase4_production_report_real_emits_required_metrics_from_lean_inputs(tmp_path: Path) -> None:
    lean_ledger_path = tmp_path / "lean_ledger.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "nav": [100.0, 110.0, 121.0],
            "log_return": [0.0, 0.0953101798, 0.0953101798],
            "turnover": [10.0, 20.0, 30.0],
            "costs_total": [1.0, 1.5, 2.0],
            "weights_cash": [0.2, 0.15, 0.1],
            "weights_assets": ["[0.8]", "[0.85]", "[0.9]"],
        },
    ).to_csv(lean_ledger_path, index=False)

    lean_result_path = tmp_path / "lean_result.json"
    lean_result_path.write_text(
        json.dumps(
            {
                "Charts": {
                    "Strategy Equity": {
                        "Series": {
                            "Equity": {
                                "Values": [
                                    {"x": 1704153600, "y": 100000.0},
                                    {"x": 1704240000, "y": 101000.0},
                                    {"x": 1704326400, "y": 102000.0},
                                ],
                            },
                        },
                    },
                    "Benchmark": {
                        "Series": {
                            "Benchmark": {
                                "Values": [
                                    {"x": 1704153600, "y": 300.0},
                                    {"x": 1704240000, "y": 301.0},
                                    {"x": 1704326400, "y": 302.0},
                                ],
                            },
                        },
                    },
                },
            },
        ),
        encoding="utf-8",
    )

    four_track_report_path = tmp_path / "track_report.json"
    four_track_report_path.write_text(
        json.dumps(
            {
                "manifest": {
                    "run_mode": "REAL",
                    "data_version": "sp100_adj_v1",
                    "trading_days_per_year": 252.0,
                },
                "source_lean_ledger": str(lean_ledger_path),
            },
        ),
        encoding="utf-8",
    )

    output_dir = tmp_path / "reports"
    config = {
        "seed": 1,
        "env": {"use_tiny_data": False},
        "run": {
            "run_mode": "REAL",
            "output_dir": str(output_dir),
        },
        "input": {
            "four_track_report": str(four_track_report_path),
            "lean_result_json": str(lean_result_path),
        },
        "report": {
            "periods": [2, "ALL"],
        },
    }

    run_phase4_production_report_real(config=config, dry_run=False)

    run_dirs = sorted(output_dir.iterdir())
    assert len(run_dirs) == 1
    report_path = run_dirs[0] / "production_report.json"
    markdown_path = run_dirs[0] / "production_report.md"
    assert report_path.exists()
    assert markdown_path.exists()

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    summary = dict(payload["summary_metrics"])

    assert payload["run_mode"] == "REAL"
    assert payload["source_lean_ledger"] == str(lean_ledger_path)
    assert payload["source_lean_result_json"] == str(lean_result_path)
    assert payload["source_lean_execution_mode"] is None
    assert summary["total_return"] == pytest.approx(0.21, rel=1e-6)
    assert summary["total_fees_dollar"] == pytest.approx(4.5, rel=1e-6)
    assert summary["turnover"] > 0.0
    assert summary["cagr"] > 0.0
    assert summary["sharpe"] > 0.0
    assert summary["max_drawdown"] >= 0.0


def test_phase4_production_report_real_rejects_proxy_generated_four_track_report(tmp_path: Path) -> None:
    lean_ledger_path = tmp_path / "lean_ledger.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03"],
            "nav": [100.0, 101.0],
            "log_return": [0.0, 0.00995033],
            "turnover": [10.0, 12.0],
            "costs_total": [1.0, 1.1],
            "weights_cash": [0.1, 0.1],
            "weights_assets": ["[0.9]", "[0.9]"],
        },
    ).to_csv(lean_ledger_path, index=False)

    four_track_report_path = tmp_path / "track_report.json"
    four_track_report_path.write_text(
        json.dumps(
            {
                "manifest": {
                    "run_mode": "REAL",
                    "data_version": "sp100_adj_v1",
                    "trading_days_per_year": 252.0,
                },
                "lean_runtime": {
                    "execution_mode": "proxy_ledger_replay",
                },
                "source_lean_ledger": str(lean_ledger_path),
            },
        ),
        encoding="utf-8",
    )

    config = {
        "seed": 1,
        "env": {"use_tiny_data": False},
        "run": {
            "run_mode": "REAL",
            "output_dir": str(tmp_path / "reports"),
        },
        "input": {
            "four_track_report": str(four_track_report_path),
        },
        "report": {
            "periods": [2, "ALL"],
        },
    }

    with pytest.raises(ValueError, match="forbids source four_track report generated with"):
        run_phase4_production_report_real(config=config, dry_run=False)
