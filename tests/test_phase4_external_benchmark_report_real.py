from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.train import run_phase4_external_benchmark_report_real


def test_phase4_external_benchmark_report_real_forbids_dry_run() -> None:
    with pytest.raises(ValueError, match="forbids --dry-run"):
        run_phase4_external_benchmark_report_real(config={}, dry_run=True)


def test_phase4_external_benchmark_report_real_emits_benchmark_comparison(tmp_path: Path) -> None:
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

    four_track_report_path = tmp_path / "track_report.json"
    four_track_report_path.write_text(
        json.dumps(
            {
                "manifest": {
                    "run_mode": "REAL",
                    "data_version": "sp100_adj_v1",
                    "trading_days_per_year": 252.0,
                },
                "blind_window": {"start_date": "2024-01-02", "end_date": "2024-01-04"},
                "best_track": {
                    "track_id": "track_01",
                    "model_id": "m1",
                    "variant": "PatchTST-Attn-EntmaxHard",
                    "algorithm": "diffusion_ql",
                },
                "source_lean_ledger": str(lean_ledger_path),
            },
        ),
        encoding="utf-8",
    )

    oex_path = tmp_path / "benchmark_oex.parquet"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "cumulative_return": [0.0, 0.02, 0.05],
        },
    ).to_parquet(oex_path, index=False)

    oef_path = tmp_path / "OEF.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "adjClose": [50.0, 50.5, 51.0],
        },
    ).to_csv(oef_path, index=False)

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
        },
        "report": {
            "periods": [2, "ALL"],
            "primary_benchmark_id": "oex",
            "benchmarks": [
                {
                    "id": "oex",
                    "label": "^OEX",
                    "path": str(oex_path),
                    "date_column": "date",
                    "cumulative_return_column": "cumulative_return",
                },
                {
                    "id": "oef",
                    "label": "OEF",
                    "path": str(oef_path),
                    "date_column": "date",
                    "price_column": "adjClose",
                },
            ],
        },
    }

    run_phase4_external_benchmark_report_real(config=config, dry_run=False)

    run_dirs = sorted(output_dir.iterdir())
    assert len(run_dirs) == 1
    report_path = run_dirs[0] / "external_benchmark_report.json"
    markdown_path = run_dirs[0] / "external_benchmark_report.md"
    summary_csv = run_dirs[0] / "external_benchmark_summary.csv"
    assert report_path.exists()
    assert markdown_path.exists()
    assert summary_csv.exists()

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["run_mode"] == "REAL"
    assert payload["primary_benchmark_id"] == "oex"
    assert payload["source_lean_ledger"] == str(lean_ledger_path)
    assert len(payload["benchmarks"]) == 2

    first = payload["comparison_table"][0]
    assert first["benchmark_id"] == "oex"
    assert first["benchmark_total_return"] == pytest.approx(0.05, rel=1e-6)
    assert first["excess_return"] == pytest.approx(0.16, rel=1e-6)
    assert "tracking_error" in first
    assert "information_ratio" in first
    assert "alpha_annualized" in first


def test_phase4_external_benchmark_report_real_supports_explicit_track_selection(tmp_path: Path) -> None:
    lean_ledger_default = tmp_path / "lean_default.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "nav": [100.0, 101.0, 102.0],
            "log_return": [0.0, 0.00995033, 0.0098523],
            "turnover": [1.0, 1.0, 1.0],
            "costs_total": [0.1, 0.1, 0.1],
            "weights_cash": [0.2, 0.2, 0.2],
            "weights_assets": ["[0.8]", "[0.8]", "[0.8]"],
        },
    ).to_csv(lean_ledger_default, index=False)

    lean_ledger_track4 = tmp_path / "lean_track4.csv"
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
    ).to_csv(lean_ledger_track4, index=False)

    child_track_report = tmp_path / "track_04_report.json"
    child_track_report.write_text(
        json.dumps(
            {
                "track_id": "track_04",
                "policy": {"checkpoint_path": "/tmp/model.pth"},
                "tracking": {"passed": True},
                "artifacts": {
                    "lean_ledger_legacy_csv": str(lean_ledger_track4),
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
                "blind_window": {"resolved_start_date": "2024-01-02", "resolved_end_date": "2024-01-04"},
                "best_track": {
                    "track_id": "track_01",
                    "model_id": "m1",
                },
                "source_lean_ledger": str(lean_ledger_default),
                "tracks": [
                    {
                        "track_id": "track_04",
                        "model_id": "m4",
                        "variant": "PatchTST-Attn-EntmaxHard",
                        "algorithm": "sac",
                        "track_report_path": str(child_track_report),
                    },
                ],
            },
        ),
        encoding="utf-8",
    )

    oex_path = tmp_path / "benchmark_oex.parquet"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "cumulative_return": [0.0, 0.02, 0.05],
        },
    ).to_parquet(oex_path, index=False)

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
            "track_id": "track_04",
        },
        "report": {
            "periods": [2, "ALL"],
            "primary_benchmark_id": "oex",
            "benchmarks": [
                {
                    "id": "oex",
                    "label": "^OEX",
                    "path": str(oex_path),
                    "date_column": "date",
                    "cumulative_return_column": "cumulative_return",
                },
            ],
        },
    }

    run_phase4_external_benchmark_report_real(config=config, dry_run=False)

    run_dirs = sorted(output_dir.iterdir())
    report_path = run_dirs[0] / "external_benchmark_report.json"
    payload = json.loads(report_path.read_text(encoding="utf-8"))

    assert payload["selected_track"]["track_id"] == "track_04"
    assert payload["selected_track"]["model_id"] == "m4"
    assert payload["source_track_report"] == str(child_track_report)
    assert payload["source_lean_ledger"] == str(lean_ledger_track4)
    assert payload["comparison_table"][0]["excess_return"] == pytest.approx(0.16, rel=1e-6)
