from __future__ import annotations

import json
from pathlib import Path

from src.train import run_extract_baseline_models


def _write_checkpoint(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def test_extract_baselines_selects_top_per_temporal_group(tmp_path: Path) -> None:
    checkpoints = tmp_path / "checkpoints"
    tcn_best = checkpoints / "tcn_best.pt"
    tcn_other = checkpoints / "tcn_other.pt"
    mamba_best = checkpoints / "mamba_best.pt"
    patch_best = checkpoints / "patch_best.pt"
    patch_bad = checkpoints / "patch_bad.pt"

    _write_checkpoint(tcn_best, "tcn_best")
    _write_checkpoint(tcn_other, "tcn_other")
    _write_checkpoint(mamba_best, "mamba_best")
    _write_checkpoint(patch_best, "patch_best")
    _write_checkpoint(patch_bad, "patch_bad")

    report_path = tmp_path / "runs" / "matrix" / "20260303-120000" / "matrix_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "leaderboard": [
            {
                "variant": "TCN-None-EntmaxHard",
                "seed": 1,
                "logit_scale": 1.0,
                "cash_scale": 1.0,
                "val_sharpe": 0.9,
                "total_return": 0.02,
                "checkpoint_path": str(tcn_other),
            },
            {
                "variant": "TCN-DeepSets-EntmaxHard",
                "seed": 1,
                "logit_scale": 15.0,
                "cash_scale": 1.0,
                "val_sharpe": 1.4,
                "total_return": 0.04,
                "checkpoint_path": str(tcn_best),
            },
            {
                "variant": "Mamba-Attn-EntmaxOnly",
                "seed": 1,
                "logit_scale": 5.0,
                "cash_scale": 1.0,
                "val_sharpe": 0.8,
                "total_return": 0.01,
                "checkpoint_path": str(mamba_best),
            },
            {
                "variant": "PatchTST-None-EntmaxHard",
                "seed": 1,
                "logit_scale": 1.0,
                "cash_scale": 1.0,
                "val_sharpe": -0.3,
                "total_return": -0.01,
                "checkpoint_path": str(patch_bad),
            },
            {
                "variant": "PatchTST-Attn-EntmaxOnly",
                "seed": 1,
                "logit_scale": 5.0,
                "cash_scale": 1.0,
                "val_sharpe": 0.4,
                "total_return": 0.01,
                "checkpoint_path": str(patch_best),
            },
        ],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=True), encoding="utf-8")

    output_dir = tmp_path / "baseline_models"
    config = {
        "runner": "extract_baseline_models",
        "promotion": {
            "matrix_report_path": str(report_path),
            "output_dir": str(output_dir),
            "group_by": "temporal",
            "top_k_per_group": 1,
            "min_val_sharpe": 0.0,
        },
    }

    run_extract_baseline_models(config=config, dry_run=False)

    expected_files = {
        "TCN_DeepSets_EntmaxHard_SAC_base.pth": "tcn_best",
        "Mamba_Attn_EntmaxOnly_SAC_base.pth": "mamba_best",
        "PatchTST_Attn_EntmaxOnly_SAC_base.pth": "patch_best",
    }
    for filename, payload in expected_files.items():
        out_path = output_dir / filename
        assert out_path.exists()
        assert out_path.read_text(encoding="utf-8") == payload

    baseline_report_path = output_dir / "baseline_report.json"
    assert baseline_report_path.exists()
    baseline_report = json.loads(baseline_report_path.read_text(encoding="utf-8"))
    assert baseline_report["source_matrix_report"] == str(report_path)
    manifest = baseline_report["manifest"]
    required_fields = {
        "run_mode",
        "dry_run",
        "data_version",
        "start_date",
        "end_date",
        "lookback",
        "trading_days_per_year",
        "seed",
        "git_sha",
    }
    assert required_fields.issubset(manifest.keys())
    assert len(baseline_report["selected_models"]) == 3
