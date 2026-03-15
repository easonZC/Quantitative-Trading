from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.pipeline.phase4.profile_loading import (
    _load_calibration_model_profiles,
    _load_final_backtest_model_profiles,
    _resolve_best_models_report_path,
    _resolve_profile_best_model_path,
)


def test_resolve_best_models_report_path_smoke(tmp_path, monkeypatch) -> None:
    import src.pipeline.phase4.profile_loading as module

    report_path = tmp_path / "best_models_report.json"
    report_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)

    resolved = _resolve_best_models_report_path({"best_models_report": str(report_path)})
    assert resolved == report_path


def test_resolve_best_models_report_path_from_pointer_manifest(tmp_path, monkeypatch) -> None:
    import src.pipeline.phase4.profile_loading as module

    report_path = tmp_path / "reports" / "best_models_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("{}", encoding="utf-8")

    pointer_path = tmp_path / "artifacts" / "promoted" / "phase3_winners" / "current" / "pointer_manifest.json"
    pointer_path.parent.mkdir(parents=True, exist_ok=True)
    pointer_path.write_text(
        json.dumps({"canonical_report_path": "reports/best_models_report.json"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)

    resolved = _resolve_best_models_report_path(
        {"best_models_report": "artifacts/promoted/phase3_winners/current/pointer_manifest.json"},
    )
    assert resolved == report_path


def test_resolve_profile_best_model_path_resolves_relative(tmp_path, monkeypatch) -> None:
    import src.pipeline.phase4.profile_loading as module

    model_path = tmp_path / "models" / "winner.zip"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text("x", encoding="utf-8")
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)

    resolved = _resolve_profile_best_model_path({"best_model_path": "models/winner.zip"})
    assert resolved == model_path


def test_load_profile_lists_smoke(tmp_path, monkeypatch) -> None:
    import src.pipeline.phase4.profile_loading as module

    model_path = tmp_path / "models" / "winner.zip"
    checkpoint_path = tmp_path / "ckpt" / "winner.ckpt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text("x", encoding="utf-8")
    checkpoint_path.write_text("y", encoding="utf-8")
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)

    report_path = tmp_path / "best_models_report.json"
    report_path.write_text(
        json.dumps(
            {
                "selected_models": [
                    {
                        "finalist_id": "m1",
                        "variant": "PatchTST-None-EntmaxHard",
                        "algorithm": "sac",
                        "seed": 1,
                        "logit_scale": 5.0,
                        "cash_scale": 1.0,
                        "topk": 8,
                        "best_model_path": "models/winner.zip",
                        "source_checkpoint_path": "ckpt/winner.ckpt",
                    },
                ],
            },
        ),
        encoding="utf-8",
    )

    final_profiles = _load_final_backtest_model_profiles(report_path, dry_run=False, max_tracks=4)
    calib_profiles = _load_calibration_model_profiles(report_path, dry_run=False, max_models=4)

    assert final_profiles[0]["model_id"] == "m1"
    assert final_profiles[0]["best_model_path"] == str(model_path)
    assert final_profiles[0]["source_checkpoint_path"] == str(checkpoint_path)
    assert final_profiles[0]["profile_topk"] == 8

    assert calib_profiles[0]["model_id"] == "m1"
    assert calib_profiles[0]["algorithm"] == "sac"


def test_resolve_profile_best_model_path_requires_existing_file(tmp_path, monkeypatch) -> None:
    import src.pipeline.phase4.profile_loading as module

    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        _resolve_profile_best_model_path({"best_model_path": "missing.zip"})
