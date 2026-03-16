from __future__ import annotations

import json
from pathlib import Path

import src.train_impl as train_impl
from src.train import build_matrix_variants, run_extract_baseline_models


def _write_checkpoint(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def test_extract_baselines_archives_all_18_variants(tmp_path: Path) -> None:
    checkpoints = tmp_path / "checkpoints"
    variants = build_matrix_variants()
    assert len(variants) == 18

    leaderboard: list[dict[str, object]] = []
    for idx, variant in enumerate(variants, start=1):
        checkpoint = checkpoints / f"{variant.signature}_best.pt"
        _write_checkpoint(checkpoint, variant.signature)
        leaderboard.append(
            {
                "variant": variant.signature,
                "seed": 20260303,
                "logit_scale": 5.0,
                "cash_scale": 1.0,
                "val_sharpe": float(100 - idx),
                "total_return": -0.01 if idx % 5 == 0 else 0.01 * idx,
                "checkpoint_path": str(checkpoint),
            },
        )

    report_path = tmp_path / "runs" / "matrix" / "20260303-120000" / "matrix_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"leaderboard": leaderboard}
    report_path.write_text(json.dumps(report, ensure_ascii=True), encoding="utf-8")

    output_dir = tmp_path / "baseline_models"
    config = {
        "runner": "extract_baseline_models",
        "promotion": {
            "matrix_report_path": str(report_path),
            "output_dir": str(output_dir),
        },
    }

    run_extract_baseline_models(config=config, dry_run=False)

    for variant in variants:
        filename = f"{variant.temporal}_{variant.mixer}_{variant.execution_mapping}_SAC_base.pth"
        out_path = output_dir / filename
        assert out_path.exists()
        assert out_path.read_text(encoding="utf-8") == variant.signature
        sidecar_path = out_path.with_suffix(".spec.json")
        assert sidecar_path.exists()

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
    assert baseline_report["selection_rule"]["rule_name"] == "archive_all_matrix_18_variants_hardcoded"
    assert baseline_report["selection_rule"]["required_variant_count"] == 18
    selected_models = baseline_report["selected_models"]
    assert len(selected_models) == 18
    assert {item["variant"] for item in selected_models} == {variant.signature for variant in variants}
    assert all(Path(item["baseline_checkpoint_path"]).exists() for item in selected_models)


def test_extract_baselines_relocates_migrated_absolute_checkpoint_paths(
    tmp_path: Path,
    monkeypatch,
) -> None:
    repo_root = train_impl.PROJECT_ROOT
    project_root = tmp_path / "Quantitative-Trading"
    project_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(train_impl, "PROJECT_ROOT", project_root)

    checkpoints = project_root / "runs" / "matrix" / "20260303-120000" / "checkpoints"
    variants = build_matrix_variants()
    leaderboard: list[dict[str, object]] = []
    for idx, variant in enumerate(variants, start=1):
        checkpoint = checkpoints / f"{variant.signature}_best.pt"
        _write_checkpoint(checkpoint, variant.signature)
        migrated_checkpoint = Path("/workspace") / project_root.name / checkpoint.relative_to(project_root)
        leaderboard.append(
            {
                "variant": variant.signature,
                "seed": 20260303,
                "logit_scale": 5.0,
                "cash_scale": 1.0,
                "val_sharpe": float(100 - idx),
                "total_return": 0.01 * idx,
                "checkpoint_path": str(migrated_checkpoint),
            },
        )

    report_path = project_root / "runs" / "matrix" / "20260303-120000" / "matrix_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"leaderboard": leaderboard}, ensure_ascii=True), encoding="utf-8")

    output_dir = project_root / "baseline_models"
    config = {
        "runner": "extract_baseline_models",
        "promotion": {
            "matrix_report_path": str(report_path),
            "output_dir": str(output_dir),
            "promotion_rules_path": str(repo_root / "conf" / "exec" / "promotion_rules.yaml"),
        },
    }

    run_extract_baseline_models(config=config, dry_run=False)

    expected = output_dir / f"{variants[0].temporal}_{variants[0].mixer}_{variants[0].execution_mapping}_SAC_base.pth"
    assert expected.exists()
    assert expected.with_suffix(".spec.json").exists()
    baseline_report = json.loads((output_dir / "baseline_report.json").read_text(encoding="utf-8"))
    assert baseline_report["source_matrix_report"] == "runs/matrix/20260303-120000/matrix_report.json"
    assert baseline_report["selected_models"][0]["baseline_checkpoint_path"].startswith("baseline_models/")
    assert baseline_report["selected_models"][0]["source_checkpoint_path"].startswith("runs/matrix/")
