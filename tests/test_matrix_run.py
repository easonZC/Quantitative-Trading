from __future__ import annotations

from src.train import (
    _build_metrics_payload_from_folds,
    _resolve_validation_folds,
    build_matrix_trial_grid,
    build_matrix_variants,
)


def test_matrix_variants_cover_3x3x2_space() -> None:
    variants = build_matrix_variants()
    signatures = {variant.signature for variant in variants}
    assert len(variants) == 18
    assert len(signatures) == 18


def test_matrix_trial_grid_expands_seed_and_temperature_axes() -> None:
    variants = build_matrix_variants()
    grid = build_matrix_trial_grid(
        variants,
        seeds=[1, 2],
        logit_scales=[1.0, 5.0, 15.0],
        cash_scales=[1.0, 3.0],
    )
    assert len(grid) == 18 * 2 * 3 * 2


def test_resolve_validation_folds_loads_real_expanding_window(tmp_path) -> None:
    folds_path = tmp_path / "cv_folds.yaml"
    folds_path.write_text(
        """
folds:
  - fold_id: fold_1
    val_start: "2020-01-02"
    val_end: "2020-12-31"
  - fold_id: fold_2
    val_start: "2021-01-04"
    val_end: "2021-12-31"
  - fold_id: fold_3
    val_start: "2022-01-03"
    val_end: "2022-12-30"
  - fold_id: fold_4
    val_start: "2023-01-03"
    val_end: "2023-12-29"
""".strip(),
        encoding="utf-8",
    )
    cfg = {"cv_folds_path": str(folds_path)}

    resolved_path, folds = _resolve_validation_folds(
        cfg,
        runtime_mode="REAL",
        stage_name="test_stage",
    )

    assert resolved_path == str(folds_path)
    assert len(folds) == 4
    assert folds[0]["fold_id"] == "fold_1"
    assert folds[-1]["val_end"] == "2023-12-29"


def test_build_metrics_payload_from_folds_aggregates_means() -> None:
    metrics_agg, val_score = _build_metrics_payload_from_folds(
        [
            {"fold_id": "fold_1", "val_sharpe": 1.0, "total_return": 0.10},
            {"fold_id": "fold_2", "val_sharpe": 3.0, "total_return": 0.30},
        ],
    )
    assert metrics_agg["n_folds"] == 2
    assert metrics_agg["val_sharpe_mean"] == 2.0
    assert metrics_agg["total_return_mean"] == 0.2
    assert val_score == 2.0
