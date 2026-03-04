from __future__ import annotations

from pathlib import Path

import pytest

from src.train import (
    MatrixTrialResult,
    MatrixVariant,
    _assert_real_k_train_locked_to_15,
    _build_metrics_payload_from_folds,
    _resolve_torch_device,
    _resolve_validation_folds,
    _select_best_logit_scale_from_summary,
    _summarize_logit_pilot_results,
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


def test_logit_pilot_summary_and_selection_prefers_best_mean_sharpe() -> None:
    pilot_variant = MatrixVariant(temporal="TCN", mixer="None", execution_mapping="EntmaxOnly")
    trial_template = {
        "variant": pilot_variant,
        "cash_scale": 1.0,
        "checkpoint_path": Path("dummy.pt"),
    }
    pilot_results = [
        MatrixTrialResult(seed=1, logit_scale=1.0, val_sharpe=0.5, total_return=0.03, **trial_template),
        MatrixTrialResult(seed=2, logit_scale=1.0, val_sharpe=0.7, total_return=0.02, **trial_template),
        MatrixTrialResult(seed=1, logit_scale=5.0, val_sharpe=1.2, total_return=0.05, **trial_template),
        MatrixTrialResult(seed=2, logit_scale=5.0, val_sharpe=1.0, total_return=0.06, **trial_template),
        MatrixTrialResult(seed=1, logit_scale=15.0, val_sharpe=0.8, total_return=0.07, **trial_template),
        MatrixTrialResult(seed=2, logit_scale=15.0, val_sharpe=0.9, total_return=0.06, **trial_template),
    ]

    summary = _summarize_logit_pilot_results(pilot_results)
    assert len(summary) == 3
    selected = _select_best_logit_scale_from_summary(summary)
    assert selected == 5.0


def test_select_best_logit_scale_prefers_lower_logit_on_exact_tie() -> None:
    summary = [
        {"logit_scale": 1.0, "val_sharpe_mean": 1.0, "total_return_mean": 0.1},
        {"logit_scale": 5.0, "val_sharpe_mean": 1.0, "total_return_mean": 0.1},
    ]
    assert _select_best_logit_scale_from_summary(summary) == 1.0


def test_resolve_validation_folds_loads_real_expanding_window(tmp_path) -> None:
    folds_path = tmp_path / "cv_folds.yaml"
    folds_path.write_text(
        """
folds:
  - fold_id: fold_1
    train_end: "2019-12-31"
    val_start: "2020-01-02"
    val_end: "2020-12-31"
  - fold_id: fold_2
    train_end: "2020-12-31"
    val_start: "2021-01-04"
    val_end: "2021-12-31"
  - fold_id: fold_3
    train_end: "2021-12-31"
    val_start: "2022-01-03"
    val_end: "2022-12-30"
  - fold_id: fold_4
    train_end: "2022-12-30"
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
    assert folds[0]["train_end"] == "2019-12-31"
    assert folds[-1]["val_end"] == "2023-12-29"


def test_resolve_validation_folds_requires_train_end_in_real_mode(tmp_path) -> None:
    folds_path = tmp_path / "cv_folds_missing_train_end.yaml"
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

    with pytest.raises(ValueError, match="train_end"):
        _resolve_validation_folds(
            {"cv_folds_path": str(folds_path)},
            runtime_mode="REAL",
            stage_name="test_stage",
        )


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


def test_assert_real_k_train_locked_to_15_requires_search_topk_when_requested() -> None:
    with pytest.raises(ValueError, match="requires explicit search.topk"):
        _assert_real_k_train_locked_to_15(
            stage_name="Phase3 structural_auto_iteration",
            runtime_mode="REAL",
            env_cfg={"topk": 15},
            search_cfg={},
            require_search_topk=True,
        )


def test_assert_real_k_train_locked_to_15_rejects_non_15_search_grid() -> None:
    with pytest.raises(ValueError, match="search.topk fixed to \\[15\\]"):
        _assert_real_k_train_locked_to_15(
            stage_name="Phase3 structural_auto_iteration",
            runtime_mode="REAL",
            env_cfg={"topk": 15},
            search_cfg={"topk": [8, 10, 15]},
            require_search_topk=True,
        )


def test_resolve_torch_device_auto_falls_back_to_cpu_without_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert (
        _resolve_torch_device(
            runtime_mode="REAL",
            rl_cfg={},
            stage_name="unit_test",
        )
        == "cpu"
    )


def test_resolve_torch_device_auto_prefers_cuda_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert (
        _resolve_torch_device(
            runtime_mode="REAL",
            rl_cfg={},
            stage_name="unit_test",
        )
        == "cuda"
    )


def test_resolve_torch_device_rejects_explicit_cuda_without_runtime_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        _resolve_torch_device(
            runtime_mode="REAL",
            rl_cfg={"device": "cuda"},
            stage_name="unit_test",
        )
