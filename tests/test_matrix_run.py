from __future__ import annotations

import json
from pathlib import Path

import pytest

import src.pipeline.phase2.runtime_helpers as phase2_runtime
import src.pipeline.phase3.common_helpers as phase3_common
import src.pipeline.phase2.trial_runner as phase2_trial_runner
import src.train_impl as train_impl
from src.pipeline.phase2 import matrix_18_sac as phase2_matrix
from src.pipeline.phase2 import parallel_helpers as phase2_parallel
from src.train import (
    MatrixTrialResult,
    MatrixTrialTask,
    MatrixVariant,
    _assert_real_k_train_locked_to_15,
    _evaluate_policy_with_validation_folds,
    _build_metrics_payload_from_folds,
    _resolve_parallel_trial_workers,
    _resolve_stage_parallel_trial_workers,
    _resolve_torch_device,
    _resolve_validation_folds,
    _resolve_execution_topk,
    _run_matrix_trial_tasks,
    _select_best_logit_scale_from_summary,
    _summarize_logit_pilot_results,
    build_matrix_trial_grid,
    build_matrix_variants,
    run_matrix_18_sac,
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


def test_resolve_parallel_trial_workers_caps_smoke_mode_to_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(phase2_parallel, "_detect_effective_cpu_cores", lambda: 8.0)

    workers = _resolve_parallel_trial_workers(
        matrix_cfg={"parallel_trials": 6},
        runtime_mode="SMOKE",
        rl_cfg={},
    )

    assert workers == 2


def test_resolve_stage_parallel_trial_workers_applies_stage_specific_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(phase2_parallel, "_detect_effective_cpu_cores", lambda: 8.0)
    monkeypatch.setattr(phase2_parallel, "_resolve_torch_device", lambda **kwargs: "cpu")

    workers = _resolve_stage_parallel_trial_workers(
        matrix_cfg={
            "parallel_trials": 2,
            "parallel_trials_matrix": 5,
            "parallel_trials_matrix_max": 4,
        },
        runtime_mode="REAL",
        rl_cfg={},
        stage_name="matrix",
        default_workers=2,
    )

    assert workers == 4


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


def test_resolve_validation_folds_relocates_migrated_absolute_project_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path / "Quantitative-Trading"
    project_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(train_impl, "PROJECT_ROOT", project_root)

    folds_path = project_root / "conf" / "exec" / "cv_folds.yaml"
    folds_path.parent.mkdir(parents=True, exist_ok=True)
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

    migrated_path = Path("/workspace") / project_root.name / folds_path.relative_to(project_root)
    resolved_path, folds = _resolve_validation_folds(
        {"cv_folds_path": str(migrated_path)},
        runtime_mode="REAL",
        stage_name="test_stage",
    )

    assert resolved_path == str(folds_path)
    assert len(folds) == 4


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


def test_phase2_resolve_execution_topk_matches_execution_mapping_rules() -> None:
    assert phase2_runtime._resolve_execution_topk("EntmaxOnly", {"topk": 8}) is None
    assert phase2_runtime._resolve_execution_topk("EntmaxHard", {}) == 15
    assert phase2_runtime._resolve_execution_topk("EntmaxHard", {"topk": 8}) == 8
    with pytest.raises(ValueError, match="Unsupported execution_mapping"):
        phase2_runtime._resolve_execution_topk("BadMapping", {})


def test_build_phase2_trial_kwargs_bundle_structures_env_and_train_kwargs() -> None:
    variant = MatrixVariant(temporal="TCN", mixer="None", execution_mapping="EntmaxHard")
    bundle = phase2_runtime._build_phase2_trial_kwargs_bundle(
        variant=variant,
        logit_scale=5.0,
        cash_scale=1.0,
        env_cfg={
            "lookback": 8,
            "execution_mode": "EOD",
            "topk": 15,
            "min_weight": 0.001,
        },
        rl_cfg={
            "rich_info": True,
            "train_emit_step_info": False,
            "random_reset_start": True,
            "min_episode_steps": 7,
        },
        tiny_paths={
            "ohlcv_dir": Path("/tmp/ohlcv"),
            "snapshot_path": Path("/tmp/snapshot.csv"),
            "exec_path": Path("/tmp/exec.csv"),
            "macro_path": Path("/tmp/macro.csv"),
            "constituents_path": Path("/tmp/constituents.csv"),
            "universe_path": Path("/tmp/universe.csv"),
        },
    )

    assert bundle.topk == 15
    assert bundle.env_kwargs["topk"] == 15
    assert bundle.env_kwargs["logit_scale"] == pytest.approx(5.0)
    assert bundle.env_kwargs["cash_scale"] == pytest.approx(1.0)
    assert bundle.train_env_base_kwargs["rich_info"] is True
    assert bundle.train_env_base_kwargs["emit_step_info"] is False
    assert bundle.train_env_base_kwargs["random_reset_start"] is True
    assert bundle.train_env_base_kwargs["min_episode_steps"] == 7
    assert bundle.random_reset_start is True
    assert bundle.min_episode_steps == 7


def test_train_impl_resolve_execution_topk_delegates_to_canonical_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    def _fake_resolve_execution_topk(execution_mapping: str, env_cfg: dict[str, object]) -> int | None:
        calls.append((execution_mapping, dict(env_cfg)))
        return 99

    monkeypatch.setattr(phase2_runtime, "_resolve_execution_topk", _fake_resolve_execution_topk)

    assert _resolve_execution_topk("EntmaxHard", {"topk": 8}) == 99
    assert calls == [("EntmaxHard", {"topk": 8})]


def test_train_impl_assert_real_k_train_locked_to_15_delegates_to_shared_common_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def _fake_assert_real_k_train_locked_to_15(
        *,
        stage_name: str,
        runtime_mode: str,
        env_cfg: dict[str, object],
        search_cfg: dict[str, object] | None = None,
        require_search_topk: bool = False,
    ) -> None:
        calls.append(
            {
                "stage_name": stage_name,
                "runtime_mode": runtime_mode,
                "env_cfg": dict(env_cfg),
                "search_cfg": None if search_cfg is None else dict(search_cfg),
                "require_search_topk": require_search_topk,
            },
        )

    monkeypatch.setattr(
        phase3_common,
        "_assert_real_k_train_locked_to_15",
        _fake_assert_real_k_train_locked_to_15,
    )

    _assert_real_k_train_locked_to_15(
        stage_name="Phase3 structural_auto_iteration",
        runtime_mode="REAL",
        env_cfg={"topk": 15},
        search_cfg={"topk": [15]},
        require_search_topk=True,
    )

    assert calls == [
        {
            "stage_name": "Phase3 structural_auto_iteration",
            "runtime_mode": "REAL",
            "env_cfg": {"topk": 15},
            "search_cfg": {"topk": [15]},
            "require_search_topk": True,
        },
    ]


def test_phase3_evaluate_policy_with_validation_folds_aggregates_fold_metrics() -> None:
    calls: list[tuple[dict[str, object], int]] = []

    def _fake_evaluate_policy(policy, *, env_kwargs: dict[str, object], seed: int) -> dict[str, float]:
        calls.append((dict(env_kwargs), int(seed)))
        return {
            "val_sharpe": float(seed),
            "total_return": float(seed) / 100.0,
            "max_drawdown": 0.1,
            "turnover": 0.2,
            "action_entropy": 0.3,
            "avg_cash_weight": 0.4,
            "avg_net_stock_exposure": 0.5,
            "avg_gross_stock_exposure": 0.6,
            "avg_invested_ratio": 0.7,
            "cash_ratio": 0.4,
            "max_weight": 0.8,
        }

    metrics_by_fold, metrics_agg, val_score = phase3_common._evaluate_policy_with_validation_folds(
        object(),
        env_kwargs={"episode_start_date": "2024-01-01", "episode_end_date": "2024-12-31"},
        seed=10,
        validation_folds=[
            {
                "fold_id": "fold_1",
                "train_end": "2023-12-29",
                "val_start": "2024-01-02",
                "val_end": "2024-06-28",
            },
            {
                "fold_id": "fold_2",
                "train_end": "2024-06-28",
                "val_start": "2024-07-01",
                "val_end": "2024-12-31",
            },
        ],
        evaluate_policy_fn=_fake_evaluate_policy,
    )

    assert [item["fold_id"] for item in metrics_by_fold] == ["fold_1", "fold_2"]
    assert metrics_agg["n_folds"] == 2
    assert metrics_agg["val_sharpe_mean"] == pytest.approx(11.5)
    assert val_score == pytest.approx(11.5)
    assert calls == [
        ({"episode_start_date": "2024-01-02", "episode_end_date": "2024-06-28"}, 11),
        ({"episode_start_date": "2024-07-01", "episode_end_date": "2024-12-31"}, 12),
    ]


def test_train_impl_evaluate_policy_with_validation_folds_delegates_to_shared_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def _fake_evaluate_policy_with_validation_folds(
        policy: object,
        *,
        env_kwargs: dict[str, object],
        seed: int,
        validation_folds: list[dict[str, str]],
        evaluate_policy_fn: object,
    ) -> tuple[list[dict[str, object]], dict[str, object], float]:
        calls.append(
            {
                "policy": policy,
                "env_kwargs": dict(env_kwargs),
                "seed": seed,
                "validation_folds": list(validation_folds),
                "evaluate_policy_fn": evaluate_policy_fn,
            },
        )
        return ([{"fold_id": "fold_1", "val_sharpe": 1.0, "total_return": 0.1}], {"n_folds": 1, "val_sharpe_mean": 1.0, "total_return_mean": 0.1}, 1.0)

    monkeypatch.setattr(
        phase3_common,
        "_evaluate_policy_with_validation_folds",
        _fake_evaluate_policy_with_validation_folds,
    )

    policy = object()
    result = _evaluate_policy_with_validation_folds(
        policy,
        env_kwargs={"episode_end_date": "2024-12-31"},
        seed=17,
        validation_folds=[],
    )

    assert result[1]["val_sharpe_mean"] == pytest.approx(1.0)
    assert len(calls) == 1
    assert calls[0]["policy"] is policy
    assert calls[0]["env_kwargs"] == {"episode_end_date": "2024-12-31"}
    assert calls[0]["seed"] == 17
    assert calls[0]["validation_folds"] == []
    assert calls[0]["evaluate_policy_fn"] is train_impl._evaluate_matrix_policy


def test_run_matrix_trial_tasks_sequential_wrapper_preserves_trial_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_indices: list[int] = []

    def _fake_run_single_matrix_trial(**kwargs) -> MatrixTrialResult:
        seen_indices.append(int(kwargs["trial_index"]))
        variant = kwargs["variant"]
        trial_index = int(kwargs["trial_index"])
        checkpoint_path = tmp_path / f"trial_{trial_index:03d}.pth"
        checkpoint_path.write_text(variant.signature, encoding="utf-8")
        return MatrixTrialResult(
            variant=variant,
            seed=int(kwargs["seed"]),
            logit_scale=float(kwargs["logit_scale"]),
            cash_scale=float(kwargs["cash_scale"]),
            val_sharpe=float(100 - trial_index),
            total_return=float(trial_index) / 100.0,
            checkpoint_path=checkpoint_path,
        )

    monkeypatch.setattr(train_impl, "_run_single_matrix_trial", _fake_run_single_matrix_trial)

    variants = build_matrix_variants()
    tasks = [
        MatrixTrialTask(
            trial_index=2,
            trial_total=2,
            variant=variants[1],
            seed=2,
            logit_scale=5.0,
            cash_scale=1.0,
        ),
        MatrixTrialTask(
            trial_index=1,
            trial_total=2,
            variant=variants[0],
            seed=1,
            logit_scale=5.0,
            cash_scale=1.0,
        ),
    ]

    results = _run_matrix_trial_tasks(
        tasks=tasks,
        parallel_workers=1,
        validation_folds=[],
        env_cfg={},
        model_cfg={},
        rl_cfg={},
        tiny_paths={},
        run_dir=tmp_path,
        dry_run=True,
    )

    assert seen_indices == [1, 2]
    assert [item.variant.signature for item in results] == [variants[0].signature, variants[1].signature]


def test_phase2_matrix_trial_tasks_use_canonical_trial_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_indices: list[int] = []

    def _legacy_single_trial_should_not_run(**kwargs) -> MatrixTrialResult:
        raise AssertionError("phase2 matrix scheduler should use canonical trial runner")

    def _fake_run_single_matrix_trial(**kwargs) -> MatrixTrialResult:
        seen_indices.append(int(kwargs["trial_index"]))
        variant = kwargs["variant"]
        trial_index = int(kwargs["trial_index"])
        checkpoint_path = tmp_path / f"canonical_trial_{trial_index:03d}.pth"
        checkpoint_path.write_text(variant.signature, encoding="utf-8")
        return MatrixTrialResult(
            variant=variant,
            seed=int(kwargs["seed"]),
            logit_scale=float(kwargs["logit_scale"]),
            cash_scale=float(kwargs["cash_scale"]),
            val_sharpe=float(100 - trial_index),
            total_return=float(trial_index) / 100.0,
            checkpoint_path=checkpoint_path,
        )

    monkeypatch.setattr(train_impl, "_run_single_matrix_trial", _legacy_single_trial_should_not_run)
    monkeypatch.setattr(phase2_matrix, "_run_single_matrix_trial", _fake_run_single_matrix_trial)

    variants = build_matrix_variants()
    tasks = [
        MatrixTrialTask(
            trial_index=2,
            trial_total=2,
            variant=variants[1],
            seed=2,
            logit_scale=5.0,
            cash_scale=1.0,
        ),
        MatrixTrialTask(
            trial_index=1,
            trial_total=2,
            variant=variants[0],
            seed=1,
            logit_scale=5.0,
            cash_scale=1.0,
        ),
    ]

    results = phase2_matrix._run_matrix_trial_tasks(
        tasks=tasks,
        parallel_workers=1,
        validation_folds=[],
        env_cfg={},
        model_cfg={},
        rl_cfg={},
        tiny_paths={},
        run_dir=tmp_path,
        dry_run=True,
    )

    assert seen_indices == [1, 2]
    assert [item.variant.signature for item in results] == [variants[0].signature, variants[1].signature]


def test_train_impl_run_single_matrix_trial_delegates_to_canonical_module(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    variants = build_matrix_variants()
    calls: list[dict[str, object]] = []

    def _fake_run_single_matrix_trial(**kwargs) -> MatrixTrialResult:
        calls.append(dict(kwargs))
        checkpoint_path = tmp_path / "delegated_trial.pth"
        checkpoint_path.write_text(kwargs["variant"].signature, encoding="utf-8")
        return MatrixTrialResult(
            variant=kwargs["variant"],
            seed=int(kwargs["seed"]),
            logit_scale=float(kwargs["logit_scale"]),
            cash_scale=float(kwargs["cash_scale"]),
            val_sharpe=1.23,
            total_return=0.045,
            checkpoint_path=checkpoint_path,
            deploy_trained=False,
        )

    monkeypatch.setattr(phase2_trial_runner, "_run_single_matrix_trial", _fake_run_single_matrix_trial)

    result = train_impl._run_single_matrix_trial(
        variant=variants[0],
        seed=7,
        logit_scale=5.0,
        cash_scale=1.0,
        validation_folds=[],
        env_cfg={"use_tiny_data": True},
        model_cfg={"tag": "model"},
        rl_cfg={"tag": "rl"},
        tiny_paths={},
        run_dir=tmp_path,
        dry_run=True,
        trial_index=3,
        trial_total=9,
        stage="pilot",
    )

    assert result.val_sharpe == pytest.approx(1.23)
    assert result.deploy_trained is False
    assert len(calls) == 1
    assert calls[0]["variant"] == variants[0]
    assert calls[0]["seed"] == 7
    assert calls[0]["trial_index"] == 3
    assert calls[0]["trial_total"] == 9
    assert calls[0]["stage"] == "pilot"


def test_train_impl_run_matrix_18_sac_delegates_to_canonical_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[dict[str, object], bool]] = []

    def _fake_run_matrix_18_sac(*, config: dict[str, object], dry_run: bool) -> None:
        calls.append((config, dry_run))

    monkeypatch.setattr(phase2_matrix, "run_matrix_18_sac", _fake_run_matrix_18_sac)

    train_impl.run_matrix_18_sac(config={"runner": "matrix_18_sac"}, dry_run=True)

    assert calls == [({"runner": "matrix_18_sac"}, True)]


def test_public_run_matrix_18_sac_writes_report_and_phase_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path / "Quantitative-Trading"
    project_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(train_impl, "PROJECT_ROOT", project_root)

    monkeypatch.setattr(phase2_matrix, "_append_local_deps", lambda: None)
    monkeypatch.setattr(phase2_matrix, "_set_seed", lambda seed: None)
    monkeypatch.setattr(
        phase2_matrix,
        "_resolve_dataset_paths",
        lambda env_cfg, prefix: (
            {
                "ohlcv_dir": tmp_path / "ohlcv",
                "snapshot_path": tmp_path / "snapshot.csv",
                "exec_path": tmp_path / "exec.csv",
                "macro_path": tmp_path / "macro.csv",
                "constituents_path": tmp_path / "constituents.csv",
                "universe_path": tmp_path / "universe.csv",
            },
            None,
        ),
    )
    monkeypatch.setattr(phase2_matrix, "_with_report_identity", lambda payload, **kwargs: dict(payload))
    monkeypatch.setattr(
        phase2_matrix,
        "_build_report_runtime_metadata",
        lambda *, manifest: {"generated_at_utc": "2026-03-14T00:00:00+00:00"},
    )
    monkeypatch.setattr(
        phase2_matrix,
        "_load_model_alignment_registry",
        lambda: {"_path": "conf/model_alignment.yaml"},
    )

    def _fake_build_run_manifest(**kwargs) -> dict[str, object]:
        return {
            "run_id": kwargs["run_id"],
            "seed": kwargs["seed"],
            "git_sha": "unit-test-sha",
            "git_hash": "unit-test-sha",
            "data_version": kwargs["data_version"],
            "model_signature": kwargs["model_signature"],
            "fee_schedule_id": kwargs["fee_schedule_id"],
            "run_mode": "SMOKE",
            "dry_run": bool(kwargs["dry_run"]),
            "start_date": "2024-01-02",
            "end_date": "2024-01-31",
            "lookback": 8,
            "trading_days_per_year": 252,
        }

    def _fake_run_matrix_trial_tasks(
        *,
        tasks,
        parallel_workers,
        validation_folds,
        env_cfg,
        model_cfg,
        rl_cfg,
        tiny_paths,
        run_dir,
        dry_run,
    ) -> list[MatrixTrialResult]:
        assert tasks
        assert all(task.trial_kwargs is not None for task in tasks)
        assert all(task.trial_kwargs.env_kwargs["logit_scale"] == pytest.approx(5.0) for task in tasks)
        results: list[MatrixTrialResult] = []
        for task in tasks:
            checkpoint_path = run_dir / f"trial_{task.trial_index:03d}.pth"
            checkpoint_path.write_text(task.variant.signature, encoding="utf-8")
            score = float(1000 - task.trial_index)
            results.append(
                MatrixTrialResult(
                    variant=task.variant,
                    seed=task.seed,
                    logit_scale=task.logit_scale,
                    cash_scale=task.cash_scale,
                    val_sharpe=score,
                    total_return=score / 10_000.0,
                    checkpoint_path=checkpoint_path,
                    metrics_by_fold=[
                        {
                            "fold_id": "fold_1",
                            "val_sharpe": score,
                            "total_return": score / 10_000.0,
                        },
                    ],
                    metrics_agg={
                        "n_folds": 1,
                        "val_sharpe_mean": score,
                        "total_return_mean": score / 10_000.0,
                    },
                    val_score=score,
                    deploy_trained=True,
                ),
            )
        return results

    monkeypatch.setattr(phase2_matrix, "_build_run_manifest", _fake_build_run_manifest)
    monkeypatch.setattr(phase2_matrix, "_run_matrix_trial_tasks", _fake_run_matrix_trial_tasks)

    config = {
        "runner": "matrix_18_sac",
        "seed": 20260303,
        "env": {},
        "model": {},
        "rl": {},
        "matrix": {
            "logit_scales": [5.0],
            "cash_scales": [1.0],
        },
        "run": {
            "output_dir": "runs/matrix",
            "data_version": "unit_test_matrix",
        },
    }

    run_matrix_18_sac(config=config, dry_run=True)

    run_dirs = sorted((project_root / "runs" / "matrix").iterdir())
    assert len(run_dirs) == 1

    run_dir = run_dirs[0]
    report_path = run_dir / "matrix_report.json"
    manifest_path = run_dir / "run_manifest.json"
    assert report_path.exists()
    assert manifest_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_best_variant = build_matrix_variants()[0].signature

    assert report["n_variants"] == 18
    assert report["n_trials"] == 18
    assert report["n_trials_total"] == 18
    assert report["trial_grid"]["executed_trials"] == 18
    assert report["phase2_structure"]["mode"] == "full_grid"
    assert len(report["leaderboard"]) == 18
    assert report["best_overall"]["variant"] == expected_best_variant
    assert manifest["run_mode"] == "SMOKE"

    current_phase_index = project_root / "experiments" / "phase2" / "CURRENT.json"
    assert current_phase_index.exists()
    phase_index = json.loads(current_phase_index.read_text(encoding="utf-8"))
    report_path_rel = str(report_path.relative_to(project_root))
    manifest_path_rel = str(manifest_path.relative_to(project_root))
    assert phase_index["current_stage"] == "matrix_screening"
    assert phase_index["matrix_report_path"] == report_path_rel
    assert phase_index["manifest_path"] == manifest_path_rel

    run_metadata_path = project_root / "experiments" / "phase2" / "runs" / manifest["run_id"] / "metadata.json"
    assert run_metadata_path.exists()
    run_metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
    assert run_metadata["workflow"] == "matrix_screening"
    assert run_metadata["primary_report_path"] == report_path_rel
    assert run_metadata["lineage_anchors"]["best_variant"] == expected_best_variant
