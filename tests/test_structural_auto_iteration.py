from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.train import (
    _build_phase3_trial_registry_payload,
    AutoIterationTrialResult,
    MatrixVariant,
    PromotionHardFilters,
    _build_phase3_diffusion_progressive_schedule_state_from_snapshot,
    _resolve_phase3_diffusion_resume_action,
    _assign_phase3_diffusion_calls_to_gpu_queues,
    _build_phase3_diffusion_progressive_schedule_state,
    _build_phase3_leaderboard_rows,
    _load_or_create_phase3_stage1_structural_specs,
    _load_phase3_rl_candidates,
    _load_phase3_trial_summary,
    _phase3_repair_patchtst_trial_config,
    _prepare_phase3_diffusion_repair_resume,
    _resolve_phase3_diffusion_gpu_dispatch,
    _with_phase3_call_device_override,
    _write_phase3_leaderboard_artifacts,
    build_structural_trial_specs,
    select_structural_champions,
)


def test_build_structural_trial_specs_respects_tcn_and_deepsets_grid_axes() -> None:
    variant = MatrixVariant(temporal="TCN", mixer="DeepSets", execution_mapping="EntmaxHard")
    model_cfg = {
        "tcn": {"channels": [32, 32, 32, 32]},
        "mixer_deepsets": {"hidden_dim": 64},
    }
    search_cfg = {
        "tcn": {
            "kernel_size": [2, 5],
            "num_layers": [4],
            "channels": [32],
            "dropout": [0.05],
        },
        "mixer_deepsets": {
            "hidden_dim": [64],
            "num_layers": [1, 2],
            "pool": ["mean", "sum"],
            "dropout": [0.0],
        },
        "logit_scales": [1.0, 5.0],
        "cash_scales": [1.0],
        "topk": [20],
        "max_structural_trials_per_arch": 0,
    }

    specs = build_structural_trial_specs(
        variant,
        model_cfg=model_cfg,
        search_cfg=search_cfg,
        dry_run=False,
        seed=7,
    )

    assert len(specs) == 16
    for spec in specs:
        assert spec["temporal"]["kernel_size"] in {2, 5}
        assert spec["temporal"]["num_layers"] == 4
        assert spec["temporal"]["channel_width"] == 32
        assert spec["temporal"]["dropout"] == 0.05

        assert spec["mixer"]["hidden_dim"] == 64
        assert spec["mixer"]["num_layers"] in {1, 2}
        assert spec["mixer"]["pool"] in {"mean", "sum"}

        assert spec["mapping"]["logit_scale"] in {1.0, 5.0}
        assert spec["mapping"]["cash_scale"] == 1.0
        assert spec["mapping"]["topk"] == 20


def test_phase3_rl_candidates_excludes_dtql_from_formal_roster() -> None:
    rl_candidates = _load_phase3_rl_candidates(
        {"rl_candidates_path": "conf/exec/rl_candidates.yaml"},
    )

    assert rl_candidates["enabled_diffusion"] == ["diffusion_ql", "idql"]
    assert "dtql" not in rl_candidates["enabled_algorithms"]


def test_resolve_phase3_diffusion_gpu_dispatch_caps_workers_and_dedupes_gpu_ids() -> None:
    resolved = _resolve_phase3_diffusion_gpu_dispatch(
        auto_cfg={
            "diffusion_gpu_dispatch": {
                "enabled": True,
                "gpu_ids": [2, 0, 2],
                "isolate_process_per_trial": True,
            },
        },
        trial_parallel={"sb3": 2, "diffusion": 4},
        stage_name="Phase3 structural_auto_iteration",
    )

    assert resolved["enabled"] is True
    assert resolved["gpu_ids"] == [2, 0]
    assert resolved["isolate_process_per_trial"] is True
    assert resolved["effective_parallel_workers"] == 2


def test_phase3_diffusion_gpu_queue_assignment_sets_device_override_without_mutating_source() -> None:
    source_call = {
        "algorithm": "idql",
        "planned_item": {"trial_key": "trial_a"},
        "call_kwargs": {
            "rl_cfg": {"device": "auto", "batch_size": 128},
        },
    }

    patched = _with_phase3_call_device_override(source_call, resolved_device="cuda:3")

    assert source_call["call_kwargs"]["rl_cfg"]["device"] == "auto"
    assert patched["call_kwargs"]["rl_cfg"]["device"] == "cuda:3"
    assert patched["call_kwargs"]["rl_cfg"]["torch_device"] == "cuda:3"
    assert patched["assigned_device"] == "cuda:3"

    queue_map = _assign_phase3_diffusion_calls_to_gpu_queues(
        calls=[
            {**source_call, "planned_item": {"trial_key": "trial_a"}},
            {**source_call, "planned_item": {"trial_key": "trial_b"}},
            {**source_call, "planned_item": {"trial_key": "trial_c"}},
            {**source_call, "planned_item": {"trial_key": "trial_d"}},
        ],
        gpu_ids=[0, 2],
    )

    assert list(queue_map) == [0, 2]
    assert [item["planned_item"]["trial_key"] for item in queue_map[0]] == ["trial_a", "trial_c"]
    assert [item["planned_item"]["trial_key"] for item in queue_map[2]] == ["trial_b", "trial_d"]
    assert {item["assigned_device"] for item in queue_map[0]} == {"cuda:0"}
    assert {item["assigned_device"] for item in queue_map[2]} == {"cuda:2"}


def test_structural_specs_manifest_reuses_existing_payload(tmp_path: Path) -> None:
    run_dir = tmp_path / "phase3_run"
    selected_baselines = [
        {
            "variant": "TCN-DeepSets-EntmaxHard",
            "seed": 11,
            "val_sharpe": 1.2,
            "checkpoint_path": "/tmp/mock.pt",
        },
    ]
    model_cfg = {
        "tcn": {"channels": [32, 32, 32, 32]},
        "mixer_deepsets": {"hidden_dim": 64},
    }
    search_cfg = {
        "max_structural_trials_per_arch": 2,
        "tcn": {
            "kernel_size": [2],
            "num_layers": [4],
            "channels": [32],
            "dropout": [0.1],
        },
        "mixer_deepsets": {
            "hidden_dim": [64],
            "num_layers": [1],
            "pool": ["mean"],
            "dropout": [0.0],
        },
        "logit_scales": [1.0, 5.0],
        "cash_scales": [1.0],
        "topk": [15],
        "env": {"lookback": [8, 12]},
    }
    env_cfg = {"lookback": 8}

    first = _load_or_create_phase3_stage1_structural_specs(
        run_dir=run_dir,
        run_id="run_a",
        selected_baselines=selected_baselines,
        model_cfg=model_cfg,
        search_cfg=search_cfg,
        env_cfg=env_cfg,
        default_logit_scale=2.0,
        default_cash_scale=1.0,
        dry_run=False,
        seed=7,
    )
    second = _load_or_create_phase3_stage1_structural_specs(
        run_dir=run_dir,
        run_id="run_b",
        selected_baselines=selected_baselines,
        model_cfg=model_cfg,
        search_cfg={
            **search_cfg,
            "logit_scales": [9.0],
            "env": {"lookback": [99]},
        },
        env_cfg={"lookback": 99},
        default_logit_scale=9.0,
        default_cash_scale=9.0,
        dry_run=False,
        seed=999,
    )

    assert second == first
    assert first["n_specs_total"] == 2
    assert first["flat_specs"][0]["baseline_variant"] == "TCN-DeepSets-EntmaxHard"
    assert first["flat_specs"][0]["baseline_temporal_family"] == "TCN"
    assert first["flat_specs"][0]["mapping"]["logit_scale"] == 2.0


def test_phase3_trial_summary_loader_resolves_existing_checkpoint_when_present(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial"
    checkpoint = trial_dir / "model.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text("ok", encoding="utf-8")
    (trial_dir / "trial_summary.json").write_text(
        """
{
  "val_sharpe": 1.25,
  "total_return": 0.12,
  "checkpoint_path": "model.pt",
  "metrics_by_fold": [{"fold_id": "fold_1"}],
  "metrics_agg": {"val_sharpe_mean": 1.25},
  "val_score": -1.25
}
""".strip(),
        encoding="utf-8",
    )

    summary = _load_phase3_trial_summary(trial_dir)

    assert summary is not None
    assert summary[0] == 1.25
    assert summary[2] == checkpoint


def test_phase3_trial_summary_loader_accepts_screening_only_summary_without_checkpoint(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial"
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "trial_summary.json").write_text(
        """
{
  "val_sharpe": 0.75,
  "total_return": 0.08,
  "checkpoint_path": null,
  "metrics_by_fold": [{"fold_id": "fold_1"}],
  "metrics_agg": {"val_sharpe_mean": 0.75},
  "val_score": -0.75,
  "artifact_policy": {
    "mode": "screening_only",
    "deploy_after_trial": false,
    "checkpoint_expected": false,
    "checkpoint_generated": false
  }
}
""".strip(),
        encoding="utf-8",
    )

    summary = _load_phase3_trial_summary(trial_dir)

    assert summary is not None
    assert summary[0] == 0.75
    assert summary[2] is None


def test_phase3_trial_summary_loader_rejects_missing_checkpoint_when_deploy_expected(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial"
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "trial_summary.json").write_text(
        """
{
  "val_sharpe": 0.75,
  "total_return": 0.08,
  "checkpoint_path": "missing_model.pt",
  "metrics_by_fold": [{"fold_id": "fold_1"}],
  "metrics_agg": {"val_sharpe_mean": 0.75},
  "val_score": -0.75,
  "artifact_policy": {
    "mode": "deploy_after_trial",
    "deploy_after_trial": true,
    "checkpoint_expected": true,
    "checkpoint_generated": true
  }
}
""".strip(),
        encoding="utf-8",
    )

    summary = _load_phase3_trial_summary(trial_dir)

    assert summary is None


def test_phase3_leaderboard_artifacts_archive_groups_and_filter_flags(tmp_path: Path) -> None:
    hard_filters = PromotionHardFilters(
        config_path="conf/exec/promotion_rules.yaml",
        min_total_return=0.0,
        max_drawdown_limit=0.35,
        max_turnover_limit=0.30,
        min_trade_notional=0.0,
        min_weight=0.0,
        require_band_weight_or_band_notional=False,
        enabled_run_modes=("REAL",),
    )
    report_trials = [
        {
            "variant": "PatchTST-Attn-EntmaxHard",
            "algorithm": "sac",
            "seed": 21,
            "structural_id": 2,
            "val_score": 26.0,
            "val_sharpe": 1.15,
            "total_return": 0.18,
            "metrics_agg": {
                "max_drawdown_mean": 0.16,
                "turnover_mean": 0.02,
                "n_folds": 4,
            },
            "logit_scale": 5.0,
            "cash_scale": 1.0,
            "topk": 15,
            "encoder_key": "patchtst",
            "mixer_key": "attn",
            "algo_key": "sac",
            "alignment_tier": "gold",
            "checkpoint_path": "/tmp/mock_sac.pt",
        },
        {
            "variant": "PatchTST-None-EntmaxHard",
            "algorithm": "diffusion_ql",
            "seed": 22,
            "structural_id": 4,
            "val_score": 30.0,
            "val_sharpe": 0.90,
            "total_return": -0.01,
            "metrics_agg": {
                "max_drawdown_mean": 0.42,
                "turnover_mean": 0.05,
                "n_folds": 4,
            },
            "logit_scale": 5.0,
            "cash_scale": 1.0,
            "topk": 15,
            "encoder_key": "patchtst",
            "mixer_key": "none",
            "algo_key": "diffusion_ql",
            "alignment_tier": "gold",
            "checkpoint_path": "/tmp/mock_diffusion.pt",
        },
    ]

    rows = _build_phase3_leaderboard_rows(
        report_trials=report_trials,
        runtime_mode="REAL",
        stage1_hard_filters=hard_filters,
        real_hard_filters=hard_filters,
    )

    assert [row["group"] for row in rows] == ["non_diffusion", "diffusion"]
    assert [row["group_rank"] for row in rows] == [1, 1]
    assert rows[0]["passes_stage1_hard_filters"] is True
    assert rows[1]["passes_stage1_hard_filters"] is False
    assert "total_return" in str(rows[1]["stage1_rejection_reason"])

    paths = _write_phase3_leaderboard_artifacts(
        run_dir=tmp_path / "auto_iteration_run",
        run_id="20260309-archive-test",
        report_trials=report_trials,
        runtime_mode="REAL",
        stage1_hard_filters=hard_filters,
        real_hard_filters=hard_filters,
    )

    manifest_path = Path(paths["manifest_path"])
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["counts"] == {"all_trials": 2, "diffusion": 1, "non_diffusion": 1}

    all_trials_payload = json.loads(Path(paths["all_trials_json"]).read_text(encoding="utf-8"))
    assert all_trials_payload["record_count"] == 2
    assert all_trials_payload["records"][0]["algorithm"] == "sac"
    assert Path(paths["all_trials_csv"]).exists()


def test_diffusion_progressive_schedule_counts_and_stage_progression() -> None:
    hard_filters = PromotionHardFilters(
        config_path="conf/exec/promotion_rules.yaml",
        min_total_return=0.0,
        max_drawdown_limit=0.35,
        max_turnover_limit=0.30,
        min_trade_notional=0.0,
        min_weight=0.0,
        require_band_weight_or_band_notional=False,
        enabled_run_modes=("REAL",),
    )
    schedule_cfg = {
        "enabled": True,
        "max_structural_specs": 3,
        "stage2_top_fraction": 0.5,
        "stage3_top_k": 4,
    }
    groups = [
        ("PatchTST-Attn-EntmaxHard", "diffusion_ql"),
        ("PatchTST-Attn-EntmaxHard", "idql"),
        ("Mamba-DeepSets-EntmaxHard", "diffusion_ql"),
        ("Mamba-DeepSets-EntmaxHard", "idql"),
        ("TCN-DeepSets-EntmaxHard", "diffusion_ql"),
        ("TCN-DeepSets-EntmaxHard", "idql"),
    ]
    planned_trials = []
    for group_idx, (variant, algorithm) in enumerate(groups, start=1):
        for structural_id in range(1, 7):
            planned_trials.append(
                {
                    "trial_key": f"{variant}:{algorithm}:sid{structural_id}",
                    "variant": variant,
                    "algorithm": algorithm,
                    "algorithm_group": "diffusion",
                    "seed": 1000 + group_idx * 100 + structural_id,
                    "structural_id": structural_id,
                },
            )

    initial_state = _build_phase3_diffusion_progressive_schedule_state(
        planned_trials=planned_trials,
        completed_results=[],
        runtime_mode="REAL",
        stage1_hard_filters=hard_filters,
        real_hard_filters=hard_filters,
        score_weights={"sharpe": 2.0, "cagr": 1.0, "max_drawdown": 1.0, "turnover": 1.0},
        schedule_cfg=schedule_cfg,
    )

    assert initial_state["group_count"] == 6
    assert initial_state["materialized_trial_slots_total"] == 36
    assert initial_state["fixed_trial_total"] == 18
    assert initial_state["estimated_progressive_trial_total"] == 12
    assert initial_state["current_stage_name"] == "stage1"
    assert len(initial_state["current_stage_trial_keys"]) == 6

    def _variant_obj(variant_name: str) -> MatrixVariant:
        temporal, mixer, execution_mapping = variant_name.split("-")
        return MatrixVariant(
            temporal=temporal,
            mixer=mixer,
            execution_mapping=execution_mapping,
        )

    stage1_results = [
        AutoIterationTrialResult(
            variant=_variant_obj(variant),
            algorithm=algorithm,
            seed=1000 + group_idx * 100 + 1,
            structural_id=1,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=15,
            val_sharpe=1.2 - 0.1 * group_idx,
            total_return=0.20 - 0.02 * group_idx,
            model_overrides={},
            checkpoint_path=Path(f"/tmp/{group_idx}_sid1.pt"),
            metrics_agg={"max_drawdown_mean": 0.10 + 0.01 * group_idx, "turnover_mean": 0.02 + 0.01 * group_idx},
            val_score=float(group_idx),
        )
        for group_idx, (variant, algorithm) in enumerate(groups, start=1)
    ]

    stage2_state = _build_phase3_diffusion_progressive_schedule_state(
        planned_trials=planned_trials,
        completed_results=stage1_results,
        runtime_mode="REAL",
        stage1_hard_filters=hard_filters,
        real_hard_filters=hard_filters,
        score_weights={"sharpe": 2.0, "cagr": 1.0, "max_drawdown": 1.0, "turnover": 1.0},
        schedule_cfg=schedule_cfg,
    )

    assert stage2_state["current_stage_name"] == "stage2"
    assert stage2_state["stage2"]["keep_count"] == 3
    assert len(stage2_state["current_stage_trial_keys"]) == 3

    top_stage2_group_keys = set(stage2_state["stage2"]["group_keys"])
    stage2_results = list(stage1_results)
    for group_idx, (variant, algorithm) in enumerate(groups, start=1):
        group_key = f"{variant}::{algorithm}"
        if group_key not in top_stage2_group_keys:
            continue
        stage2_results.append(
            AutoIterationTrialResult(
                variant=_variant_obj(variant),
                algorithm=algorithm,
                seed=1000 + group_idx * 100 + 2,
                structural_id=2,
                logit_scale=1.0,
                cash_scale=1.0,
                topk=15,
                val_sharpe=1.25 - 0.1 * group_idx,
                total_return=0.22 - 0.02 * group_idx,
                model_overrides={},
                checkpoint_path=Path(f"/tmp/{group_idx}_sid2.pt"),
                metrics_agg={"max_drawdown_mean": 0.09 + 0.01 * group_idx, "turnover_mean": 0.02 + 0.01 * group_idx},
                val_score=float(group_idx),
            ),
        )

    stage3_state = _build_phase3_diffusion_progressive_schedule_state(
        planned_trials=planned_trials,
        completed_results=stage2_results,
        runtime_mode="REAL",
        stage1_hard_filters=hard_filters,
        real_hard_filters=hard_filters,
        score_weights={"sharpe": 2.0, "cagr": 1.0, "max_drawdown": 1.0, "turnover": 1.0},
        schedule_cfg=schedule_cfg,
    )

    assert stage3_state["current_stage_name"] == "stage3"
    assert stage3_state["stage3"]["keep_count"] == 3
    assert len(stage3_state["current_stage_trial_keys"]) == 3


def _phase3_test_diffusion_variant_obj(variant_name: str) -> MatrixVariant:
    temporal, mixer, execution_mapping = variant_name.split("-")
    return MatrixVariant(
        temporal=temporal,
        mixer=mixer,
        execution_mapping=execution_mapping,
    )


def _phase3_test_planned_diffusion_item(
    *,
    variant: str,
    algorithm: str,
    structural_id: int,
) -> dict[str, Any]:
    variant_obj = _phase3_test_diffusion_variant_obj(variant)
    return {
        "trial_key": f"{variant}:{algorithm}:sid{structural_id}",
        "variant": variant,
        "variant_obj": variant_obj,
        "algorithm": algorithm,
        "algorithm_group": "diffusion",
        "seed": 1000 + structural_id,
        "structural_id": structural_id,
        "call_kwargs": {
            "rl_cfg": {
                "idql": {"batch_size": 128},
                "diffusion_ql": {"batch_size": 128},
            },
        },
    }


def test_diffusion_progressive_schedule_advances_after_terminal_stage1_failures() -> None:
    hard_filters = PromotionHardFilters(
        config_path="conf/exec/promotion_rules.yaml",
        min_total_return=0.0,
        max_drawdown_limit=0.35,
        max_turnover_limit=0.30,
        min_trade_notional=0.0,
        min_weight=0.0,
        require_band_weight_or_band_notional=False,
        enabled_run_modes=("REAL",),
    )
    schedule_cfg = {
        "enabled": True,
        "max_structural_specs": 3,
        "stage2_top_fraction": 0.5,
        "stage3_top_k": 4,
    }
    groups = [
        ("PatchTST-Attn-EntmaxHard", "diffusion_ql"),
        ("PatchTST-Attn-EntmaxHard", "idql"),
        ("Mamba-DeepSets-EntmaxHard", "diffusion_ql"),
        ("Mamba-DeepSets-EntmaxHard", "idql"),
        ("TCN-DeepSets-EntmaxHard", "diffusion_ql"),
        ("TCN-DeepSets-EntmaxHard", "idql"),
    ]
    planned_trials = [
        _phase3_test_planned_diffusion_item(
            variant=variant,
            algorithm=algorithm,
            structural_id=structural_id,
        )
        for variant, algorithm in groups
        for structural_id in range(1, 7)
    ]
    successful_groups = {
        "PatchTST-Attn-EntmaxHard::diffusion_ql",
        "Mamba-DeepSets-EntmaxHard::diffusion_ql",
        "TCN-DeepSets-EntmaxHard::idql",
    }
    completed_results = []
    trial_state_lookup = {}
    for group_idx, (variant, algorithm) in enumerate(groups, start=1):
        trial_key = f"{variant}:{algorithm}:sid1"
        group_key = f"{variant}::{algorithm}"
        if group_key in successful_groups:
            completed_results.append(
                AutoIterationTrialResult(
                    variant=_phase3_test_diffusion_variant_obj(variant),
                    algorithm=algorithm,
                    seed=1000 + group_idx,
                    structural_id=1,
                    logit_scale=1.0,
                    cash_scale=1.0,
                    topk=15,
                    val_sharpe=1.2 - 0.1 * group_idx,
                    total_return=0.20 - 0.02 * group_idx,
                    model_overrides={},
                    checkpoint_path=Path(f"/tmp/{group_idx}_sid1.pt"),
                    metrics_agg={"max_drawdown_mean": 0.10 + 0.01 * group_idx, "turnover_mean": 0.02},
                    val_score=float(group_idx),
                ),
            )
            trial_state_lookup[trial_key] = {"status": "done"}
        else:
            trial_state_lookup[trial_key] = {
                "status": "failed",
                "last_error": "AcceleratorError: CUDA error: invalid configuration argument",
            }

    schedule_state = _build_phase3_diffusion_progressive_schedule_state(
        planned_trials=planned_trials,
        completed_results=completed_results,
        runtime_mode="REAL",
        stage1_hard_filters=hard_filters,
        real_hard_filters=hard_filters,
        score_weights={"sharpe": 2.0, "cagr": 1.0, "max_drawdown": 1.0, "turnover": 1.0},
        schedule_cfg=schedule_cfg,
        trial_state_lookup=trial_state_lookup,
    )

    assert schedule_state["current_stage_name"] == "stage2"
    assert schedule_state["stage1"]["completed_group_count"] == 3
    assert schedule_state["stage1"]["terminal_group_count"] == 6
    assert len(schedule_state["current_stage_trial_keys"]) == 3
    assert schedule_state["semantic_status_counts"]["done"] == 3
    assert schedule_state["semantic_status_counts"]["failed"] == 3
    assert schedule_state["semantic_status_counts"]["pending_scheduled"] == 3
    assert schedule_state["semantic_status_counts"]["pending_unscheduled"] == 3
    assert schedule_state["semantic_status_counts"]["dropped_by_progressive_schedule"] == 24


def test_diffusion_progressive_schedule_keeps_retryable_mamba_idql_stage1_open() -> None:
    hard_filters = PromotionHardFilters(
        config_path="conf/exec/promotion_rules.yaml",
        min_total_return=0.0,
        max_drawdown_limit=0.35,
        max_turnover_limit=0.30,
        min_trade_notional=0.0,
        min_weight=0.0,
        require_band_weight_or_band_notional=False,
        enabled_run_modes=("REAL",),
    )
    schedule_cfg = {
        "enabled": True,
        "max_structural_specs": 3,
        "stage2_top_fraction": 0.5,
        "stage3_top_k": 4,
    }
    groups = [
        ("PatchTST-Attn-EntmaxHard", "diffusion_ql"),
        ("PatchTST-Attn-EntmaxHard", "idql"),
        ("Mamba-DeepSets-EntmaxHard", "diffusion_ql"),
        ("Mamba-DeepSets-EntmaxHard", "idql"),
        ("TCN-DeepSets-EntmaxHard", "diffusion_ql"),
        ("TCN-DeepSets-EntmaxHard", "idql"),
    ]
    planned_trials = [
        _phase3_test_planned_diffusion_item(
            variant=variant,
            algorithm=algorithm,
            structural_id=structural_id,
        )
        for variant, algorithm in groups
        for structural_id in range(1, 7)
    ]
    completed_results = []
    trial_state_lookup = {}
    successful_groups = {
        "PatchTST-Attn-EntmaxHard::diffusion_ql",
        "Mamba-DeepSets-EntmaxHard::diffusion_ql",
        "TCN-DeepSets-EntmaxHard::idql",
    }
    retryable_trial_key = "Mamba-DeepSets-EntmaxHard:idql:sid1"
    for group_idx, (variant, algorithm) in enumerate(groups, start=1):
        trial_key = f"{variant}:{algorithm}:sid1"
        group_key = f"{variant}::{algorithm}"
        if group_key in successful_groups:
            completed_results.append(
                AutoIterationTrialResult(
                    variant=_phase3_test_diffusion_variant_obj(variant),
                    algorithm=algorithm,
                    seed=1000 + group_idx,
                    structural_id=1,
                    logit_scale=1.0,
                    cash_scale=1.0,
                    topk=15,
                    val_sharpe=1.2 - 0.1 * group_idx,
                    total_return=0.20 - 0.02 * group_idx,
                    model_overrides={},
                    checkpoint_path=Path(f"/tmp/{group_idx}_sid1.pt"),
                    metrics_agg={"max_drawdown_mean": 0.10 + 0.01 * group_idx, "turnover_mean": 0.02},
                    val_score=float(group_idx),
                ),
            )
            trial_state_lookup[trial_key] = {"status": "done"}
        elif trial_key == retryable_trial_key:
            trial_state_lookup[trial_key] = {
                "status": "failed",
                "last_error": "OutOfMemoryError: CUDA out of memory. Tried to allocate 294.00 MiB.",
            }
        else:
            trial_state_lookup[trial_key] = {
                "status": "failed",
                "last_error": "AcceleratorError: CUDA error: invalid configuration argument",
            }

    schedule_state = _build_phase3_diffusion_progressive_schedule_state(
        planned_trials=planned_trials,
        completed_results=completed_results,
        runtime_mode="REAL",
        stage1_hard_filters=hard_filters,
        real_hard_filters=hard_filters,
        score_weights={"sharpe": 2.0, "cagr": 1.0, "max_drawdown": 1.0, "turnover": 1.0},
        schedule_cfg=schedule_cfg,
        trial_state_lookup=trial_state_lookup,
    )

    assert schedule_state["current_stage_name"] == "stage1"
    assert schedule_state["retryable_failed_trial_keys"] == [retryable_trial_key]
    assert schedule_state["current_stage_trial_keys"] == [retryable_trial_key]
    assert schedule_state["semantic_status_counts"]["done"] == 3
    assert schedule_state["semantic_status_counts"]["failed"] == 2
    assert schedule_state["semantic_status_counts"]["failed_retryable"] == 1
    assert schedule_state["semantic_status_counts"]["pending_unscheduled"] == 12
    assert schedule_state["semantic_status_counts"]["dropped_by_progressive_schedule"] == 18


def test_phase3_trial_registry_payload_tracks_progressive_status_semantics(tmp_path: Path) -> None:
    trial_a = tmp_path / "trial_a"
    trial_b = tmp_path / "trial_b"
    trial_c = tmp_path / "trial_c"
    for trial_dir in (trial_a, trial_b, trial_c):
        trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_a / "trial_state.json").write_text('{"status":"pending"}', encoding="utf-8")
    (trial_b / "trial_state.json").write_text('{"status":"pending"}', encoding="utf-8")
    (trial_c / "trial_state.json").write_text('{"status":"pending"}', encoding="utf-8")

    planned_trials = [
        {
            "trial_key": "trial_a",
            "variant": "Mamba-DeepSets-EntmaxHard",
            "algorithm": "idql",
            "algorithm_group": "diffusion",
            "seed": 1,
            "structural_id": 2,
            "logit_scale": 1.0,
            "cash_scale": 1.0,
            "topk": 15,
            "temporal": {},
            "mixer": {},
            "mapping": {},
            "env": {"lookback": 8},
            "trial_dir": trial_a,
        },
        {
            "trial_key": "trial_b",
            "variant": "Mamba-DeepSets-EntmaxHard",
            "algorithm": "idql",
            "algorithm_group": "diffusion",
            "seed": 2,
            "structural_id": 3,
            "logit_scale": 1.0,
            "cash_scale": 1.0,
            "topk": 15,
            "temporal": {},
            "mixer": {},
            "mapping": {},
            "env": {"lookback": 8},
            "trial_dir": trial_b,
        },
        {
            "trial_key": "trial_c",
            "variant": "Mamba-DeepSets-EntmaxHard",
            "algorithm": "idql",
            "algorithm_group": "diffusion",
            "seed": 3,
            "structural_id": 4,
            "logit_scale": 1.0,
            "cash_scale": 1.0,
            "topk": 15,
            "temporal": {},
            "mixer": {},
            "mapping": {},
            "env": {"lookback": 8},
            "trial_dir": trial_c,
        },
    ]
    payload = _build_phase3_trial_registry_payload(
        run_id="run_a",
        stage_name="Phase3 structural_auto_iteration",
        trial_parallel={"sb3": 1, "diffusion": 1},
        planned_trials=planned_trials,
        diffusion_schedule_state={
            "trial_schedule_disposition_by_key": {
                "trial_a": "scheduled",
                "trial_b": "unscheduled",
                "trial_c": "dropped",
            },
            "trial_schedule_reason_by_key": {
                "trial_a": "selected_for_stage2",
                "trial_b": "awaiting_stage2_completion",
                "trial_c": "structural_id_exceeds_max_structural_specs",
            },
        },
    )

    by_key = {record["trial_key"]: record for record in payload["records"]}
    assert by_key["trial_a"]["status_semantic"] == "pending_scheduled"
    assert by_key["trial_b"]["status_semantic"] == "pending_unscheduled"
    assert by_key["trial_c"]["status_semantic"] == "dropped_by_progressive_schedule"
    assert payload["status_summary"]["pending_scheduled"] == 1
    assert payload["status_summary"]["pending_unscheduled"] == 1
    assert payload["status_summary"]["dropped_by_progressive_schedule"] == 1


def test_phase3_diffusion_resume_action_only_retries_retryable_oom() -> None:
    planned_item = {
        "variant": "Mamba-DeepSets-EntmaxHard",
        "variant_obj": MatrixVariant(
            temporal="Mamba",
            mixer="DeepSets",
            execution_mapping="EntmaxHard",
        ),
        "algorithm": "idql",
        "call_kwargs": {"rl_cfg": {"idql": {"batch_size": 128}}},
    }

    retryable = _resolve_phase3_diffusion_resume_action(
        planned_item=planned_item,
        state_payload={
            "status": "failed",
            "last_error": "OutOfMemoryError: CUDA out of memory. Tried to allocate 294.00 MiB.",
            "retry": {"retry_count": 0, "max_auto_retries": 0},
        },
    )
    exhausted = _resolve_phase3_diffusion_resume_action(
        planned_item=planned_item,
        state_payload={
            "status": "failed",
            "last_error": "OutOfMemoryError: CUDA out of memory. Tried to allocate 294.00 MiB.",
            "retry": {"retry_count": 1, "max_auto_retries": 1},
        },
    )
    invalid = _resolve_phase3_diffusion_resume_action(
        planned_item=planned_item,
        state_payload={
            "status": "failed",
            "last_error": "AcceleratorError: CUDA error: invalid configuration argument",
        },
    )

    assert retryable["should_enqueue"] is True
    assert retryable["retryable_failure"] is True
    assert exhausted["should_enqueue"] is False
    assert exhausted["retryable_failure"] is False
    assert invalid["should_enqueue"] is False
    assert invalid["retryable_failure"] is False


def test_phase3_patchtst_structural_spec_repair_makes_invalid_pair_legal() -> None:
    repaired_cfg, repair_meta = _phase3_repair_patchtst_trial_config(
        lookback=8,
        temporal_cfg={
            "patch_len": 32,
            "stride": 16,
            "d_model": 128,
            "n_heads": 8,
            "n_layers": 4,
        },
        search_cfg={"patchtst": {"patch_len": [8, 16, 32]}},
    )

    assert repair_meta["repair_applied"] is True
    assert repair_meta["repair_reason"] == "patch_len_gt_lookback"
    assert repaired_cfg["patch_len"] == 4
    assert repaired_cfg["stride"] == 2
    assert repaired_cfg["patch_len"] < 8


def test_prepare_phase3_diffusion_repair_resume_resets_failed_trial_to_pending(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial"
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "trial_state.json").write_text(
        json.dumps(
            {
                "trial_key": "PatchTST-Attn-EntmaxHard:diffusion_ql:sid1",
                "variant": "PatchTST-Attn-EntmaxHard",
                "algorithm": "diffusion_ql",
                "structural_id": 1,
                "status": "failed",
                "status_semantic": "failed",
                "last_error": "AcceleratorError: CUDA error: invalid configuration argument",
                "failure_type": "cuda_invalid_config",
                "failure_stage": "stage1",
                "failure_context": {"exception_message": "CUDA error: invalid configuration argument"},
                "folds": {
                    "fold_1": {"fold_id": "fold_1", "status": "running"},
                    "fold_2": {"fold_id": "fold_2", "status": "pending"},
                },
                "deploy": {"status": "failed", "checkpoint_path": None},
            },
        ),
        encoding="utf-8",
    )

    repaired_state = _prepare_phase3_diffusion_repair_resume(
        trial_dir=trial_dir,
        planned_item={
            "trial_key": "PatchTST-Attn-EntmaxHard:diffusion_ql:sid1",
            "variant": "PatchTST-Attn-EntmaxHard",
            "algorithm": "diffusion_ql",
            "structural_id": 1,
        },
        state_payload=json.loads((trial_dir / "trial_state.json").read_text(encoding="utf-8")),
        repair_override={
            "allow_failed_resume": True,
            "max_resume_attempts": 1,
            "failure_types": ["cuda_invalid_config"],
            "notes": "PatchTST math-only SDPA repair resume",
            "rl_overrides": {},
        },
    )

    assert repaired_state["status"] == "pending"
    assert repaired_state["status_semantic"] == "pending"
    assert repaired_state["last_error"] is None
    assert repaired_state["failure_type"] is None
    assert repaired_state["folds"]["fold_1"]["status"] == "pending"
    assert repaired_state["folds"]["fold_2"]["status"] == "pending"
    assert repaired_state["repair"]["resume_attempt_count"] == 1
    assert repaired_state["repair"]["notes"] == "PatchTST math-only SDPA repair resume"
    assert repaired_state["repair"]["last_failure_snapshot"]["failure_type"] == "cuda_invalid_config"


def test_diffusion_progressive_schedule_snapshot_preserves_existing_selected_trials() -> None:
    groups = [
        ("PatchTST-Attn-EntmaxHard", "diffusion_ql"),
        ("PatchTST-Attn-EntmaxHard", "idql"),
        ("Mamba-DeepSets-EntmaxHard", "diffusion_ql"),
        ("Mamba-DeepSets-EntmaxHard", "idql"),
        ("TCN-DeepSets-EntmaxHard", "diffusion_ql"),
        ("TCN-DeepSets-EntmaxHard", "idql"),
    ]
    planned_trials = [
        _phase3_test_planned_diffusion_item(
            variant=variant,
            algorithm=algorithm,
            structural_id=structural_id,
        )
        for variant, algorithm in groups
        for structural_id in range(1, 4)
    ]
    stage1_group_keys = [f"{variant}::{algorithm}" for variant, algorithm in groups]
    stage2_group_keys = [
        "Mamba-DeepSets-EntmaxHard::diffusion_ql",
        "TCN-DeepSets-EntmaxHard::diffusion_ql",
        "TCN-DeepSets-EntmaxHard::idql",
    ]
    stage3_group_keys = list(stage2_group_keys)
    snapshot = {
        "fixed_trial_total": 18,
        "estimated_progressive_trial_total": 12,
        "trial_schedule_disposition_by_key": {},
        "trial_schedule_reason_by_key": {},
        "stage1": {
            "trial_total": 6,
            "group_keys": stage1_group_keys,
        },
        "stage2": {
            "trial_total": 3,
            "keep_count": 3,
            "estimated_keep_count": 3,
            "estimated_trial_total": 3,
            "group_keys": stage2_group_keys,
            "ranking": [],
        },
        "stage3": {
            "trial_total": 3,
            "keep_count": 3,
            "estimated_keep_count": 3,
            "estimated_trial_total": 3,
            "group_keys": stage3_group_keys,
        },
    }
    trial_state_lookup: dict[str, dict[str, Any]] = {}
    patchtst_pending_keys = {
        "PatchTST-Attn-EntmaxHard:diffusion_ql:sid1",
        "PatchTST-Attn-EntmaxHard:idql:sid1",
    }
    mamba_stage3_pending_key = "Mamba-DeepSets-EntmaxHard:diffusion_ql:sid3"
    for item in planned_trials:
        trial_key = str(item["trial_key"])
        group_key = f"{item['variant']}::{item['algorithm']}"
        structural_id = int(item["structural_id"])
        if structural_id == 1:
            disposition = "scheduled"
            reason = "stage1_all_groups"
        elif structural_id == 2:
            disposition = "scheduled" if group_key in stage2_group_keys else "dropped"
            reason = "selected_for_stage2" if disposition == "scheduled" else "group_not_selected_for_stage2"
        else:
            disposition = "scheduled" if group_key in stage3_group_keys else "dropped"
            reason = "selected_for_stage3" if disposition == "scheduled" else "group_not_selected_for_stage3"
        snapshot["trial_schedule_disposition_by_key"][trial_key] = disposition
        snapshot["trial_schedule_reason_by_key"][trial_key] = reason
        if trial_key in patchtst_pending_keys or trial_key == mamba_stage3_pending_key:
            status = "pending"
        elif disposition == "scheduled":
            status = "done"
        else:
            status = "pending"
        trial_state_lookup[trial_key] = {"status": status}

    stage1_open_state = _build_phase3_diffusion_progressive_schedule_state_from_snapshot(
        planned_trials=planned_trials,
        schedule_cfg={
            "enabled": True,
            "max_structural_specs": 3,
            "stage2_top_fraction": 0.5,
            "stage3_top_k": 4,
        },
        trial_state_lookup=trial_state_lookup,
        selection_snapshot=snapshot,
    )

    assert stage1_open_state["current_stage_name"] == "stage1"
    assert set(stage1_open_state["current_stage_trial_keys"]) == patchtst_pending_keys
    assert stage1_open_state["stage1"]["completed_group_count"] == 4
    assert stage1_open_state["semantic_status_counts"]["pending_scheduled"] == 3
    assert stage1_open_state["semantic_status_counts"]["done"] == 9
    assert stage1_open_state["semantic_status_counts"]["dropped_by_progressive_schedule"] == 6

    for trial_key in patchtst_pending_keys:
        trial_state_lookup[trial_key] = {"status": "done"}

    stage3_open_state = _build_phase3_diffusion_progressive_schedule_state_from_snapshot(
        planned_trials=planned_trials,
        schedule_cfg={
            "enabled": True,
            "max_structural_specs": 3,
            "stage2_top_fraction": 0.5,
            "stage3_top_k": 4,
        },
        trial_state_lookup=trial_state_lookup,
        selection_snapshot=snapshot,
    )

    assert stage3_open_state["current_stage_name"] == "stage3"
    assert stage3_open_state["current_stage_trial_keys"] == [mamba_stage3_pending_key]
    assert stage3_open_state["stage1"]["completed_group_count"] == 6


def test_diffusion_progressive_schedule_snapshot_infers_missing_dispositions_for_repair_resume() -> None:
    groups = [
        ("PatchTST-Attn-EntmaxHard", "diffusion_ql"),
        ("PatchTST-Attn-EntmaxHard", "idql"),
        ("Mamba-DeepSets-EntmaxHard", "diffusion_ql"),
        ("Mamba-DeepSets-EntmaxHard", "idql"),
        ("TCN-DeepSets-EntmaxHard", "diffusion_ql"),
        ("TCN-DeepSets-EntmaxHard", "idql"),
    ]
    planned_trials = [
        _phase3_test_planned_diffusion_item(
            variant=variant,
            algorithm=algorithm,
            structural_id=structural_id,
        )
        for variant, algorithm in groups
        for structural_id in range(1, 4)
    ]
    stage2_group_keys = [
        "Mamba-DeepSets-EntmaxHard::diffusion_ql",
        "TCN-DeepSets-EntmaxHard::diffusion_ql",
        "TCN-DeepSets-EntmaxHard::idql",
    ]
    stage3_group_keys = list(stage2_group_keys)
    snapshot = {
        "current_stage_name": "complete",
        "fixed_trial_total": 18,
        "estimated_progressive_trial_total": 12,
        "trial_schedule_disposition_by_key": {},
        "trial_schedule_reason_by_key": {},
        "stage1": {
            "trial_total": 6,
            "group_keys": [f"{variant}::{algorithm}" for variant, algorithm in groups],
        },
        "stage2": {
            "trial_total": 3,
            "keep_count": 3,
            "estimated_keep_count": 3,
            "estimated_trial_total": 3,
            "group_keys": stage2_group_keys,
            "ranking": [],
        },
        "stage3": {
            "trial_total": 3,
            "keep_count": 3,
            "estimated_keep_count": 3,
            "estimated_trial_total": 3,
            "group_keys": stage3_group_keys,
        },
    }
    patchtst_pending_keys = {
        "PatchTST-Attn-EntmaxHard:diffusion_ql:sid1",
        "PatchTST-Attn-EntmaxHard:idql:sid1",
    }
    mamba_stage3_pending_key = "Mamba-DeepSets-EntmaxHard:diffusion_ql:sid3"
    trial_state_lookup: dict[str, dict[str, Any]] = {}
    for item in planned_trials:
        trial_key = str(item["trial_key"])
        group_key = f"{item['variant']}::{item['algorithm']}"
        structural_id = int(item["structural_id"])
        if trial_key in patchtst_pending_keys or trial_key == mamba_stage3_pending_key:
            status = "pending"
        elif structural_id == 1:
            status = "done"
        elif structural_id == 2 and group_key in stage2_group_keys:
            status = "done"
        elif structural_id == 3 and group_key in stage3_group_keys:
            status = "done"
        else:
            status = "pending"
        trial_state_lookup[trial_key] = {"status": status}

    state = _build_phase3_diffusion_progressive_schedule_state_from_snapshot(
        planned_trials=planned_trials,
        schedule_cfg={
            "enabled": True,
            "max_structural_specs": 3,
            "stage2_top_fraction": 0.5,
            "stage3_top_k": 4,
        },
        trial_state_lookup=trial_state_lookup,
        selection_snapshot=snapshot,
    )

    assert state["current_stage_name"] == "stage1"
    assert set(state["current_stage_trial_keys"]) == patchtst_pending_keys
    assert set(state["pending_scheduled_trial_keys"]) == patchtst_pending_keys | {mamba_stage3_pending_key}
    assert state["trial_schedule_disposition_by_key"][mamba_stage3_pending_key] == "scheduled"
    assert state["trial_schedule_disposition_by_key"]["PatchTST-Attn-EntmaxHard:diffusion_ql:sid2"] == "dropped"


def test_select_structural_champions_keeps_top_two_diffusion_and_non_diffusion() -> None:
    variant = MatrixVariant(temporal="TCN", mixer="DeepSets", execution_mapping="EntmaxHard")
    results = [
        AutoIterationTrialResult(
            variant=variant,
            algorithm="diffusion_ql",
            seed=1,
            structural_id=1,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=0.8,
            total_return=0.01,
            model_overrides={},
            checkpoint_path=Path("/tmp/d1.pt"),
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="dtql",
            seed=2,
            structural_id=2,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.6,
            total_return=0.02,
            model_overrides={},
            checkpoint_path=Path("/tmp/d2.pt"),
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="diffusion_ql",
            seed=3,
            structural_id=3,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.1,
            total_return=0.03,
            model_overrides={},
            checkpoint_path=Path("/tmp/d3.pt"),
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="sac",
            seed=4,
            structural_id=1,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=0.5,
            total_return=0.00,
            model_overrides={},
            checkpoint_path=Path("/tmp/s1.pt"),
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="ppo",
            seed=5,
            structural_id=2,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.7,
            total_return=0.04,
            model_overrides={},
            checkpoint_path=Path("/tmp/p1.pt"),
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="sac",
            seed=6,
            structural_id=3,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.2,
            total_return=0.02,
            model_overrides={},
            checkpoint_path=Path("/tmp/s2.pt"),
        ),
    ]

    champions = select_structural_champions(
        results,
        top_k_diffusion=2,
        top_k_non_diffusion=2,
    )

    assert [item.val_sharpe for item in champions["diffusion"]] == [1.6, 1.1]
    assert [item.val_sharpe for item in champions["non_diffusion"]] == [1.7, 1.2]


def test_select_structural_champions_prefers_soft_score_over_raw_sharpe() -> None:
    variant = MatrixVariant(temporal="TCN", mixer="DeepSets", execution_mapping="EntmaxHard")
    results = [
        AutoIterationTrialResult(
            variant=variant,
            algorithm="diffusion_ql",
            seed=1,
            structural_id=1,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.8,
            total_return=0.02,
            model_overrides={},
            checkpoint_path=Path("/tmp/d1.pt"),
            metrics_agg={"max_drawdown_mean": 0.40, "turnover_mean": 0.35},
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="dtql",
            seed=2,
            structural_id=2,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.1,
            total_return=0.07,
            model_overrides={},
            checkpoint_path=Path("/tmp/d2.pt"),
            metrics_agg={"max_drawdown_mean": 0.08, "turnover_mean": 0.05},
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="ppo",
            seed=3,
            structural_id=3,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.7,
            total_return=0.01,
            model_overrides={},
            checkpoint_path=Path("/tmp/n1.pt"),
            metrics_agg={"max_drawdown_mean": 0.38, "turnover_mean": 0.30},
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="sac",
            seed=4,
            structural_id=4,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.0,
            total_return=0.06,
            model_overrides={},
            checkpoint_path=Path("/tmp/n2.pt"),
            metrics_agg={"max_drawdown_mean": 0.10, "turnover_mean": 0.06},
        ),
    ]

    champions = select_structural_champions(
        results,
        top_k_diffusion=2,
        top_k_non_diffusion=2,
    )

    assert [item.seed for item in champions["diffusion"]] == [2, 1]
    assert [item.seed for item in champions["non_diffusion"]] == [4, 3]


def test_select_structural_champions_rejects_non_top2_rule() -> None:
    variant = MatrixVariant(temporal="TCN", mixer="DeepSets", execution_mapping="EntmaxHard")
    results = [
        AutoIterationTrialResult(
            variant=variant,
            algorithm="diffusion_ql",
            seed=1,
            structural_id=1,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.0,
            total_return=0.01,
            model_overrides={},
            checkpoint_path=Path("/tmp/d1.pt"),
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="dtql",
            seed=2,
            structural_id=2,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=0.9,
            total_return=0.01,
            model_overrides={},
            checkpoint_path=Path("/tmp/d2.pt"),
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="sac",
            seed=3,
            structural_id=3,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.1,
            total_return=0.01,
            model_overrides={},
            checkpoint_path=Path("/tmp/s1.pt"),
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="ppo",
            seed=4,
            structural_id=4,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.2,
            total_return=0.01,
            model_overrides={},
            checkpoint_path=Path("/tmp/p1.pt"),
        ),
    ]

    with pytest.raises(ValueError, match="Top-2 diffusion .* Top-2 non-diffusion|fixed to target Top-2 diffusion"):
        select_structural_champions(
            results,
            top_k_diffusion=1,
            top_k_non_diffusion=2,
        )


def test_select_structural_champions_applies_real_hard_filters() -> None:
    variant = MatrixVariant(temporal="TCN", mixer="DeepSets", execution_mapping="EntmaxHard")
    hard_filters = PromotionHardFilters(
        config_path="conf/exec/promotion_rules.yaml",
        min_total_return=0.0,
        max_drawdown_limit=0.30,
        max_turnover_limit=0.20,
        min_trade_notional=0.0,
        min_weight=0.0,
        require_band_weight_or_band_notional=True,
        enabled_run_modes=("REAL",),
    )
    results = [
        AutoIterationTrialResult(
            variant=variant,
            algorithm="diffusion_ql",
            seed=1,
            structural_id=1,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.8,
            total_return=0.06,
            model_overrides={},
            checkpoint_path=Path("/tmp/d1.pt"),
            metrics_agg={"max_drawdown_mean": 0.10, "turnover_mean": 0.08},
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="dtql",
            seed=2,
            structural_id=2,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.6,
            total_return=0.04,
            model_overrides={},
            checkpoint_path=Path("/tmp/d2.pt"),
            metrics_agg={"max_drawdown_mean": 0.45, "turnover_mean": 0.10},
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="diffusion_ql",
            seed=3,
            structural_id=3,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.2,
            total_return=0.03,
            model_overrides={},
            checkpoint_path=Path("/tmp/d3.pt"),
            metrics_agg={"max_drawdown_mean": 0.20, "turnover_mean": 0.10},
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="ppo",
            seed=4,
            structural_id=4,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.7,
            total_return=0.05,
            model_overrides={},
            checkpoint_path=Path("/tmp/n1.pt"),
            metrics_agg={"max_drawdown_mean": 0.12, "turnover_mean": 0.08},
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="sac",
            seed=5,
            structural_id=5,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.5,
            total_return=0.04,
            model_overrides={},
            checkpoint_path=Path("/tmp/n2.pt"),
            metrics_agg={"max_drawdown_mean": 0.14, "turnover_mean": 0.45},
        ),
        AutoIterationTrialResult(
            variant=variant,
            algorithm="sac",
            seed=6,
            structural_id=6,
            logit_scale=1.0,
            cash_scale=1.0,
            topk=20,
            val_sharpe=1.1,
            total_return=0.02,
            model_overrides={},
            checkpoint_path=Path("/tmp/n3.pt"),
            metrics_agg={"max_drawdown_mean": 0.18, "turnover_mean": 0.10},
        ),
    ]

    champions = select_structural_champions(
        results,
        top_k_diffusion=2,
        top_k_non_diffusion=2,
        hard_filters=hard_filters,
        runtime_mode="REAL",
    )

    assert [item.seed for item in champions["diffusion"]] == [1, 3]
    assert [item.seed for item in champions["non_diffusion"]] == [4, 6]
