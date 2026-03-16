from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.pipeline.phase3 import final_optuna_payload_helpers as final_optuna_payload_helpers
from src.train import (
    FinalistCandidate,
    MatrixVariant,
    PHASE3_FINAL_OPTUNA_HARD_FILTER_OBJECTIVE_PENALTY,
    PromotionHardFilters,
    _Phase3FinalOptunaCudaOOM,
    _phase3_build_final_optuna_failure_record,
    _load_optuna_module,
    _phase3_final_optuna_score_payload,
    _phase3_optuna_categorical,
    _phase3_final_optuna_fold_prune_decision,
    _normalize_final_optuna_trial_summary_payload,
    _phase3_resolve_patchtst_legal_sampling_space,
    _phase3_resolve_patchtst_static_sampling_space,
    _phase3_sample_temporal_override,
    _resolve_phase3_final_optuna_max_trials_per_model,
    _resolve_phase3_final_optuna_sampler_and_pruner,
    _phase3_validate_patchtst_optuna_sample,
    _phase3_validate_patchtst_trial_config,
    _assert_finalists_use_phase3_roster,
    build_final_optuna_trial_specs,
    select_final_optuna_finalists,
)


def test_select_final_optuna_finalists_reads_champions_and_trial_payload(tmp_path: Path) -> None:
    ckpt_diff_1 = tmp_path / "d1.pt"
    ckpt_diff_2 = tmp_path / "d2.pt"
    ckpt_non_1 = tmp_path / "n1.pt"
    ckpt_non_2 = tmp_path / "n2.pt"
    for path in (ckpt_diff_1, ckpt_diff_2, ckpt_non_1, ckpt_non_2):
        path.write_text("ckpt", encoding="utf-8")

    auto_report = {
        "champions": {
            "diffusion": [
                {
                    "variant": "PatchTST-None-EntmaxHard",
                    "algorithm": "diffusion_ql",
                    "seed": 11,
                    "structural_id": 1,
                    "val_sharpe": 1.7,
                    "checkpoint_path": str(ckpt_diff_1),
                },
                {
                    "variant": "TCN-DeepSets-EntmaxHard",
                    "algorithm": "dtql",
                    "seed": 12,
                    "structural_id": 2,
                    "val_sharpe": 1.4,
                    "checkpoint_path": str(ckpt_diff_2),
                },
            ],
            "non_diffusion": [
                {
                    "variant": "Mamba-Attn-EntmaxHard",
                    "algorithm": "ppo",
                    "seed": 21,
                    "structural_id": 1,
                    "val_sharpe": 1.6,
                    "checkpoint_path": str(ckpt_non_1),
                },
                {
                    "variant": "PatchTST-None-EntmaxHard",
                    "algorithm": "sac",
                    "seed": 22,
                    "structural_id": 1,
                    "val_sharpe": 1.2,
                    "checkpoint_path": str(ckpt_non_2),
                },
            ],
        },
        "trials": [
            {
                "variant": "PatchTST-None-EntmaxHard",
                "algorithm": "diffusion_ql",
                "seed": 11,
                "structural_id": 1,
                "logit_scale": 5.0,
                "cash_scale": 1.0,
                "topk": 15,
                "val_sharpe": 1.7,
                "total_return": 0.03,
                "checkpoint_path": str(ckpt_diff_1),
                "model_overrides": {
                    "temporal": {
                        "patch_len": 16,
                        "stride": 8,
                        "d_model": 64,
                        "n_heads": 8,
                        "num_layers": 3,
                        "dropout": 0.15,
                    },
                    "mixer": {},
                    "mapping": {"logit_scale": 5.0, "cash_scale": 1.0, "topk": 15},
                },
            },
            {
                "variant": "TCN-DeepSets-EntmaxHard",
                "algorithm": "dtql",
                "seed": 12,
                "structural_id": 2,
                "logit_scale": 10.0,
                "cash_scale": 1.0,
                "topk": 15,
                "val_sharpe": 1.4,
                "total_return": 0.02,
                "checkpoint_path": str(ckpt_diff_2),
                "model_overrides": {
                    "temporal": {
                        "kernel_size": 3,
                        "num_layers": 6,
                        "channel_width": 64,
                        "dropout": 0.15,
                    },
                    "mixer": {
                        "hidden_dim": 128,
                        "num_layers": 2,
                        "dropout": 0.1,
                        "pool": "sum",
                    },
                    "mapping": {"logit_scale": 10.0, "cash_scale": 1.0, "topk": 15},
                },
            },
            {
                "variant": "Mamba-Attn-EntmaxHard",
                "algorithm": "ppo",
                "seed": 21,
                "structural_id": 1,
                "logit_scale": 15.0,
                "cash_scale": 1.0,
                "topk": 15,
                "val_sharpe": 1.6,
                "total_return": 0.04,
                "checkpoint_path": str(ckpt_non_1),
                "model_overrides": {
                    "temporal": {
                        "d_model": 128,
                        "d_conv": 4,
                        "n_layers": 4,
                        "dropout": 0.1,
                    },
                    "mixer": {
                        "n_heads": 8,
                        "num_layers": 2,
                        "dropout": 0.1,
                    },
                    "mapping": {"logit_scale": 15.0, "cash_scale": 1.0, "topk": 15},
                },
            },
            {
                "variant": "PatchTST-None-EntmaxHard",
                "algorithm": "sac",
                "seed": 22,
                "structural_id": 1,
                "logit_scale": 5.0,
                "cash_scale": 1.0,
                "topk": 15,
                "val_sharpe": 1.2,
                "total_return": 0.01,
                "checkpoint_path": str(ckpt_non_2),
                "model_overrides": {
                    "temporal": {
                        "patch_len": 8,
                        "stride": 4,
                        "d_model": 64,
                        "n_heads": 4,
                        "num_layers": 2,
                        "dropout": 0.1,
                    },
                    "mixer": {},
                    "mapping": {"logit_scale": 5.0, "cash_scale": 1.0, "topk": 15},
                },
            },
        ],
    }

    finalists = select_final_optuna_finalists(
        auto_report,
        top_k_diffusion=2,
        top_k_non_diffusion=2,
    )

    assert len(finalists) == 4
    assert [item.group for item in finalists[:2]] == ["diffusion", "diffusion"]
    assert [item.group for item in finalists[2:]] == ["non_diffusion", "non_diffusion"]
    assert finalists[0].variant.signature == "PatchTST-None-EntmaxHard"
    assert finalists[0].algorithm == "diffusion_ql"
    assert finalists[0].logit_scale == 5.0
    assert finalists[0].metrics_by_fold[0]["fold_id"] == "fold_1"
    assert finalists[0].metrics_agg["n_folds"] == 1
    assert finalists[0].val_score < finalists[1].val_score
    assert finalists[1].model_overrides["mixer"]["pool"] == "sum"


def test_select_final_optuna_finalists_accepts_phase3_screening_only_source_without_checkpoint() -> None:
    auto_report = {
        "champions": {
            "diffusion": [
                {
                    "variant": "PatchTST-None-EntmaxHard",
                    "algorithm": "diffusion_ql",
                    "seed": 11,
                    "structural_id": 1,
                    "val_sharpe": 1.7,
                    "total_return": 0.03,
                    "checkpoint_path": None,
                },
                {
                    "variant": "TCN-DeepSets-EntmaxHard",
                    "algorithm": "idql",
                    "seed": 12,
                    "structural_id": 2,
                    "val_sharpe": 1.4,
                    "total_return": 0.02,
                    "checkpoint_path": None,
                },
            ],
            "non_diffusion": [
                {
                    "variant": "Mamba-Attn-EntmaxHard",
                    "algorithm": "ppo",
                    "seed": 21,
                    "structural_id": 1,
                    "val_sharpe": 1.6,
                    "total_return": 0.04,
                    "checkpoint_path": None,
                },
                {
                    "variant": "PatchTST-None-EntmaxHard",
                    "algorithm": "sac",
                    "seed": 22,
                    "structural_id": 1,
                    "val_sharpe": 1.2,
                    "total_return": 0.01,
                    "checkpoint_path": None,
                },
            ],
        },
        "trials": [
            {
                "variant": "PatchTST-None-EntmaxHard",
                "algorithm": "diffusion_ql",
                "seed": 11,
                "structural_id": 1,
                "logit_scale": 5.0,
                "cash_scale": 1.0,
                "topk": 15,
                "val_sharpe": 1.7,
                "total_return": 0.03,
                "checkpoint_path": None,
                "artifact_policy": {
                    "mode": "screening_only",
                    "deploy_after_trial": False,
                    "checkpoint_expected": False,
                    "checkpoint_generated": False,
                },
                "model_overrides": {
                    "temporal": {
                        "patch_len": 8,
                        "stride": 4,
                        "d_model": 64,
                        "n_heads": 4,
                        "num_layers": 2,
                        "dropout": 0.1,
                    },
                    "mixer": {},
                    "mapping": {"logit_scale": 5.0, "cash_scale": 1.0, "topk": 15},
                },
            },
            {
                "variant": "TCN-DeepSets-EntmaxHard",
                "algorithm": "idql",
                "seed": 12,
                "structural_id": 2,
                "logit_scale": 10.0,
                "cash_scale": 1.0,
                "topk": 15,
                "val_sharpe": 1.4,
                "total_return": 0.02,
                "checkpoint_path": None,
                "artifact_policy": {
                    "mode": "screening_only",
                    "deploy_after_trial": False,
                    "checkpoint_expected": False,
                    "checkpoint_generated": False,
                },
                "model_overrides": {
                    "temporal": {
                        "kernel_size": 3,
                        "num_layers": 6,
                        "channel_width": 64,
                        "dropout": 0.15,
                    },
                    "mixer": {
                        "hidden_dim": 128,
                        "num_layers": 2,
                        "dropout": 0.1,
                        "pool": "sum",
                    },
                    "mapping": {"logit_scale": 10.0, "cash_scale": 1.0, "topk": 15},
                },
            },
            {
                "variant": "Mamba-Attn-EntmaxHard",
                "algorithm": "ppo",
                "seed": 21,
                "structural_id": 1,
                "logit_scale": 15.0,
                "cash_scale": 1.0,
                "topk": 15,
                "val_sharpe": 1.6,
                "total_return": 0.04,
                "checkpoint_path": None,
                "artifact_policy": {
                    "mode": "screening_only",
                    "deploy_after_trial": False,
                    "checkpoint_expected": False,
                    "checkpoint_generated": False,
                },
                "model_overrides": {
                    "temporal": {
                        "d_model": 128,
                        "d_conv": 4,
                        "n_layers": 4,
                        "dropout": 0.1,
                    },
                    "mixer": {
                        "n_heads": 8,
                        "num_layers": 2,
                        "dropout": 0.1,
                    },
                    "mapping": {"logit_scale": 15.0, "cash_scale": 1.0, "topk": 15},
                },
            },
            {
                "variant": "PatchTST-None-EntmaxHard",
                "algorithm": "sac",
                "seed": 22,
                "structural_id": 1,
                "logit_scale": 5.0,
                "cash_scale": 1.0,
                "topk": 15,
                "val_sharpe": 1.2,
                "total_return": 0.01,
                "checkpoint_path": None,
                "artifact_policy": {
                    "mode": "screening_only",
                    "deploy_after_trial": False,
                    "checkpoint_expected": False,
                    "checkpoint_generated": False,
                },
                "model_overrides": {
                    "temporal": {
                        "patch_len": 8,
                        "stride": 4,
                        "d_model": 64,
                        "n_heads": 4,
                        "num_layers": 2,
                        "dropout": 0.1,
                    },
                    "mixer": {},
                    "mapping": {"logit_scale": 5.0, "cash_scale": 1.0, "topk": 15},
                },
            },
        ],
    }

    finalists = select_final_optuna_finalists(
        auto_report,
        top_k_diffusion=2,
        top_k_non_diffusion=2,
    )

    assert len(finalists) == 4
    assert finalists[0].checkpoint_path is None
    assert finalists[1].checkpoint_path is None
    assert finalists[2].checkpoint_path is None
    assert finalists[3].checkpoint_path is None


def test_select_final_optuna_finalists_prefers_soft_score_over_raw_sharpe(tmp_path: Path) -> None:
    ckpt_diff_1 = tmp_path / "d1.pt"
    ckpt_diff_2 = tmp_path / "d2.pt"
    ckpt_non_1 = tmp_path / "n1.pt"
    ckpt_non_2 = tmp_path / "n2.pt"
    for path in (ckpt_diff_1, ckpt_diff_2, ckpt_non_1, ckpt_non_2):
        path.write_text("ckpt", encoding="utf-8")

    auto_report = {
        "champions": {
            "diffusion": [
                {
                    "variant": "PatchTST-None-EntmaxHard",
                    "algorithm": "diffusion_ql",
                    "seed": 11,
                    "structural_id": 1,
                    "val_sharpe": 1.8,
                    "total_return": 0.02,
                    "metrics_agg": {"max_drawdown_mean": 0.40, "turnover_mean": 0.35},
                    "checkpoint_path": str(ckpt_diff_1),
                },
                {
                    "variant": "TCN-DeepSets-EntmaxHard",
                    "algorithm": "dtql",
                    "seed": 12,
                    "structural_id": 2,
                    "val_sharpe": 1.2,
                    "total_return": 0.07,
                    "metrics_agg": {"max_drawdown_mean": 0.08, "turnover_mean": 0.05},
                    "checkpoint_path": str(ckpt_diff_2),
                },
            ],
            "non_diffusion": [
                {
                    "variant": "Mamba-Attn-EntmaxHard",
                    "algorithm": "ppo",
                    "seed": 21,
                    "structural_id": 1,
                    "val_sharpe": 1.7,
                    "total_return": 0.01,
                    "metrics_agg": {"max_drawdown_mean": 0.38, "turnover_mean": 0.30},
                    "checkpoint_path": str(ckpt_non_1),
                },
                {
                    "variant": "PatchTST-None-EntmaxHard",
                    "algorithm": "sac",
                    "seed": 22,
                    "structural_id": 1,
                    "val_sharpe": 1.0,
                    "total_return": 0.06,
                    "metrics_agg": {"max_drawdown_mean": 0.10, "turnover_mean": 0.06},
                    "checkpoint_path": str(ckpt_non_2),
                },
            ],
        },
        "trials": [
            {
                "variant": "PatchTST-None-EntmaxHard",
                "algorithm": "diffusion_ql",
                "seed": 11,
                "structural_id": 1,
                "val_sharpe": 1.8,
                "total_return": 0.02,
                "metrics_agg": {"max_drawdown_mean": 0.40, "turnover_mean": 0.35},
                "checkpoint_path": str(ckpt_diff_1),
            },
            {
                "variant": "TCN-DeepSets-EntmaxHard",
                "algorithm": "dtql",
                "seed": 12,
                "structural_id": 2,
                "val_sharpe": 1.2,
                "total_return": 0.07,
                "metrics_agg": {"max_drawdown_mean": 0.08, "turnover_mean": 0.05},
                "checkpoint_path": str(ckpt_diff_2),
            },
            {
                "variant": "Mamba-Attn-EntmaxHard",
                "algorithm": "ppo",
                "seed": 21,
                "structural_id": 1,
                "val_sharpe": 1.7,
                "total_return": 0.01,
                "metrics_agg": {"max_drawdown_mean": 0.38, "turnover_mean": 0.30},
                "checkpoint_path": str(ckpt_non_1),
            },
            {
                "variant": "PatchTST-None-EntmaxHard",
                "algorithm": "sac",
                "seed": 22,
                "structural_id": 1,
                "val_sharpe": 1.0,
                "total_return": 0.06,
                "metrics_agg": {"max_drawdown_mean": 0.10, "turnover_mean": 0.06},
                "checkpoint_path": str(ckpt_non_2),
            },
        ],
    }

    finalists = select_final_optuna_finalists(
        auto_report,
        top_k_diffusion=2,
        top_k_non_diffusion=2,
    )

    assert [item.seed for item in finalists[:2]] == [12, 11]
    assert [item.seed for item in finalists[2:]] == [22, 21]


def test_select_final_optuna_finalists_rejects_non_top2_rule(tmp_path: Path) -> None:
    ckpt = tmp_path / "m.pt"
    ckpt.write_text("ckpt", encoding="utf-8")
    auto_report = {
        "champions": {
            "diffusion": [
                {
                    "variant": "PatchTST-None-EntmaxHard",
                    "algorithm": "diffusion_ql",
                    "seed": 11,
                    "structural_id": 1,
                    "val_sharpe": 1.7,
                    "checkpoint_path": str(ckpt),
                },
                {
                    "variant": "TCN-DeepSets-EntmaxHard",
                    "algorithm": "dtql",
                    "seed": 12,
                    "structural_id": 2,
                    "val_sharpe": 1.4,
                    "checkpoint_path": str(ckpt),
                },
            ],
            "non_diffusion": [
                {
                    "variant": "Mamba-Attn-EntmaxHard",
                    "algorithm": "ppo",
                    "seed": 21,
                    "structural_id": 1,
                    "val_sharpe": 1.6,
                    "checkpoint_path": str(ckpt),
                },
                {
                    "variant": "PatchTST-None-EntmaxHard",
                    "algorithm": "sac",
                    "seed": 22,
                    "structural_id": 1,
                    "val_sharpe": 1.2,
                    "checkpoint_path": str(ckpt),
                },
            ],
        },
        "trials": [
            {
                "variant": "PatchTST-None-EntmaxHard",
                "algorithm": "diffusion_ql",
                "seed": 11,
                "structural_id": 1,
                "val_sharpe": 1.7,
                "total_return": 0.03,
                "checkpoint_path": str(ckpt),
            },
        ],
    }
    with pytest.raises(ValueError, match="Top-2 diffusion .* Top-2 non-diffusion|fixed to target Top-2 diffusion"):
        select_final_optuna_finalists(
            auto_report,
            top_k_diffusion=1,
            top_k_non_diffusion=2,
        )


def test_select_final_optuna_finalists_applies_real_hard_filters(tmp_path: Path) -> None:
    ckpt_diff_1 = tmp_path / "d1.pt"
    ckpt_diff_2 = tmp_path / "d2.pt"
    ckpt_non_1 = tmp_path / "n1.pt"
    ckpt_non_2 = tmp_path / "n2.pt"
    for path in (ckpt_diff_1, ckpt_diff_2, ckpt_non_1, ckpt_non_2):
        path.write_text("ckpt", encoding="utf-8")

    auto_report = {
        "champions": {
            "diffusion": [
                {
                    "variant": "PatchTST-None-EntmaxHard",
                    "algorithm": "diffusion_ql",
                    "seed": 11,
                    "structural_id": 1,
                    "val_sharpe": 1.7,
                    "total_return": 0.04,
                    "metrics_agg": {"max_drawdown_mean": 0.12, "turnover_mean": 0.10},
                    "checkpoint_path": str(ckpt_diff_1),
                },
                {
                    "variant": "TCN-DeepSets-EntmaxHard",
                    "algorithm": "dtql",
                    "seed": 12,
                    "structural_id": 2,
                    "val_sharpe": 1.4,
                    "total_return": 0.03,
                    "metrics_agg": {"max_drawdown_mean": 0.20, "turnover_mean": 0.12},
                    "checkpoint_path": str(ckpt_diff_2),
                },
            ],
            "non_diffusion": [
                {
                    "variant": "Mamba-Attn-EntmaxHard",
                    "algorithm": "ppo",
                    "seed": 21,
                    "structural_id": 1,
                    "val_sharpe": 1.6,
                    "total_return": 0.05,
                    "metrics_agg": {"max_drawdown_mean": 0.10, "turnover_mean": 0.08},
                    "checkpoint_path": str(ckpt_non_1),
                },
                {
                    "variant": "PatchTST-None-EntmaxHard",
                    "algorithm": "sac",
                    "seed": 22,
                    "structural_id": 1,
                    "val_sharpe": 1.2,
                    "total_return": 0.02,
                    "metrics_agg": {"max_drawdown_mean": 0.55, "turnover_mean": 0.09},
                    "checkpoint_path": str(ckpt_non_2),
                },
            ],
        },
        "trials": [
            {
                "variant": "PatchTST-None-EntmaxHard",
                "algorithm": "diffusion_ql",
                "seed": 11,
                "structural_id": 1,
                "val_sharpe": 1.7,
                "total_return": 0.04,
                "metrics_agg": {"max_drawdown_mean": 0.12, "turnover_mean": 0.10},
                "checkpoint_path": str(ckpt_diff_1),
            },
            {
                "variant": "TCN-DeepSets-EntmaxHard",
                "algorithm": "dtql",
                "seed": 12,
                "structural_id": 2,
                "val_sharpe": 1.4,
                "total_return": 0.03,
                "metrics_agg": {"max_drawdown_mean": 0.20, "turnover_mean": 0.12},
                "checkpoint_path": str(ckpt_diff_2),
            },
            {
                "variant": "Mamba-Attn-EntmaxHard",
                "algorithm": "ppo",
                "seed": 21,
                "structural_id": 1,
                "val_sharpe": 1.6,
                "total_return": 0.05,
                "metrics_agg": {"max_drawdown_mean": 0.10, "turnover_mean": 0.08},
                "checkpoint_path": str(ckpt_non_1),
            },
            {
                "variant": "PatchTST-None-EntmaxHard",
                "algorithm": "sac",
                "seed": 22,
                "structural_id": 1,
                "val_sharpe": 1.2,
                "total_return": 0.02,
                "metrics_agg": {"max_drawdown_mean": 0.55, "turnover_mean": 0.09},
                "checkpoint_path": str(ckpt_non_2),
            },
        ],
    }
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

    with pytest.raises(RuntimeError, match="hard filtering|rejections"):
        select_final_optuna_finalists(
            auto_report,
            top_k_diffusion=2,
            top_k_non_diffusion=2,
            hard_filters=hard_filters,
            runtime_mode="REAL",
        )


def test_build_final_optuna_trial_specs_keeps_base_candidate_in_dry_run() -> None:
    finalist = FinalistCandidate(
        group="non_diffusion",
        rank=1,
        variant=MatrixVariant(temporal="TCN", mixer="DeepSets", execution_mapping="EntmaxHard"),
        algorithm="sac",
        seed=123,
        structural_id=1,
        logit_scale=5.0,
        cash_scale=1.0,
        topk=15,
        val_sharpe=1.0,
        total_return=0.02,
        model_overrides={
            "temporal": {
                "kernel_size": 2,
                "num_layers": 6,
                "channel_width": 64,
                "dropout": 0.15,
            },
            "mixer": {
                "hidden_dim": 128,
                "num_layers": 2,
                "dropout": 0.1,
                "pool": "mean",
            },
        },
        checkpoint_path=Path("/tmp/mock.pt"),
    )

    specs = build_final_optuna_trial_specs(
        finalist,
        model_cfg={"tcn": {"channels": [32, 32, 32, 32]}},
        env_cfg={"lookback": 8, "band_weight": 0.0, "band_notional": 0.0, "min_trade_notional": 0.0},
        rl_cfg={"sac": {"learning_rate": 3e-4, "batch_size": 8, "gamma": 0.99, "tau": 0.005}},
        search_cfg={
            "dry_run_max_trials_per_model": 1,
            "logit_scales": [1.0, 5.0],
            "cash_scales": [1.0],
            "topk": [15],
            "tcn": {
                "kernel_size": [2],
                "num_layers": [6],
                "channels": [64],
                "dropout": [0.15],
            },
            "mixer_deepsets": {
                "hidden_dim": [128],
                "num_layers": [2],
                "dropout": [0.1],
                "pool": ["mean"],
            },
        },
        dry_run=True,
        seed=7,
    )

    assert len(specs) == 1
    assert specs[0]["temporal"]["num_layers"] == 6
    assert specs[0]["mixer"]["hidden_dim"] == 128
    assert specs[0]["mapping"]["logit_scale"] == 5.0


def test_resolve_phase3_final_optuna_max_trials_per_model_prefers_configured_cap() -> None:
    assert _resolve_phase3_final_optuna_max_trials_per_model(
        search_cfg={"max_trials_per_model": 15, "dry_run_max_trials_per_model": 1},
        dry_run=False,
    ) == 15
    assert _resolve_phase3_final_optuna_max_trials_per_model(
        search_cfg={"max_trials_per_model": 15, "dry_run_max_trials_per_model": 1},
        dry_run=True,
    ) == 1


def test_normalize_final_optuna_trial_summary_payload_accepts_screening_only_without_checkpoint(
    tmp_path: Path,
) -> None:
    payload = {
        "trial_id": 1,
        "checkpoint_path": None,
        "val_score": -1.23,
        "artifact_policy": {
            "mode": "screening_only",
            "deploy_after_trial": False,
            "checkpoint_expected": False,
            "checkpoint_generated": False,
        },
    }

    normalized = _normalize_final_optuna_trial_summary_payload(
        trial_dir=tmp_path,
        payload=payload,
    )

    assert normalized is not None
    assert normalized["checkpoint_path"] is None
    assert normalized["val_score"] == pytest.approx(-1.23)


def test_normalize_final_optuna_trial_summary_payload_rejects_missing_expected_checkpoint(
    tmp_path: Path,
) -> None:
    payload = {
        "trial_id": 1,
        "checkpoint_path": "missing.pt",
        "artifact_policy": {
            "mode": "best_trial_deploy",
            "deploy_after_trial": False,
            "checkpoint_expected": True,
            "checkpoint_generated": True,
        },
    }

    normalized = _normalize_final_optuna_trial_summary_payload(
        trial_dir=tmp_path,
        payload=payload,
    )

    assert normalized is None


def test_normalize_final_optuna_trial_summary_payload_rejects_failed_summary_payload(
    tmp_path: Path,
) -> None:
    payload = {
        "trial_id": 4,
        "status": "failed",
        "checkpoint_path": None,
        "val_score": None,
        "val_sharpe": None,
        "artifact_policy": {
            "mode": "screening_only",
            "deploy_after_trial": False,
            "checkpoint_expected": False,
            "checkpoint_generated": False,
        },
    }

    normalized = _normalize_final_optuna_trial_summary_payload(
        trial_dir=tmp_path,
        payload=payload,
    )

    assert normalized is None


def test_build_final_optuna_trial_registry_record_prefers_state_and_summary_fields(tmp_path: Path) -> None:
    finalist = FinalistCandidate(
        group="diffusion",
        rank=1,
        variant=MatrixVariant("PatchTST", "None", "EntmaxHard"),
        algorithm="diffusion_ql",
        seed=11,
        structural_id=3,
        logit_scale=5.0,
        cash_scale=1.0,
        topk=15,
        val_sharpe=1.2,
        total_return=0.03,
        model_overrides={},
        checkpoint_path=None,
    )
    trial_dir = tmp_path / "finalists" / "f1" / "trials" / "trial_001"
    record = final_optuna_payload_helpers._build_final_optuna_trial_registry_record(
        finalist=finalist,
        trial_dir=trial_dir,
        spec_payload={
            "trial_id": 7,
            "scale_source": "phase31_default",
            "default_scale_center": {"logit_scale": 5.0, "cash_scale": 1.0},
            "temporal": {"patch_len": 16},
            "mixer": {},
            "mapping": {"logit_scale": 5.0, "cash_scale": 1.0, "topk": 15},
            "env": {"lookback": 32},
            "rl": {"learning_rate": 3e-4},
        },
        state_payload={
            "trial_id": 9,
            "status": "failed",
            "checkpoint_path": None,
            "last_error": "boom",
            "failure_type": "cuda_oom",
            "failure_stage": "final_optuna_objective",
            "failure_context": {"stage": "final_optuna_objective"},
            "seed_runs": {"seed_0": {"status": "failed"}},
            "artifact_policy": {"checkpoint_expected": False},
        },
        summary_payload={
            "failure_type": "summary_failure",
            "metrics_agg": {"val_sharpe_mean": 1.1},
            "val_score": -1.1,
            "objective": {"score": -1.1},
        },
    )

    assert record["trial_id"] == 9
    assert record["status"] == "failed"
    assert record["failure_type"] == "cuda_oom"
    assert record["lookback"] == 32
    assert record["topk"] == 15
    assert record["metrics_agg"] == {"val_sharpe_mean": 1.1}
    assert record["objective"] == {"score": -1.1}


def test_resolve_final_optuna_deploy_artifact_stale_reason_detects_blind_start_conflict() -> None:
    reason = final_optuna_payload_helpers._resolve_final_optuna_deploy_artifact_stale_reason(
        deploy_artifact={
            "deploy_window_start_date": "2023-01-01",
            "deploy_window_end_date": "2024-01-01",
        },
        expected_start="2023-01-01",
        expected_end="2023-12-31",
        blind_start_date="2024-01-01",
    )

    assert reason == "deploy_end_ge_blind_start"


def test_build_final_optuna_deploy_artifact_payload_tracks_window_source(tmp_path: Path) -> None:
    artifact = final_optuna_payload_helpers._build_final_optuna_deploy_artifact_payload(
        checkpoint_path=tmp_path / "best.pt",
        deploy_run_dir=tmp_path / "deploy",
        deploy_window_start="2023-01-01",
        deploy_window_end="2023-12-31",
        cv_folds_path="conf/exec/cv_folds.yaml",
        last_validation_fold_id="fold_4",
    )

    assert artifact["status"] == "done"
    assert artifact["checkpoint_path"].endswith("best.pt")
    assert artifact["deploy_window_start_date"] == "2023-01-01"
    assert artifact["deploy_window_end_date"] == "2023-12-31"
    assert artifact["deploy_window_source"] == {
        "cv_folds_path": "conf/exec/cv_folds.yaml",
        "fold_id": "fold_4",
        "policy": "phase3_train_plus_val",
    }


def test_build_final_optuna_resume_artifact_policy_preserves_existing_mode_and_flags() -> None:
    policy = final_optuna_payload_helpers._build_final_optuna_resume_artifact_policy(
        base_policy={
            "mode": "best_trial_deploy",
            "deploy_after_trial": False,
            "custom": "keep",
        },
        checkpoint_path="/tmp/best.pt",
    )

    assert policy == {
        "mode": "best_trial_deploy",
        "deploy_after_trial": False,
        "checkpoint_expected": True,
        "checkpoint_generated": True,
        "custom": "keep",
    }


def test_build_final_optuna_screening_artifact_policy_resets_checkpoint_flags() -> None:
    policy = final_optuna_payload_helpers._build_final_optuna_screening_artifact_policy(
        base_policy={"mode": "best_trial_deploy", "custom": "keep"},
    )

    assert policy == {
        "mode": "screening_only",
        "deploy_after_trial": False,
        "checkpoint_expected": False,
        "checkpoint_generated": False,
        "custom": "keep",
    }


def test_phase3_validate_patchtst_trial_config_rejects_patch_len_above_lookback() -> None:
    valid, reason, details = _phase3_validate_patchtst_trial_config(
        lookback=12,
        temporal_cfg={"patch_len": 16, "stride_ratio": 0.5},
    )

    assert valid is False
    assert reason == "patch_len_gt_lookback"
    assert details["patch_tokens"] == 0


def test_phase3_validate_patchtst_trial_config_rejects_single_patch() -> None:
    valid, reason, details = _phase3_validate_patchtst_trial_config(
        lookback=12,
        temporal_cfg={"patch_len": 12, "stride_ratio": 0.5},
    )

    assert valid is False
    assert reason == "patch_tokens_lt_2"
    assert details["patch_tokens"] == 1


def test_phase3_validate_patchtst_trial_config_accepts_two_or_more_patches() -> None:
    valid, reason, details = _phase3_validate_patchtst_trial_config(
        lookback=16,
        temporal_cfg={"patch_len": 8, "stride_ratio": 0.5},
    )

    assert valid is True
    assert reason is None
    assert details["patch_tokens"] >= 2
    assert details["preferred"] is True


def test_phase3_validate_patchtst_trial_config_marks_two_patches_as_borderline() -> None:
    valid, reason, details = _phase3_validate_patchtst_trial_config(
        lookback=12,
        temporal_cfg={"patch_len": 8, "stride_ratio": 0.5},
    )

    assert valid is True
    assert reason is None
    assert details["patch_tokens"] == 2
    assert details["preferred"] is False


def test_phase3_optuna_categorical_can_keep_defaults_inside_refinement_space() -> None:
    class FakeTrial:
        def __init__(self) -> None:
            self.calls: list[tuple[str, list[int]]] = []

        def suggest_categorical(self, param_name: str, choices: list[int]) -> int:
            self.calls.append((param_name, list(choices)))
            return int(choices[0])

    trial = FakeTrial()
    value = _phase3_optuna_categorical(
        trial,
        param_name="lookback",
        choices=[12, 16, 24, 32],
        default=8,
        allow_default_outside_choices=False,
    )

    assert value == 12
    assert trial.calls == [("lookback", [12, 16, 24, 32])]


def test_phase3_resolve_patchtst_legal_sampling_space_prefers_ge3_patch_tokens() -> None:
    space = _phase3_resolve_patchtst_legal_sampling_space(
        lookback=12,
        patch_cfg={
            "patch_len": [16, 8, 4],
            "stride_ratio": [0.5, 0.25],
        },
        default_temporal={"patch_len": 16, "stride_ratio": 0.5},
    )

    assert space["sampling_tier"] == "preferred"
    assert space["patch_len_choices"] == [4, 8]
    assert space["stride_ratio_choices_by_patch_len"][8] == [0.25]
    assert (16, 0.5) not in space["validation_details_by_pair"]


def test_phase3_resolve_patchtst_legal_sampling_space_falls_back_to_legal_when_preferred_missing() -> None:
    space = _phase3_resolve_patchtst_legal_sampling_space(
        lookback=12,
        patch_cfg={
            "patch_len": [8],
            "stride_ratio": [0.5],
        },
        default_temporal={"patch_len": 8, "stride_ratio": 0.5},
    )

    assert space["sampling_tier"] == "legal"
    assert space["patch_len_choices"] == [8]
    assert space["stride_ratio_choices_by_patch_len"][8] == [0.5]


def test_phase3_resolve_patchtst_static_sampling_space_keeps_global_choices() -> None:
    space = _phase3_resolve_patchtst_static_sampling_space(
        patch_cfg={
            "patch_len": [16, 8, 4],
            "stride_ratio": [0.5, 0.25],
            "d_model": [64, 128],
            "n_heads_by_d_model": {"64": [4, 8], "128": [8]},
            "n_layers": [2, 4],
        },
        default_temporal={"patch_len": 16, "stride_ratio": 0.5, "d_model": 128, "n_heads": 8, "n_layers": 4},
    )

    assert space["patch_len_choices"] == [4, 8, 16]
    assert space["stride_ratio_choices"] == [0.25, 0.5]
    assert space["d_model_choices"] == [64, 128]
    assert space["n_layers_choices"] == [2, 4]
    assert space["n_heads_choices"] == [4, 8]
    assert space["n_heads_choices_by_d_model"][64] == [4, 8]
    assert space["n_heads_choices_by_d_model"][128] == [8]


def test_phase3_validate_patchtst_optuna_sample_rejects_incompatible_static_combo() -> None:
    patch_cfg = {
        "patch_len": [16, 8, 4],
        "stride_ratio": [0.5, 0.25],
        "d_model": [64, 128],
        "n_heads_by_d_model": {"64": [4, 8], "128": [8]},
        "n_layers": [2, 4],
    }
    default_temporal = {"patch_len": 16, "stride_ratio": 0.5, "d_model": 128, "n_heads": 8, "n_layers": 4}

    valid, reason, details = _phase3_validate_patchtst_optuna_sample(
        lookback=12,
        temporal_cfg={"patch_len": 16, "stride_ratio": 0.5, "stride": 8, "d_model": 64, "n_heads": 8},
        patch_cfg=patch_cfg,
        default_temporal=default_temporal,
    )

    assert valid is False
    assert reason == "patch_len_gt_lookback"
    assert details["d_model"] == 64
    assert details["n_heads"] == 8

    valid, reason, details = _phase3_validate_patchtst_optuna_sample(
        lookback=12,
        temporal_cfg={"patch_len": 4, "stride_ratio": 0.5, "stride": 2, "d_model": 64, "n_heads": 16},
        patch_cfg=patch_cfg,
        default_temporal=default_temporal,
    )

    assert valid is False
    assert reason == "n_heads_not_supported_for_d_model"
    assert details["allowed_n_heads"] == [4, 8]


def test_phase3_sample_temporal_override_uses_static_patchtst_space() -> None:
    class FakeTrial:
        def __init__(self) -> None:
            self.calls: list[tuple[str, list[float | int]]] = []

        def suggest_categorical(self, param_name: str, choices: list[float | int]) -> float | int:
            self.calls.append((param_name, list(choices)))
            return choices[0]

    finalist = FinalistCandidate(
        group="diffusion",
        rank=1,
        variant=MatrixVariant(temporal="PatchTST", mixer="None", execution_mapping="EntmaxHard"),
        algorithm="diffusion_ql",
        seed=1,
        structural_id=1,
        logit_scale=5.0,
        cash_scale=1.0,
        topk=15,
        val_sharpe=1.0,
        total_return=0.01,
        model_overrides={},
        checkpoint_path=Path("/tmp/mock.pt"),
    )
    trial = FakeTrial()

    override = _phase3_sample_temporal_override(
        trial=trial,
        finalist=finalist,
        base_temporal={"patch_len": 16, "stride_ratio": 0.5, "d_model": 64, "n_heads": 8, "n_layers": 2},
        search_cfg={
            "patchtst": {
                "patch_len": [16, 8, 4],
                "stride_ratio": [0.5, 0.25],
                "d_model": [64],
                "n_heads_by_d_model": {"64": [8]},
                "n_layers": [2],
            },
        },
        lookback=12,
    )

    assert trial.calls[0] == ("enc_patch_len", [4, 8, 16])
    assert trial.calls[1] == ("enc_stride_ratio", [0.25, 0.5])
    assert override["patch_len"] == 4
    assert override["stride"] == 1


def test_patchtst_static_sampling_space_allows_multiple_optuna_trials_without_dynamic_value_error() -> None:
    optuna = _load_optuna_module()
    study = optuna.create_study(direction="minimize")
    finalist = FinalistCandidate(
        group="diffusion",
        rank=1,
        variant=MatrixVariant(temporal="PatchTST", mixer="None", execution_mapping="EntmaxHard"),
        algorithm="diffusion_ql",
        seed=1,
        structural_id=1,
        logit_scale=5.0,
        cash_scale=1.0,
        topk=15,
        val_sharpe=1.0,
        total_return=0.01,
        model_overrides={},
        checkpoint_path=Path("/tmp/mock.pt"),
    )
    base_temporal = {
        "patch_len": 16,
        "stride_ratio": 0.5,
        "d_model": 128,
        "n_heads": 8,
        "n_layers": 4,
    }
    search_cfg = {
        "patchtst": {
            "patch_len": [16, 8, 4],
            "stride_ratio": [0.5, 0.25],
            "d_model": [64, 128],
            "n_heads_by_d_model": {"64": [4, 8], "128": [8]},
            "n_layers": [2, 4],
        },
    }

    def objective(trial: object) -> float:
        lookback = int(getattr(trial, "suggest_categorical")("lookback", [12, 24]))
        temporal = _phase3_sample_temporal_override(
            trial=trial,
            finalist=finalist,
            base_temporal=base_temporal,
            search_cfg=search_cfg,
            lookback=lookback,
        )
        valid, reason, _ = _phase3_validate_patchtst_optuna_sample(
            lookback=lookback,
            temporal_cfg=temporal,
            patch_cfg=search_cfg["patchtst"],
            default_temporal=base_temporal,
        )
        if not valid:
            raise optuna.TrialPruned(str(reason))
        return float(lookback)

    study.enqueue_trial({"lookback": 12})
    study.enqueue_trial({"lookback": 24})
    study.optimize(objective, n_trials=2, show_progress_bar=False)

    assert len(study.trials) == 2
    assert {trial.state.name for trial in study.trials} <= {"PRUNED", "COMPLETE"}
    assert all(trial.state.name != "FAIL" for trial in study.trials)


def test_build_final_optuna_trial_specs_rejects_invalid_patchtst_space(tmp_path: Path) -> None:
    checkpoint = tmp_path / "mock.pt"
    checkpoint.write_text("ckpt", encoding="utf-8")

    finalist = FinalistCandidate(
        group="non_diffusion",
        rank=1,
        variant=MatrixVariant(temporal="PatchTST", mixer="None", execution_mapping="EntmaxHard"),
        algorithm="sac",
        seed=123,
        structural_id=1,
        logit_scale=5.0,
        cash_scale=1.0,
        topk=15,
        val_sharpe=1.0,
        total_return=0.02,
        model_overrides={
            "temporal": {
                "patch_len": 16,
                "stride": 8,
                "stride_ratio": 0.5,
                "d_model": 64,
                "n_heads": 8,
                "num_layers": 2,
                "attn_dropout": 0.15,
                "fc_dropout": 0.15,
            },
        },
        checkpoint_path=checkpoint,
    )

    with pytest.raises(RuntimeError, match="No valid final_optuna trial specs remain"):
        build_final_optuna_trial_specs(
            finalist,
            model_cfg={},
            env_cfg={"band_weight": 0.0, "band_notional": 0.0, "min_trade_notional": 0.0, "min_weight": 0.0},
            rl_cfg={"sac": {"learning_rate": 3e-4, "batch_size": 8, "gamma": 0.99, "tau": 0.005}},
            search_cfg={
                "dry_run_max_trials_per_model": 2,
                "env": {"lookback": [12]},
                "frontend": {
                    "patchtst": {
                        "patch_len": [16],
                        "stride_ratio": [0.5],
                        "d_model": [64],
                        "n_heads_by_d_model": {"64": [8]},
                        "n_layers": [2],
                        "attn_dropout": [0.15],
                        "fc_dropout": [0.15],
                    },
                    "logit_scales": [5.0],
                    "cash_scales": [1.0],
                    "topk": [15],
                    "dry_run_max_structural_trials_per_arch": 1,
                },
            },
            dry_run=True,
            seed=7,
        )


def test_resolve_phase3_final_optuna_sampler_and_pruner_builds_tpe_study_components() -> None:
    optuna = _load_optuna_module()
    sampler, pruner = _resolve_phase3_final_optuna_sampler_and_pruner(
        optuna=optuna,
        sampler_seed=7,
        finalist_index=2,
        pruner_name="hyperband",
    )
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)

    assert study.sampler.__class__.__name__ == "TPESampler"
    assert study.pruner.__class__.__name__ == "HyperbandPruner"


def test_phase3_build_final_optuna_failure_record_captures_cuda_oom_metadata(tmp_path: Path) -> None:
    finalist = FinalistCandidate(
        group="diffusion",
        rank=1,
        variant=MatrixVariant("Mamba", "DeepSets", "EntmaxHard"),
        algorithm="diffusion_ql",
        seed=11,
        structural_id=3,
        logit_scale=5.0,
        cash_scale=1.0,
        topk=15,
        val_sharpe=1.2,
        total_return=0.03,
        model_overrides={},
        checkpoint_path=None,
    )
    trial_dir = tmp_path / "trial_1"
    seed_dir = trial_dir / "seed_1_111"
    seed_dir.mkdir(parents=True)
    (seed_dir / "trial_state.json").write_text(
        json.dumps(
            {
                "status": "failed",
                "failure_stage": "stage2",
                "failure_context": {
                    "stage": "stage2",
                    "algorithm": "diffusion_ql",
                    "structural_id": 101,
                },
                "folds": {
                    "fold_1": {"status": "done"},
                    "fold_2": {"status": "running"},
                    "fold_3": {"status": "pending"},
                },
            },
        ),
        encoding="utf-8",
    )

    failure_record = _phase3_build_final_optuna_failure_record(
        finalist=finalist,
        run_id="run_x",
        trial_id=1,
        optuna_trial_number=0,
        trial_dir=trial_dir,
        logit_scale=5.0,
        cash_scale=1.0,
        topk=15,
        lookback=8,
        rl_override={"learning_rate": 3e-4},
        temporal_override={"d_model": 128},
        mixer_override={"hidden_dim": 64},
        trial_rl_cfg={"diffusion_ql": {"batch_size": 128, "epochs": 10}},
        exc=RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB."),
        seed_index=1,
        run_seed=111,
        run_structural_id=101,
        seed_dir=seed_dir,
    )

    assert failure_record["failure_type"] == "cuda_oom"
    assert failure_record["failure_stage"] == "stage2"
    assert failure_record["resource_config"]["batch_size"] == 128
    assert failure_record["seed_progress"]["seed"] == 111
    assert failure_record["seed_progress"]["fold_progress"]["counts"]["done"] == 1
    assert failure_record["seed_progress"]["fold_progress"]["current_fold_id"] == "fold_2"
    assert failure_record["failure_context"]["seed_failure_context"]["stage"] == "stage2"


def test_phase3_final_optuna_cuda_oom_catch_marks_fail_and_continues() -> None:
    optuna = _load_optuna_module()
    study = optuna.create_study(direction="minimize")

    def objective(trial: object) -> float:
        trial_number = int(getattr(trial, "number"))
        if trial_number == 0:
            raise _Phase3FinalOptunaCudaOOM("RuntimeError: CUDA out of memory")
        return 0.25

    study.optimize(
        objective,
        n_trials=2,
        catch=(_Phase3FinalOptunaCudaOOM,),
        show_progress_bar=False,
    )

    assert [trial.state.name for trial in study.trials[:2]] == ["FAIL", "COMPLETE"]
    assert study.best_value == pytest.approx(0.25)


def test_phase3_final_optuna_fold_prune_decision_reports_and_prunes_via_trial_should_prune() -> None:
    class FakeTrial:
        def __init__(self) -> None:
            self.report_calls: list[tuple[float, int]] = []

        def report(self, value: float, step: int) -> None:
            self.report_calls.append((float(value), int(step)))

        def should_prune(self) -> bool:
            return True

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
    trial = FakeTrial()

    should_prune, reason = _phase3_final_optuna_fold_prune_decision(
        trial=trial,
        fold_index=2,
        fold_metrics={"val_sharpe": 0.3, "total_return": 0.01, "max_drawdown": 0.10, "turnover": 0.05},
        metrics_by_fold=[{"val_sharpe": 0.5}, {"val_sharpe": 0.3}],
        hard_filters=hard_filters,
        best_median_sharpe_so_far=0.8,
    )

    assert trial.report_calls == [(-0.4, 2)]
    assert should_prune is True
    assert reason == "hyperband:trial.should_prune"


def test_phase3_final_optuna_fold_prune_decision_respects_warmup_before_fold2() -> None:
    class FakeTrial:
        def __init__(self) -> None:
            self.report_calls: list[tuple[float, int]] = []

        def report(self, value: float, step: int) -> None:
            self.report_calls.append((float(value), int(step)))

        def should_prune(self) -> bool:
            return True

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
    trial = FakeTrial()

    should_prune, reason = _phase3_final_optuna_fold_prune_decision(
        trial=trial,
        fold_index=1,
        fold_metrics={"val_sharpe": -0.2, "total_return": -0.03, "max_drawdown": 0.10, "turnover": 0.05},
        metrics_by_fold=[{"val_sharpe": -0.2}],
        hard_filters=hard_filters,
        best_median_sharpe_so_far=0.8,
    )

    assert trial.report_calls == [(0.2, 1)]
    assert should_prune is False
    assert reason is None


def test_phase3_final_optuna_fold_prune_decision_can_prune_by_gap_rule() -> None:
    class FakeTrial:
        def __init__(self) -> None:
            self.report_calls: list[tuple[float, int]] = []

        def report(self, value: float, step: int) -> None:
            self.report_calls.append((float(value), int(step)))

        def should_prune(self) -> bool:
            return False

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
    trial = FakeTrial()

    should_prune, reason = _phase3_final_optuna_fold_prune_decision(
        trial=trial,
        fold_index=2,
        fold_metrics={"val_sharpe": 0.1, "total_return": 0.01, "max_drawdown": 0.10, "turnover": 0.05},
        metrics_by_fold=[{"val_sharpe": 0.2}, {"val_sharpe": 0.1}],
        hard_filters=hard_filters,
        best_median_sharpe_so_far=0.6,
    )

    assert trial.report_calls == [(-0.15000000000000002, 2)]
    assert should_prune is True
    assert reason == "gap_rule:median_sharpe<0.400000"


def test_phase3_final_optuna_score_payload_penalizes_hard_filter_failures() -> None:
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

    payload = _phase3_final_optuna_score_payload(
        val_sharpe=1.25,
        total_return=-0.02,
        metrics_agg={
            "total_return_mean": -0.02,
            "max_drawdown_mean": 0.10,
            "turnover_mean": 0.05,
        },
        aggregate_method="median",
        aggregate_std_penalty=0.25,
        runtime_mode="REAL",
        hard_filters=hard_filters,
    )

    assert payload["raw_score"] == pytest.approx(-1.25)
    assert payload["hard_filters_passed"] is False
    assert payload["score"] == pytest.approx(
        -1.25 + PHASE3_FINAL_OPTUNA_HARD_FILTER_OBJECTIVE_PENALTY
    )
    assert "median" in str(payload["formula"])


def test_final_optuna_roster_guard_rejects_algorithm_outside_candidates(tmp_path: Path) -> None:
    checkpoint = tmp_path / "mock.pt"
    checkpoint.write_text("ckpt", encoding="utf-8")

    finalists = [
        FinalistCandidate(
            group="diffusion",
            rank=1,
            variant=MatrixVariant(temporal="TCN", mixer="DeepSets", execution_mapping="EntmaxHard"),
            algorithm="diffusion_ql",
            seed=1,
            structural_id=1,
            logit_scale=5.0,
            cash_scale=1.0,
            topk=15,
            val_sharpe=1.0,
            total_return=0.01,
            model_overrides={},
            checkpoint_path=checkpoint,
        ),
        FinalistCandidate(
            group="diffusion",
            rank=2,
            variant=MatrixVariant(temporal="PatchTST", mixer="None", execution_mapping="EntmaxHard"),
            algorithm="diffusion_bc_proxy",
            seed=2,
            structural_id=2,
            logit_scale=5.0,
            cash_scale=1.0,
            topk=15,
            val_sharpe=0.9,
            total_return=0.01,
            model_overrides={},
            checkpoint_path=checkpoint,
        ),
        FinalistCandidate(
            group="non_diffusion",
            rank=1,
            variant=MatrixVariant(temporal="Mamba", mixer="Attn", execution_mapping="EntmaxHard"),
            algorithm="ppo",
            seed=3,
            structural_id=1,
            logit_scale=5.0,
            cash_scale=1.0,
            topk=15,
            val_sharpe=0.8,
            total_return=0.01,
            model_overrides={},
            checkpoint_path=checkpoint,
        ),
        FinalistCandidate(
            group="non_diffusion",
            rank=2,
            variant=MatrixVariant(temporal="PatchTST", mixer="None", execution_mapping="EntmaxHard"),
            algorithm="sac",
            seed=4,
            structural_id=1,
            logit_scale=5.0,
            cash_scale=1.0,
            topk=15,
            val_sharpe=0.7,
            total_return=0.01,
            model_overrides={},
            checkpoint_path=checkpoint,
        ),
    ]
    rl_candidates = {
        "enabled_diffusion": ["diffusion_ql", "idql"],
        "enabled_non_diffusion": ["sac", "ppo"],
    }

    with pytest.raises(RuntimeError, match="forbids banned algorithm|not allowed by conf/exec/rl_candidates.yaml"):
        _assert_finalists_use_phase3_roster(finalists, rl_candidates=rl_candidates)
