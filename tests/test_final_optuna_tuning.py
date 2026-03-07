from __future__ import annotations

from pathlib import Path

import pytest

from src.train import (
    FinalistCandidate,
    MatrixVariant,
    PromotionHardFilters,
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
    with pytest.raises(ValueError, match="Top-2 diffusion vs Top-2 non-diffusion"):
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

    with pytest.raises(RuntimeError, match="hard_filter_rejections"):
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
        "enabled_diffusion": ["diffusion_ql", "dtql"],
        "enabled_non_diffusion": ["sac", "ppo"],
    }

    with pytest.raises(RuntimeError, match="forbids banned algorithm|not allowed by conf/exec/rl_candidates.yaml"):
        _assert_finalists_use_phase3_roster(finalists, rl_candidates=rl_candidates)
