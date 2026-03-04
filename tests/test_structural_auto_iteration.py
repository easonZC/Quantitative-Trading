from __future__ import annotations

from pathlib import Path

import pytest

from src.train import (
    AutoIterationTrialResult,
    MatrixVariant,
    PromotionHardFilters,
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

    with pytest.raises(ValueError, match="Top-2 diffusion vs Top-2 non-diffusion"):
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
