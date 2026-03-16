from __future__ import annotations

from types import SimpleNamespace

from src.pipeline.promotion_payloads import (
    build_phase2_baseline_promotion_record,
    build_phase3_best_model_promotion_record,
)


def test_build_phase2_baseline_promotion_record_smoke() -> None:
    payload = build_phase2_baseline_promotion_record(
        item={
            "group_key": "TCN-DeepSets-EntmaxHard",
            "group_rank": 1,
            "variant": "TCN-DeepSets-EntmaxHard",
            "seed": 11,
            "logit_scale": 5.0,
            "cash_scale": 1.0,
            "val_sharpe": 1.2,
            "total_return": 0.1,
            "checkpoint_path": "/tmp/source.pth",
        },
        destination_path="/tmp/baseline.pth",
    )

    assert payload["group_key"] == "TCN-DeepSets-EntmaxHard"
    assert payload["source_checkpoint_path"] == "/tmp/source.pth"
    assert payload["baseline_checkpoint_path"] == "/tmp/baseline.pth"


def test_build_phase3_best_model_promotion_record_smoke() -> None:
    variant = SimpleNamespace(
        signature="PatchTST-None-EntmaxHard",
        temporal="PatchTST",
        mixer="None",
        execution_mapping="EntmaxHard",
    )
    finalist = SimpleNamespace(
        finalist_id="f1",
        group="diffusion",
        rank=1,
        variant=variant,
        algorithm="diffusion_ql",
        metrics_by_fold=[{"fold_id": "f1"}],
        metrics_agg={"val_sharpe_mean": 1.5},
        val_score=-1.5,
    )
    best_item = SimpleNamespace(
        metrics_by_fold=[{"fold_id": "f1"}],
        metrics_agg={"val_sharpe_mean": 1.8},
        val_score=-1.8,
        seed=31,
        trial_id=99,
        val_sharpe=1.8,
        total_return=0.2,
        logit_scale=15.0,
        cash_scale=1.0,
        topk=8,
        lookback=20,
        band_weight=0.3,
        band_notional=1000.0,
        min_trade_notional=50.0,
        min_weight=0.01,
        rl_overrides={"lr": 1e-4},
        checkpoint_path="/tmp/source_best.pth",
    )

    payload = build_phase3_best_model_promotion_record(
        finalist=finalist,
        best_item=best_item,
        destination_path="/tmp/promoted_best.pth",
    )

    assert payload["finalist_id"] == "f1"
    assert payload["encoder"] == "PatchTST"
    assert payload["trial_id"] == 99
    assert payload["best_model_path"] == "/tmp/promoted_best.pth"
