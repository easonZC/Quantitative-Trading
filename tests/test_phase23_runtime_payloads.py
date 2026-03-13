from __future__ import annotations

import json
from pathlib import Path

from src.pipeline.phase23_runtime_payloads import (
    _build_phase3_active_baseline_payload,
    _build_phase3_leaderboard_rows,
    _build_phase3_pinned_scale_summary,
    _build_phase3_scale_probe_summary,
    _build_phase3_trial_registry_payload,
)
from src.train import AutoIterationTrialResult, MatrixVariant, PromotionHardFilters


def test_phase23_runtime_payloads_active_baseline_smoke(tmp_path: Path) -> None:
    payload = _build_phase3_active_baseline_payload(
        baseline_report={
            "manifest": {"run_id": "phase2_run"},
            "selected_models": [
                {"variant": "TCN-DeepSets-EntmaxHard", "val_sharpe": 1.2},
                {"variant": "PatchTST-None-EntmaxHard", "val_sharpe": 1.1},
            ],
        },
        source_baseline_report=tmp_path / "baseline_report.json",
    )

    assert payload["manifest"]["run_id"] == "phase2_run"
    assert len(payload["selected_models"]) >= 1
    assert payload["selection_rule"]["rule_name"] == "phase3_active_top_architectures_with_temporal_family_coverage"


def test_phase23_runtime_payloads_scale_summaries_smoke() -> None:
    pinned = _build_phase3_pinned_scale_summary(
        logit_scale=5.0,
        cash_scale=1.0,
        stage_name="Phase3 structural_auto_iteration",
    )
    assert pinned["winner"]["logit_scale"] == 5.0
    assert pinned["scale_source"] == "pinned_phase30"

    probe = _build_phase3_scale_probe_summary(
        scale_probe_results=[
            AutoIterationTrialResult(
                variant=MatrixVariant("TCN", "DeepSets", "EntmaxHard"),
                algorithm="sac",
                seed=1,
                structural_id=1,
                logit_scale=5.0,
                cash_scale=1.0,
                topk=15,
                val_sharpe=1.1,
                total_return=0.1,
                model_overrides={},
                checkpoint_path=Path("/tmp/mock.ckpt"),
                metrics_by_fold=[{"val_sharpe": 1.0}, {"val_sharpe": 1.2}],
                metrics_agg={},
            ),
            AutoIterationTrialResult(
                variant=MatrixVariant("PatchTST", "None", "EntmaxHard"),
                algorithm="idql",
                seed=2,
                structural_id=1,
                logit_scale=5.0,
                cash_scale=1.0,
                topk=15,
                val_sharpe=0.9,
                total_return=0.05,
                model_overrides={},
                checkpoint_path=Path("/tmp/mock2.ckpt"),
                metrics_by_fold=[{"val_sharpe": 0.8}, {"val_sharpe": 1.0}],
                metrics_agg={},
            ),
        ],
        winner_method="cross_baseline_metric_min",
        std_penalty=0.0,
    )

    assert probe["enabled"] is True
    assert probe["default_scale"]["logit_scale"] == 5.0
    assert probe["scale_probe_cross_baseline_summary"][0]["n_baselines"] == 2


def test_phase23_runtime_payloads_trial_registry_smoke(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial_001"
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "trial_state.json").write_text(
        json.dumps(
            {
                "status": "done",
                "status_semantic": "done",
                "checkpoint_path": "checkpoint.pth",
                "artifact_policy": {"checkpoint_expected": True, "checkpoint_generated": True},
                "deploy": {"status": "completed"},
                "folds": {"fold_1": {"status": "done"}},
            },
        ),
        encoding="utf-8",
    )

    payload = _build_phase3_trial_registry_payload(
        run_id="phase3_run",
        stage_name="Phase3 structural_auto_iteration",
        trial_parallel={"sb3": 2, "diffusion": 1},
        planned_trials=[
            {
                "trial_key": "trial-001",
                "variant": "TCN-DeepSets-EntmaxHard",
                "algorithm": "sac",
                "algorithm_group": "sb3",
                "seed": 7,
                "structural_id": 1,
                "logit_scale": 5.0,
                "cash_scale": 1.0,
                "topk": 15,
                "temporal": {"kernel_size": 2},
                "mixer": {"hidden_dim": 64},
                "mapping": {"logit_scale": 5.0, "cash_scale": 1.0, "topk": 15},
                "env": {"lookback": 8},
                "trial_dir": str(trial_dir),
            },
        ],
        scale_source="scale_probe",
        default_logit_scale=5.0,
        default_cash_scale=1.0,
    )

    assert payload["status_summary"]["done"] == 1
    assert payload["records"][0]["status_semantic"] == "done"
    assert payload["records"][0]["trial_spec_path"].endswith("trial_spec.json")


def test_phase23_runtime_payloads_leaderboard_rows_smoke(tmp_path: Path) -> None:
    hard_filters = PromotionHardFilters(
        config_path="conf/exec/promotion_rules.yaml",
        min_total_return=-1.0,
        max_drawdown_limit=1.0,
        max_turnover_limit=10.0,
        min_trade_notional=0.0,
        min_weight=0.0,
        require_band_weight_or_band_notional=False,
        enabled_run_modes=("REAL", "SMOKE"),
    )

    rows = _build_phase3_leaderboard_rows(
        report_trials=[
            {
                "variant": "PatchTST-None-EntmaxHard",
                "algorithm": "idql",
                "seed": 9,
                "structural_id": 2,
                "val_score": -1.3,
                "val_sharpe": 1.3,
                "total_return": 0.12,
                "metrics_agg": {
                    "total_return_mean": 0.12,
                    "max_drawdown_mean": 0.25,
                    "turnover_mean": 0.4,
                    "n_folds": 3,
                },
                "logit_scale": 5.0,
                "cash_scale": 1.0,
                "topk": 8,
                "encoder_key": "patchtst",
                "mixer_key": "none",
                "algo_key": "idql",
                "alignment_tier": "mid",
                "checkpoint_path": tmp_path / "winner.pth",
            },
        ],
        runtime_mode="REAL",
        stage1_hard_filters=hard_filters,
        real_hard_filters=hard_filters,
    )

    assert len(rows) == 1
    assert rows[0]["group"] == "diffusion"
    assert rows[0]["passes_stage1_hard_filters"] is True
    assert rows[0]["checkpoint_path"].endswith("winner.pth")
