from __future__ import annotations

from types import SimpleNamespace

from src.pipeline.phase23_report_payloads import (
    build_phase2_matrix_best_overall_payload,
    build_phase2_matrix_leaderboard_row_payload,
    build_phase3_auto_iteration_best_overall_payload,
    build_phase3_auto_iteration_champion_row_payload,
    build_phase2_matrix_report_payload,
    build_phase3_auto_iteration_report_payload,
    build_phase3_champion_report_payload,
    build_phase3_auto_iteration_trial_row_payload,
    build_phase3_final_optuna_best_overall_payload,
    build_phase3_final_optuna_finalist_row_payload,
    build_phase3_final_optuna_report_payload,
    build_phase3_final_optuna_trial_row_payload,
)


def test_build_phase2_matrix_row_payloads_smoke() -> None:
    item = SimpleNamespace(
        variant=SimpleNamespace(signature="TCN-DeepSets-EntmaxHard"),
        seed=11,
        logit_scale=5.0,
        cash_scale=1.0,
        val_sharpe=1.2,
        total_return=0.1,
        metrics_by_fold=[{"fold_id": "f1"}],
        metrics_agg={"val_sharpe_mean": 1.2},
        val_score=-1.2,
        deploy_trained=True,
    )

    row = build_phase2_matrix_leaderboard_row_payload(item=item, checkpoint_path="/tmp/model.pth")
    best = build_phase2_matrix_best_overall_payload(item=item, checkpoint_path="/tmp/model.pth")

    assert row["variant"] == "TCN-DeepSets-EntmaxHard"
    assert row["deploy_trained"] is True
    assert best["checkpoint_path"] == "/tmp/model.pth"


def test_build_phase2_matrix_report_payload_smoke() -> None:
    payload = build_phase2_matrix_report_payload(
        manifest={"run_id": "phase2_run"},
        dry_run=False,
        report_runtime={"generated_at_utc": "2026-03-13T00:00:00+00:00"},
        alignment_registry_path="conf/model_registry.yaml",
        n_variants=18,
        n_trials=36,
        n_trials_total=40,
        n_trials_pilot=4,
        n_trials_matrix_stage=32,
        cv_folds_path="runs/cv/folds.json",
        validation_folds=[{"fold_id": "fold_1"}],
        seeds=[11, 12],
        logit_scales=[5.0],
        cash_scales=[1.0],
        planned_trials=36,
        executed_trials=36,
        executed_trials_total=40,
        executed_trials_pilot=4,
        executed_trials_matrix_stage=32,
        parallel_trials=4,
        parallel_trials_pilot=2,
        parallel_trials_matrix=4,
        parallel_trials_full_grid=8,
        phase2_deploy_train_enabled=True,
        reduction_enabled=True,
        reduction_details={"pilot_keep": 18},
        phase2_search_profile={"name": "default"},
        best_overall={"variant": "TCN-DeepSets-EntmaxHard", "val_sharpe": 1.2},
        leaderboard=[{"variant": "TCN-DeepSets-EntmaxHard"}],
    )

    assert payload["trial_grid"]["parallel_trials"] == 4
    assert payload["phase2_structure"]["mode"] == "two_stage_reduction"
    assert payload["best_overall"]["variant"] == "TCN-DeepSets-EntmaxHard"


def test_build_phase3_auto_iteration_row_payloads_smoke() -> None:
    item = SimpleNamespace(
        variant=SimpleNamespace(signature="PatchTST-None-EntmaxHard"),
        algorithm="diffusion_ql",
        seed=21,
        structural_id=7,
        logit_scale=10.0,
        cash_scale=1.0,
        topk=8,
        val_sharpe=1.5,
        total_return=0.12,
        metrics_by_fold=[{"fold_id": "f1"}],
        metrics_agg={"val_sharpe_mean": 1.5},
        val_score=-1.5,
        model_overrides={"temporal": {"d_model": 64}},
    )

    trial = build_phase3_auto_iteration_trial_row_payload(item=item, checkpoint_path="/tmp/a.pth")
    champion = build_phase3_auto_iteration_champion_row_payload(
        item=item,
        group="diffusion",
        checkpoint_path="/tmp/a.pth",
    )
    best = build_phase3_auto_iteration_best_overall_payload(
        item=item,
        checkpoint_path="/tmp/a.pth",
    )

    assert trial["algorithm"] == "diffusion_ql"
    assert trial["model_overrides"]["temporal"]["d_model"] == 64
    assert champion["group"] == "diffusion"
    assert best["structural_id"] == 7


def test_build_phase3_champion_report_payload_smoke() -> None:
    payload = build_phase3_champion_report_payload(
        manifest={"run_id": "phase3_auto"},
        dry_run=False,
        run_mode="REAL",
        real_mode_enabled=True,
        formal_promotion_enabled=True,
        report_runtime={"generated_at_utc": "2026-03-13T00:00:00+00:00"},
        alignment_registry_path="conf/model_registry.yaml",
        phase3_scale_handoff={"logit_scale": 5.0},
        champions={"diffusion": [{"variant": "PatchTST-None-EntmaxHard"}], "non_diffusion": []},
        promotion_meta={"enabled": True},
        tentative_champions={"diffusion": [], "non_diffusion": []},
    )

    assert payload["run_mode"] == "REAL"
    assert payload["champions"]["diffusion"][0]["variant"] == "PatchTST-None-EntmaxHard"
    assert payload["promotion_meta"]["enabled"] is True


def test_build_phase3_auto_iteration_report_payload_smoke() -> None:
    payload = build_phase3_auto_iteration_report_payload(
        manifest={"run_id": "phase3_auto"},
        dry_run=False,
        run_mode="REAL",
        real_mode_enabled=True,
        formal_promotion_enabled=True,
        report_runtime={"generated_at_utc": "2026-03-13T00:00:00+00:00"},
        alignment_registry_path="conf/model_registry.yaml",
        source_baseline_report="baseline_models/baseline_report.json",
        cv_folds_path="runs/cv/folds.json",
        validation_folds=[{"fold_id": "fold_1"}],
        selected_baselines=[{"variant": "TCN-DeepSets-EntmaxHard"}],
        structural_specs_manifest_path="runs/auto/specs.json",
        trial_registry_path="runs/auto/trial_registry.json",
        phase3_scale_handoff={"logit_scale": 5.0},
        trial_parallel_sb3=2,
        trial_parallel_diffusion=1,
        rl_candidates_config_path="conf/exec/rl_candidates.yaml",
        rl_candidates_enabled_statuses=["enabled"],
        rl_candidates_diffusion_candidates=["diffusion_ql"],
        rl_candidates_non_diffusion_candidates=["sac"],
        top_k_diffusion=2,
        top_k_non_diffusion=2,
        stage1_hard_filters={"min_total_return": 0.0},
        real_hard_filters={"min_total_return": 0.0},
        soft_score={"formula": "score"},
        ranking_direction="desc",
        algorithms=["diffusion_ql", "sac"],
        scale_probe={"best_scale": 5.0},
        n_scale_probe_trials=8,
        n_trials=12,
        best_overall={"variant": "PatchTST-None-EntmaxHard", "algorithm": "diffusion_ql"},
        champions={"diffusion": [{"variant": "PatchTST-None-EntmaxHard"}], "non_diffusion": []},
        tentative_champions={"diffusion": [], "non_diffusion": []},
        promotion_meta={"enabled": True},
        trials=[{"variant": "PatchTST-None-EntmaxHard"}],
    )

    assert payload["trial_parallel"]["sb3"] == 2
    assert payload["selection_rule"]["top_k_diffusion"] == 2
    assert payload["rl_candidates"]["diffusion_candidates"] == ["diffusion_ql"]


def test_build_phase3_final_optuna_row_payloads_smoke() -> None:
    variant = SimpleNamespace(signature="PatchTST-None-EntmaxHard")
    finalist = SimpleNamespace(
        finalist_id="f1",
        group="diffusion",
        rank=1,
        variant=variant,
        algorithm="diffusion_ql",
        seed=11,
        structural_id=5,
        val_sharpe=1.6,
        total_return=0.14,
        metrics_by_fold=[{"fold_id": "f1"}],
        metrics_agg={"val_sharpe_mean": 1.6},
        val_score=-1.6,
    )
    item = SimpleNamespace(
        finalist=finalist,
        trial_id=33,
        seed=41,
        logit_scale=15.0,
        cash_scale=1.0,
        topk=8,
        lookback=20,
        band_weight=0.3,
        band_notional=1000.0,
        min_trade_notional=50.0,
        min_weight=0.01,
        rl_overrides={"lr": 1e-4},
        temporal_override={"patch_len": 16},
        mixer_override={"hidden_dim": 64},
        val_sharpe=1.8,
        total_return=0.2,
        metrics_by_fold=[{"fold_id": "f1"}],
        metrics_agg={"val_sharpe_mean": 1.8},
        val_score=-1.8,
    )

    trial = build_phase3_final_optuna_trial_row_payload(
        item=item,
        checkpoint_path="/tmp/final.pth",
        scale_source="phase3_probe",
        default_scale_center={"logit_scale": 5.0, "cash_scale": 1.0},
    )
    finalist_row = build_phase3_final_optuna_finalist_row_payload(
        finalist=finalist,
        source_checkpoint_path="/tmp/source.pth",
    )
    best = build_phase3_final_optuna_best_overall_payload(
        item=item,
        checkpoint_path="/tmp/final.pth",
    )

    assert trial["finalist_id"] == "f1"
    assert trial["default_scale_center"]["logit_scale"] == 5.0
    assert finalist_row["group_rank"] == 1
    assert best["trial_id"] == 33


def test_build_phase3_final_optuna_report_payload_smoke() -> None:
    payload = build_phase3_final_optuna_report_payload(
        manifest={"run_id": "phase3_final"},
        dry_run=False,
        run_mode="REAL",
        real_mode_enabled=True,
        formal_promotion_enabled=True,
        report_runtime={"generated_at_utc": "2026-03-13T00:00:00+00:00"},
        alignment_registry_path="conf/model_registry.yaml",
        source_auto_iteration_report="runs/auto_iteration/report.json",
        trial_registry_path="runs/final_optuna/trial_registry.json",
        phase3_scale_handoff={"logit_scale": 5.0},
        trial_parallel_sb3=2,
        trial_parallel_diffusion=1,
        cv_folds_path="runs/cv/folds.json",
        validation_folds=[{"fold_id": "fold_1"}],
        top_k_diffusion=2,
        top_k_non_diffusion=2,
        hard_filters={"min_total_return": 0.0},
        soft_score={"formula": "score"},
        ranking_direction="desc",
        roster_config_path="conf/exec/rl_candidates.yaml",
        enabled_diffusion=["diffusion_ql"],
        enabled_non_diffusion=["sac"],
        phase3_1_logit_scale=5.0,
        phase3_1_cash_scale=1.0,
        scale_source="phase3_probe",
        use_real_optuna=True,
        optuna_pruner="hyperband",
        scale_range_ratio=0.2,
        objective_formula="val_score = -(mean(val_sharpe_by_seed) - 0.100000 * std(val_sharpe_by_seed)) + hard_filter_failure_penalty",
        aggregate_method="mean",
        aggregate_std_penalty=0.1,
        hard_filter_failure_penalty=1_000_000.0,
        n_seed_aggregate=3,
        min_prune_folds=2,
        hard_filter_min_total_return=0.0,
        hard_filter_max_drawdown_limit=0.3,
        hard_filter_max_turnover_limit=0.8,
        final_optuna_fold_prune_counts={"f1": {"total": 1}},
        total_fold_prune_counts={"total": 1},
        finalists=[{"finalist_id": "f1"}],
        n_trials=6,
        best_overall={"finalist_id": "f1", "algorithm": "diffusion_ql"},
        best_by_finalist=[{"finalist_id": "f1"}],
        trials=[{"trial_id": 1}],
    )

    assert payload["selection_rule"]["enabled_diffusion"] == ["diffusion_ql"]
    assert payload["phase3_1_scale_probe_winner"]["cash_scale"] == 1.0
    assert payload["optuna"]["fold_pruning"]["hard_gate"]["max_drawdown"] == 0.3
