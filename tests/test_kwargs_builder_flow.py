from __future__ import annotations

from pathlib import Path

from src import train, train_impl
from src.pipeline.common import kwargs_builders as common_kwargs_builders
from src.pipeline.phase3 import config_builders as phase3_config_builders
from src.pipeline.phase3 import final_optuna_failure_helpers as phase3_final_optuna_failure_helpers
from src.pipeline.phase3 import final_optuna_state_helpers as phase3_final_optuna_state_helpers
from src.pipeline.phase3 import promotion_helpers as phase3_promotion_helpers
from src.pipeline.phase3 import trial_state_helpers as phase3_trial_state_helpers
from src.pipeline.phase3 import types as phase3_types


def test_build_training_env_kwargs_canonicalizes_training_flags() -> None:
    train_env_kwargs, random_reset_start, min_episode_steps = common_kwargs_builders._build_training_env_kwargs(
        env_kwargs={"topk": 15, "episode_end_date": "2024-01-31"},
        rl_cfg={
            "rich_info": "true",
            "train_emit_step_info": "false",
            "random_reset_start": "yes",
            "min_episode_steps": 32,
        },
        stage_name="phase3_test",
    )

    assert train_env_kwargs["rich_info"] is True
    assert train_env_kwargs["emit_step_info"] is False
    assert train_env_kwargs["random_reset_start"] is True
    assert train_env_kwargs["min_episode_steps"] == 32
    assert random_reset_start is True
    assert min_episode_steps == 32


def test_train_impl_build_training_env_kwargs_remains_wrapper(monkeypatch) -> None:
    called: dict[str, object] = {}

    def fake_builder(*, env_kwargs, rl_cfg, stage_name):
        called["env_kwargs"] = dict(env_kwargs)
        called["rl_cfg"] = dict(rl_cfg)
        called["stage_name"] = stage_name
        return {"wrapped": True}, False, None

    monkeypatch.setattr(common_kwargs_builders, "_build_training_env_kwargs", fake_builder)

    result = train_impl._build_training_env_kwargs(
        env_kwargs={"topk": 15},
        rl_cfg={"rich_info": False},
        stage_name="wrapper_stage",
    )

    assert called == {
        "env_kwargs": {"topk": 15},
        "rl_cfg": {"rich_info": False},
        "stage_name": "wrapper_stage",
    }
    assert result == ({"wrapped": True}, False, None)


def test_build_phase3_trial_runtime_configs_shapes_inputs_without_mutating_bases() -> None:
    base_env_cfg = {"lookback": 8, "use_tiny_data": True}
    base_model_cfg = {"patchtst": {"d_model": 64}}
    base_rl_cfg = {"sac": {"learning_rate": 3e-4}}
    calls: dict[str, object] = {}

    def fake_apply_structural_overrides_fn(**kwargs):
        calls.update(kwargs)
        return {"resolved_model": True, "variant": kwargs["variant"].signature}

    model_cfg, env_cfg, rl_cfg = phase3_config_builders._build_phase3_trial_runtime_configs(
        variant=train.MatrixVariant("PatchTST", "None", "EntmaxHard"),
        algorithm="sac",
        base_env_cfg=base_env_cfg,
        base_model_cfg=base_model_cfg,
        base_rl_cfg=base_rl_cfg,
        temporal_override={"patch_len": 8},
        mixer_override={},
        env_overrides={"lookback": 16, "band_weight": 0.01},
        rl_overrides={"batch_size": 64},
        apply_structural_overrides_fn=fake_apply_structural_overrides_fn,
        tiny_days=30,
        episode_start_date="2024-01-02",
        episode_end_date="2024-02-01",
    )

    assert calls["base_model_cfg"] == {"patchtst": {"d_model": 64}}
    assert model_cfg == {"resolved_model": True, "variant": "PatchTST-None-EntmaxHard"}
    assert env_cfg["lookback"] == 16
    assert env_cfg["band_weight"] == 0.01
    assert env_cfg["tiny_days"] == 30
    assert env_cfg["episode_start_date"] == "2024-01-02"
    assert env_cfg["episode_end_date"] == "2024-02-01"
    assert rl_cfg["sac"]["learning_rate"] == 3e-4
    assert rl_cfg["sac"]["batch_size"] == 64
    assert base_env_cfg == {"lookback": 8, "use_tiny_data": True}
    assert base_rl_cfg == {"sac": {"learning_rate": 3e-4}}


def test_train_public_final_optuna_spec_builder_remains_wrapper(monkeypatch) -> None:
    finalized_calls: dict[str, object] = {}

    def fake_builder(finalist, **kwargs):
        finalized_calls["finalist_id"] = finalist.finalist_id
        finalized_calls.update(kwargs)
        return [{"trial": "spec"}]

    monkeypatch.setattr(phase3_config_builders, "build_final_optuna_trial_specs", fake_builder)
    finalist = train.FinalistCandidate(
        group="diffusion",
        rank=1,
        variant=train.MatrixVariant("PatchTST", "None", "EntmaxHard"),
        algorithm="diffusion_ql",
        seed=11,
        structural_id=3,
        logit_scale=5.0,
        cash_scale=1.0,
        topk=15,
        val_sharpe=1.2,
        total_return=0.03,
        model_overrides={},
        checkpoint_path=Path("/tmp/mock.pt"),
    )

    specs = train.build_final_optuna_trial_specs(
        finalist,
        model_cfg={"patchtst": {}},
        env_cfg={"lookback": 8},
        rl_cfg={"diffusion_ql": {"batch_size": 16}},
        search_cfg={"dry_run_max_trials_per_model": 1},
        dry_run=True,
        seed=7,
    )

    assert specs == [{"trial": "spec"}]
    assert finalized_calls["finalist_id"] == finalist.finalist_id
    assert finalized_calls["dry_run"] is True
    assert finalized_calls["seed"] == 7


def test_train_impl_phase3_rl_candidates_remains_wrapper(monkeypatch) -> None:
    called: dict[str, object] = {}

    def fake_loader(auto_cfg):
        called["auto_cfg"] = dict(auto_cfg)
        return {"enabled_algorithms": ["diffusion_ql"]}

    monkeypatch.setattr(phase3_promotion_helpers, "_load_phase3_rl_candidates", fake_loader)

    result = train_impl._load_phase3_rl_candidates(
        {"rl_candidates_path": "conf/exec/rl_candidates.yaml"},
    )

    assert called == {"auto_cfg": {"rl_candidates_path": "conf/exec/rl_candidates.yaml"}}
    assert result == {"enabled_algorithms": ["diffusion_ql"]}


def test_train_impl_phase3_types_and_constants_remain_canonical_exports() -> None:
    assert train_impl.AutoIterationTrialResult is phase3_types.AutoIterationTrialResult
    assert train_impl.FinalistCandidate is phase3_types.FinalistCandidate
    assert train_impl.FinalOptunaTrialResult is phase3_types.FinalOptunaTrialResult
    assert train_impl.Phase3TrialSummary == phase3_types.Phase3TrialSummary
    assert train_impl.STRUCTURAL_ALGORITHM_OFFSETS is phase3_types.STRUCTURAL_ALGORITHM_OFFSETS
    assert (
        train_impl.PHASE3_FINAL_OPTUNA_MIN_PRUNE_FOLDS
        == phase3_types.PHASE3_FINAL_OPTUNA_MIN_PRUNE_FOLDS
    )
    assert (
        train_impl.PHASE3_FINAL_OPTUNA_HARD_FILTER_OBJECTIVE_PENALTY
        == phase3_types.PHASE3_FINAL_OPTUNA_HARD_FILTER_OBJECTIVE_PENALTY
    )


def test_train_impl_phase3_trial_state_helpers_remain_canonical_exports() -> None:
    assert train_impl._ensure_phase3_trial_state is phase3_trial_state_helpers._ensure_phase3_trial_state
    assert train_impl._update_phase3_trial_state is phase3_trial_state_helpers._update_phase3_trial_state
    assert train_impl._load_phase3_trial_summary is phase3_trial_state_helpers._load_phase3_trial_summary
    assert (
        train_impl._load_phase3_trial_state_lookup
        is phase3_trial_state_helpers._load_phase3_trial_state_lookup
    )


def test_train_impl_final_optuna_summary_normalizer_remains_canonical_export() -> None:
    assert (
        train_impl._normalize_final_optuna_trial_summary_payload
        is phase3_final_optuna_state_helpers._normalize_final_optuna_trial_summary_payload
    )


def test_train_impl_phase3_failure_classifier_wrapper_preserves_pruned_type() -> None:
    exc = train_impl._Phase3FoldPruned("pruned")

    payload = train_impl._classify_phase3_failure(exc=exc)

    assert payload["failure_type"] == "phase3_fold_pruned"
    assert payload["exception_class"] == "_Phase3FoldPruned"


def test_train_impl_final_optuna_failure_record_wrapper_remains_behaviorally_compatible(tmp_path: Path) -> None:
    finalist = train.FinalistCandidate(
        group="diffusion",
        rank=1,
        variant=train.MatrixVariant("PatchTST", "None", "EntmaxHard"),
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
    seed_dir = tmp_path / "seed_0"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "trial_state.json").write_text(
        """
{
  "status": "failed",
  "failure_stage": "stage2",
  "failure_context": {"stage": "stage2"},
  "folds": {
    "fold_1": {"status": "done"},
    "fold_2": {"status": "running"}
  }
}
""".strip(),
        encoding="utf-8",
    )

    wrapped = train_impl._phase3_build_final_optuna_failure_record(
        finalist=finalist,
        run_id="run_x",
        trial_id=1,
        optuna_trial_number=0,
        trial_dir=tmp_path / "trial_001",
        logit_scale=5.0,
        cash_scale=1.0,
        topk=15,
        lookback=8,
        rl_override={"learning_rate": 3e-4},
        temporal_override={"d_model": 128},
        mixer_override={"hidden_dim": 64},
        trial_rl_cfg={"diffusion_ql": {"batch_size": 128, "epochs": 10}},
        exc=RuntimeError("CUDA out of memory"),
        seed_index=1,
        run_seed=111,
        run_structural_id=101,
        seed_dir=seed_dir,
    )
    direct = phase3_final_optuna_failure_helpers._phase3_build_final_optuna_failure_record(
        finalist=finalist,
        run_id="run_x",
        trial_id=1,
        optuna_trial_number=0,
        trial_dir=tmp_path / "trial_001",
        logit_scale=5.0,
        cash_scale=1.0,
        topk=15,
        lookback=8,
        rl_override={"learning_rate": 3e-4},
        temporal_override={"d_model": 128},
        mixer_override={"hidden_dim": 64},
        trial_rl_cfg={"diffusion_ql": {"batch_size": 128, "epochs": 10}},
        exc=RuntimeError("CUDA out of memory"),
        seed_index=1,
        run_seed=111,
        run_structural_id=101,
        seed_dir=seed_dir,
        phase3_fold_pruned_type=train_impl._Phase3FoldPruned,
    )

    assert wrapped == direct
