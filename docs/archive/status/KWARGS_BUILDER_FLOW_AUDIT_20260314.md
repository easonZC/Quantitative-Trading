# KWARGS Builder Flow Audit

> Historical-only note:
> - this file records a cleanup-time refactor audit
> - do not treat it as the current implementation contract or current task list
> - for active guidance, start from `PIPELINE.md`, `ARCHITECTURE.md`,
>   `docs/CURRENT_CONTRACT.md`, `docs/archive/status/README.md`, and the
>   current code under `src/pipeline/`

## Scope

This audit only tracks configuration assembly, kwargs shaping, and pre-execution mutation.
It does not include training execution bodies, payload schema logic, or retention behavior.

## Mapping

| Logic type | Current location | Should stay / should move | Proposed destination |
| --- | --- | --- | --- |
| training env kwargs assembly (`rich_info`, `emit_step_info`, `random_reset_start`, `min_episode_steps`) | `src/train_impl.py::_build_training_env_kwargs` | should move | `src/pipeline/common/kwargs_builders.py` |
| Phase2 trial kwargs bundle assembly (`env_kwargs`, `train_env_base_kwargs`, `execution_topk`) | `src/pipeline/phase2/runtime_helpers.py::_build_phase2_trial_kwargs_bundle` | should stay | `src/pipeline/phase2/runtime_helpers.py` |
| execution topk resolution | `src/pipeline/phase2/runtime_helpers.py::_resolve_execution_topk` | should stay | `src/pipeline/phase2/runtime_helpers.py` |
| validation fold resolution / `k_train=15` lock | `src/pipeline/phase3/common_helpers.py` | should stay | `src/pipeline/phase3/common_helpers.py` |
| Phase3 final Optuna trial spec assembly | `src/train_impl.py::build_final_optuna_trial_specs` | should move | `src/pipeline/phase3/config_builders.py` |
| Phase3 final Optuna max-trials config resolution | `src/train_impl.py::_resolve_phase3_final_optuna_max_trials_per_model` | should move | `src/pipeline/phase3/config_builders.py` |
| Phase3 sampler / pruner construction | `src/train_impl.py::_resolve_phase3_final_optuna_sampler_and_pruner` | should move | `src/pipeline/phase3/config_builders.py` |
| Phase3 per-trial runtime config assembly (`trial_env_cfg`, `trial_model_cfg`, `trial_rl_cfg`) | inline in `src/pipeline/phase3/final_optuna.py`; one inline assembly site in `src/pipeline/phase3/auto_iteration.py` | should move | `src/pipeline/phase3/config_builders.py` |
| Phase3 fold-prune hook input shaping | inline closure in `src/pipeline/phase3/final_optuna.py` | should move | `src/pipeline/phase3/config_builders.py` |
| executor input shaping for Phase3 call kwargs | mixed between `src/pipeline/phase3/auto_iteration.py` and `src/pipeline/phase3/final_optuna.py` | partially stay | keep orchestration-local call dispatch in pipeline files; move shared config assembly into `src/pipeline/phase3/config_builders.py` |
| payload / report builder inputs | `src/pipeline/phase3/report_payloads.py`, `src/pipeline/phase3/runtime_payloads.py`, `src/pipeline/promotion_payloads.py` | should stay | existing canonical payload modules |

## Immediate Cleanup Target

The high-value cleanup area is:

1. shared env/train kwargs assembly
2. Phase3 trial config assembly
3. Phase3 sampler/pruner config ownership

The execution path should end up closer to:

`config -> builder -> pipeline -> executor`

and further away from:

`config -> train_impl -> inline kwargs mutation -> executor`
