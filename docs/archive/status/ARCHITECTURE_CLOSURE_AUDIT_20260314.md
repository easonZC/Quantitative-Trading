# Architecture Closure Audit

Date: `2026-03-14`

> Historical-only note:
> - this file is a dated architecture-audit snapshot from the cleanup window
> - do not treat it as the current architecture contract or current validation checklist
> - for active guidance, start from `ARCHITECTURE.md`, `PIPELINE.md`,
>   `docs/CURRENT_CONTRACT.md`, and `docs/archive/status/README.md`

Scope:

- Phase2 / Phase3 architecture closure only
- No new migration
- No cleanup execution
- Current verification baseline: `./.phase3-py311/bin/python -m pytest -q` -> `208 passed`

Working question:

```text
stop refactoring, start validation
```

## Section 1 - Canonical Implementation Audit

| Capability | Canonical path | Wrapper path(s) | Duplicate logic found? | Status | Notes |
| --- | --- | --- | --- | --- | --- |
| single matrix trial execution | `src/pipeline/phase2/trial_runner.py::_run_single_matrix_trial` | `src/train_impl.py::_run_single_matrix_trial`, `src/pipeline/phase2/matrix_18_sac.py::_run_matrix_trial_tasks`, `src/pipeline/phase2/trial_tasks.py::_run_matrix_trial_tasks` | No substantive second implementation found | `CLOSED` | `train_impl` is a delegation wrapper here. The remaining caveat is a compatibility fallback inside `trial_runner` that can rebuild `trial_kwargs` if callers omit the bundle. |
| `matrix_18_sac` orchestration | `src/pipeline/phase2/matrix_18_sac.py::run_matrix_18_sac` | `src/runners/phase2_matrix.py::run_matrix_18_sac`, `src/train_impl.py::run_matrix_18_sac`, `src/train.py::dispatch` | No second orchestration body found | `CLOSED` | Business logic is in pipeline. The only duplication nearby is entry dispatch, not matrix business logic. |
| execution topk helper | `src/pipeline/phase2/runtime_helpers.py::_resolve_execution_topk` | `src/train_impl.py::_resolve_execution_topk` | No | `CLOSED` | Canonical behavior is single-point and `tests/test_matrix_run.py` locks both canonical behavior and wrapper delegation. |
| `k_train = 15` lock | `src/pipeline/phase3/common_helpers.py::_assert_real_k_train_locked_to_15` | `src/train_impl.py::_assert_real_k_train_locked_to_15`; call sites in `src/pipeline/phase2/matrix_18_sac.py`, `src/pipeline/phase3/auto_iteration.py`, `src/pipeline/phase3/final_optuna.py` | No | `CLOSED` | This is now the shared enforcement point across Phase2 and Phase3. |
| validation fold aggregation | `src/pipeline/phase3/common_helpers.py::_evaluate_policy_with_validation_folds` and `src/pipeline/phase3/common_helpers.py::_build_metrics_payload_from_folds` | `src/train_impl.py::_evaluate_policy_with_validation_folds` | No | `CLOSED` | Fold aggregation logic is centralized. Execution-specific env date overrides still happen inside executors, which is expected. |
| runtime / report / payload builder | `src/pipeline/phase3/report_payloads.py`, `src/pipeline/phase3/runtime_payloads.py`, `src/pipeline/phase3/active_state_payloads.py`, `src/pipeline/promotion_payloads.py` | `src/pipeline/phase23_report_payloads.py`, `src/pipeline/phase23_runtime_payloads.py`, `src/train_impl.py::_build_phase2_baseline_promotion_report`, `src/train_impl.py::_build_phase3_active_baseline_payload`, `src/train_impl.py::_build_phase3_best_models_report` | No business-schema duplication found, but there are multiple compatibility import surfaces | `PARTIALLY_CLOSED` | Schema logic is single-point per function, but the public import surface is still layered through compatibility wrappers, especially for `phase23_*` modules and active baseline payload aliases. |

Summary:

- Phase2 canonicalization is effectively single-point for the audited core behaviors.
- The one area that is not fully clean is payload builder exposure: logic is centralized, but compatibility aliases are still active enough to count as only partially closed.

## Section 2 - Layering Audit (`runner` / `train_impl` / `pipeline`)

### runners

Current responsibility:

- thin dispatch and entry adaptation
- map runner names to callable entrypoints
- keep public CLI entry stable

Assessment:

- `src/runners/*.py` files are thin and single-purpose.
- `src/train.py` is also thin by runtime standards: load config, resolve run mode, dispatch to runner.
- No meaningful business logic is buried in `src/runners/phase2_matrix.py`, `src/runners/phase3_auto_iteration.py`, or `src/runners/phase3_final_optuna.py`.

Residual issue:

- `src/train_impl.py::main` still contains a second legacy dispatch chain.
- That means runner dispatch is stable, but not fully single-homed.

Judgment:

- runner layer is functionally thin
- dispatch surface is not fully singular

### train_impl

Current responsibility in practice:

- compatibility wrappers for migrated Phase2 / Phase4 entrypoints
- shared runtime helpers
- remaining Phase3 builders, selectors, trial executors, and pruning logic
- legacy CLI / parser / config helpers

Assessment:

- `train_impl` is not yet a pure compatibility layer.
- It still contains real business logic, not just delegation.
- The file is still large: `10088` lines.

Real business logic still living in `src/train_impl.py`:

- `_build_training_env_kwargs`
- `_evaluate_matrix_policy`
- `_run_single_structural_sb3_trial`
- `_run_single_diffusion_trial`
- `select_final_optuna_finalists`
- `build_final_optuna_trial_specs`
- `_phase3_final_optuna_fold_prune_decision`
- `_resolve_phase3_final_optuna_sampler_and_pruner`
- legacy `main` dispatch

Judgment:

- Phase2-facing entrypoints are thin
- `train_impl` overall is not thin
- it still carries a large amount of Phase3 business logic and config/build logic

### pipeline

Current responsibility in practice:

- Phase2 canonical implementation layer
- Phase3 canonical orchestration layer
- payload/report builders
- structural helper modules

Assessment:

- Phase2 pipeline is close to the target model.
- Phase3 pipeline is only partially self-contained.
- `src/pipeline/phase3/auto_iteration.py` contains `70` direct `_legacy` aliases.
- `src/pipeline/phase3/final_optuna.py` contains `75` direct `_legacy` aliases.

What still does not belong there long-term:

- heavy dependence on `train_impl` trial executors
- heavy dependence on `train_impl` selectors, sampling, pruning, and failure logic
- repeated inline assembly of per-trial `env/model/rl` override payloads inside phase-specific orchestration files

Judgment:

- pipeline is the canonical orchestration layer
- but Phase3 canonical files are still coupled to `train_impl` too heavily to call the layer fully closed

Overall layering status:

`NEARLY_CLOSED`

Reason:

- runners are thin
- Phase2 is in good shape
- the remaining closure gap is concentrated in `train_impl` and Phase3 helper ownership

## Section 3 - Refactor Yield Audit

### High-value structure changes already completed

- Phase2 `matrix_18_sac` orchestration moved to `src/pipeline/phase2/`
- single matrix trial execution moved to `src/pipeline/phase2/trial_runner.py`
- execution topk helper moved to `src/pipeline/phase2/runtime_helpers.py`
- `k_train=15` and validation fold aggregation centralized in `src/pipeline/phase3/common_helpers.py`
- Phase2 trial kwargs bundle introduced so matrix orchestration prebuilds execution kwargs
- smoke script added to validate end-to-end pipeline chain
- runs retention audit foundation added as non-destructive operational governance

### Low-value or edge-value changes now dominating

- adding more thin wrapper migrations
- further polishing compatibility comments
- adding more maintenance docs or execution drafts around retention
- re-homing already-thin adapter layers without reducing runtime risk

Current yield assessment:

- the next broad refactor step would almost certainly target deep Phase3 helpers inside `train_impl`
- that is a larger surface with higher behavioral risk than the recent Phase2 moves
- smaller remaining moves outside that area are mostly documentation or wrapper cleanup and are low-value

Conclusion:

`Refactoring should pause`

Reason:

- the broad high-value Phase2 extraction work is done
- the remaining big work is concentrated in a narrow but risky Phase3 area
- everything else now trends toward low-return cleanup

## Section 4 - Test Boundary Audit

Current evidence:

- full suite on this branch: `208 passed`
- targeted architecture/boundary subset: `75 passed`

### Tests protecting canonical behavior

- `tests/test_matrix_run.py`
  - Phase2 canonical matrix space and grid generation
  - canonical `execution_topk` behavior
  - canonical `k_train=15` lock behavior
  - canonical validation fold aggregation behavior
  - canonical matrix report / phase index output
  - canonical trial task use of the phase2 trial runner
- `tests/test_final_optuna_tuning.py`
  - finalist selection behavior
  - final Optuna trial-spec generation behavior
  - pruning and sampler/pruner behavior
- `tests/test_phase23_report_payloads.py`
  - report schema builders
- `tests/test_phase23_runtime_payloads.py`
  - runtime payload builders
- `tests/test_baseline_promotion.py`
  - baseline promotion flow and artifact lineage behavior
- `tests/test_promotion_payload_builders.py`
  - promotion payload schema builders
- `tests/test_runs_retention.py`
  - retention audit classification and reference discovery behavior

### Tests protecting wrapper delegation

- `tests/test_matrix_run.py`
  - `train_impl._resolve_execution_topk` delegates to canonical runtime helper
  - `train_impl._assert_real_k_train_locked_to_15` delegates to shared common helper
  - `train_impl._evaluate_policy_with_validation_folds` delegates to shared common helper
  - `train_impl._run_single_matrix_trial` delegates to canonical trial runner
  - `train_impl.run_matrix_18_sac` delegates to canonical pipeline orchestration

### Tests protecting retention policy / audit behavior

- `tests/test_runs_retention.py`
  - pointer discovery
  - baseline/archive/disposable classification
  - flat `runs/<run>` layout handling
  - interrupted / launch-only residue classification

### Remaining gaps

- no explicit delegation tests for `train_impl.run_structural_auto_iteration`
- no explicit delegation tests for `train_impl.run_final_optuna_tuning`
- no explicit thin-runner tests for `src.runners.phase3_*`
- no explicit test locking `src.train.dispatch` against drift from `src.train_impl.main`
- no explicit test asserting Phase2 `trial_runner` fallback bundle path remains equivalent when `trial_kwargs` is omitted

Conclusion:

`BOUNDARIES_GUARDED`

Reason:

- the dominant testing direction is boundary guarding, not structural hole patching
- there are gaps, but the current suite mainly protects established interfaces and payload schemas

## Section 5 - kwargs / builder / config Flow Audit

This is the main not-yet-closed area.

### Representative Flow A - Phase2 matrix

```text
conf/train/matrix_18_sac.yaml
-> src.train.dispatch
-> src.runners.phase2_matrix.run_matrix_18_sac
-> src.pipeline.phase2.matrix_18_sac.run_matrix_18_sac
-> _build_matrix_trial_task(...)
-> src.pipeline.phase2.runtime_helpers._build_phase2_trial_kwargs_bundle(...)
-> MatrixTrialTask.trial_kwargs
-> src.pipeline.phase2.trial_tasks._run_matrix_trial_tasks(...)
-> src.pipeline.phase2.trial_runner._run_single_matrix_trial(...)
-> src.pipeline.phase3.common_helpers._evaluate_policy_with_validation_folds(...)
-> src.pipeline.phase3.report_payloads.build_phase2_matrix_report_payload(...)
-> experiment metadata writers
```

Observations:

- `env_kwargs` and `train_env_base_kwargs` are prebuilt before trial execution.
- `trial_runner` mostly consumes structured kwargs and behaves like execution code.
- runner layer does not mutate kwargs.
- remaining caveat:
  `src/pipeline/phase2/trial_runner.py` still has a compatibility fallback that rebuilds the bundle if `trial_kwargs` is absent.
- `src/pipeline/phase2/runtime_helpers.py` still calls `src.train_impl._build_training_env_kwargs`, so one shared builder is not yet owned by a pipeline/common module.

Phase2 flow judgment:

- mostly clean
- builder chain is understandable
- one shared builder still sits in `train_impl`

### Representative Flow B - Phase3 final Optuna

```text
config
-> src.train.dispatch
-> src.runners.phase3_final_optuna.run_final_optuna_tuning
-> src.pipeline.phase3.final_optuna.run_final_optuna_tuning
-> select_final_optuna_finalists(...) in src.train_impl
-> build_final_optuna_trial_specs(...) in src.train_impl
-> inline trial_env_cfg / trial_model_cfg / trial_rl_cfg assembly in src/pipeline/phase3/final_optuna.py
-> src.train_impl._run_single_structural_sb3_trial(...) or src.train_impl._run_single_diffusion_trial(...)
-> _build_env_kwargs(...) + _build_training_env_kwargs(...)
-> fold evaluation / payload assembly
-> report and promotion builders in src/pipeline/
```

Observations:

- Phase3 does not yet have a single builder surface comparable to Phase2 trial kwargs bundling.
- `env/model/rl` overrides are still assembled inline in orchestration code.
- execution helpers in `train_impl` still perform meaningful config-to-runtime translation.
- `topk`, lookback, fold metadata, and per-trial overrides are not yet owned by one shared builder layer.

### Questions

1. Are parameters built in a single-point builder?

- Phase2: mostly yes
- Phase3: no

2. Does `trial_runner` only execute?

- Phase2 `trial_runner`: mostly yes
- it still contains a compatibility fallback bundle build, but no longer holds the main config assembly path

3. Is there repeated Phase2 / Phase3 parameter stitching?

- yes
- `env_kwargs` construction is still repeated across Phase2 and Phase3 execution paths
- `train_env_base_kwargs` logic is still centralized in `src/train_impl._build_training_env_kwargs`
- fold-specific env rewrites exist in both Phase2 and Phase3 executors

4. Do runner / train_impl / pipeline all mutate kwargs?

- runner: no material mutation found
- train_impl: yes, especially in Phase3 executors and builders
- pipeline: yes, especially in Phase3 orchestration when applying per-trial env/model/rl overrides

5. Can the current architecture be summarized as `builders = configuration`, `pipeline = execution`?

- Phase2: largely yes
- Phase3: not yet

Main conclusion:

```text
The main architecture is mostly closing,
but the kwargs / builder flow is not yet closed.
```

Status:

`PARTIALLY_CLOSED`

Reason:

- Phase2 achieved the intended shape
- Phase3 still mixes orchestration, per-trial config assembly, and `train_impl` execution helpers

## Section 6 - Final Scorecard

| Item | Score | Reason |
| --- | --- | --- |
| 1. Same business logic has single-point canonical implementation | `1` | For the audited Phase2 core behaviors, yes. Payload builders are a little alias-heavy, but business logic is mostly single-point. |
| 2. `runner` / `train_impl` are thin enough | `0` | runners are thin, but `train_impl` is still a large business-logic container, especially for Phase3. |
| 3. Recent refactor work has entered diminishing returns | `1` | yes; the next broad moves are either low-value wrapper cleanup or risky deep Phase3 extraction. |
| 4. Tests mainly guard boundaries | `1` | yes; current tests mostly protect canonical behavior, payload schemas, wrapper delegation, and retention audit rules. |
| 5. kwargs / builder / config flow is basically converged | `0` | Phase2 is close, Phase3 is not; this remains the major dirty area. |

Total: `3 / 5`

Interpretation:

`3`: partially closed, one major dirty area remains

That dirty area is:

- Phase3 kwargs / builder / execution ownership

## Section 7 - Final Recommendation

Choice:

`B`

```text
Pause broad refactor, clean only kwargs/builder flow
```

Why:

- Phase2 canonical implementation is already in the right place.
- runners are already thin enough.
- the remaining broad refactor surface is mostly Phase3 internals still owned by `train_impl`.
- that remaining area is both the highest-risk structural move and the main place where config/build/execution boundaries are still blurred.

Specific guidance:

- Do not continue broad `runner / train_impl / pipeline` migration right now.
- Do not spend time on more wrapper cleanup or further retention documentation.
- If any structural work continues, restrict it to the kwargs/builder chain:
  - move shared training-env builder ownership out of `train_impl`
  - reduce inline `trial_env_cfg / trial_model_cfg / trial_rl_cfg` assembly in Phase3 orchestration
  - tighten the rule that builders own config assembly and executors own runtime only

Smoke-run / validation guidance:

- yes, start smoke-run / validation emphasis now
- but if you choose to do one last narrow cleanup pass first, keep it strictly limited to kwargs/builder flow
- do not reopen broad wrapper migration
