**Scope**
- This document is a planning blueprint only.
- It does not execute any refactor.
- It is designed to reduce repository chaos without breaking the current Phase2 / Phase3 / Phase4 pipeline.

**Execution addendum**
- later cleanup waves completed several root-surface actions that were still
  pending at planning time:
  - `conf/release/phase3/` replaced the old release-config root
  - `archive/conf/recovery/phase3/` replaced the old recovery-config root
  - the former `docs/Lean/` duplicate mirror was removed
  - `repo_catalog/` was removed

**Read-Only Intent**
- The analysis behind this plan is read-only with respect to source, configs, artifacts, and manifests.
- The only action taken for this request is writing this report file for copy/use.

**Section 1 — Canonical Contracts Inventory**

**Canonical source-of-truth going forward**
- `src/`
  - Why preserve: this is the only intended live source code root. Future refactors should make it more modular, not dilute it with parallel code trees.
- `tests/`
  - Why preserve: this is the regression safety net for Phase2 / Phase3 / Phase4 behavior and should remain coupled to `src/`.
- `conf/data/`, `conf/env/`, `conf/model/`, `conf/train/`
  - Why preserve: these form the active config layering model and already encode the current pipeline entry contracts.
- `conf/exec/`
  - Why preserve selectively: most of this is execution policy/config and should remain canonical, but mutable runtime state currently stored here should be extracted later.
- `src/train.py`
  - Why preserve: this is the current top-level dispatch contract and should remain stable during early migration.
- `src/runners/*.py`
  - Why preserve: thin wrappers, but they are the named phase entrypoints. They are part of the external contract even if their implementation moves later.

**Canonical promoted artifact locations**
- `baseline_models/`
  - Why preserve: semantically meaningful promoted Phase 2 baseline bundle. Even if relocated later, it should remain a protected contract during early migration.
- `best_models/`
  - Why preserve: semantically meaningful promoted winner bundle for downstream Phase 4 use.
- `baseline_models/baseline_report.json`
  - Why preserve: current provenance pointer for baseline promotions.
- `best_models/best_models_report.json`
  - Why preserve: current provenance pointer for Phase 3 finalists / promoted winners.
- `runs/reports/20260312-025222/FINAL_LOCK.json`
  - Why preserve: current “locked final” report anchor.
- `runs/reports/20260312-025222/track_report.json`
  - Why preserve: current Phase 4 final bundle index and provenance bridge.

**Canonical data locations**
- `data/base/ohlcv/adj`
- `data/base/ohlcv/raw`
- `data/base/sp100_constituents_history.parquet`
- `data/base/sp100_superset_cleaned.csv`
- `data/intraday/adj`
- `data/intraday/raw`
- `data/features/macro/merged_macro_features.parquet`
- `data/benchmark/benchmark_oex.parquet`
- `data/benchmark/OEF.csv`
- `data/lean/Data/`
  - Why preserve: these appear to be the active data inputs for the current pipeline. Any migration should treat them as canonical until an explicit replacement contract exists.

**Current Phase contracts that appear stable enough to keep**
- Phase 2
  - `conf/train/matrix_18_sac_real.yaml`
  - `src/runners/phase2_matrix.py`
  - `runs/matrix/<run>/matrix_report.json`
  - `baseline_models/` promotion flow
  - Reason: this looks like the baseline sweep / promotion contract and downstream phases depend on it.
- Phase 3
  - `conf/train/structural_auto_iteration_real.yaml`
  - `conf/train/final_optuna_tuning_real.yaml`
  - `src/runners/phase3_auto_iteration.py`
  - `src/runners/phase3_final_optuna.py`
  - `best_models/` promotion flow
  - Reason: this is the main candidate-generation and finalist-promotion pipeline.
- Phase 4
  - `conf/train/phase4_lean_sanity_real.yaml`
  - `conf/train/phase4_friction_calibration_real.yaml`
  - `conf/train/phase4_four_track_lean_final_real.yaml`
  - `conf/train/phase4_production_report_real.yaml`
  - `conf/train/phase_b_paper_trading.yaml`
  - `src/runners/phase4_lean_sanity_real.py`
  - `src/runners/phase4_friction_calibration_real.py`
  - `src/runners/phase4_four_track_lean_final_real.py`
  - `src/runners/phase4_production_report_real.py`
  - Reason: these already look like the operating Phase 4 execution/reporting contract.

**Artifacts/interfaces to protect during refactor**
- `run_manifest.json`
- `matrix_report.json`
- `final_optuna_report.json`
- `track_report.json`
- `tracking_metrics.json`
- `weights_bridge.csv`
- `local_ledger.csv`
- `lean_ledger.csv`
- `production_report.json`
- `phase_b_paper_trading_report.json`
  - Why preserve: these appear repeatedly across runs and likely act as implicit schema contracts for downstream analysis and validation.

**Items that are canonical for now but should be re-homed later**
- `baseline_models/`
- `best_models/`
- `runs/reports/.../FINAL_LOCK.json`
- `conf/exec/baseline_report_phase3_active.json`
  - Reason: these are operationally important now, but semantically they belong under an explicit artifacts/promoted/state model later.

**Section 2 — Proposed Target Repository Model**

**Target semantic layers**
- `source/config`
  - Live code and static configuration only.
  - No generated code.
  - No mutable runtime state.
- `experiments`
  - Ephemeral runs, sweeps, temporary diagnostics, logs, caches.
  - Safe to accumulate, prune, archive, or move without changing code semantics.
- `artifacts/promoted`
  - Official promoted outputs that downstream phases consume.
  - Baselines, winners, final reports, and canonical manifests.
- `analysis`
  - Durable human-facing analysis products that are not raw runs.
  - Regime diagnostics, sensitivity summaries, comparison tables, charts.
- `archive`
  - Historical leftovers, old backups, one-off scripts, deprecated configs, stale manifests, frozen snapshots.
- `vendor`
  - External dependency trees such as LEAN.

**Target model for this repo specifically**
- Keep `src/`, `tests/`, and most of `conf/` as the live development layer.
- Introduce a clear distinction between:
  - temporary run outputs
  - promoted model/report bundles
  - archival material
  - vendored engine code
- Treat Phase 2 / 3 / 4 as logical namespaces under experiments, not as mixed directory folklore.
- Keep timestamps, but pair them with semantic labels and machine-readable metadata.

**Suggested example target tree**

```text
repo/
├── src/
├── tests/
├── conf/
│   ├── data/
│   ├── env/
│   ├── exec/
│   ├── model/
│   └── train/
├── data/
│   ├── base/
│   ├── intraday/
│   ├── features/
│   ├── benchmark/
│   └── lean_runtime/
├── experiments/
│   ├── phase2/
│   │   ├── runs/
│   │   ├── sweeps/
│   │   └── logs/
│   ├── phase3/
│   │   ├── auto_iteration/
│   │   ├── final_optuna/
│   │   ├── sensitivity/
│   │   └── logs/
│   ├── phase4/
│   │   ├── sanity/
│   │   ├── friction/
│   │   ├── four_track/
│   │   ├── paper/
│   │   ├── reports/
│   │   └── logs/
│   ├── analysis/
│   ├── cache/
│   └── tmp/
├── artifacts/
│   ├── promoted/
│   │   ├── baseline_models/
│   │   ├── best_models/
│   │   ├── final_reports/
│   │   └── manifests/
│   └── state/
├── archive/
│   ├── backups/
│   ├── historical_runs/
│   ├── stale_configs/
│   ├── old_scripts/
│   └── old_docs/
├── vendor/
│   └── lean/
└── docs/
```

**Practical principle**
- Early migration should preserve current paths with compatibility support.
- The target model is about making semantics explicit, not just moving folders around.

**Section 3 — Migration Phases**

**Phase A — low-risk cleanup**

**Goals**
- Define canonical vs ephemeral vs archival classes.
- Reduce search ambiguity.
- Freeze unstable areas before moving anything important.

**Affects**
- Documentation only at first.
- Future implementation would touch path conventions, ignore/search policy, script classification, and inventory manifests.

**Types of changes in this phase**
- Create a written repository contract stating:
  - live source paths
  - live config paths
  - promoted artifact paths
  - ephemeral experiment paths
  - archive-only paths
- Mark dangerous directories for agents:
  - former `docs/Lean/` duplicate mirror
  - `data/backups/`
  - generated `.py` under `runs/`
  - `.phase3-py311/`
- Classify `scripts/` into:
  - pipeline entrypoints
  - maintenance utilities
  - one-off experiments
- Define a manifest/schema policy for promoted artifacts and final reports.

**Why first**
- It creates a safe contract before any real file movement.
- It reduces the chance of breaking the live pipeline by premature cleanup.

**Must not be touched yet**
- `src/train.py`
- `src/runners/*.py`
- promoted artifact JSON schemas
- active phase config includes
- current report bundle structure

**Phase B — artifact separation**

**Goals**
- Separate promoted artifacts from ephemeral runs.
- Separate logs/cache/tmp from experiment results.
- Remove mutable runtime state from config space.

**Affects**
- `runs/`
- `baseline_models/`
- `best_models/`
- `logs/`
- `runs/logs/`
- `runs/launcher_logs/`
- `runs/cache/`
- `runs/tmp/`
- `conf/exec/baseline_report_phase3_active.json`

**Types of changes in this phase**
- Introduce a dedicated promoted-artifact root.
- Introduce explicit experiment roots per phase/use-case.
- Introduce explicit cache/log/tmp roots.
- Replace config-space runtime state with a separate artifacts/state area.
- Add compatibility manifests or pointer files so current consumers do not break immediately.

**Why second**
- Path semantics need to be fixed before source modularization, otherwise code splits will bake in bad layout assumptions.

**Must not be touched yet**
- deep internal runner behavior
- `train_impl.py` logic
- active report schemas
- active ledger generation logic

**Phase C — source modularization**

**Goals**
- Decompose `src/train_impl.py`.
- Reduce hidden cross-phase coupling.
- Make entrypoints and module ownership clearer.

**Affects**
- `src/train_impl.py`
- `src/runners/`
- possibly new subpackages under `src/`

**Types of changes in this phase**
- Move orchestration logic into phase-oriented modules.
- Extract shared services: config loading, manifest IO, report building, LEAN bridge helpers, artifact promotion, runtime state management.
- Keep `src/train.py` and runner names stable as compatibility wrappers.

**Why third**
- Once path semantics and artifact contracts are explicit, code can be split safely against stable boundaries.

**Must not be touched yet**
- final archival cleanup
- vendor relocation
- historical run pruning

**Phase D — archive/vendor cleanup**

**Goals**
- Resolve LEAN duplication.
- Move historical leftovers out of live namespaces.
- Reduce agent search noise permanently.

**Affects**
- `Lean/`
- former `docs/Lean/`
- `data/backups/`
- `backups/`
- stale resume configs
- old/debug scripts
- generated replay algorithms retained for history

**Types of changes in this phase**
- Consolidate vendored LEAN under one explicit vendor contract.
- Archive or freeze duplicate LEAN copies.
- Re-home `data/backups/` content into an archive namespace.
- Reclassify stale scripts/configs as historical.

**Why last**
- Vendor/archive work is structurally valuable but operationally less urgent than stabilizing live contracts and path semantics.
- Doing this too early risks breaking implicit references before compatibility layers exist.

**Must not be touched yet**
- active LEAN integration paths until replacement pointers are verified
- currently referenced report/manifests

**Section 4 — Safe Ordering / Dependency Graph**

**What must happen first**
- First define canonical contracts.
  - Reason: later movement is unsafe unless the team agrees what is “live” versus “historical”.
- Then define artifact classes and naming rules.
  - Reason: `runs/` cannot be cleaned safely until promoted vs ephemeral vs archive boundaries are explicit.
- Then separate mutable runtime state from static config.
  - Reason: if config files keep acting as runtime state containers, path cleanup will stay brittle.

**Dependency order**
1. Contract inventory and freeze list
2. Promoted artifact model definition
3. Experiment/log/cache/tmp separation plan
4. Compatibility pointer policy
5. Runtime-state extraction from `conf/`
6. Path migration for artifacts
7. Search-noise reduction and agent safety measures
8. `train_impl.py` modularization
9. Archive and vendor cleanup

**Specific dependencies**
- `train_impl.py` splitting should happen after artifact contract definition.
  - Otherwise new modules will still encode today’s mixed `runs/` assumptions.
- `runs/` migration should happen after promoted artifact conventions are defined.
  - Otherwise “winner” and “final report” semantics remain ambiguous.
- duplicate-LEAN-tree cleanup (`Lean/` vs the former `docs/Lean/` mirror)
  should happen after active LEAN references are inventoried.
  - This was later resolved at the active-contract surface by removing the
    duplicate mirror after the LEAN-root audit.
- Moving mutable runtime state out of `conf/` should happen before broad path cleanup.
  - Because config should become static before other layers are reorganized.
- Archive cleanup should happen after compatibility shims exist.
  - Historical paths may still be referenced in manifests or scripts.

**Practical answer to “what must happen first so later cleanup does not break the pipeline?”**
- First lock the live contracts.
- Second define where promoted artifacts and runtime state belong.
- Third introduce path compatibility.
- Only then start moving internals or splitting source files.

**Section 5 — P0 Migration Tasks**

**P0-1 Define a promoted artifact root**
- Why P0: baseline and winner bundles are central to downstream phases, but they currently live as ad hoc top-level directories.
- Expected benefit: clearer provenance, easier downstream consumption, easier audits.
- Expected risk: medium, because downstream configs and reports currently point to existing paths.
- Compatibility likely needed: yes, likely via pointer files or retained legacy paths during transition.

**P0-2 Define and separate ephemeral experiment outputs**
- Why P0: `runs/` currently mixes everything.
- Expected benefit: better human navigation, safer cleanup, cleaner agent search.
- Expected risk: medium, because many scripts/manifests implicitly rely on current layout.
- Compatibility likely needed: yes.

**P0-3 Move mutable runtime state out of `conf/` semantically**
- Why P0: static config and mutable state are currently mixed.
- Expected benefit: config layer becomes trustworthy and reproducible.
- Expected risk: medium, because anything reading `conf/exec/baseline_report_phase3_active.json` must be redirected.
- Compatibility likely needed: yes.

**P0-4 Resolve LEAN tree ambiguity at the contract level**
- Why P0: `Lean/` vs the former `docs/Lean/` duplicate mirror is a severe
  agent/search hazard.
- Expected benefit: fewer wrong references, lower accidental edits/search hits.
- Expected risk: low to medium if handled as staged vendor/archive classification before actual relocation.
- Compatibility likely needed: likely not initially if done as documentation +
  freeze. Later execution removed the duplicate mirror instead of relocating it.

**P0-5 Classify one-off scripts and generated code as non-source**
- Why P0: generated `.py` under `runs/` and debug scripts under `data/backups/` are easy to mistake for real entrypoints.
- Expected benefit: major agent safety improvement with minimal pipeline risk.
- Expected risk: low.
- Compatibility likely needed: usually no, if handled as classification/documentation first.

**P0-6 Define a naming convention for runs and reports**
- Why P0: timestamp-only naming makes lineage inspection poor.
- Expected benefit: faster human lookup, less manifest spelunking, better automation.
- Expected risk: low if applied prospectively before retroactive cleanup.
- Compatibility likely needed: no for new runs, yes if retrofitting old runs.

**Section 6 — `train_impl.py` Refactor Plan**

**Current responsibility clusters inside `src/train_impl.py`**
- CLI/config loading helpers
- run mode / environment resolution
- phase runner orchestration
- model/trial selection logic
- training loops
- evaluation logic
- dataset / alignment plumbing
- artifact promotion / manifest writing
- LEAN replay and sanity utilities
- friction calibration
- four-track/final report generation
- paper-trading workflow

**Suggested split strategy**
- Preserve `src/train.py` as the public dispatcher.
- Preserve current runner names in `src/runners/`.
- Gradually hollow out `src/train_impl.py` into phase and service modules.

**Suggested future module boundaries**
- `src/pipeline/config/`
  - config loading
  - include resolution
  - run mode validation
- `src/pipeline/artifacts/`
  - manifest IO
  - promoted artifact registration
  - path resolution
  - runtime state persistence
- `src/pipeline/phase2/`
  - matrix sweep orchestration
  - baseline extraction/promotion
- `src/pipeline/phase3/`
  - structural auto-iteration
  - final optuna tuning
  - finalist selection/promotion
- `src/pipeline/phase4/`
  - lean sanity
  - friction calibration
  - four-track final replay
  - production report
  - paper trading
- `src/pipeline/lean/`
  - LEAN bridge helpers
  - launcher integration
  - replay algorithm generation
- `src/pipeline/reporting/`
  - report assembly
  - ledger export
  - tracking metrics

**Which parts should likely move first**
- First extract non-phase-specific utilities:
  - config/load helpers
  - manifest helpers
  - artifact registration helpers
  - shared path helpers
- Second extract Phase 4 reporting/replay helpers.
  - Reason: they appear operationally cohesive and likely have clearer boundaries.
- Third extract Phase 2 and Phase 3 orchestration into separate modules.
- Leave the top-level wrapper functions in `src/train_impl.py` temporarily as pass-through shims.

**Compatibility layers likely needed**
- Keep `src/train_impl.py` exporting current function names during transition.
- Keep `src/runners/*.py` unchanged initially.
- Avoid changing `runner:` names in configs until module boundaries are complete.

**What should not happen first**
- Do not start by splitting training loops and report generation simultaneously.
- Do not rename public runner functions early.
- Do not couple source modularization with large path migrations in the same pass.

**Section 7 — Runs / Artifacts Strategy**

**Future strategy by artifact type**
- Temporary experiment runs
  - Store under phase-scoped experiment roots.
  - Treat as ephemeral workspace output.
- Promoted artifacts
  - Store under a dedicated promoted root with stable names and manifest pointers.
- Final reports
  - Treat as promoted artifacts, not generic runs.
- Sensitivity studies
  - Store under a dedicated experiments/sensitivity area, not mixed with final reports.
- Caches
  - Store under a dedicated cache root, never mixed with run bundles.
- Logs
  - Store under a dedicated logs root, ideally phase-scoped.
- Archived history
  - Move old runs/backups/resume configs to archive once no live pipeline depends on them.

**Why timestamp-only naming is insufficient**
- It does not encode phase, purpose, model family, or status.
- It forces humans and agents to inspect manifests before they know what a directory means.
- It encourages stale historical configs bound to exact timestamps.

**Recommended naming convention**
- Keep timestamps, but append semantic labels.
- Suggested pattern:
  - `<phase>_<workflow>_<family-or-purpose>_<yyyymmdd-hhmmss>`
- Examples:
  - `phase3_auto_iteration_diffusion_20260308-120421`
  - `phase4_report_final_four_track_20260312-025222`
  - `phase4_sensitivity_exec_grid_20260312-051335`

**Recommended metadata convention**
- Every run/report/promoted bundle should expose a small manifest with:
  - `phase`
  - `workflow`
  - `status` (`ephemeral`, `promoted`, `archived`)
  - `source_run`
  - `source_config`
  - `created_at`
  - `model_family`
  - `algorithm`
  - `benchmark`
  - `legacy_path` if migrated

**Recommendation on timestamps**
- Timestamps should remain.
- They should be augmented, not replaced.
- Timestamp + semantic label is the best balance for traceability and chronology.

**Section 8 — Agent Safety Improvements**

**Highest-value structural improvements for agent reliability**
- Eliminate duplicate live-looking code trees.
  - Main target: `Lean/` vs the former duplicate LEAN mirror.
- Isolate generated Python away from source search paths.
  - Main target: `runs/reports/.../phase4_weights_replay_algorithm.py`
  - Main target: generated analysis scripts under `runs/analysis/...`
- Make promoted artifact roots explicit.
  - So agents do not infer winners by scanning random `runs/` directories.
- Separate one-off scripts from official pipeline entrypoints.
- Reduce log/cache/tmp clutter under `runs/`.
- Keep archive content out of live namespaces like `data/` and `docs/`.
- Make runtime state explicit and non-config.

**Most dangerous current paths**
- former `docs/Lean/` duplicate mirror path in historical docs
- `runs/reports/.../phase4_weights_replay_algorithm.py`
- `runs/sensitivity/.../phase4_weights_replay_algorithm.py`
- `data/backups/scripts_backup/`
- `data/backups/Other_backup/`
- `.phase3-py311/`
- `logs/` vs `runs/logs/` vs `runs/launcher_logs/`
- `conf/train/*resume*.yaml`
- `conf/exec/baseline_report_phase3_active.json`

**Practical agent-safety policies to adopt later**
- Search defaults should prioritize `src/`, `conf/`, `tests/`, `docs/*.md`.
- Search defaults should de-prioritize or exclude:
  - `runs/`
  - `archive/`
  - `.phase*`
  - `vendor/`
  - generated code directories
- Official entrypoints should be documented in one short index file.

**Section 9 — “Do Not Break” List**

**Do not casually change during the first real refactor pass**
- `src/train.py`
- current `runner:` names in active configs
- `src/runners/*.py` filenames and exported function names
- config include structure in active phase configs
- `baseline_models/baseline_report.json`
- `best_models/best_models_report.json`
- current `track_report.json` schema
- current ledger filenames:
  - `local_ledger.csv`
  - `lean_ledger.csv`
  - `weights_bridge.csv`
  - `tracking_metrics.json`
- `runs/reports/20260312-025222/FINAL_LOCK.json`
- canonical data files:
  - `data/features/macro/merged_macro_features.parquet`
  - `data/benchmark/benchmark_oex.parquet`
  - `data/base/sp100_constituents_history.parquet`
  - active `data/base/ohlcv/*`
  - active `data/intraday/*`
- active LEAN integration path assumptions until explicitly replaced
- Phase 2 / 3 / 4 report/manifests that current analysis already depends on

**Operational safety checklist**
- Do not combine path migration and source refactor in one pass.
- Do not rename promoted artifacts before compatibility pointers exist.
- Do not archive historical runs until active manifests no longer point to them.
- Do not touch current final locked report bundles without a replacement provenance chain.

**Section 10 — Implementation Roadmap (Planning Only)**

1. Write a canonical repository contract doc for live vs ephemeral vs archive paths — establish shared semantics — `P0` — low
2. Define the official phase entrypoint index (`train.py`, active configs, runner names) — reduce ambiguity — `P0` — low
3. Define the promoted artifact model for baselines, winners, and final reports — stabilize downstream lineage — `P0` — medium
4. Define a future experiment directory taxonomy for runs/logs/cache/tmp/sensitivity — clean `runs/` semantics — `P0` — medium
5. Define a runtime-state location outside `conf/` and mark current state files as legacy — unmix config and state — `P0` — medium
6. Define a semantic run naming convention with timestamp suffixes — improve traceability — `P0` — low
7. Classify `scripts/` into pipeline, maintenance, and one-off groups — reduce agent confusion — `P0` — low
8. Freeze duplicate LEAN tree handling and designate the single intended vendor root — reduce wrong references — `P0` — medium
9. Define archive policy for `data/backups/`, `backups/`, stale resume configs, and generated replay code — reduce live-namespace pollution — `P1` — medium
10. Introduce a compatibility strategy for legacy paths and manifests — allow safe migration — `P1` — medium
11. Separate promoted artifacts from ephemeral experiment outputs — improve auditability — `P1` — medium
12. Separate logs/cache/tmp from run bundles — improve workspace hygiene — `P1` — medium
13. Extract shared config/artifact utilities out of `src/train_impl.py` — prepare modularization — `P1` — medium
14. Split Phase 4 orchestration/reporting out of `src/train_impl.py` behind compatibility wrappers — reduce monolith risk — `P2` — high
15. Split Phase 2 / Phase 3 orchestration into dedicated modules and retire remaining monolith internals — complete modularization — `P2` — high

**Recommended First Migration Wave**
- Define canonical contracts and freeze list.
- Define promoted artifact model and naming convention.
- Classify `runs/` into experiments/logs/cache/tmp/sensitivity/promoted semantics.
- Mark `conf/exec/baseline_report_phase3_active.json` as legacy runtime state and plan its relocation.
- Classify dangerous paths for agent tooling:
  - former `docs/Lean/` duplicate mirror path in historical docs
  - `data/backups/`
  - generated `.py` under `runs/`
  - `.phase3-py311/`
- Classify `scripts/` into official vs one-off.

**Why this first wave**
- Highest value, lowest operational risk.
- Improves readability and agent safety immediately without touching core logic.

**Recommended Second Migration Wave**
- Introduce explicit promoted-artifact root and compatibility pointers.
- Separate `runs/` into clearer phase/workflow namespaces.
- Separate logs/cache/tmp out of experiment bundles.
- Re-home runtime state out of `conf/`.
- Start archive migration plan for `data/backups/`, `backups/`, stale configs, and duplicate LEAN content.

**Why this second wave**
- Medium-risk structural work that depends on the contract definitions from wave one.

**Recommended Third Migration Wave**
- Decompose `src/train_impl.py`.
- Extract shared services first, then Phase 4 modules, then Phase 2 / Phase 3 modules.
- Retain wrapper compatibility in `src/train_impl.py` and `src/runners/` until all configs/tests are stable.
- Finish vendor/archive cleanup only after source and artifact contracts are stable.

**Why this third wave**
- Deep refactors should only happen after path semantics and live contracts are explicit.

**Bottom Line**
- The safest strategy is:
  - first define and freeze live contracts
  - second separate artifacts/state/workspace by semantics
  - third split the monolith
  - last clean archive/vendor leftovers
- This ordering minimizes pipeline risk while still delivering real improvements in readability, traceability, and agent safety.
