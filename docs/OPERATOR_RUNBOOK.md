# Operator Runbook

This document is the shortest practical handbook for day-to-day repository operation.

Use it when the task is:

- inspect the current active lineage
- inspect promoted checkpoints and their sidecars
- run audits before a push
- repair tracked metadata / control-plane drift
- review Phase 4 promotion-chain integrity
- review run-retention candidates without retraining

Do not use this document as the primary source for:

- architectural rationale
- full model-registry semantics
- unattended Codex loop automation

For those, prefer:

- `../ARCHITECTURE.md`
- `MODEL_ZOO.md`
- `ALIGNMENT.md`
- `LEAN_GUIDE.md`
- `PHASE4_CALIBRATION_PLAYBOOK.md`
- `CODEX_AUTOPILOT_RUNBOOK.md`

## Operating Assumptions

This runbook assumes the task is operational rather than training-heavy.

Typical examples:

- GPU is unavailable or intentionally not being used
- existing Phase 2 / 3 / 4 outputs already exist
- the goal is inspection, verification, docs, metadata normalization, or retention review

## First Five Minutes

If you just opened the repo and need to establish current state quickly:

1. Read `../README.md`
2. Read `../PIPELINE.md`
3. Read `../ARTIFACTS.md`
4. Run:

```bash
./.phase3-py311/bin/python scripts/maintenance/audit_preflight.py --fail-on-errors
```

5. Inspect the active promoted surface:

```bash
./.phase3-py311/bin/python scripts/maintenance/inspect_model_artifacts.py --kind all
```

That gives you:

- the active phase order
- the current control-plane state
- whether docs / live state / legacy surface drift exists
- which promoted checkpoints are currently active and where their lineage lives

## Daily Task Routes

### Route A: inspect the current active lineage

Start from these canonical small-state surfaces:

- `../artifacts/promoted/`
- `../runtime/state/phase3/`
- `../experiments/phase2/CURRENT.json`
- `../experiments/phase3/CURRENT.json`
- `../experiments/phase4/CURRENT.json`

Supporting reports:

- `../baseline_models/baseline_report.json`
- `../best_models/best_models_report.json`

Use this command first:

```bash
./.phase3-py311/bin/python scripts/maintenance/audit_control_plane.py --fail-on-errors
```

Use this when you need the promoted-model summary:

```bash
./.phase3-py311/bin/python scripts/maintenance/inspect_model_artifacts.py --kind all
```

### Route B: inspect promoted checkpoints without chasing `runs/` manually

Promoted checkpoints are operationally meaningful only as:

- `.pth`
- colocated `.spec.json`
- promotion report

Useful commands:

```bash
./.phase3-py311/bin/python scripts/maintenance/inspect_model_artifacts.py --kind best
./.phase3-py311/bin/python scripts/maintenance/inspect_model_artifacts.py --kind baseline
./.phase3-py311/bin/python scripts/maintenance/inspect_model_artifacts.py --kind best --artifact-name PatchTST_Attn_EntmaxHard_sac_final.pth
```

What to look for:

- variant, algorithm, encoder, mixer, mapping
- source checkpoint path
- sidecar path
- source trial spec / summary / state paths

If a sidecar is missing or stale:

```bash
./.phase3-py311/bin/python scripts/maintenance/materialize_model_spec_sidecars.py
./.phase3-py311/bin/python scripts/maintenance/normalize_promoted_model_reports.py
```

Run preflight again after either command.

### Route C: pre-push audit and controlled repair

Recommended pre-push aggregate check:

```bash
./.phase3-py311/bin/python scripts/maintenance/audit_preflight.py --fail-on-errors
```

Useful focused audits:

```bash
./.phase3-py311/bin/python scripts/maintenance/audit_control_plane.py --fail-on-errors
./.phase3-py311/bin/python scripts/maintenance/audit_live_state_policy.py --fail-on-errors
./.phase3-py311/bin/python scripts/maintenance/audit_log_surface.py --fail-on-errors
./.phase3-py311/bin/python scripts/maintenance/audit_docs_contract.py --fail-on-errors
./.phase3-py311/bin/python scripts/maintenance/audit_legacy_surface.py --fail-on-errors
./.phase3-py311/bin/python scripts/maintenance/audit_json_absolute_paths.py --max-samples 30
```

If preflight fails and the issue is tracked metadata or control-plane drift:

```bash
./.phase3-py311/bin/python scripts/maintenance/repair_preflight_surfaces.py
```

If the issue is stale tracked live-state pointers rather than broken payloads:

```bash
./.phase3-py311/bin/python scripts/maintenance/refresh_tracked_live_state.py
```

Read first when doing repair:

- `LIVE_STATE_GIT_POLICY.md`
- `PREFLIGHT_REPAIR_PLAYBOOK.md`

### Route D: verify the Phase 4 promotion chain

Use this when the question is whether Phase 3 winners and Phase 4 promoted reports still form a coherent chain:

```bash
./.phase3-py311/bin/python scripts/maintenance/audit_phase4_promotion_chain.py
```

This is especially useful after:

- metadata normalization
- pointer refresh work
- report-path cleanup
- manual review of promoted assets

Supporting surfaces:

- `../artifacts/promoted/phase3_winners/current/`
- `../artifacts/promoted/phase4_locked/current/`
- `../artifacts/promoted/phase4_paper/current/`
- `../artifacts/promoted/phase4_production/current/`

What this route is for:

- pointer-chain integrity
- canonical metadata presence
- canonical report-path consistency

What this route is not for:

- LEAN execution semantics
- friction-grid design

For those, switch to:

- `LEAN_GUIDE.md`
- `PHASE4_CALIBRATION_PLAYBOOK.md`

### Route E: inspect current Phase 4 report quality

If the promoted chain is intact and you now want to inspect the content quality of current Phase 4 outputs, start from:

- `../runs/friction_calibration/<run_id>/friction_report.json`
- `../runs/reports/<run_id>/track_report.json`
- `../runs/reports/<run_id>/production_report.json`

Review questions that are worth checking:

- does the locked winner exceed tracking-error warning thresholds
- is the production benchmark actually wired to an external benchmark rather than a strategy mirror
- do report bundles still contain absolute-path portability debt

Companion docs:

- `PHASE4_CALIBRATION_PLAYBOOK.md`
  - calibration logic and candidate-selection contract
- `LEAN_GUIDE.md`
  - LEAN execution semantics and local runtime setup

Operational rule:

- treat these as report-quality review questions, not as reasons to rewrite historical bundles blindly
- if you decide to normalize paths or repair canonical metadata, rerun preflight afterward

### Route F: review run retention and archive candidates

Decision authority first:

- `../RUNS_RETENTION_POLICY.md`

This route is the operator command flow, not the retention rulebook itself.

Non-destructive review commands:

```bash
./.phase3-py311/bin/python scripts/maintenance/audit_runs_retention.py
./.phase3-py311/bin/python scripts/maintenance/audit_archive_runs_retention.py
./.phase3-py311/bin/python scripts/maintenance/render_archive_review_first_candidates.py
./.phase3-py311/bin/python scripts/maintenance/render_archive_quick_delete_draft.py
./.phase3-py311/bin/python scripts/maintenance/render_archive_quick_delete_batches.py
./.phase3-py311/bin/python scripts/maintenance/render_archive_delete_batch_execution_draft.py
```

When the review is already accepted and you want to apply the policy:

```bash
./.phase3-py311/bin/python scripts/maintenance/apply_runs_retention.py --apply
```

Operational rule:

- prefer review and archive over direct deletion when provenance is unclear
- exact-path review beats coarse assumptions
- if any manual deletion is still under discussion, follow the safety checks in
  `../RUNS_RETENTION_POLICY.md` before touching paths

## Maintenance Log Families

Treat `../runtime/logs/maintenance/` as a generated review-artifact area, not as
the primary policy surface.

Use the current docs for rules:

- `../RUNS_RETENTION_POLICY.md`
- `../ARTIFACTS.md`
- this runbook

Use the maintenance-log directory for evidence snapshots:

- `archive_runs_retention_audit*.json`
  - raw archive-retention audit snapshots
- `archive_runs_review_first_candidates*.md`
  - human-readable review-first candidate lists
- `archive_runs_quick_delete_draft*.md`
  - exact-path draft deletion proposals before approval
- `archive_runs_quick_delete_batches*.md`
  - batch slicing for safer staged review/execution
- `*_execution*.md`
  - execution drafts or applied execution notes
- `*_final_review*.md`
  - final human review summaries for specific candidates
- `runs_retention_cleanup_checklist.md`
  - stable checklist-style review aid when present

Practical rule:

- read the latest file in the family that matches your current cleanup pass
- treat these files as evidence and review notes, not as the place where policy
  is defined
- do not edit old snapshots just to make them look cleaner; generate a fresh
  snapshot for a new cleanup pass instead

## Minimal Safe Command Set

If you only need the most common operational commands, keep this list:

```bash
./.phase3-py311/bin/python scripts/maintenance/audit_preflight.py --fail-on-errors
./.phase3-py311/bin/python scripts/maintenance/inspect_model_artifacts.py --kind all
./.phase3-py311/bin/python scripts/maintenance/audit_control_plane.py --fail-on-errors
./.phase3-py311/bin/python scripts/maintenance/audit_docs_contract.py --fail-on-errors
./.phase3-py311/bin/python scripts/maintenance/repair_preflight_surfaces.py
./.phase3-py311/bin/python scripts/maintenance/audit_phase4_promotion_chain.py
./.phase3-py311/bin/python scripts/maintenance/audit_runs_retention.py
```

## Safety Rules

- Do not retrain or rerun large experiments unless the task explicitly requires it.
- Do not treat `experiments/phase*/CURRENT.json` timestamp changes as proof that a fresh run happened.
- Do not bulk rewrite historical `runs/**`, `analysis/**`, or `archive/**` JSON only to eliminate old absolute paths.
- Do not use `scripts/legacy/` as the first choice for new automation.
- Do not use broad deletion commands on archive or run trees without exact-path review.

## When To Escalate To Other Docs

- use `../ARCHITECTURE.md` when the question is about research boundary, execution semantics, or long-term design rationale
- use `MODEL_ZOO.md` when the question is about registry keys, implementation status, or tuning targets
- use `ALIGNMENT.md` when the question is about Phase 3 admission rules or alignment tiers
- use `CROSS_ASSET_MIXER.md` when the question is about mask propagation, mixer semantics, or macro late-fusion
- use `LEAN_GUIDE.md` when the task touches LEAN runtime behavior, execution semantics, or local QuantConnect integration
- use `PHASE4_CALIBRATION_PLAYBOOK.md` when the task touches friction-grid design, candidate scoring, or calibration-specific risk review
- use `CODEX_AUTOPILOT_RUNBOOK.md` when the task is unattended Codex loop automation instead of normal day-to-day repo operation
