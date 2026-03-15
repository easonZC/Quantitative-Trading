# Preflight Repair Playbook

Use this when the maintained metadata/control-plane preflight goes red:

```bash
./.phase3-py311/bin/python scripts/maintenance/audit_preflight.py --fail-on-errors
```

## Default Repair Command

```bash
./.phase3-py311/bin/python scripts/maintenance/repair_preflight_surfaces.py
```

That wrapper runs these steps in order:

1. `scripts/maintenance/normalize_promoted_model_reports.py`
2. `scripts/maintenance/materialize_model_spec_sidecars.py --kind all`
3. `scripts/maintenance/refresh_tracked_live_state.py`
4. `scripts/maintenance/audit_preflight.py --fail-on-errors`

## What It Repairs

- repo-relative path normalization in:
  - `baseline_models/baseline_report.json`
  - `best_models/best_models_report.json`
- colocated promoted checkpoint sidecars:
  - `baseline_models/*.spec.json`
  - `best_models/*.spec.json`
- tracked live-state and promoted metadata surfaces:
  - `artifacts/promoted/**`
  - `runtime/state/phase3/**`
  - `experiments/phase*/CURRENT.json`
  - `conf/exec/baseline_report_phase3_active.json`

## What It Does Not Touch

- model weights such as `*.pth` / `*.pt`
- large historical payload roots such as:
  - `runs/**`
  - `analysis/**`
  - `archive/**`
- training, backtests, LEAN reruns, or GPU work

## Typical Use Cases

- `audit_control_plane.py` reports `canonical_report_sha256` drift after a
  promoted report was edited or normalized
- `audit_preflight.py` fails because promoted reports and tracked live-state
  metadata no longer agree
- promoted checkpoint sidecars need to be regenerated after a report/schema
  cleanup pass

## Narrow Repairs

Only refresh tracked live state:

```bash
./.phase3-py311/bin/python scripts/maintenance/repair_preflight_surfaces.py --step refresh_tracked_live_state
```

Skip the final audit when you are batching several cleanup commands and only
want the repair mutations:

```bash
./.phase3-py311/bin/python scripts/maintenance/repair_preflight_surfaces.py --skip-audit
```

## Escalation Rule

If the final `audit_preflight.py` step still fails after the repair wrapper,
stop and inspect the failing audit directly rather than adding more blind repair
commands.
