# Runtime State Marker

Most of `conf/exec/` is execution/config policy.

Exception:
- `conf/exec/baseline_report_phase3_active.json` is now a legacy compatibility copy of live runtime state.

Canonical location:
- `runtime/state/phase3/baseline_report_active.json`

Read/write behavior:
- Readers should prefer the canonical runtime-state pointer/state under `runtime/state/phase3/`.
- Writers may still dual-write this legacy file for compatibility with older consumers.

Practical rule:
- Do not treat `conf/exec/baseline_report_phase3_active.json` as canonical static config.
