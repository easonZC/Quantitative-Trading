# Phase 4 Analysis Root

This directory is the canonical home for new lightweight Phase 4 analysis outputs.

Current intended layout:

- `analysis/phase4/sensitivity/`
  - execution tuning
  - force-exposure studies
  - execution-limit comparisons

- future `analysis/phase4/diagnostics/`
  - derived diagnostics
  - one-off validation summaries

- future `analysis/phase4/paper_vs_truelean/`
  - local-vs-LEAN comparison bundles

Compatibility rule:

- new analysis scripts should prefer `analysis/phase4/...`
- historical bundles may remain under `runs/analysis/` and `runs/sensitivity/`
- do not move old experiment payloads just to satisfy this layout
