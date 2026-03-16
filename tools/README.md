# Tools

This directory contains small operator and agent-support helper scripts.

Current contents:

- `make_context_pack.sh`
  - builds a compact context pack for unattended Codex/agent loops
  - reads `AGENT_STATE.md` / `TODO.md` by default and supports `AGENT_STATE_FILE` / `TODO_FILE` overrides
- `run_agent_loop.sh`
  - runs a guarded unattended task loop around TODO-driven agent execution
  - requires a TODO file with `- [ ] ...` items and treats `AGENT_STATE` as optional state notes

Use this directory when the task is:

- unattended Codex / agent-loop automation
- context-pack generation
- operator-side helper flows that are not part of the active ML pipeline

Do not treat this directory as:

- the main training entry surface
- the maintenance audit surface
- the canonical pipeline wrapper surface

For those, prefer:

- `src/train.py`
- `scripts/pipeline/`
- `scripts/maintenance/`

Primary companion doc:

- `docs/CODEX_AUTOPILOT_RUNBOOK.md`
