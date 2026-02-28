# AGENT_STATE

## Current phase
- Phase: Phase 1.1 completed; entering Phase 1.2 (Env & Normalization)

## Objective (1 sentence)
- 完成 PIT 掩码骨架后，下一步实现 TS-only rolling 标准化（含 macro）并补齐防泄漏测试。

## Next task (single-task)
- Task: 实现 `src/envs/normalizer.py` 的 rolling TS-only 标准化（股票与 macro 同口径），并编写 `tests/test_normalizer.py` 覆盖无泄漏与边界窗口行为。

## Allowed files (whitelist)
- AGENT_STATE.md
- requirements.txt
- src/envs/masks.py
- tests/test_masks.py

## Commands (must pass)
- pytest tests/test_masks.py -q
- pytest -q

## Last failure
- Date/Run: 2026-02-28 / local
- Error: N/A (green)
- Pointer: `requirements.txt`、`src/envs/masks.py`、`tests/test_masks.py` 已完成并通过测试。

## What changed
- Confirmed/scaffolded core tree: `src/`, `conf/`, `tests/`, `runs/` (+ expected subdirs).
- Added project dependencies in `requirements.txt` (gymnasium, SB3/tianshou, torch, hydra, pandas, entmax, etc.).
- Implemented Phase 1.1 mask skeleton in `src/envs/masks.py`:
  - constituent history loading entry (csv/parquet),
  - availability mask,
  - data-valid mask,
  - min-history mask,
  - final tradeable mask combination,
  - `PITMaskBuilder` orchestration skeleton.
- Added unit tests in `tests/test_masks.py` for loader/availability, data-valid+history, and bundle combination.

## Reproduce
- `pytest tests/test_masks.py -q`
- `pytest -q`

## Stop conditions
- Max iterations: 500
- Stop if: repeated same failure 5x OR no improvement 5x OR costs exceed budget
