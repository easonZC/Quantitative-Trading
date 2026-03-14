# Phase 4 Promotion Chain Audit (2026-03-14)

## 结论

- 当前 promoted 链路是通的。
- `best_models` -> `phase4_locked` -> `phase4_paper` -> `phase4_production` 的 canonical metadata、pointer manifest、canonical report 文件都存在。
- `phase3_winners_current`、`phase4_locked_current`、`phase4_paper_current`、`phase4_production_current` 的 report SHA256 与 metadata/pointer 中记录值一致。
- 没发现“指针断链”或“metadata 指向不存在文件”的错误。

本次使用：

```bash
./.phase3-py311/bin/python scripts/maintenance/audit_phase4_promotion_chain.py
```

结果：

- `status=ok`
- `errors=0`
- `warnings=6`

## 已验证链路

### Phase 3 Winners

- canonical report: `best_models/best_models_report.json`
- canonical metadata: `artifacts/promoted/phase3_winners/current/metadata.json`
- canonical pointer: `artifacts/promoted/phase3_winners/current/pointer_manifest.json`
- source final Optuna report: `runs/final_optuna/20260311-040209/final_optuna_report.json`

### Phase 4 Locked

- canonical report: `runs/reports/20260312-025222/track_report.json`
- canonical metadata: `artifacts/promoted/phase4_locked/current/metadata.json`
- canonical pointer: `artifacts/promoted/phase4_locked/current/pointer_manifest.json`
- lineage:
  - source best models report: `best_models/best_models_report.json`
  - source friction report: `runs/friction_calibration/20260312-021636/friction_report.json`
  - final lock: `runs/reports/20260312-025222/FINAL_LOCK.json`

### Phase 4 Paper

- canonical report: `runs/paper_trading/20260312-182330/phase_b_paper_trading_report.json`
- canonical metadata: `artifacts/promoted/phase4_paper/current/metadata.json`
- canonical pointer: `artifacts/promoted/phase4_paper/current/pointer_manifest.json`
- lineage:
  - source four-track report: `runs/reports/20260312-025222/track_report.json`
  - source friction report: `runs/friction_calibration/20260312-021636/friction_report.json`
  - paper track report: `runs/paper_trading/20260312-182330/paper_track/track_report.json`

### Phase 4 Production

- canonical report: `runs/reports/20260312-033116/production_report.json`
- canonical metadata: `artifacts/promoted/phase4_production/current/metadata.json`
- canonical pointer: `artifacts/promoted/phase4_production/current/pointer_manifest.json`
- lineage:
  - source four-track report: `runs/reports/20260312-025222/track_report.json`
  - source lean ledger: `runs/reports/20260312-025222/track_01_diffusion_r1_PatchTST_Attn_EntmaxHard_diffusion_ql/ledger/lean_ledger.parquet`

## 警告与观察

### 1. Locked winner tracking error 仍然超 warning 阈值

- `runs/reports/20260312-025222/track_report.json`
- `best_track.tracking_error_pct = 11.749389155415194`
- 当前 `winner_reason` 明确写到 warning 阈值为 `10%`，veto 阈值为 `25%`
- 这意味着结果还没到“完全放心继续扩实盘口径”的程度

### 2. Report bundle 仍然写入绝对路径，便携性不足

- `runs/reports/20260312-025222/track_report.json` 中 `source_lean_ledger` 是绝对路径
- `runs/reports/20260312-033116/production_report.json` 中 `source_four_track_report` 和 `source_lean_ledger` 也是绝对路径
- promoted metadata 层已经基本使用 repo-relative 路径，但 report bundle 本体仍有 portability debt

### 3. Production benchmark contract 可疑

- `runs/reports/20260312-033116/production_report.json`
- `benchmark_source = "lean_ledger_strategy"`
- `summary_metrics.total_return == summary_metrics.benchmark_total_return`
- `summary_metrics.excess_return == 0`

这看起来更像“策略镜像”而不是外部 benchmark。要么这是占位逻辑，要么是 benchmark plumbing 还没真正接入 `^OEX` / 既定基准序列。

## 当前最该做的事

按收益优先级排序：

1. 先修 Phase 4 production benchmark contract，明确 production report 的 benchmark 到底来自哪里。
2. 再追 locked winner 的 tracking error，把 11.75% 这类 warning 解释清楚或压回阈值内。
3. 然后把 report bundle 内的绝对路径改成 repo-relative 或 canonical pointer，可迁移性会明显更强。
4. 在上述三项没有收敛前，不再继续做大范围 Phase 3 helper 清理。

## 关联文件

- `scripts/maintenance/audit_phase4_promotion_chain.py`
- `artifacts/promoted/CURRENT_PROMOTED.json`
- `artifacts/promoted/phase3_winners/current/metadata.json`
- `artifacts/promoted/phase4_locked/current/metadata.json`
- `artifacts/promoted/phase4_paper/current/metadata.json`
- `artifacts/promoted/phase4_production/current/metadata.json`
