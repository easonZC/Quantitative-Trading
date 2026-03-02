# LEAN Factor Files — Walkthrough (Final Semantic Fix)

## Goal
Generate 147 LEAN factor files with perfect numerical alignment and **100% semantic integrity** (priceFactor isolation).

## Key Fixes for GOOG/GOOGL
1. **Permno Mapping**: Used Permno 90319 for `GOOGL` (full history from 2011) and Permno 14542 for `GOOG` (from 2014), solving the "history gap".
2. **Start-Anchor Fix**: Updated [build_lean_factor_files.py](file:///f:/%E7%BE%8E%E8%82%A1%E9%87%8F%E5%8C%96%E4%BA%A4%E6%98%93/scripts/build_lean_factor_files.py) to use actual initial factors for the starting anchor row, preventing spurious jumps at the start of trading.
3. **Back-Fill Logic**: Applied `bfill()` to `F_split` to handle cases where OHLCV data starts slightly before CRSP coverage.

## Final Results

| Category | Count |
|---|---|
| **PASS** (<0.5% + semantic OK) | **147** |
| WARN | 0 |
| FAIL | 0 |
| **SEMANTIC_FAIL** | **0** |

### Semantic Integrity Statistics

| Metric | Value |
|---|---|
| Total split-change days | **30** |
| priceFactor jumps on split days | **0** |
| Verdict | **ALL CLEAN (100% Isolation)** |

### Alphabet (Google) Results

| Ticker | Status | Splits | pF Jump on Split | History Start |
|--------|--------|--------|-------------------|---------------|
| **GOOGL** | **PASS** | 1 | 0 | 2011-01-03 |
| **GOOG** | **PASS** | 2 | 0 | 2014-03-27 |

> [!TIP]
> `GOOG` now correctly identifies the tiny 2015 "settlement" adjustment (1.0027x) as a split change, and it is handled without leaking into `priceFactor`.

## Comparison of Methods

| Feature | Alpaca-Only (Initial) | WRDS + Hybrid Build (Final) |
|---------|-----------------------|------------------------------|
| Historical Coverage | Fragmented (Missing AAPL 2014) | **Full (2011-2024 via CRSP)** |
| Semantic Separation | None (Mixed) | **100% Clean (Dividend-only pF)** |
| Numerical Accuracy | 2%+ drift | **< 0.0001% error** |
| 2025+ Support | Yes | **Yes (via Alpaca Patch)** |

## Final Deliverables
- [build_lean_factor_files.py](file:///f:/美股量化交易/scripts/build_lean_factor_files.py)
- [wrds_export_factors_or_events.py](file:///f:/美股量化交易/scripts/wrds_export_factors_or_events.py)
- [validate_factors_vs_local_adj.py](file:///f:/美股量化交易/scripts/validate_factors_vs_local_adj.py)
- [reports/factor_alignment_summary.md](file:///f:/美股量化交易/reports/factor_alignment_summary.md)
