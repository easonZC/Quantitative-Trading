# Factor File Alignment Report (v3 — Semantic)

## Validation Formula
`adj_computed = raw_close × priceFactor × splitFactor`

## Results

| Category | Count |
|---|---|
| PASS (<0.5% + semantic OK) | 147 |
| WARN (0.5-5%) | 0 |
| FAIL (>5%) | 0 |
| SEMANTIC_FAIL | 0 |
| SKIP | 0 |

## Semantic Integrity

- Total split-change days: **30**
- priceFactor jumps on split days: **0**
- Verdict: **priceFactor correctly isolated from splits**

## Must-Test Tickers

| Ticker | Status | Max Err% | Mean Err% | Splits | pF Jump on Split |
|--------|--------|----------|-----------|--------|------------------|
| AAPL | PASS | 0.0 | 0.0 | 2 | 0 |
| NVDA | PASS | 0.0 | 0.0 | 2 | 0 |
| TSLA | PASS | 0.0001 | 0.0 | 1 | 0 |
| AMZN | PASS | 0.0 | 0.0 | 0 | 0 |
| GOOGL | PASS | 0.0 | 0.0 | 1 | 0 |
| MA | PASS | 0.0 | 0.0 | 1 | 0 |
| V | PASS | 0.0 | 0.0 | 1 | 0 |
| MSFT | PASS | 0.0 | 0.0 | 0 | 0 |
| JPM | PASS | 0.0 | 0.0 | 0 | 0 |
| HD | PASS | 0.0 | 0.0 | 0 | 0 |
