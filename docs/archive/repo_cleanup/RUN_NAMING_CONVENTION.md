# Run Naming Convention

## Goal
Future outputs should keep timestamps but also expose enough meaning for humans to identify the run family without opening a manifest.

This naming convention applies to new outputs only.
Do not rename old runs.

## Naming Rule
Recommended format:
- `{timestamp}__{family}__{mode}__{label}`

Where:
- `timestamp` = `YYYYMMDD-HHMMSS`
- `family` = short phase/stage token
- `mode` = `real`, `smoke`, `local`, `lean`, `paper`, `analysis`, or `sens`
- `label` = short semantic label, usually the winner/model/study tag

Rules:
- keep all lowercase except unavoidable model acronyms if needed
- use hyphens inside tokens, not spaces
- keep `label` short; do not encode the full config in the directory name
- put detailed parameters in manifests, not in the path name

## Family Tokens
Recommended family tokens:
- `p2-matrix`
- `p3-autoiter`
- `p3-finalopt`
- `p4-friction`
- `p4-report`
- `p4-paper`
- `sens-execgrid`
- `sens-forceexp`
- `analysis-regime`
- `analysis-deltaexec`
- `analysis-papercmp`

## Examples
### Phase 2 runs
- `20260305-084346__p2-matrix__real__baseline18`

### Phase 3 auto-iteration
- `20260308-120421__p3-autoiter__real__sb3-first`
- `20260308-120421__p3-autoiter__real__diffusion-repair`

### Phase 3 final optuna
- `20260311-040209__p3-finalopt__real__winner-top4`

### Phase 4 friction calibration
- `20260312-021636__p4-friction__real__winner-diffusion`

### Phase 4 final report
- `20260312-025222__p4-report__real__final-lock`
- `20260312-033116__p4-report__real__production`

### Paper runs
- `20260312-182330__p4-paper__paper__winner-diffusion`

### Sensitivity sweeps
- `20260312-051335__sens-execgrid__lean__winner-diffusion`
- `20260312-045032__sens-forceexp__local__winner-diffusion`

### Analysis outputs
- `20260312-191231__analysis-regime__analysis__baseline-diffusion`
- `20260312-185138__analysis-deltaexec__analysis__phaseb`
- `20260312-185238__analysis-papercmp__analysis__paper-vs-truelean`

## Why Timestamp-Only Naming Is Insufficient
Timestamp-only names do not tell a human:
- which phase created the output
- whether the bundle is promoted or exploratory
- whether the run is a report, paper run, sensitivity study, or diagnosis
- whether the output corresponds to the current winner or an old experiment

## Recommendation
Keep timestamps, but augment them with a short phase/stage token and one compact semantic label.
That is enough to improve lookup without turning directory names into configs.
