# Promoted Artifacts

This file documents the current promoted artifact chain.
It does not modify any artifact payloads.

## Canonical Metadata Layer
- Canonical promoted-artifact metadata root:
  - `artifacts/promoted/`
- Canonical promoted-artifact index:
  - `artifacts/promoted/CURRENT_PROMOTED.json`
- Read rule:
  - prefer `artifacts/promoted/.../current/pointer_manifest.json`
  - fall back to legacy payload reports if the canonical metadata layer is missing
- Payload rule:
  - large payload trees remain in their legacy roots for compatibility

## 1. Phase 2 Baselines
- Promoted artifact root: `baseline_models/`
- Canonical metadata path:
  - `artifacts/promoted/phase2_baselines/current/metadata.json`
- Meaning:
  - promoted Phase 2 baseline checkpoints
  - baseline promotion manifest
- Canonical report:
  - `baseline_models/baseline_report.json`
- Current source run:
  - `runs/matrix/20260305-084346/`
- Notes:
  - `baseline_report.json` points to `runs/matrix/20260305-084346/matrix_report.json`.
  - This is the current baseline provenance anchor.

## 2. Phase 3 Best Models
- Promoted artifact root: `best_models/`
- Canonical metadata path:
  - `artifacts/promoted/phase3_winners/current/metadata.json`
- Meaning:
  - promoted Phase 3 finalists/winners used downstream in Phase 4
  - winner promotion manifest
- Canonical report:
  - `best_models/best_models_report.json`
- Supporting deploy-window metadata:
  - `best_models/phase3_2_deploy_window.json`
- Current source final-optuna run:
  - `runs/final_optuna/20260311-040209/`
- Current upstream auto-iteration run:
  - `runs/auto_iteration/20260308-120421/`
- Notes:
  - `best_models_report.json` points to `runs/final_optuna/20260311-040209/final_optuna_report.json` and `trial_registry.json`.

## 3. Phase 4 Locked Final Output
- Current locked final bundle:
  - `runs/reports/20260312-025222/`
- Canonical metadata path:
  - `artifacts/promoted/phase4_locked/current/metadata.json`
- Canonical lock file:
  - `runs/reports/20260312-025222/FINAL_LOCK.json`
- Canonical four-track report:
  - `runs/reports/20260312-025222/track_report.json`
- Best track in the locked bundle:
  - `track_01`
  - model: `diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql`
- Current supporting friction report:
  - `runs/friction_calibration/20260312-021636/friction_report.json`

## 4. Current Production Output
- Current production report bundle:
  - `runs/reports/20260312-033116/`
- Canonical metadata path:
  - `artifacts/promoted/phase4_production/current/metadata.json`
- Canonical report:
  - `runs/reports/20260312-033116/production_report.json`
- Notes:
  - This points back to the locked four-track report at `runs/reports/20260312-025222/`.
  - Older production report bundles from the same day are superseded.

## 5. Current Paper Output
- Current paper bundle:
  - `runs/paper_trading/20260312-182330/`
- Canonical metadata path:
  - `artifacts/promoted/phase4_paper/current/metadata.json`
- Canonical report:
  - `runs/paper_trading/20260312-182330/phase_b_paper_trading_report.json`
- Notes:
  - This points back to:
    - `runs/reports/20260312-025222/track_report.json`
    - `runs/friction_calibration/20260312-021636/friction_report.json`

## 6. Current Lineage Chain
- Phase 2 source run:
  - `runs/matrix/20260305-084346/`
- Phase 2 promoted artifacts:
  - `baseline_models/`
- Phase 3 source runs:
  - `runs/auto_iteration/20260308-120421/`
  - `runs/final_optuna/20260311-040209/`
- Phase 3 promoted artifacts:
  - `best_models/`
- Phase 4 support run:
  - `runs/friction_calibration/20260312-021636/`
- Phase 4 locked final:
  - `runs/reports/20260312-025222/`
- Phase 4 production output:
  - `runs/reports/20260312-033116/`
- Phase B paper output:
  - `runs/paper_trading/20260312-182330/`

## 7. Runtime-State-Like Bridge
- Path:
  - canonical: `runtime/state/phase3/baseline_report_active.json`
  - legacy compatibility: `conf/exec/baseline_report_phase3_active.json`
- Why it matters:
  - it acts as the Phase 2 -> Phase 3 active baseline bridge
- Important caution:
  - operationally important now
  - semantically closer to runtime state than to static config
  - readers should prefer the canonical runtime-state layer
