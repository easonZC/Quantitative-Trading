from __future__ import annotations

from pathlib import Path

from src.runtime.docs_contract_audit import audit_docs_contract


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_passing_docs(project_root: Path) -> None:
    _write_text(
        project_root / "README.md",
        """# Repo

## Read First

1. `README.md`
2. `PIPELINE.md`
3. `ARTIFACTS.md`
4. `docs/CURRENT_CONTRACT.md`
5. `docs/REPO_GLOSSARY.md`
6. `ARCHITECTURE.md`

## Current Operational Surface

- `artifacts/promoted/`
- `runtime/state/phase3/`
- `experiments/phase2/`, `experiments/phase3/`, `experiments/phase4/`
- `baseline_models/`, `best_models/`, `runs/...`

## Live-State Note

- `docs/LIVE_STATE_GIT_POLICY.md`

## Notes

- `scripts/legacy/`
""",
    )
    _write_text(
        project_root / "PIPELINE.md",
        """# Pipeline

## Active Phase Order

| Stage | Runner / Config | Purpose | Output |
| --- | --- | --- | --- |
| Phase 2 matrix | a | b | c |
| Phase 2 baseline promotion | a | b | c |
| Phase 3 auto-iteration | a | b | c |
| Phase 3 final Optuna | a | b | c |
| Phase 4 LEAN sanity | a | b | c |
| Phase 4 friction calibration | a | b | c |
| Phase 4 locked final | a | b | c |
| Phase 4 paper | a | b | c |
| Phase 4 production report | a | b | c |

## Active Config Families

- `conf/release/phase3/`
- `archive/conf/recovery/phase3/`

## Script Surface

- `scripts/pipeline/`
- `scripts/maintenance/`
- `scripts/experiments/`
- `scripts/legacy/`

## Surface Boundaries

- `artifacts/promoted/`
- `runtime/state/phase3/`
- `experiments/phase2/`
- `experiments/phase3/`
- `experiments/phase4/`

## CURRENT.json Semantics

- `docs/LIVE_STATE_GIT_POLICY.md`
""",
    )
    _write_text(
        project_root / "ARTIFACTS.md",
        """# Artifacts

- `artifacts/promoted/`
- `runtime/state/phase3/`
- `runtime/logs/`
- `experiments/phase2/`
- `experiments/phase3/`
- `experiments/phase4/`
- `baseline_models/`
- `best_models/`
- `runs/matrix/`
- `runs/final_optuna/`
- `runs/friction_calibration/`
- `runs/reports/`
- `runs/paper_trading/`
- `baseline_models/*.spec.json`
- `best_models/*.spec.json`
""",
    )
    _write_text(
        project_root / "docs" / "CURRENT_CONTRACT.md",
        """# Current Contract

## Active Phase Order

1. Phase 2 matrix screening
2. Phase 2 baseline promotion
3. Phase 3 structural auto-iteration
4. Phase 3 final Optuna tuning
5. Phase 4 LEAN sanity
6. Phase 4 friction calibration
7. Phase 4 locked final
8. Phase 4 paper continuation
9. Phase 4 production report

## Official Runtime Entry

- `src/train.py`

## Active Control Plane

- `artifacts/promoted/`
- `runtime/state/phase3/`
- `runtime/logs/`
- `experiments/phase2/CURRENT.json`
- `experiments/phase3/CURRENT.json`
- `experiments/phase4/CURRENT.json`

## Legacy Payload Roots Still In Active Use

- `baseline_models/*.spec.json`
- `best_models/*.spec.json`

## Naming Rules

- `phase23` is legacy compatibility only
""",
    )
    _write_text(
        project_root / "docs" / "REPO_GLOSSARY.md",
        """# Repo Glossary

## Phase Terms

- `phase23`
  - Legacy compatibility label only.
  - Not a current architectural stage.

## Directory Terms

- `scripts/legacy/`
- `experiments/`
- `runs/`
- `artifacts/promoted/`
- `runtime/state/phase3/`
- `conf/release/`
- `archive/conf/recovery/`
- `Lean/`
""",
    )
    _write_text(
        project_root / "docs" / "README.md",
        """# Docs Index

## Current Operational Docs

1. `../README.md`
2. `../PIPELINE.md`
3. `../ARTIFACTS.md`
4. `CURRENT_CONTRACT.md`
5. `REPO_GLOSSARY.md`
6. `../ARCHITECTURE.md`

Current focused docs under `docs/`:

- `CURRENT_CONTRACT.md`
- `REPO_GLOSSARY.md`
- `LIVE_STATE_GIT_POLICY.md`
- `internal/REFACTOR_GUARDRAILS.md`

## Top-Level Surface Map

- `../experiments/`
- `../runs/`
- `../artifacts/promoted/`
- `../runtime/state/phase3/`
- `../Lean/`
""",
    )
    _write_text(project_root / "ARCHITECTURE.md", "# Architecture\n")


def test_docs_contract_audit_accepts_current_contract_fixture(tmp_path: Path) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir(parents=True, exist_ok=True)
    _write_passing_docs(project_root)

    report = audit_docs_contract(project_root)

    assert report["status"] == "ok"
    assert report["error_count"] == 0
    assert report["summary"]["readme_doc_order"] == [
        "README.md",
        "PIPELINE.md",
        "ARTIFACTS.md",
        "docs/CURRENT_CONTRACT.md",
        "docs/REPO_GLOSSARY.md",
        "ARCHITECTURE.md",
    ]
    assert report["summary"]["phase_order"]["pipeline_stage_keys"] == [
        "phase2_matrix",
        "phase2_baseline_promotion",
        "phase3_auto_iteration",
        "phase3_final_optuna",
        "phase4_lean_sanity",
        "phase4_friction_calibration",
        "phase4_locked_final",
        "phase4_paper",
        "phase4_production_report",
    ]


def test_docs_contract_audit_rejects_doc_order_phase_order_and_anchor_drift(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir(parents=True, exist_ok=True)
    _write_passing_docs(project_root)

    _write_text(
        project_root / "README.md",
        """# Repo

## Read First

1. `README.md`
2. `ARTIFACTS.md`
3. `PIPELINE.md`
4. `docs/CURRENT_CONTRACT.md`
5. `docs/REPO_GLOSSARY.md`
6. `ARCHITECTURE.md`
""",
    )
    _write_text(
        project_root / "PIPELINE.md",
        """# Pipeline

## Active Phase Order

| Stage | Runner / Config | Purpose | Output |
| --- | --- | --- | --- |
| Phase 2 matrix | a | b | c |
| Phase 2 baseline promotion | a | b | c |
| Phase 3 auto-iteration | a | b | c |
| Phase 3 final Optuna | a | b | c |
| Phase 4 LEAN sanity | a | b | c |
| Phase 4 locked final | a | b | c |
| Phase 4 paper | a | b | c |
| Phase 4 production report | a | b | c |
""",
    )
    _write_text(
        project_root / "docs" / "CURRENT_CONTRACT.md",
        """# Current Contract

## Active Phase Order

1. Phase 2 matrix screening
2. Phase 2 baseline promotion
3. Phase 3 structural auto-iteration
4. Phase 3 final Optuna tuning
5. Phase 4 LEAN sanity
6. Phase 4 friction calibration
7. Phase 4 locked final
8. Phase 4 paper continuation
9. Phase 4 production report

## Official Runtime Entry

- `src/train.py`
""",
    )
    _write_text(
        project_root / "docs" / "REPO_GLOSSARY.md",
        """# Repo Glossary

## Phase Terms

- `phase23`
  - Compatible label.
""",
    )

    report = audit_docs_contract(project_root)
    issue_codes = {item["code"] for item in report["issues"]}

    assert report["status"] == "error"
    assert {
        "readme_doc_order_mismatch",
        "pipeline_phase_order_mismatch",
        "missing_doc_anchor",
    }.issubset(issue_codes)
