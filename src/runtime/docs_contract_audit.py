from __future__ import annotations

"""Non-destructive audit helpers for active-document contract drift."""

from pathlib import Path
import re
from typing import Any


DOC_PATHS = {
    "readme": "README.md",
    "pipeline": "PIPELINE.md",
    "artifacts": "ARTIFACTS.md",
    "current_contract": "docs/CURRENT_CONTRACT.md",
    "glossary": "docs/REPO_GLOSSARY.md",
    "docs_index": "docs/README.md",
}
CORE_DOC_ORDER = [
    "README.md",
    "PIPELINE.md",
    "ARTIFACTS.md",
    "docs/CURRENT_CONTRACT.md",
    "docs/REPO_GLOSSARY.md",
    "ARCHITECTURE.md",
]
CURRENT_CONTRACT_PHASE_HEADING = "## Active Phase Order"
PIPELINE_PHASE_HEADING = "## Active Phase Order"
README_READ_FIRST_HEADING = "## Read First"
DOCS_INDEX_READ_FIRST_HEADING = "## Current Operational Docs"
EXPECTED_STAGE_KEYS = [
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
DOC_REQUIRED_SUBSTRINGS = {
    "README.md": (
        "artifacts/promoted/",
        "runtime/state/phase3/",
        "experiments/phase2/",
        "experiments/phase3/",
        "experiments/phase4/",
        "baseline_models/",
        "best_models/",
        "runs/...",
        "docs/LIVE_STATE_GIT_POLICY.md",
        "scripts/legacy/",
    ),
    "PIPELINE.md": (
        "scripts/pipeline/",
        "scripts/maintenance/",
        "scripts/experiments/",
        "scripts/legacy/",
        "artifacts/promoted/",
        "runtime/state/phase3/",
        "experiments/phase2/",
        "experiments/phase3/",
        "experiments/phase4/",
        "conf/release/phase3/",
        "archive/conf/recovery/phase3/",
        "docs/LIVE_STATE_GIT_POLICY.md",
    ),
    "ARTIFACTS.md": (
        "artifacts/promoted/",
        "runtime/state/phase3/",
        "runtime/logs/",
        "experiments/phase2/",
        "experiments/phase3/",
        "experiments/phase4/",
        "baseline_models/",
        "best_models/",
        "runs/matrix/",
        "runs/final_optuna/",
        "runs/friction_calibration/",
        "runs/reports/",
        "runs/paper_trading/",
        "baseline_models/*.spec.json",
        "best_models/*.spec.json",
    ),
    "docs/CURRENT_CONTRACT.md": (
        "src/train.py",
        "artifacts/promoted/",
        "runtime/state/phase3/",
        "runtime/logs/",
        "experiments/phase2/CURRENT.json",
        "experiments/phase3/CURRENT.json",
        "experiments/phase4/CURRENT.json",
        "baseline_models/*.spec.json",
        "best_models/*.spec.json",
        "`phase23` is legacy compatibility only",
    ),
    "docs/REPO_GLOSSARY.md": (
        "Legacy compatibility label only.",
        "Not a current architectural stage.",
        "scripts/legacy/",
        "experiments/",
        "runs/",
        "artifacts/promoted/",
        "runtime/state/phase3/",
        "conf/release/",
        "archive/conf/recovery/",
        "Lean/",
    ),
    "docs/README.md": (
        "CURRENT_CONTRACT.md",
        "REPO_GLOSSARY.md",
        "LIVE_STATE_GIT_POLICY.md",
        "internal/REFACTOR_GUARDRAILS.md",
        "../experiments/",
        "../runs/",
        "../artifacts/promoted/",
        "../runtime/state/phase3/",
        "../Lean/",
    ),
}


def _add_issue(
    issues: list[dict[str, str]],
    *,
    severity: str,
    code: str,
    message: str,
    reference: str | None = None,
) -> None:
    payload = {
        "severity": severity,
        "code": code,
        "message": message,
    }
    if reference:
        payload["reference"] = reference
    issues.append(payload)


def _load_text(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="ignore")


def _extract_ordered_list(text: str, heading: str) -> list[str]:
    items: list[str] = []
    in_section = False
    pattern = re.compile(r"^\d+\.\s+(.*)$")
    for line in text.splitlines():
        if not in_section:
            if line.strip() == heading:
                in_section = True
            continue
        if line.startswith("## "):
            break
        match = pattern.match(line.strip())
        if match:
            items.append(match.group(1).strip())
            continue
        if items and line.strip() and not line.startswith(" "):
            break
    return items


def _extract_backtick_path(text: str) -> str:
    match = re.search(r"`([^`]+)`", text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _normalize_doc_ref(path_text: str, *, source_doc: str) -> str:
    raw = _extract_backtick_path(path_text)
    if raw.startswith("../"):
        return raw[3:]
    if source_doc.startswith("docs/") and "/" not in raw:
        return f"docs/{raw}"
    return raw


def _stage_key(label: str) -> str | None:
    lowered = label.lower()
    checks = (
        ("matrix", "phase2_matrix"),
        ("baseline promotion", "phase2_baseline_promotion"),
        ("auto-iteration", "phase3_auto_iteration"),
        ("final optuna", "phase3_final_optuna"),
        ("lean sanity", "phase4_lean_sanity"),
        ("friction calibration", "phase4_friction_calibration"),
        ("locked final", "phase4_locked_final"),
        ("production report", "phase4_production_report"),
        ("paper", "phase4_paper"),
    )
    for needle, stage_key in checks:
        if needle in lowered:
            return stage_key
    return None


def _extract_pipeline_stage_labels(text: str) -> list[str]:
    labels: list[str] = []
    in_section = False
    for line in text.splitlines():
        if not in_section:
            if line.strip() == PIPELINE_PHASE_HEADING:
                in_section = True
            continue
        if line.startswith("## "):
            break
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        if stripped.startswith("| ---"):
            continue
        cells = [cell.strip() for cell in stripped.split("|")[1:-1]]
        if not cells:
            continue
        first = cells[0]
        if first == "Stage":
            continue
        labels.append(first)
    return labels


def _audit_doc_anchor_coverage(
    *,
    relative_path: str,
    text: str | None,
    issues: list[dict[str, str]],
) -> dict[str, Any]:
    required = list(DOC_REQUIRED_SUBSTRINGS.get(relative_path, ()))
    if text is None:
        _add_issue(
            issues,
            severity="error",
            code="missing_doc",
            reference=relative_path,
            message=f"{relative_path} is missing or unreadable.",
        )
        return {
            "required": required,
            "hits": [],
            "missing": required,
        }

    hits = [item for item in required if item in text]
    missing = [item for item in required if item not in text]
    for item in missing:
        _add_issue(
            issues,
            severity="error",
            code="missing_doc_anchor",
            reference=relative_path,
            message=f"{relative_path} is missing required contract anchor {item!r}.",
        )

    return {
        "required": required,
        "hits": hits,
        "missing": missing,
    }


def audit_docs_contract(project_root: Path) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    texts = {
        relative_path: _load_text(project_root / relative_path)
        for relative_path in DOC_PATHS.values()
    }

    anchor_coverage = {
        relative_path: _audit_doc_anchor_coverage(
            relative_path=relative_path,
            text=text,
            issues=issues,
        )
        for relative_path, text in texts.items()
    }

    readme_list = _extract_ordered_list(texts["README.md"] or "", README_READ_FIRST_HEADING)
    readme_order = [
        _normalize_doc_ref(item, source_doc="README.md")
        for item in readme_list[: len(CORE_DOC_ORDER)]
    ]
    if readme_order != CORE_DOC_ORDER:
        _add_issue(
            issues,
            severity="error",
            code="readme_doc_order_mismatch",
            reference="README.md",
            message=(
                "README.md Read First order diverges from the active doc contract: "
                f"expected {CORE_DOC_ORDER!r}, found {readme_order!r}."
            ),
        )

    docs_index_list = _extract_ordered_list(
        texts["docs/README.md"] or "",
        DOCS_INDEX_READ_FIRST_HEADING,
    )
    docs_index_order = [
        _normalize_doc_ref(item, source_doc="docs/README.md")
        for item in docs_index_list[: len(CORE_DOC_ORDER)]
    ]
    if docs_index_order != CORE_DOC_ORDER:
        _add_issue(
            issues,
            severity="error",
            code="docs_index_doc_order_mismatch",
            reference="docs/README.md",
            message=(
                "docs/README.md Current Operational Docs order diverges from the active doc contract: "
                f"expected {CORE_DOC_ORDER!r}, found {docs_index_order!r}."
            ),
        )

    current_contract_phase_labels = _extract_ordered_list(
        texts["docs/CURRENT_CONTRACT.md"] or "",
        CURRENT_CONTRACT_PHASE_HEADING,
    )
    current_contract_stage_keys = [
        stage_key
        for stage_key in (_stage_key(label) for label in current_contract_phase_labels)
        if stage_key is not None
    ]
    if current_contract_stage_keys != EXPECTED_STAGE_KEYS:
        _add_issue(
            issues,
            severity="error",
            code="current_contract_phase_order_mismatch",
            reference="docs/CURRENT_CONTRACT.md",
            message=(
                "docs/CURRENT_CONTRACT.md active phase order diverges from the expected contract: "
                f"expected {EXPECTED_STAGE_KEYS!r}, found {current_contract_stage_keys!r}."
            ),
        )

    pipeline_phase_labels = _extract_pipeline_stage_labels(texts["PIPELINE.md"] or "")
    pipeline_stage_keys = [
        stage_key
        for stage_key in (_stage_key(label) for label in pipeline_phase_labels)
        if stage_key is not None
    ]
    if pipeline_stage_keys != EXPECTED_STAGE_KEYS:
        _add_issue(
            issues,
            severity="error",
            code="pipeline_phase_order_mismatch",
            reference="PIPELINE.md",
            message=(
                "PIPELINE.md Active Phase Order table diverges from the expected contract: "
                f"expected {EXPECTED_STAGE_KEYS!r}, found {pipeline_stage_keys!r}."
            ),
        )

    if current_contract_stage_keys and pipeline_stage_keys and current_contract_stage_keys != pipeline_stage_keys:
        _add_issue(
            issues,
            severity="error",
            code="doc_phase_order_divergence",
            reference="PIPELINE.md",
            message="docs/CURRENT_CONTRACT.md and PIPELINE.md disagree on active phase order.",
        )

    error_count = sum(1 for item in issues if item["severity"] == "error")
    warning_count = sum(1 for item in issues if item["severity"] == "warning")

    return {
        "status": "error" if error_count else "warning" if warning_count else "ok",
        "error_count": error_count,
        "warning_count": warning_count,
        "issues": issues,
        "summary": {
            "doc_paths": dict(DOC_PATHS),
            "core_doc_order": list(CORE_DOC_ORDER),
            "anchor_coverage": anchor_coverage,
            "readme_doc_order": readme_order,
            "docs_index_doc_order": docs_index_order,
            "phase_order": {
                "current_contract_labels": current_contract_phase_labels,
                "current_contract_stage_keys": current_contract_stage_keys,
                "pipeline_labels": pipeline_phase_labels,
                "pipeline_stage_keys": pipeline_stage_keys,
                "expected_stage_keys": list(EXPECTED_STAGE_KEYS),
            },
        },
    }
