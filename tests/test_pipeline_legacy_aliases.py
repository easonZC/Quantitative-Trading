from __future__ import annotations

import importlib
from pathlib import Path

import pytest


def test_phase23_legacy_flat_module_aliases_to_phase3_module() -> None:
    legacy = importlib.import_module("src.pipeline.phase23_runtime_payloads")
    canonical = importlib.import_module("src.pipeline.phase3.runtime_payloads")

    assert legacy is canonical


def test_phase23_report_legacy_flat_module_aliases_to_phase3_module() -> None:
    legacy = importlib.import_module("src.pipeline.phase23_report_payloads")
    canonical = importlib.import_module("src.pipeline.phase3.report_payloads")

    assert legacy is canonical


def test_phase23_legacy_alias_surface_is_limited() -> None:
    pipeline_package = importlib.import_module("src.pipeline")
    alias_map = dict(getattr(pipeline_package, "_LEGACY_MODULE_ALIASES"))

    phase23_aliases = {
        legacy_name: canonical_name
        for legacy_name, canonical_name in alias_map.items()
        if "phase23_" in legacy_name
    }

    assert phase23_aliases == {
        "src.pipeline.phase23_report_payloads": "src.pipeline.phase3.report_payloads",
        "src.pipeline.phase23_runtime_payloads": "src.pipeline.phase3.runtime_payloads",
    }


def test_src_python_modules_do_not_use_internal_phase23_helper_aliases() -> None:
    project_root = Path(__file__).resolve().parents[1]
    offenders: list[str] = []

    for path in sorted((project_root / "src").rglob("*.py")):
        if path.name == "__init__.py" and path.parent.name == "pipeline":
            continue
        text = path.read_text(encoding="utf-8")
        if "_phase23_" in text:
            offenders.append(str(path.relative_to(project_root)))

    assert offenders == []


def test_phase4_legacy_flat_module_aliases_to_phase4_subpackage_module() -> None:
    legacy = importlib.import_module("src.pipeline.phase4_result_types")
    canonical = importlib.import_module("src.pipeline.phase4.result_types")

    assert legacy is canonical


@pytest.mark.parametrize(
    ("legacy_name", "canonical_name"),
    [
        ("src.pipeline.phase4_paper_helpers", "src.pipeline.phase4.paper_trading"),
        ("src.pipeline.phase4_payloads", "src.pipeline.phase4.paper_trading"),
        ("src.pipeline.phase4.paper_helpers", "src.pipeline.phase4.paper_trading"),
        ("src.pipeline.phase4.payloads", "src.pipeline.phase4.paper_trading"),
    ],
)
def test_phase4_paper_aliases_resolve_to_consolidated_module(
    legacy_name: str,
    canonical_name: str,
) -> None:
    legacy = importlib.import_module(legacy_name)
    canonical = importlib.import_module(canonical_name)

    assert legacy is canonical
