from __future__ import annotations

import importlib

import pytest


def test_phase23_legacy_flat_module_aliases_to_phase3_module() -> None:
    legacy = importlib.import_module("src.pipeline.phase23_runtime_payloads")
    canonical = importlib.import_module("src.pipeline.phase3.runtime_payloads")

    assert legacy is canonical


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
