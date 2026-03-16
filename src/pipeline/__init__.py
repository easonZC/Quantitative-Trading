from __future__ import annotations

"""Canonical pipeline package surface.

Canonical implementation modules live under:

- ``src.pipeline.common``
- ``src.pipeline.phase2``
- ``src.pipeline.phase3``
- ``src.pipeline.phase4``

Only a small documented set of legacy flat imports is still supported, and the
aliasing is centralized here instead of scattering tiny wrapper files across
``src/pipeline``.
"""

import importlib
import importlib.abc
import importlib.util
import sys
from typing import Final

_LEGACY_MODULE_ALIASES: Final[dict[str, str]] = {
    "src.pipeline.phase23_report_payloads": "src.pipeline.phase3.report_payloads",
    "src.pipeline.phase23_runtime_payloads": "src.pipeline.phase3.runtime_payloads",
    "src.pipeline.phase4_paper_helpers": "src.pipeline.phase4.paper_trading",
    "src.pipeline.phase4_payloads": "src.pipeline.phase4.paper_trading",
    "src.pipeline.phase4_result_types": "src.pipeline.phase4.result_types",
    "src.pipeline.phase4.paper_helpers": "src.pipeline.phase4.paper_trading",
    "src.pipeline.phase4.payloads": "src.pipeline.phase4.paper_trading",
}


class _LegacyAliasLoader(importlib.abc.Loader):
    def __init__(self, fullname: str, target_name: str) -> None:
        self._fullname = fullname
        self._target_name = target_name

    def create_module(self, spec):  # type: ignore[override]
        module = importlib.import_module(self._target_name)
        sys.modules[self._fullname] = module
        return module

    def exec_module(self, module) -> None:  # type: ignore[override]
        return None


class _LegacyAliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path=None, target=None):  # type: ignore[override]
        target_name = _LEGACY_MODULE_ALIASES.get(fullname)
        if target_name is None:
            return None
        return importlib.util.spec_from_loader(
            fullname,
            _LegacyAliasLoader(fullname, target_name),
            origin=f"legacy-alias:{target_name}",
        )


def _install_legacy_alias_finder() -> None:
    if any(isinstance(finder, _LegacyAliasFinder) for finder in sys.meta_path):
        return
    sys.meta_path.insert(0, _LegacyAliasFinder())


_install_legacy_alias_finder()

__all__ = ["_LEGACY_MODULE_ALIASES"]
