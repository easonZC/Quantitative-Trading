from __future__ import annotations

"""Canonical pipeline package surface.

Canonical implementation modules live under:

- ``src.pipeline.common``
- ``src.pipeline.phase2``
- ``src.pipeline.phase3``
- ``src.pipeline.phase4``

Legacy flat imports such as ``src.pipeline.phase4_result_types`` are still
supported, but the aliasing is now centralized here instead of scattering
dozens of tiny wrapper files across ``src/pipeline``.
"""

import importlib
import importlib.abc
import importlib.util
import sys
from typing import Final

_LEGACY_MODULE_ALIASES: Final[dict[str, str]] = {
    "src.pipeline.phase23_active_state_payloads": "src.pipeline.phase3.active_state_payloads",
    "src.pipeline.phase23_common_helpers": "src.pipeline.phase3.common_helpers",
    "src.pipeline.phase23_promotion_helpers": "src.pipeline.phase3.promotion_helpers",
    "src.pipeline.phase23_report_payloads": "src.pipeline.phase3.report_payloads",
    "src.pipeline.phase23_runtime_payloads": "src.pipeline.phase3.runtime_payloads",
    "src.pipeline.phase23_runtime_support": "src.pipeline.phase3.runtime_support",
    "src.pipeline.phase23_scale_payloads": "src.pipeline.phase3.scale_payloads",
    "src.pipeline.phase23_structural_helpers": "src.pipeline.phase3.structural_helpers",
    "src.pipeline.phase23_trial_registry_payloads": "src.pipeline.phase3.trial_registry_payloads",
    "src.pipeline.phase4_calibration_action": "src.pipeline.phase4.trial_runners",
    "src.pipeline.phase4_facade": "src.pipeline.phase4.facade",
    "src.pipeline.phase4_four_track_backtest": "src.pipeline.phase4.four_track_backtest",
    "src.pipeline.phase4_four_track_final_real": "src.pipeline.phase4.four_track_final_real",
    "src.pipeline.phase4_four_track_payloads": "src.pipeline.phase4.four_track_payloads",
    "src.pipeline.phase4_four_track_real_paths": "src.pipeline.phase4.four_track_final_real",
    "src.pipeline.phase4_four_track_real_reporting": "src.pipeline.phase4.four_track_final_real",
    "src.pipeline.phase4_friction_calibration_real": "src.pipeline.phase4.friction_calibration_real",
    "src.pipeline.phase4_friction_payloads": "src.pipeline.phase4.friction_payloads",
    "src.pipeline.phase4_friction_real_helpers": "src.pipeline.phase4.friction_real_helpers",
    "src.pipeline.phase4_lean_sanity_real": "src.pipeline.phase4.lean_sanity_real",
    "src.pipeline.phase4_local_lean_sanity": "src.pipeline.phase4.local_lean_sanity",
    "src.pipeline.phase4_orchestration": "src.pipeline.phase4.orchestration",
    "src.pipeline.phase4_paper_helpers": "src.pipeline.phase4.paper_trading",
    "src.pipeline.phase4_paper_trading": "src.pipeline.phase4.paper_trading",
    "src.pipeline.phase4_paths": "src.pipeline.phase4.paths",
    "src.pipeline.phase4_payloads": "src.pipeline.phase4.paper_trading",
    "src.pipeline.phase4_physical_friction_calibration": "src.pipeline.phase4.physical_friction_calibration",
    "src.pipeline.phase4_policy_loading": "src.pipeline.phase4.policy_loading",
    "src.pipeline.phase4_production_payloads": "src.pipeline.phase4.production_payloads",
    "src.pipeline.phase4_production_report": "src.pipeline.phase4.production_report",
    "src.pipeline.phase4_production_report_real": "src.pipeline.phase4.production_report_real",
    "src.pipeline.phase4_profile_loading": "src.pipeline.phase4.profile_loading",
    "src.pipeline.phase4_reporting": "src.pipeline.phase4.reporting",
    "src.pipeline.phase4_result_types": "src.pipeline.phase4.result_types",
    "src.pipeline.phase4_runtime_helpers": "src.pipeline.phase4.runtime_helpers",
    "src.pipeline.phase4_selection_helpers": "src.pipeline.phase4.selection_helpers",
    "src.pipeline.phase4_tracking_payloads": "src.pipeline.phase4.tracking_payloads",
    "src.pipeline.phase4_trial_runners": "src.pipeline.phase4.trial_runners",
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
