from __future__ import annotations

"""Compatibility alias for legacy flat Phase 4 pipeline imports."""

from importlib import import_module as _import_module
import sys as _sys

_impl = _import_module("src.pipeline.phase4.physical_friction_calibration")
_sys.modules[__name__] = _impl
