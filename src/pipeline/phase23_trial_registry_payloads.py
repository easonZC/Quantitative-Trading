from __future__ import annotations

"""Compatibility wrapper for legacy flat Phase 2/3 pipeline imports."""

from src.pipeline.phase3 import trial_registry_payloads as _impl

def __getattr__(name: str):
    return getattr(_impl, name)

def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
