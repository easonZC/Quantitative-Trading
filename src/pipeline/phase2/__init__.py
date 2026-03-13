"""Phase 2 pipeline modules."""

_EXPORTS = {
    "MatrixTrialResult": ("src.pipeline.phase2.common", "MatrixTrialResult"),
    "MatrixTrialTask": ("src.pipeline.phase2.common", "MatrixTrialTask"),
    "build_matrix_trial_grid": ("src.pipeline.phase2.common", "build_matrix_trial_grid"),
    "build_matrix_variants": ("src.pipeline.phase2.common", "build_matrix_variants"),
    "run_extract_baseline_models": ("src.pipeline.phase2.extract_baseline_models", "run_extract_baseline_models"),
    "run_matrix_18_sac": ("src.pipeline.phase2.matrix_18_sac", "run_matrix_18_sac"),
}


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    module_name, attr_name = target
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))


__all__ = sorted(_EXPORTS)
