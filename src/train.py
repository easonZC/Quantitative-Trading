from __future__ import annotations

from typing import Any, Callable

from src import train_impl as _impl
from src.runners.phase2_matrix import run_matrix_18_sac
from src.runners.phase3_auto_iteration import run_structural_auto_iteration
from src.runners.phase3_final_optuna import run_final_optuna_tuning
from src.runners.phase4_four_track import run_four_track_lean_final_backtest
from src.runners.phase4_four_track_lean_final_real import run_phase4_four_track_lean_final_real
from src.runners.phase4_external_benchmark_report_real import run_phase4_external_benchmark_report_real
from src.runners.phase4_friction_calibration_real import run_phase4_friction_calibration_real
from src.runners.phase4_physical_friction_calibration import run_physical_friction_calibration
from src.runners.phase4_local_lean_sanity import run_local_lean_sanity
from src.runners.phase4_lean_sanity_real import run_phase4_lean_sanity_real
from src.runners.phase4_paper import run_phase_b_paper_trading
from src.runners.phase4_production_report import run_production_report
from src.runners.phase4_production_report_real import run_phase4_production_report_real

RunnerCallable = Callable[..., None]

_RUNNER_DISPATCH: dict[str, RunnerCallable] = {
    "tcn_sac_sanity": _impl.run_tcn_sac_sanity,
    "tcn_bc_pretrain": _impl.run_tcn_bc_pretrain,
    "matrix_18_sac": run_matrix_18_sac,
    "extract_baseline_models": _impl.run_extract_baseline_models,
    "structural_auto_iteration": run_structural_auto_iteration,
    "final_optuna_tuning": run_final_optuna_tuning,
    "physical_friction_calibration": run_physical_friction_calibration,
    "local_lean_sanity": run_local_lean_sanity,
    "phase4_lean_sanity_real": run_phase4_lean_sanity_real,
    "phase4_friction_calibration_real": run_phase4_friction_calibration_real,
    "phase4_four_track_lean_final_real": run_phase4_four_track_lean_final_real,
    "phase4_external_benchmark_report_real": run_phase4_external_benchmark_report_real,
    "four_track_lean_final_backtest": run_four_track_lean_final_backtest,
    "phase_b_paper_trading": run_phase_b_paper_trading,
    "production_report": run_production_report,
    "phase4_production_report_real": run_phase4_production_report_real,
}


def _build_parser():
    return _impl._build_parser()


def dispatch(config_path: str, *, dry_run: bool) -> None:
    config = _impl._load_config(config_path)
    _impl._resolve_run_mode(config, dry_run=bool(dry_run))

    runner = str(config.get("runner", "tcn_sac_sanity")).strip().lower()
    runner_fn = _RUNNER_DISPATCH.get(runner)
    if runner_fn is None:
        raise ValueError(f"Unknown runner: {runner}")

    runner_fn(config=config, dry_run=bool(dry_run))


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    dispatch(args.config, dry_run=bool(args.dry_run))


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))


if __name__ == "__main__":
    main()
