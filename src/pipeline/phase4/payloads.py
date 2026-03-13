from __future__ import annotations

from typing import Any


def build_phase4_paper_lean_runtime_payload(
    *,
    lean_root: str,
    launcher_config: str,
    launcher_config_exists: bool,
    launcher_dll: str,
    launcher_dll_exists: bool,
    dotnet_available: bool,
    execution_mode: str,
    exec_mode: str,
) -> dict[str, Any]:
    return {
        "lean_root": str(lean_root),
        "launcher_config": str(launcher_config),
        "launcher_config_exists": bool(launcher_config_exists),
        "launcher_dll": str(launcher_dll),
        "launcher_dll_exists": bool(launcher_dll_exists),
        "dotnet_available": bool(dotnet_available),
        "execution_mode": str(execution_mode),
        "exec_mode": str(exec_mode),
    }


def build_phase4_paper_report_payload(
    *,
    manifest: dict[str, Any],
    dry_run: bool,
    phase_b_price_table: dict[str, Any],
    source_four_track_report: str,
    source_friction_report: str,
    selected_profile: dict[str, Any],
    locked_execution_params: dict[str, Any],
    paper_window: dict[str, Any],
    tracking_threshold_pct: float,
    paper_metrics: dict[str, Any],
    track_report_path: str,
    lean_runtime: dict[str, Any],
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "phase_b_price_table": dict(phase_b_price_table),
        "source_four_track_report": str(source_four_track_report),
        "source_friction_report": str(source_friction_report),
        "selected_profile": dict(selected_profile),
        "locked_execution_params": dict(locked_execution_params),
        "paper_window": dict(paper_window),
        "tracking_threshold_pct": float(tracking_threshold_pct),
        "paper_metrics": dict(paper_metrics),
        "track_report_path": str(track_report_path),
        "lean_runtime": dict(lean_runtime),
    }


def build_phase4_paper_instructions(
    *,
    execution_mode: str,
    lean_exec_mode: str,
    model_id: str,
    k_live: int,
) -> str:
    return (
        "Phase B paper-trading package generated.\n"
        "price_mode_bt=raw, price_mode_exec=raw, DataNormalizationMode=Raw.\n"
        f"execution_mode={execution_mode} (LEAN exec_mode={lean_exec_mode}).\n"
        f"Use the selected profile {model_id} and keep locked K_live={k_live}.\n"
        "Replay paper_track/weights_bridge.csv in LEAN Algorithm.Python for pseudo-MOC fractional paper runs.\n"
    )
