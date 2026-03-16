from __future__ import annotations

from typing import Any


def build_phase4_proxy_lean_runtime_payload(
    *,
    lean_root: str,
    launcher_config: str,
    launcher_config_exists: bool,
    launcher_dll: str,
    launcher_dll_exists: bool,
    dotnet_available: bool,
    execution_mode: str,
) -> dict[str, Any]:
    return {
        "lean_root": str(lean_root),
        "launcher_config": str(launcher_config),
        "launcher_config_exists": bool(launcher_config_exists),
        "launcher_dll": str(launcher_dll),
        "launcher_dll_exists": bool(launcher_dll_exists),
        "dotnet_available": bool(dotnet_available),
        "execution_mode": str(execution_mode),
    }


def build_phase4_track_report_payload(
    *,
    manifest: dict[str, Any],
    track_id: str,
    profile: dict[str, Any],
    checkpoint_path: str,
    env_kwargs: dict[str, Any],
    use_true_lean: bool,
    n_days: int,
    total_return: float,
    cagr: float,
    annualized_volatility: float,
    sharpe: float,
    max_drawdown: float,
    avg_turnover_ratio: float,
    avg_orders_per_day: float,
    execution_failure_rate: float,
    attempted_orders: int,
    failed_orders: int,
    tracking_threshold_pct: float,
    tracking_passed: bool,
    tracking_metrics: dict[str, Any],
    artifacts: dict[str, Any],
    lean_runtime_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "manifest": manifest,
        "track_id": str(track_id),
        "profile": dict(profile),
        "policy": {
            "loader": "PolicyLoader",
            "checkpoint_path": str(checkpoint_path),
        },
        "execution": {
            "k_live": int(env_kwargs["topk"]) if env_kwargs.get("topk") is not None else None,
            "band_weight": float(env_kwargs.get("band_weight", 0.0)),
            "band_notional": float(env_kwargs.get("band_notional", 0.0)),
            "min_weight": float(env_kwargs.get("min_weight", 0.0)),
            "min_trade_notional": float(env_kwargs.get("min_trade_notional", 0.0)),
            "execution_mode": str(env_kwargs.get("execution_mode", "EOD")),
            "lean_backend": "lean_launcher" if use_true_lean else "proxy_ledger_replay",
        },
        "metrics": {
            "n_days": int(n_days),
            "total_return": float(total_return),
            "cagr": float(cagr),
            "annualized_volatility": float(annualized_volatility),
            "sharpe": float(sharpe),
            "max_drawdown": float(max_drawdown),
            "avg_turnover_ratio": float(avg_turnover_ratio),
            "avg_orders_per_day": float(avg_orders_per_day),
            "execution_failure_rate": float(execution_failure_rate),
            "attempted_orders": int(attempted_orders),
            "failed_orders": int(failed_orders),
        },
        "tracking": {
            "threshold_pct": float(tracking_threshold_pct),
            "passed": bool(tracking_passed),
            "metrics": dict(tracking_metrics),
        },
        "artifacts": dict(artifacts),
    }
    if use_true_lean and lean_runtime_state is not None:
        payload["lean_runtime"] = {
            **dict(lean_runtime_state),
            "execution_mode": "lean_launcher",
        }
    return payload


def build_phase4_local_lean_sanity_report_payload(
    *,
    manifest: dict[str, Any],
    dry_run: bool,
    threshold_pct: float,
    passed: bool,
    metrics: dict[str, Any],
    artifacts: dict[str, Any],
    lean_runtime: dict[str, Any],
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "threshold_pct": float(threshold_pct),
        "passed": bool(passed),
        "metrics": dict(metrics),
        "artifacts": dict(artifacts),
        "lean_runtime": dict(lean_runtime),
    }


def build_phase4_local_lean_sanity_instructions(
    *,
    lean_root: str,
    launcher_config: str,
) -> str:
    return (
        "LEAN parity bridge package generated.\n"
        f"LEAN root: {lean_root}\n"
        f"Launcher config template: {launcher_config}\n"
        "Use weights_bridge.csv as the deterministic target-weight feed in Algorithm.Python.\n"
        "When dotnet + launcher are available, run QuantConnect.Lean.Launcher.dll with an algorithm\n"
        "that replays weights_bridge.csv and compare its equity curve against local_ledger.csv.\n"
    )


def build_phase4_lean_sanity_model_report_payload(
    *,
    manifest: dict[str, Any],
    model_id: str,
    best_model_path: str,
    source_checkpoint_path: str | None,
    git_sha: str,
    threshold_ratio: float,
    threshold_pct: float,
    sanity_metrics: dict[str, Any],
    legacy_max_abs_tracking_error_pct: float,
    passed: bool,
    artifacts: dict[str, Any],
    track_report_path: str,
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "model_id": str(model_id),
        "best_model_path": str(best_model_path),
        "source_checkpoint_path": source_checkpoint_path,
        "git_sha": str(git_sha),
        "run_mode": "REAL",
        "thresholds": {
            "max_equity_tracking_error": float(threshold_ratio),
            "max_equity_tracking_error_pct": float(threshold_pct),
            "failure_condition": "equity_tracking_error >= max_equity_tracking_error",
        },
        "metrics": {
            **dict(sanity_metrics),
            "legacy_max_abs_tracking_error_pct": float(legacy_max_abs_tracking_error_pct),
        },
        "passed": bool(passed),
        "artifacts": dict(artifacts),
        "track_report_path": str(track_report_path),
    }


def build_phase4_lean_sanity_model_result_payload(
    *,
    track_id: str,
    model_id: str,
    variant: str,
    algorithm: str,
    best_model_path: str,
    source_checkpoint_path: str | None,
    equity_tracking_error: float,
    equity_tracking_error_pct: float,
    turnover_diff: float,
    cost_diff: float,
    passed: bool,
    sanity_report_path: str,
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    return {
        "track_id": str(track_id),
        "model_id": str(model_id),
        "variant": str(variant),
        "algorithm": str(algorithm),
        "best_model_path": str(best_model_path),
        "source_checkpoint_path": source_checkpoint_path,
        "equity_tracking_error": float(equity_tracking_error),
        "equity_tracking_error_pct": float(equity_tracking_error_pct),
        "turnover_diff": float(turnover_diff),
        "cost_diff": float(cost_diff),
        "passed": bool(passed),
        "sanity_report_path": str(sanity_report_path),
        "artifacts": dict(artifacts),
    }


def build_phase4_lean_sanity_real_report_payload(
    *,
    manifest: dict[str, Any],
    source_best_models_report: str,
    source_best_models_run_mode: str,
    resolved_start_date: str,
    resolved_end_date: str,
    start_index: int,
    end_index: int,
    max_steps: int | None,
    threshold_ratio: float,
    threshold_pct: float,
    lean_runtime: dict[str, Any],
    models: list[dict[str, Any]],
    passed: bool,
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "run_mode": "REAL",
        "dry_run": False,
        "source_best_models_report": str(source_best_models_report),
        "source_best_models_run_mode": str(source_best_models_run_mode),
        "selection_rule": "target_top2_diffusion_with_min1_and_non_diffusion_fallback",
        "validation_window": {
            "start_date": str(resolved_start_date),
            "end_date": str(resolved_end_date),
            "start_index": int(start_index),
            "end_index": int(end_index),
            "n_calendar_days": int(end_index - start_index + 1),
            "max_steps": None if max_steps is None else int(max_steps),
        },
        "thresholds": {
            "max_equity_tracking_error": float(threshold_ratio),
            "max_equity_tracking_error_pct": float(threshold_pct),
            "failure_condition": "equity_tracking_error >= max_equity_tracking_error",
        },
        "lean_runtime": dict(lean_runtime),
        "models": list(models),
        "passed": bool(passed),
    }
