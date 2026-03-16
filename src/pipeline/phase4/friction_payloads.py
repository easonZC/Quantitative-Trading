from __future__ import annotations

from typing import Any, Callable


def build_phase4_friction_per_model_results(
    results: list[Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in results:
        rows.append(
            {
                "model_id": str(item.model_id),
                "variant": str(item.variant),
                "algorithm": str(item.algorithm),
                "k_live": int(item.k_live),
                "band_weight": float(item.band_weight),
                "band_notional": float(item.band_notional),
                "min_weight": float(item.min_weight),
                "min_trade_notional": float(item.min_trade_notional),
                "n_days": int(item.n_days),
                "avg_orders_per_day": float(item.avg_orders_per_day),
                "execution_failure_rate": float(item.execution_failure_rate),
                "attempted_orders": int(item.attempted_orders),
                "failed_orders": int(item.failed_orders),
                "mean_turnover_ratio": float(item.mean_turnover_ratio),
                "val_sharpe": float(item.val_sharpe),
                "total_return": float(item.total_return),
                "max_drawdown": float(item.max_drawdown),
                "fold_id": str(item.fold_id),
            },
        )
    return rows


def build_phase4_friction_report_payload(
    *,
    manifest: dict[str, Any],
    dry_run: bool,
    source_best_models_report: str,
    start_date: str,
    end_date: str,
    start_index: int,
    end_index: int,
    max_steps: int | None,
    order_weight: float,
    failure_weight: float,
    candidate_grid_size: int,
    model_profiles: list[dict[str, Any]],
    best_candidate: dict[str, Any],
    aggregate_results: list[dict[str, Any]],
    per_model_results: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "dry_run": bool(dry_run),
        "source_best_models_report": str(source_best_models_report),
        "validation_window": {
            "start_date": str(start_date),
            "end_date": str(end_date),
            "start_index": int(start_index),
            "end_index": int(end_index),
            "n_calendar_days": int(end_index - start_index + 1),
            "forced_max_steps": None if max_steps is None else int(max_steps),
        },
        "objective": {
            "order_weight": float(order_weight),
            "failure_weight": float(failure_weight),
            "score_formula": "score = order_weight * avg_orders_per_day + failure_weight * execution_failure_rate",
        },
        "candidate_grid_size": int(candidate_grid_size),
        "model_profiles": list(model_profiles),
        "best_candidate": dict(best_candidate),
        "aggregate_results": list(aggregate_results),
        "per_model_results": list(per_model_results),
    }


def build_phase4_friction_real_trial_row(item: Any) -> dict[str, Any]:
    return {
        "model_id": str(item.model_id),
        "variant": str(item.variant),
        "algorithm": str(item.algorithm),
        "fold_id": str(item.fold_id),
        "k_live": int(item.k_live),
        "band_weight": float(item.band_weight),
        "band_notional": float(item.band_notional),
        "min_weight": float(item.min_weight),
        "min_trade_notional": float(item.min_trade_notional),
        "n_days": int(item.n_days),
        "return": float(item.total_return),
        "sharpe": float(item.val_sharpe),
        "max_drawdown": float(item.max_drawdown),
        "turnover": float(item.mean_turnover_ratio),
        "exec_fail_rate": float(item.execution_failure_rate),
        "avg_orders_per_day": float(item.avg_orders_per_day),
        "attempted_orders": int(item.attempted_orders),
        "failed_orders": int(item.failed_orders),
    }


def build_phase4_friction_real_per_trial_results(
    results: list[Any],
    *,
    row_decorator: Callable[[dict[str, Any], Any], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in results:
        row = build_phase4_friction_real_trial_row(item)
        if row_decorator is not None:
            row = row_decorator(dict(row), item)
        rows.append(row)
    return rows


def build_phase4_friction_real_selected_params(
    *,
    best_candidate: dict[str, Any],
) -> dict[str, Any]:
    return {
        "K_live": int(best_candidate["k_live"]),
        "rebalance_band": {
            "band_weight": float(best_candidate["band_weight"]),
            "band_notional": float(best_candidate["band_notional"]),
        },
        "execution_thresholds": {
            "min_weight": float(best_candidate.get("min_weight", 0.0)),
            "min_trade_notional": float(best_candidate.get("min_trade_notional", 0.0)),
        },
    }


def build_phase4_friction_real_report_payload(
    *,
    manifest: dict[str, Any],
    report_runtime: dict[str, Any],
    alignment_registry_path: str,
    source_best_models_report: str,
    source_best_models_run_mode: str,
    cv_folds_path: str,
    friction_grid_path: str,
    validation_folds: list[dict[str, Any]],
    order_weight: float,
    failure_weight: float,
    candidate_grid_size: int,
    model_profiles: list[dict[str, Any]],
    best_candidate: dict[str, Any],
    aggregate_results: list[dict[str, Any]],
    per_trial_results: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "run_mode": "REAL",
        "dry_run": False,
        "report_runtime": dict(report_runtime),
        "alignment_registry_path": str(alignment_registry_path),
        "source_best_models_report": str(source_best_models_report),
        "source_best_models_run_mode": str(source_best_models_run_mode),
        "cv_folds_path": str(cv_folds_path),
        "friction_grid_path": str(friction_grid_path),
        "validation_folds": list(validation_folds),
        "guardrails": {
            "strict_pre_2024_only": True,
            "max_allowed_end_date": "2023-12-31",
            "hard_error_on_2024_plus": True,
            "message": "严禁在 2024-2026 测试区间拟合，检测到越界将直接报错。",
        },
        "objective": {
            "order_weight": float(order_weight),
            "failure_weight": float(failure_weight),
            "score_formula": "score = order_weight * avg_orders_per_day + failure_weight * execution_failure_rate",
        },
        "candidate_grid_size": int(candidate_grid_size),
        "model_profiles": list(model_profiles),
        "best_candidate": dict(best_candidate),
        "selected_friction_params": build_phase4_friction_real_selected_params(
            best_candidate=best_candidate,
        ),
        "aggregate_results": list(aggregate_results),
        "per_trial_results": list(per_trial_results),
    }
