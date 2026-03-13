from __future__ import annotations

"""Common Phase 2/3 runtime helpers shared across payload/report/runtime modules."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _load_json_payload(path: Path) -> Any | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _phase3_trial_spec_path(run_dir: Path) -> Path:
    return run_dir / "trial_spec.json"


def _phase3_trial_state_path(run_dir: Path) -> Path:
    return run_dir / "trial_state.json"


def _phase3_trial_summary_path(run_dir: Path) -> Path:
    return run_dir / "trial_summary.json"


def _serialize_optional_path(path_like: Path | str | None) -> str | None:
    if path_like is None:
        return None
    return str(path_like)


def _to_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _to_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _to_optional_float(value: Any) -> float | None:
    try:
        resolved = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(resolved):
        return None
    return resolved


def _resolve_first_numeric(*values: Any) -> float | None:
    for value in values:
        resolved = _to_optional_float(value)
        if resolved is not None:
            return resolved
    return None


def _normalize_phase3_trial_status(status: Any) -> str:
    value = str(status).strip().lower()
    return value if value else "pending"


def _resolve_project_path_with_relocation(project_root: Path, path_like: str | Path) -> Path:
    path = Path(path_like)
    if not path.is_absolute():
        path = project_root / path
    if path.exists() or not path.is_absolute():
        return path

    project_name = project_root.name
    parts = path.parts
    for idx, part in enumerate(parts):
        if part != project_name:
            continue
        candidate = project_root.joinpath(*parts[idx + 1 :])
        if candidate.exists():
            return candidate
    return path


def _normalize_fold_date(value: Any, *, field: str) -> str:
    if value is None:
        raise ValueError(f"Fold field '{field}' is required.")
    text = str(value).strip()
    if not text:
        raise ValueError(f"Fold field '{field}' is required.")
    try:
        return str(pd.Timestamp(text).date())
    except Exception as exc:  # pragma: no cover - defensive parse guard
        raise ValueError(f"Invalid fold date for '{field}': {value!r}") from exc


def _resolve_validation_folds(
    stage_cfg: dict[str, Any],
    *,
    runtime_mode: str,
    stage_name: str,
    project_root: Path,
) -> tuple[str | None, list[dict[str, str]]]:
    if runtime_mode != "REAL":
        return None, []

    fold_path_raw = stage_cfg.get("cv_folds_path", "conf/exec/cv_folds.yaml")
    folds_path = _resolve_project_path_with_relocation(project_root, Path(str(fold_path_raw)))
    if not folds_path.exists():
        raise FileNotFoundError(f"{stage_name} REAL requires fold config: {folds_path}")

    with folds_path.open("r", encoding="utf-8") as fp:
        payload = yaml.safe_load(fp) or {}

    folds_raw = payload.get("folds")
    if not isinstance(folds_raw, list) or not folds_raw:
        raise ValueError(f"{stage_name} REAL requires non-empty folds list in {folds_path}.")

    normalized_folds: list[dict[str, str]] = []
    prev_train_end: pd.Timestamp | None = None
    prev_val_end: pd.Timestamp | None = None
    for idx, fold in enumerate(folds_raw, start=1):
        if not isinstance(fold, dict):
            raise ValueError(f"{stage_name} fold entry #{idx} must be a mapping.")
        fold_id = str(fold.get("fold_id", f"fold_{idx}"))
        train_end = _normalize_fold_date(fold.get("train_end"), field=f"{fold_id}.train_end")
        val_start = _normalize_fold_date(fold.get("val_start"), field=f"{fold_id}.val_start")
        val_end = _normalize_fold_date(fold.get("val_end"), field=f"{fold_id}.val_end")
        train_end_ts = pd.Timestamp(train_end)
        val_start_ts = pd.Timestamp(val_start)
        val_end_ts = pd.Timestamp(val_end)
        if train_end_ts >= val_start_ts:
            raise ValueError(
                f"{stage_name} fold {fold_id} requires train_end < val_start; "
                f"got train_end={train_end}, val_start={val_start}.",
            )
        if val_end_ts < val_start_ts:
            raise ValueError(
                f"{stage_name} fold {fold_id} requires val_end >= val_start; "
                f"got val_start={val_start}, val_end={val_end}.",
            )
        if prev_train_end is not None and train_end_ts < prev_train_end:
            raise ValueError(
                f"{stage_name} folds must be chronological with non-decreasing train_end; "
                f"fold {fold_id} has train_end={train_end} earlier than previous {prev_train_end.date()}.",
            )
        if prev_val_end is not None and val_start_ts <= prev_val_end:
            raise ValueError(
                f"{stage_name} folds must be non-overlapping in validation windows; "
                f"fold {fold_id} has val_start={val_start} not after previous val_end={prev_val_end.date()}.",
            )
        normalized_folds.append(
            {
                "fold_id": fold_id,
                "train_end": train_end,
                "val_start": val_start,
                "val_end": val_end,
            },
        )
        prev_train_end = train_end_ts
        prev_val_end = val_end_ts

    if len(normalized_folds) < 4:
        raise ValueError(
            f"{stage_name} REAL requires at least 4 folds, got {len(normalized_folds)} "
            f"from {folds_path}.",
        )

    return str(folds_path), normalized_folds


def _assert_real_k_train_locked_to_15(
    *,
    stage_name: str,
    runtime_mode: str,
    env_cfg: dict[str, Any],
    search_cfg: dict[str, Any] | None = None,
    require_search_topk: bool = False,
) -> None:
    if str(runtime_mode).strip().upper() != "REAL":
        return

    env_topk_raw = env_cfg.get("topk")
    if env_topk_raw is not None and int(env_topk_raw) != 15:
        raise ValueError(
            f"{stage_name} REAL requires env.topk=15 (K_train lock), got {env_topk_raw}.",
        )

    if search_cfg is None:
        return
    search_topk_raw = search_cfg.get("topk")
    if search_topk_raw is None:
        if require_search_topk:
            raise ValueError(
                f"{stage_name} REAL requires explicit search.topk=[15] (K_train lock).",
            )
        return
    search_topk_values = {
        int(value)
        for value in _as_list(search_topk_raw)
        if value is not None
    }
    if search_topk_values and search_topk_values != {15}:
        raise ValueError(
            f"{stage_name} REAL requires search.topk fixed to [15] (K_train lock), "
            f"got {sorted(search_topk_values)}.",
        )


def _evaluate_policy_with_validation_folds(
    policy: Any,
    *,
    env_kwargs: dict[str, Any],
    seed: int,
    validation_folds: list[dict[str, str]],
    evaluate_policy_fn: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    if not validation_folds:
        metrics = evaluate_policy_fn(
            policy,
            env_kwargs=env_kwargs,
            seed=seed,
        )
        metrics_by_fold = [
            {
                "fold_id": "fold_1",
                "val_sharpe": float(metrics["val_sharpe"]),
                "total_return": float(metrics["total_return"]),
                "max_drawdown": float(metrics["max_drawdown"]),
                "turnover": float(metrics["turnover"]),
                "action_entropy": float(metrics.get("action_entropy", 0.0)),
                "avg_cash_weight": float(metrics.get("avg_cash_weight", metrics.get("cash_ratio", 0.0))),
                "avg_net_stock_exposure": float(metrics.get("avg_net_stock_exposure", 0.0)),
                "avg_gross_stock_exposure": float(metrics.get("avg_gross_stock_exposure", 0.0)),
                "avg_invested_ratio": float(metrics.get("avg_invested_ratio", 0.0)),
                "cash_ratio": float(metrics.get("cash_ratio", 0.0)),
                "max_weight": float(metrics.get("max_weight", 0.0)),
            },
        ]
        metrics_agg, val_score = _build_metrics_payload_from_folds(metrics_by_fold)
        return metrics_by_fold, metrics_agg, val_score

    metrics_by_fold: list[dict[str, Any]] = []
    for idx, fold in enumerate(validation_folds, start=1):
        fold_env_kwargs = dict(env_kwargs)
        fold_env_kwargs["episode_start_date"] = fold["val_start"]
        fold_env_kwargs["episode_end_date"] = fold["val_end"]
        fold_metrics = evaluate_policy_fn(
            policy,
            env_kwargs=fold_env_kwargs,
            seed=seed + idx,
        )
        metrics_by_fold.append(
            {
                "fold_id": fold["fold_id"],
                "train_end": fold.get("train_end"),
                "val_start": fold["val_start"],
                "val_end": fold["val_end"],
                "val_sharpe": float(fold_metrics["val_sharpe"]),
                "total_return": float(fold_metrics["total_return"]),
                "max_drawdown": float(fold_metrics["max_drawdown"]),
                "turnover": float(fold_metrics["turnover"]),
                "action_entropy": float(fold_metrics.get("action_entropy", 0.0)),
                "avg_cash_weight": float(
                    fold_metrics.get("avg_cash_weight", fold_metrics.get("cash_ratio", 0.0)),
                ),
                "avg_net_stock_exposure": float(fold_metrics.get("avg_net_stock_exposure", 0.0)),
                "avg_gross_stock_exposure": float(fold_metrics.get("avg_gross_stock_exposure", 0.0)),
                "avg_invested_ratio": float(fold_metrics.get("avg_invested_ratio", 0.0)),
                "cash_ratio": float(fold_metrics.get("cash_ratio", 0.0)),
                "max_weight": float(fold_metrics.get("max_weight", 0.0)),
            },
        )

    metrics_agg, val_score = _build_metrics_payload_from_folds(metrics_by_fold)
    return metrics_by_fold, metrics_agg, val_score


def _build_metrics_payload_from_folds(
    metrics_by_fold: list[dict[str, Any]],
) -> tuple[dict[str, Any], float]:
    if not metrics_by_fold:
        raise ValueError("metrics_by_fold cannot be empty.")

    sharpe_values = [float(item["val_sharpe"]) for item in metrics_by_fold]
    total_return_values = [float(item["total_return"]) for item in metrics_by_fold]
    max_drawdown_values = [
        value
        for value in (
            _to_optional_float(item.get("max_drawdown"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    turnover_values = [
        value
        for value in (
            _to_optional_float(item.get("turnover"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    action_entropy_values = [
        value
        for value in (
            _to_optional_float(item.get("action_entropy"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    cash_ratio_values = [
        value
        for value in (
            _resolve_first_numeric(
                item.get("avg_cash_weight"),
                item.get("cash_ratio"),
            )
            for item in metrics_by_fold
        )
        if value is not None
    ]
    net_stock_exposure_values = [
        value
        for value in (
            _to_optional_float(item.get("avg_net_stock_exposure"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    gross_stock_exposure_values = [
        value
        for value in (
            _to_optional_float(item.get("avg_gross_stock_exposure"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    invested_ratio_values = [
        value
        for value in (
            _to_optional_float(item.get("avg_invested_ratio"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    max_weight_values = [
        value
        for value in (
            _to_optional_float(item.get("max_weight"))
            for item in metrics_by_fold
        )
        if value is not None
    ]
    metrics_agg = {
        "n_folds": len(metrics_by_fold),
        "val_sharpe_mean": float(np.mean(sharpe_values)),
        "total_return_mean": float(np.mean(total_return_values)),
        "max_drawdown_mean": (
            None if not max_drawdown_values else float(np.mean(max_drawdown_values))
        ),
        "turnover_mean": None if not turnover_values else float(np.mean(turnover_values)),
        "action_entropy_mean": (
            None if not action_entropy_values else float(np.mean(action_entropy_values))
        ),
        "avg_cash_weight": None if not cash_ratio_values else float(np.mean(cash_ratio_values)),
        "cash_ratio_mean": None if not cash_ratio_values else float(np.mean(cash_ratio_values)),
        "avg_net_stock_exposure": (
            None if not net_stock_exposure_values else float(np.mean(net_stock_exposure_values))
        ),
        "avg_gross_stock_exposure": (
            None if not gross_stock_exposure_values else float(np.mean(gross_stock_exposure_values))
        ),
        "avg_invested_ratio": (
            None if not invested_ratio_values else float(np.mean(invested_ratio_values))
        ),
        "max_weight_mean": None if not max_weight_values else float(np.mean(max_weight_values)),
    }
    val_score = float(metrics_agg["val_sharpe_mean"])
    return metrics_agg, val_score
