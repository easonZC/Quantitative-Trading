from __future__ import annotations

import ast
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src import train_impl as impl
from src.envs import StockEnv


DEFAULT_TRUE_LEAN_DOTNET_PATH = "/root/.dotnet/dotnet"
DEFAULT_TRUE_LEAN_PYTHONNET_PYDLL = str(
    (impl.PROJECT_ROOT / ".phase3-py311" / "lib" / "libpython3.11.so").resolve()
)


@dataclass(frozen=True)
class Phase4TrackRun:
    track_id: str
    track_dir: Path
    report_path: Path
    track_payload: dict[str, Any]
    local_ledger_path: Path
    lean_ledger_path: Path | None
    tracking_error_pct: float
    tracking_flag: str


def build_phase4_track_row(
    *,
    base_fields: dict[str, Any],
    metrics: dict[str, Any],
    track: Phase4TrackRun,
    holdings: dict[str, Any] | None = None,
    include_lean_ledger_path: bool = False,
) -> dict[str, Any]:
    row = dict(base_fields)
    row.update(metrics)
    if holdings:
        row.update(holdings)
    row["tracking_error_pct"] = track.tracking_error_pct
    row["tracking_flag"] = track.tracking_flag
    row["track_report_path"] = str(track.report_path)
    row["local_ledger_path"] = str(track.local_ledger_path)
    if include_lean_ledger_path:
        row["lean_ledger_path"] = (
            str(track.lean_ledger_path) if track.lean_ledger_path is not None else None
        )
    return row


def parse_weights_assets(series: pd.Series) -> np.ndarray:
    assets: list[Any] = []
    for item in series.to_numpy():
        if isinstance(item, str):
            try:
                assets.append(json.loads(item))
            except json.JSONDecodeError:
                try:
                    assets.append(ast.literal_eval(item))
                except (SyntaxError, ValueError):
                    assets.append([])
        else:
            assets.append(item)

    if not assets:
        return np.zeros((0, 0), dtype=np.float64)

    matrix = np.vstack([np.asarray(row, dtype=np.float64).reshape(-1) for row in assets])
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    return matrix


def compute_holdings_summary(ledger: pd.DataFrame) -> dict[str, float]:
    if ledger.empty:
        return {
            "avg_cash_weight": 0.0,
            "avg_holdings": 0.0,
            "avg_top1_weight": 0.0,
            "avg_top5_weight": 0.0,
            "avg_top10_weight": 0.0,
            "effective_holdings": 0.0,
            "zero_stock_days": 0.0,
        }

    weights_assets = parse_weights_assets(ledger["weights_assets"])
    weights_cash = ledger["weights_cash"].to_numpy(dtype=np.float64)

    if weights_assets.size == 0:
        return {
            "avg_cash_weight": float(np.mean(weights_cash)) if weights_cash.size else 0.0,
            "avg_holdings": 0.0,
            "avg_top1_weight": 0.0,
            "avg_top5_weight": 0.0,
            "avg_top10_weight": 0.0,
            "effective_holdings": 0.0,
            "zero_stock_days": float(len(ledger)),
        }

    mask = weights_assets > 1e-9
    avg_holdings = float(np.mean(mask.sum(axis=1)))

    sorted_weights = np.sort(weights_assets, axis=1)
    top1 = sorted_weights[:, -1]
    top5 = sorted_weights[:, -5:].sum(axis=1) if weights_assets.shape[1] >= 5 else sorted_weights.sum(axis=1)
    top10 = sorted_weights[:, -10:].sum(axis=1) if weights_assets.shape[1] >= 10 else sorted_weights.sum(axis=1)

    sum_sq = np.sum(np.square(weights_assets), axis=1)
    effective = np.where(sum_sq > 1e-12, 1.0 / sum_sq, 0.0)
    zero_stock_days = float(np.sum(weights_assets.sum(axis=1) <= 1e-12))

    return {
        "avg_cash_weight": float(np.mean(weights_cash)) if weights_cash.size else 0.0,
        "avg_holdings": avg_holdings,
        "avg_top1_weight": float(np.mean(top1)),
        "avg_top5_weight": float(np.mean(top5)),
        "avg_top10_weight": float(np.mean(top10)),
        "effective_holdings": float(np.mean(effective)),
        "zero_stock_days": zero_stock_days,
    }


def tracking_flag(
    tracking_error_pct: float,
    *,
    warning_threshold: float = 10.0,
    veto_threshold: float = 25.0,
) -> str:
    if tracking_error_pct > veto_threshold:
        return "veto"
    if tracking_error_pct > warning_threshold:
        return "warning"
    return "ok"


def select_true_lean_candidates(
    local_df: pd.DataFrame,
    *,
    baseline_setting_id: str = "baseline",
    max_candidates: int = 3,
) -> list[str]:
    grid_df = local_df[local_df["setting_id"] != baseline_setting_id].copy()
    if grid_df.empty:
        return [baseline_setting_id]

    best_sharpe = grid_df.sort_values("sharpe", ascending=False).iloc[0]["setting_id"]
    best_return = grid_df.sort_values("total_return", ascending=False).iloc[0]["setting_id"]

    grid_df["rank_sharpe"] = grid_df["sharpe"].rank(ascending=False, method="min")
    grid_df["rank_return"] = grid_df["total_return"].rank(ascending=False, method="min")
    grid_df["rank_dd"] = grid_df["max_drawdown"].rank(ascending=True, method="min")
    grid_df["rank_score"] = (grid_df["rank_sharpe"] + grid_df["rank_return"] + grid_df["rank_dd"]) / 3.0
    balanced = grid_df.sort_values("rank_score", ascending=True).iloc[0]["setting_id"]

    ordered = [baseline_setting_id, best_sharpe, balanced]
    unique: list[str] = []
    for setting_id in ordered:
        if setting_id not in unique:
            unique.append(str(setting_id))

    if len(unique) < max_candidates and best_return not in unique:
        unique.append(str(best_return))
    return unique[:max_candidates]


def resolve_target_profiles(
    best_models_report: Path,
    *,
    model_ids: Sequence[str],
    max_tracks: int = 4,
) -> list[dict[str, Any]]:
    profiles = impl._load_final_backtest_model_profiles(
        best_models_report,
        dry_run=False,
        max_tracks=max_tracks,
    )
    profile_by_id = {str(profile.get("model_id")): profile for profile in profiles}
    missing = [model_id for model_id in model_ids if model_id not in profile_by_id]
    if missing:
        raise RuntimeError(
            "Target model_id not found in best_models_report: " + ", ".join(missing),
        )
    return [profile_by_id[model_id] for model_id in model_ids]


def resolve_target_profile(
    best_models_report: Path,
    *,
    model_id: str,
    max_tracks: int = 4,
) -> dict[str, Any]:
    return resolve_target_profiles(
        best_models_report,
        model_ids=[model_id],
        max_tracks=max_tracks,
    )[0]


def build_execution_env_kwargs(
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    *,
    profile: dict[str, Any],
    topk: int,
    band_weight: float = 0.005,
    band_notional: float = 25.0,
    min_weight: float = 0.0,
    min_trade_notional: float = 25.0,
    force_stock_exposure: float | None = None,
) -> dict[str, Any]:
    env_kwargs = impl._build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profile["logit_scale"]),
        cash_scale=float(profile["cash_scale"]),
        topk=int(topk),
    )
    env_kwargs["band_weight"] = float(band_weight)
    env_kwargs["band_notional"] = float(band_notional)
    env_kwargs["min_weight"] = float(min_weight)
    env_kwargs["min_trade_notional"] = float(min_trade_notional)
    env_kwargs["force_stock_exposure"] = force_stock_exposure
    return env_kwargs


def configure_true_lean_process_env(
    lean_cfg: dict[str, Any],
    *,
    dotnet_path: str = DEFAULT_TRUE_LEAN_DOTNET_PATH,
    pythonnet_pydll: str = DEFAULT_TRUE_LEAN_PYTHONNET_PYDLL,
) -> None:
    lean_cfg.setdefault("dotnet_path", dotnet_path)
    dotnet_parent = str(Path(str(lean_cfg["dotnet_path"])).parent)
    current_path = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{dotnet_parent}:{current_path}" if current_path else dotnet_parent
    os.environ["PYTHONNET_PYDLL"] = pythonnet_pydll


def resolve_phase4_eval_window(
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    *,
    profile: dict[str, Any],
    phase_cfg: dict[str, Any],
    topk: int = 8,
    env_class: type[StockEnv] = StockEnv,
) -> tuple[int, int, object, object]:
    probe_env_kwargs = impl._build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=float(profile["logit_scale"]),
        cash_scale=float(profile["cash_scale"]),
        topk=int(topk),
    )
    probe_env = env_class(**probe_env_kwargs)
    try:
        start_date = impl._parse_calendar_date(
            phase_cfg.get("blind_start_date", impl.PHASE4_REAL_BLIND_START_DATE),
            field_name="four_track_final_real.blind_start_date",
        )
        end_date = impl._parse_calendar_date(
            phase_cfg.get("blind_end_date", impl.PHASE4_REAL_BLIND_END_DATE),
            field_name="four_track_final_real.blind_end_date",
        )
        start_idx, end_idx = impl._resolve_eval_window_indices(
            calendar=probe_env.calendar,
            start_date=start_date,
            end_date=end_date,
        )
        resolved_start = pd.Timestamp(probe_env.calendar[start_idx]).date()
        resolved_end = pd.Timestamp(probe_env.calendar[end_idx]).date()
        return start_idx, end_idx, resolved_start, resolved_end
    finally:
        probe_env.close()


def require_real_lean_runtime(
    lean_cfg: dict[str, Any],
    *,
    stage_name: str,
) -> dict[str, Any]:
    runtime_state = impl._assert_real_lean_runtime_available(
        lean_cfg=lean_cfg,
        stage_name=stage_name,
    )
    impl._assert_real_stage_no_proxy_backend(
        stage_name=stage_name,
        execution_mode=str(runtime_state.get("execution_mode", "")),
    )
    return runtime_state


def run_phase4_track(
    *,
    profile: dict[str, Any],
    env_kwargs: dict[str, Any],
    fee_schedule: Any,
    start_idx: int,
    end_idx: int,
    output_root: Path,
    track_token: str,
    manifest: dict[str, Any] | None = None,
    lean_cfg: dict[str, Any] | None = None,
    lean_runtime_state: dict[str, Any] | None = None,
    use_true_lean: bool,
    max_steps: int | None = None,
    tracking_threshold_pct: float = 10.0,
    project_root: Path = impl.PROJECT_ROOT,
) -> Phase4TrackRun:
    track_slug = impl._sanitize_track_token(str(profile["model_id"]))
    track_id = f"{track_slug}_{track_token}"
    track_dir = output_root / track_id
    track_dir.mkdir(parents=True, exist_ok=True)

    result = impl._run_single_final_backtest_track(
        track_id=track_id,
        profile=profile,
        env_kwargs=env_kwargs,
        fee_schedule=fee_schedule,
        start_idx=start_idx,
        end_idx=end_idx,
        max_steps=max_steps,
        tracking_threshold_pct=float(tracking_threshold_pct),
        track_dir=track_dir,
        manifest=manifest or {},
        lean_cfg=lean_cfg,
        lean_runtime_state=lean_runtime_state,
        use_true_lean=use_true_lean,
    )

    with result.report_path.open("r", encoding="utf-8") as fp:
        track_payload = json.load(fp) or {}

    artifacts = dict(track_payload.get("artifacts", {}))
    local_ledger_path = resolve_track_artifact(
        artifacts.get("local_ledger"),
        base_dir=result.report_path.parent,
        project_root=project_root,
        label="local_ledger",
    )

    lean_ledger_path: Path | None = None
    if use_true_lean:
        lean_ledger_path = resolve_track_artifact(
            artifacts.get("lean_ledger"),
            base_dir=result.report_path.parent,
            project_root=project_root,
            label="lean_ledger",
        )

    tracking_error_pct = float(
        track_payload.get("tracking", {})
        .get("metrics", {})
        .get("max_abs_tracking_error_pct", 0.0),
    )
    return Phase4TrackRun(
        track_id=track_id,
        track_dir=track_dir,
        report_path=result.report_path,
        track_payload=track_payload,
        local_ledger_path=local_ledger_path,
        lean_ledger_path=lean_ledger_path,
        tracking_error_pct=tracking_error_pct,
        tracking_flag=tracking_flag(tracking_error_pct),
    )


def resolve_track_artifact(
    raw: Any,
    *,
    base_dir: Path,
    project_root: Path,
    label: str,
) -> Path:
    if raw is None:
        raise FileNotFoundError(f"Missing artifact: {label}")

    path = Path(str(raw))
    if path.is_absolute() and path.exists():
        return path

    candidate = (base_dir / path).resolve()
    if candidate.exists():
        return candidate

    candidate = (project_root / path).resolve()
    if candidate.exists():
        return candidate

    raise FileNotFoundError(f"Artifact for {label} does not exist: {path}")
