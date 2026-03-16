#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import train_impl as impl
from src.metrics import compute_portfolio_metrics, compute_trading_metrics, read_ledger
from scripts.experiments.phase4_analysis_paths import resolve_phase4_sensitivity_run_dir
from scripts.experiments.phase4_experiment_helpers import (
    build_execution_env_kwargs,
    build_phase4_track_row,
    compute_holdings_summary,
    configure_true_lean_process_env,
    require_real_lean_runtime,
    resolve_phase4_eval_window,
    select_true_lean_candidates,
    resolve_target_profile,
    run_phase4_track,
)


TARGET_MODEL_ID = "diffusion_r1_PatchTST-Attn-EntmaxHard_diffusion_ql"

def _compute_ledger_metrics(
    ledger: pd.DataFrame,
    *,
    trading_days_per_year: float,
    risk_free_rate: float,
    min_trade_notional: float,
) -> dict[str, float]:
    nav = ledger["nav"].to_numpy(dtype=np.float64)
    log_returns = ledger["log_return"].to_numpy(dtype=np.float64)
    portfolio = compute_portfolio_metrics(
        nav_series=nav,
        log_returns=log_returns,
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
    )
    volatility = (
        float(np.sqrt(trading_days_per_year) * float(np.std(log_returns, ddof=1)))
        if log_returns.size >= 2
        else 0.0
    )
    trading = compute_trading_metrics(
        turnover_dollar=ledger["turnover"].to_numpy(dtype=np.float64),
        weights_cash=ledger["weights_cash"].to_numpy(dtype=np.float64),
        costs_total=ledger["costs_total"].to_numpy(dtype=np.float64),
        nav_before_trade=ledger["nav_before_trade"].to_numpy(dtype=np.float64),
        min_trade_notional=float(min_trade_notional),
    )
    costs_summary = dict(trading.get("costs_summary", {}))

    return {
        "total_return": float(portfolio["total_return"]),
        "cagr": float(portfolio["cagr"]),
        "sharpe": float(portfolio["sharpe"]),
        "sortino": float(portfolio["sortino"]),
        "max_drawdown": float(portfolio["max_drawdown"]),
        "volatility": float(volatility),
        "turnover": float(trading["turnover"]),
        "total_fees": float(costs_summary.get("total_costs", 0.0)),
    }


def _resolve_target_profile(best_models_report: Path) -> dict[str, Any]:
    return resolve_target_profile(best_models_report, model_id=TARGET_MODEL_ID)


def _build_env_kwargs(
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    *,
    profile: dict[str, Any],
    k_live: int,
    band_weight: float,
    force_stock_exposure: float | None,
) -> dict[str, Any]:
    return build_execution_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        profile=profile,
        topk=int(k_live),
        band_weight=float(band_weight),
        force_stock_exposure=force_stock_exposure,
    )

def _run_local_setting(
    *,
    profile: dict[str, Any],
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    start_idx: int,
    end_idx: int,
    trading_days_per_year: float,
    risk_free_rate: float,
    setting: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        profile=profile,
        k_live=int(setting["k_live"]),
        band_weight=float(setting["band_weight"]),
        force_stock_exposure=setting["force_stock_exposure"],
    )
    track = run_phase4_track(
        profile=profile,
        env_kwargs=env_kwargs,
        fee_schedule=fee_schedule,
        start_idx=start_idx,
        end_idx=end_idx,
        output_root=output_root,
        track_token=f"{setting['setting_id']}_local",
        manifest={},
        use_true_lean=False,
    )
    local_ledger = read_ledger(track.local_ledger_path)
    metrics = _compute_ledger_metrics(
        local_ledger,
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
        min_trade_notional=25.0,
    )
    holdings = compute_holdings_summary(local_ledger)

    return build_phase4_track_row(
        base_fields={
            "backend": "local_replay",
            "setting_id": setting["setting_id"],
            "force_stock_exposure": setting["force_stock_exposure"],
            "k_live": setting["k_live"],
            "band_weight": setting["band_weight"],
            "band_notional": 25.0,
            "min_weight": 0.0,
            "min_trade_notional": 25.0,
        },
        metrics=metrics,
        holdings=holdings,
        track=track,
    )


def _run_true_lean_setting(
    *,
    profile: dict[str, Any],
    env_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    fee_schedule: Any,
    lean_cfg: dict[str, Any],
    runtime_state: dict[str, Any],
    start_idx: int,
    end_idx: int,
    trading_days_per_year: float,
    risk_free_rate: float,
    setting: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        profile=profile,
        k_live=int(setting["k_live"]),
        band_weight=float(setting["band_weight"]),
        force_stock_exposure=setting["force_stock_exposure"],
    )
    track = run_phase4_track(
        profile=profile,
        env_kwargs=env_kwargs,
        fee_schedule=fee_schedule,
        start_idx=start_idx,
        end_idx=end_idx,
        output_root=output_root,
        track_token=f"{setting['setting_id']}_lean",
        manifest={},
        lean_cfg=lean_cfg,
        lean_runtime_state=runtime_state,
        use_true_lean=True,
    )
    local_ledger = read_ledger(track.local_ledger_path)
    lean_metrics = impl._compute_lean_track_metrics(
        lean_ledger_path=track.lean_ledger_path,
        trading_days_per_year=trading_days_per_year,
        risk_free_rate=risk_free_rate,
        min_trade_notional=25.0,
    )
    holdings = compute_holdings_summary(local_ledger)

    return build_phase4_track_row(
        base_fields={
            "backend": "true_lean",
            "setting_id": setting["setting_id"],
            "force_stock_exposure": setting["force_stock_exposure"],
            "k_live": setting["k_live"],
            "band_weight": setting["band_weight"],
            "band_notional": 25.0,
            "min_weight": 0.0,
            "min_trade_notional": 25.0,
        },
        metrics={
            "total_return": lean_metrics["total_return"],
            "cagr": lean_metrics["cagr"],
            "sharpe": lean_metrics["sharpe"],
            "sortino": lean_metrics["sortino"],
            "max_drawdown": lean_metrics["max_drawdown"],
            "volatility": lean_metrics["volatility"],
            "turnover": lean_metrics["turnover"],
            "total_fees": lean_metrics["total_fees_dollar"],
        },
        holdings=holdings,
        track=track,
        include_lean_ledger_path=True,
    )


def _heatmap(
    df: pd.DataFrame,
    *,
    value_col: str,
    title: str,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    pivot = df.pivot(index="force_stock_exposure", columns="k_live", values=value_col)
    x_labels = [str(c) for c in pivot.columns]
    y_labels = [str(r) for r in pivot.index]

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(pivot.values, aspect="auto", origin="lower")
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels)
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("k_live")
    ax.set_ylabel("force_stock_exposure")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for i in range(len(y_labels)):
        for j in range(len(x_labels)):
            val = pivot.values[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color="white" if val < pivot.values.mean() else "black")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    config_path = Path("conf/train/phase4_four_track_lean_final_real.yaml")
    config = impl._load_config(str(config_path))
    impl._resolve_run_mode(config, dry_run=False)

    env_cfg = dict(config.get("env", {}))
    lean_cfg = dict(config.get("lean", {}))
    phase_cfg = dict(config.get("four_track_final_real", {}))
    input_cfg = dict(config.get("input", {}))

    configure_true_lean_process_env(lean_cfg)

    best_models_report = impl._resolve_best_models_report_path(input_cfg)

    profile = _resolve_target_profile(best_models_report)
    tiny_paths, dataset_holder = impl._resolve_dataset_paths(env_cfg, prefix="execution_tuning_grid_")
    fee_schedule = impl._build_fee_schedule_from_env_cfg(env_cfg)

    start_idx, end_idx, _, _ = resolve_phase4_eval_window(
        env_cfg,
        tiny_paths,
        fee_schedule,
        profile=profile,
        phase_cfg=phase_cfg,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_root = resolve_phase4_sensitivity_run_dir(f"exec_tuning_grid_{run_id}")
    output_root.mkdir(parents=True, exist_ok=True)

    trading_days_per_year = float(phase_cfg.get("trading_days_per_year", 252.0))
    risk_free_rate = float(phase_cfg.get("risk_free_rate", 0.0))

    settings: list[dict[str, Any]] = []
    settings.append(
        {
            "setting_id": "baseline",
            "force_stock_exposure": None,
            "k_live": 8,
            "band_weight": 0.005,
        },
    )
    for exposure in (0.80, 0.90, 0.95):
        for k_live in (8, 10, 12):
            for band_weight in (0.005, 0.0025):
                setting_id = f"g{exposure:.2f}_k{k_live}_bw{band_weight:.4f}"
                settings.append(
                    {
                        "setting_id": setting_id,
                        "force_stock_exposure": exposure,
                        "k_live": k_live,
                        "band_weight": band_weight,
                    },
                )

    local_rows: list[dict[str, Any]] = []
    try:
        for setting in settings:
            local_rows.append(
                _run_local_setting(
                    profile=profile,
                    env_cfg=env_cfg,
                    tiny_paths=tiny_paths,
                    fee_schedule=fee_schedule,
                    start_idx=start_idx,
                    end_idx=end_idx,
                    trading_days_per_year=trading_days_per_year,
                    risk_free_rate=risk_free_rate,
                    setting=setting,
                    output_root=output_root,
                ),
            )
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    local_df = pd.DataFrame(local_rows)
    local_csv = output_root / "execution_tuning_local.csv"
    local_json = output_root / "execution_tuning_local.json"
    local_df.to_csv(local_csv, index=False)
    local_df.to_json(local_json, orient="records", indent=2)

    candidates = select_true_lean_candidates(local_df)
    candidate_settings = [s for s in settings if s["setting_id"] in candidates]

    true_rows: list[dict[str, Any]] = []
    runtime_state = require_real_lean_runtime(
        lean_cfg,
        stage_name="execution_tuning_grid",
    )

    for setting in candidate_settings:
        true_rows.append(
            _run_true_lean_setting(
                profile=profile,
                env_cfg=env_cfg,
                tiny_paths=tiny_paths,
                fee_schedule=fee_schedule,
                lean_cfg=lean_cfg,
                runtime_state=runtime_state,
                start_idx=start_idx,
                end_idx=end_idx,
                trading_days_per_year=trading_days_per_year,
                risk_free_rate=risk_free_rate,
                setting=setting,
                output_root=output_root,
            ),
        )

    true_df = pd.DataFrame(true_rows)
    true_csv = output_root / "execution_tuning_true_lean.csv"
    true_json = output_root / "execution_tuning_true_lean.json"
    true_df.to_csv(true_csv, index=False)
    true_df.to_json(true_json, orient="records", indent=2)

    # Heatmaps (local replay only, exclude baseline)
    grid_df = local_df[local_df["setting_id"] != "baseline"].copy()
    grid_df = grid_df[~grid_df["force_stock_exposure"].isna()]
    heatmap_root = output_root / "heatmaps"
    for band_weight in sorted(grid_df["band_weight"].unique()):
        band_df = grid_df[grid_df["band_weight"] == band_weight]
        if band_df.empty:
            continue
        tag = f"bw{band_weight:.4f}"
        _heatmap(
            band_df,
            value_col="sharpe",
            title=f"Sharpe heatmap ({tag})",
            output_path=heatmap_root / f"sharpe_{tag}.png",
        )
        _heatmap(
            band_df,
            value_col="cagr",
            title=f"CAGR heatmap ({tag})",
            output_path=heatmap_root / f"cagr_{tag}.png",
        )
        _heatmap(
            band_df,
            value_col="max_drawdown",
            title=f"Max DD heatmap ({tag})",
            output_path=heatmap_root / f"maxdd_{tag}.png",
        )
        _heatmap(
            band_df,
            value_col="avg_cash_weight",
            title=f"Avg Cash Weight heatmap ({tag})",
            output_path=heatmap_root / f"cash_{tag}.png",
        )
        _heatmap(
            band_df,
            value_col="avg_top5_weight",
            title=f"Avg Top5 Weight heatmap ({tag})",
            output_path=heatmap_root / f"top5_{tag}.png",
        )
        _heatmap(
            band_df,
            value_col="turnover",
            title=f"Turnover heatmap ({tag})",
            output_path=heatmap_root / f"turnover_{tag}.png",
        )

    summary = {
        "output_root": str(output_root),
        "local_csv": str(local_csv),
        "local_json": str(local_json),
        "true_lean_csv": str(true_csv),
        "true_lean_json": str(true_json),
        "true_lean_candidates": candidates,
    }
    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
