from __future__ import annotations

"""Canonical Phase 4 local LEAN sanity orchestration implementation."""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.pipeline.phase4.facade import (
    _build_phase4_local_lean_sanity_instructions,
    _build_phase4_local_lean_sanity_report_payload,
    _build_phase4_proxy_lean_runtime_payload,
)
from src.pipeline.phase4.runtime_helpers import (
    PROJECT_ROOT,
    _append_local_deps,
    _build_env_kwargs,
    _build_fee_schedule_from_env_cfg,
    _build_run_manifest,
    _resolve_dataset_paths,
    _set_seed,
)


def run_local_lean_sanity(config: dict[str, Any], *, dry_run: bool) -> None:
    _append_local_deps()
    from src.backtest.quantconnect import (
        compute_tracking_metrics,
        export_reconciliation_artifacts,
        replay_lean_ledger,
        rollout_local_env,
    )
    from src.envs import StockEnv

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)

    env_cfg = dict(config.get("env", {}))
    sanity_cfg = dict(config.get("lean_sanity", {}))
    lean_cfg = dict(config.get("lean", {}))
    run_cfg = dict(config.get("run", {}))

    topk_raw = env_cfg.get("topk", 15)
    topk = None if topk_raw is None else int(topk_raw)

    logit_scale = float(sanity_cfg.get("logit_scale", env_cfg.get("logit_scale", 5.0)))
    cash_scale = float(sanity_cfg.get("cash_scale", env_cfg.get("cash_scale", 1.0)))

    max_steps_key = "dry_run_steps" if dry_run else "max_steps"
    max_steps_raw = sanity_cfg.get(max_steps_key, sanity_cfg.get("max_steps"))
    max_steps = None if max_steps_raw is None else int(max_steps_raw)

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="lean_local_sanity_",
    )
    fee_schedule = _build_fee_schedule_from_env_cfg(env_cfg)
    env_kwargs = _build_env_kwargs(
        env_cfg,
        tiny_paths,
        fee_schedule,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        topk=topk,
    )

    env = StockEnv(**env_kwargs)
    try:
        local_steps = rollout_local_env(
            env,
            seed=seed,
            max_steps=max_steps,
        )
        lean_rows = replay_lean_ledger(
            local_steps,
            initial_cash=float(env.initial_cash),
            fee_schedule=fee_schedule,
            min_trade_notional=float(env.min_trade_notional),
            num_assets=int(env.num_assets),
        )
        tickers = env.tickers
    finally:
        env.close()
        if dataset_holder is not None:
            dataset_holder.cleanup()

    metrics = compute_tracking_metrics(local_steps, lean_rows)
    threshold_raw = float(sanity_cfg.get("max_tracking_error_pct", 10.0))
    threshold_pct = threshold_raw * 100.0 if threshold_raw <= 1.0 else threshold_raw
    passed = float(metrics["max_abs_tracking_error_pct"]) <= float(threshold_pct)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/lean_sanity")) / run_id
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    artifacts = export_reconciliation_artifacts(
        run_dir=run_dir,
        tickers=tickers,
        local_steps=local_steps,
        lean_rows=lean_rows,
        metrics=metrics,
    )

    lean_root = Path(lean_cfg.get("root_dir", "Lean"))
    if not lean_root.is_absolute():
        lean_root = PROJECT_ROOT / lean_root
    launcher_config = lean_root / "Launcher" / "config.json"
    launcher_dll = lean_root / "Launcher" / "bin" / "Release" / "QuantConnect.Lean.Launcher.dll"

    runtime_state = _build_phase4_proxy_lean_runtime_payload(
        lean_root=str(lean_root),
        launcher_config=str(launcher_config),
        launcher_config_exists=bool(launcher_config.exists()),
        launcher_dll=str(launcher_dll),
        launcher_dll_exists=bool(launcher_dll.exists()),
        dotnet_available=bool(shutil.which("dotnet")),
        execution_mode="proxy_ledger_replay",
    )

    data_version = str(run_cfg.get("data_version", "tiny_synth_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="phase4_local_lean_sanity",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
        start_date=None if not local_steps else local_steps[0].date,
        end_date=None if not local_steps else local_steps[-1].date,
    )

    report_payload = _build_phase4_local_lean_sanity_report_payload(
        manifest=manifest,
        dry_run=bool(dry_run),
        threshold_pct=float(threshold_pct),
        passed=bool(passed),
        metrics=metrics,
        artifacts=artifacts,
        lean_runtime=runtime_state,
    )

    report_path = run_dir / "lean_sanity_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    instructions_path = run_dir / "lean_bridge_instructions.txt"
    instructions_path.write_text(
        _build_phase4_local_lean_sanity_instructions(
            lean_root=str(lean_root),
            launcher_config=str(launcher_config),
        ),
        encoding="utf-8",
    )

    print(
        "LEAN_SANITY "
        f"steps={int(metrics['n_steps'])} "
        f"local_final_nav={float(metrics['local_final_nav']):.6f} "
        f"lean_final_nav={float(metrics['lean_final_nav']):.6f} "
        f"max_tracking_error_pct={float(metrics['max_abs_tracking_error_pct']):.6f} "
        f"threshold_pct={float(threshold_pct):.6f} "
        f"passed={passed} "
        f"report={report_path}",
    )

    if not passed:
        raise RuntimeError(
            "LEAN sanity check failed: "
            f"max_tracking_error_pct={float(metrics['max_abs_tracking_error_pct']):.6f} "
            f"threshold_pct={float(threshold_pct):.6f}",
        )
