from __future__ import annotations

import argparse
import copy
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sanitize_thread_env() -> None:
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        current = os.environ.get(key, "").strip()
        try:
            parsed = int(current)
        except Exception:
            parsed = None
        if parsed is None or parsed <= 0:
            os.environ[key] = "1"


_sanitize_thread_env()

from src.train_impl import (
    STRUCTURAL_ALGORITHM_OFFSETS,
    MatrixVariant,
    _apply_structural_overrides,
    _load_config,
    _parse_variant_signature,
    _resolve_baseline_report_path,
    _resolve_dataset_paths,
    _resolve_phase3_mode_flags,
    _resolve_validation_folds,
    _run_single_structural_sb3_trial,
    build_structural_trial_specs,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark Phase 3-1 SB3 efficiency on a reduced fold budget.")
    parser.add_argument(
        "--config",
        default="conf/train/structural_auto_iteration_real.yaml",
        help="Base Phase 3-1 config path.",
    )
    parser.add_argument(
        "--variant",
        default="Mamba-DeepSets-EntmaxHard",
        help="Baseline variant signature to benchmark.",
    )
    parser.add_argument(
        "--algorithm",
        choices=("sac", "ppo"),
        default="sac",
        help="SB3 algorithm to benchmark.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=1,
        help="How many validation folds to run for the benchmark.",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=1,
        help="Number of vectorized envs inside the trial.",
    )
    parser.add_argument(
        "--vec-env",
        choices=("dummy", "subproc"),
        default="dummy",
        help="SB3 vec env backend.",
    )
    parser.add_argument(
        "--vec-env-start-method",
        choices=("fork", "forkserver", "spawn"),
        default="fork",
        help="Start method when using SubprocVecEnv.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device passed into the SB3 trial.",
    )
    parser.add_argument(
        "--logit-scale",
        type=float,
        default=2.0,
        help="Execution mapping logit scale to benchmark.",
    )
    parser.add_argument(
        "--cash-scale",
        type=float,
        default=1.0,
        help="Execution mapping cash scale to benchmark.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=15,
        help="Top-k for EntmaxHard mappings.",
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=8,
        help="Lookback window for the env benchmark run.",
    )
    parser.add_argument(
        "--trial-index",
        type=int,
        default=1,
        help="1-based structural spec index after the internal search-space shuffle.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Directory to write benchmark artifacts into. Defaults under experiments/phase3/benchmarks.",
    )
    return parser


def _resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return Path(args.output_dir)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    case_name = (
        f"{args.variant.replace('-', '_')}_{args.algorithm}"
        f"_folds{args.folds}_{args.vec_env}_nenv{args.n_envs}"
    )
    return Path("experiments/phase3/benchmarks/sb3_efficiency") / stamp / case_name


def _load_baseline_variant(auto_cfg: dict[str, Any], variant_name: str) -> MatrixVariant:
    report_path = _resolve_baseline_report_path(auto_cfg)
    with report_path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp) or {}
    selected_models = list(payload.get("selected_models", []))
    if not selected_models:
        raise RuntimeError(f"Baseline report has no selected models: {report_path}")

    available = {str(item.get("variant", "")): item for item in selected_models}
    if variant_name not in available:
        raise RuntimeError(
            f"Variant {variant_name!r} is not present in baseline report {report_path}. "
            f"Available: {sorted(available)}",
        )

    temporal, mixer, execution_mapping = _parse_variant_signature(variant_name)
    return MatrixVariant(
        temporal=temporal,
        mixer=mixer,
        execution_mapping=execution_mapping,
    )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    config = _load_config(args.config)
    env_cfg = dict(config.get("env", {}))
    model_cfg = dict(config.get("model", {}))
    rl_cfg = dict(config.get("rl", {}))
    search_cfg = dict(config.get("search", {}))
    auto_cfg = dict(config.get("auto_iteration", {}))
    seed = int(config.get("seed", 20260303))

    variant = _load_baseline_variant(auto_cfg, args.variant)

    search_cfg_local = copy.deepcopy(search_cfg)
    search_cfg_local["logit_scales"] = [float(args.logit_scale)]
    search_cfg_local["cash_scales"] = [float(args.cash_scale)]
    search_cfg_local["topk"] = [int(args.topk)]
    search_cfg_local["max_structural_trials_per_arch"] = max(1, int(args.trial_index))

    trial_specs = build_structural_trial_specs(
        variant,
        model_cfg=model_cfg,
        search_cfg=search_cfg_local,
        dry_run=False,
        seed=seed + 1,
    )
    if int(args.trial_index) > len(trial_specs):
        raise RuntimeError(
            f"Requested trial_index={args.trial_index}, but only {len(trial_specs)} structural specs exist.",
        )
    trial_spec = copy.deepcopy(trial_specs[int(args.trial_index) - 1])
    trial_model_cfg = _apply_structural_overrides(
        base_model_cfg=model_cfg,
        variant=variant,
        temporal_override=dict(trial_spec["temporal"]),
        mixer_override=dict(trial_spec["mixer"]),
    )

    trial_env_cfg = copy.deepcopy(env_cfg)
    trial_env_cfg["lookback"] = int(args.lookback)

    rl_cfg["device"] = str(args.device)
    rl_cfg["n_envs"] = int(args.n_envs)
    rl_cfg["vec_env"] = str(args.vec_env)
    rl_cfg["vec_env_start_method"] = None if args.vec_env == "dummy" else str(args.vec_env_start_method)
    algo_cfg = dict(rl_cfg.get(args.algorithm, {}))
    algo_cfg["device"] = str(args.device)
    algo_cfg["n_envs"] = int(args.n_envs)
    algo_cfg["vec_env"] = str(args.vec_env)
    algo_cfg["vec_env_start_method"] = None if args.vec_env == "dummy" else str(args.vec_env_start_method)
    rl_cfg[args.algorithm] = algo_cfg

    run_mode, real_mode_enabled = _resolve_phase3_mode_flags(config, dry_run=False)
    runtime_mode = "REAL" if real_mode_enabled else "SMOKE"
    _, validation_folds = _resolve_validation_folds(
        auto_cfg,
        runtime_mode=runtime_mode,
        stage_name="benchmark_phase3_sb3_efficiency",
    )
    selected_folds = list(validation_folds[: max(1, int(args.folds))])
    if not selected_folds:
        raise RuntimeError("Benchmark requires at least one validation fold.")

    run_dir = _resolve_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    structural_id = int(args.trial_index)
    trial_seed = seed + 1_000 + structural_id * 31 + STRUCTURAL_ALGORITHM_OFFSETS.get(args.algorithm, 17)
    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="benchmark_phase3_sb3_efficiency_",
    )

    print(
        "BENCHMARK_START "
        f"variant={variant.signature} "
        f"algorithm={args.algorithm} "
        f"folds={len(selected_folds)} "
        f"n_envs={args.n_envs} "
        f"vec_env={args.vec_env} "
        f"device={args.device} "
        f"logit_scale={float(args.logit_scale):.4f} "
        f"cash_scale={float(args.cash_scale):.4f} "
        f"lookback={int(args.lookback)} "
        f"run_dir={run_dir}",
        flush=True,
    )

    try:
        started_at = time.perf_counter()
        (
            val_sharpe,
            total_return,
            checkpoint_path,
            metrics_by_fold,
            metrics_agg,
            val_score,
        ) = _run_single_structural_sb3_trial(
            variant=variant,
            algorithm=str(args.algorithm),
            seed=trial_seed,
            structural_id=structural_id,
            logit_scale=float(args.logit_scale),
            cash_scale=float(args.cash_scale),
            topk=int(args.topk),
            validation_folds=selected_folds,
            env_cfg=trial_env_cfg,
            model_cfg=trial_model_cfg,
            rl_cfg=rl_cfg,
            tiny_paths=tiny_paths,
            run_dir=run_dir,
            dry_run=False,
        )
        elapsed_sec = time.perf_counter() - started_at
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    summary = {
        "variant": variant.signature,
        "algorithm": str(args.algorithm),
        "folds": len(selected_folds),
        "fold_ids": [str(item["fold_id"]) for item in selected_folds],
        "n_envs": int(args.n_envs),
        "vec_env": str(args.vec_env),
        "vec_env_start_method": None if args.vec_env == "dummy" else str(args.vec_env_start_method),
        "device": str(args.device),
        "lookback": int(args.lookback),
        "logit_scale": float(args.logit_scale),
        "cash_scale": float(args.cash_scale),
        "topk": int(args.topk),
        "trial_index": int(args.trial_index),
        "seed": int(trial_seed),
        "elapsed_sec": float(elapsed_sec),
        "val_sharpe": float(val_sharpe),
        "total_return": float(total_return),
        "val_score": float(val_score),
        "checkpoint_path": str(checkpoint_path),
        "metrics_by_fold": copy.deepcopy(metrics_by_fold),
        "metrics_agg": copy.deepcopy(metrics_agg),
        "run_dir": str(run_dir),
    }
    summary_path = run_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")
    print(
        "BENCHMARK_DONE "
        f"elapsed_sec={elapsed_sec:.2f} "
        f"val_sharpe={float(val_sharpe):.6f} "
        f"total_return={float(total_return):.6f} "
        f"summary={summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
