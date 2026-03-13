from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TrialHandle:
    trial_id: int
    run_dir: Path
    log_path: Path
    process: subprocess.Popen[str]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark trial-level parallelism for Phase 3-1 SB3 runs.")
    parser.add_argument("--config", default="conf/train/structural_auto_iteration_real.yaml")
    parser.add_argument("--variant", default="Mamba-DeepSets-EntmaxHard")
    parser.add_argument("--algorithm", choices=("sac", "ppo"), default="sac")
    parser.add_argument("--folds", type=int, default=1)
    parser.add_argument("--n-envs", type=int, default=24)
    parser.add_argument("--vec-env", choices=("dummy", "subproc"), default="dummy")
    parser.add_argument("--vec-env-start-method", choices=("fork", "forkserver", "spawn"), default="fork")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--logit-scale", type=float, default=2.0)
    parser.add_argument("--cash-scale", type=float, default=1.0)
    parser.add_argument("--topk", type=int, default=15)
    parser.add_argument("--lookback", type=int, default=8)
    parser.add_argument("--trial-index", type=int, default=1)
    parser.add_argument("--total-trials", type=int, default=3)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument("--output-root", default="")
    return parser


def _resolve_output_root(args: argparse.Namespace) -> Path:
    if args.output_root:
        return Path(args.output_root)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    return Path("experiments/phase3/benchmarks/parallel_sb3") / stamp


def _query_gpu_metrics() -> dict[str, float | None]:
    try:
        line = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip().splitlines()[0]
        gpu_util, mem_used, mem_total = [float(item.strip()) for item in line.split(",")[:3]]
        return {
            "gpu_util_pct": gpu_util,
            "gpu_mem_used_mb": mem_used,
            "gpu_mem_total_mb": mem_total,
        }
    except Exception:
        return {
            "gpu_util_pct": None,
            "gpu_mem_used_mb": None,
            "gpu_mem_total_mb": None,
        }


def _launch_trial(
    *,
    args: argparse.Namespace,
    group_dir: Path,
    trial_id: int,
) -> TrialHandle:
    run_dir = group_dir / f"trial_{trial_id:03d}"
    log_path = group_dir / f"trial_{trial_id:03d}.log"
    run_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = "."
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent / "benchmark_phase3_sb3_efficiency.py"),
        "--config",
        str(args.config),
        "--variant",
        str(args.variant),
        "--algorithm",
        str(args.algorithm),
        "--folds",
        str(args.folds),
        "--n-envs",
        str(args.n_envs),
        "--vec-env",
        str(args.vec_env),
        "--vec-env-start-method",
        str(args.vec_env_start_method),
        "--device",
        str(args.device),
        "--logit-scale",
        str(args.logit_scale),
        "--cash-scale",
        str(args.cash_scale),
        "--topk",
        str(args.topk),
        "--lookback",
        str(args.lookback),
        "--trial-index",
        str(args.trial_index),
        "--output-dir",
        str(run_dir),
    ]
    fp = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        command,
        stdout=fp,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    return TrialHandle(
        trial_id=trial_id,
        run_dir=run_dir,
        log_path=log_path,
        process=process,
    )


def _collect_trial_summary(handle: TrialHandle) -> dict[str, Any]:
    summary_path = handle.run_dir / "benchmark_summary.json"
    if not summary_path.exists():
        raise RuntimeError(
            f"Trial {handle.trial_id} did not produce benchmark_summary.json. See log: {handle.log_path}"
        )
    with summary_path.open("r", encoding="utf-8") as fp:
        return json.load(fp) or {}


def _run_group(
    *,
    args: argparse.Namespace,
    output_root: Path,
    concurrency: int,
) -> dict[str, Any]:
    group_dir = output_root / f"parallel_{concurrency}way"
    group_dir.mkdir(parents=True, exist_ok=True)
    active: list[TrialHandle] = []
    completed: list[TrialHandle] = []
    next_trial_id = 1
    total_trials = int(args.total_trials)
    gpu_samples: list[dict[str, float | None]] = []

    group_started_at = time.perf_counter()
    while next_trial_id <= total_trials or active:
        while next_trial_id <= total_trials and len(active) < concurrency:
            handle = _launch_trial(
                args=args,
                group_dir=group_dir,
                trial_id=next_trial_id,
            )
            active.append(handle)
            next_trial_id += 1

        gpu_samples.append(_query_gpu_metrics())
        time.sleep(float(args.sample_interval))

        still_active: list[TrialHandle] = []
        for handle in active:
            return_code = handle.process.poll()
            if return_code is None:
                still_active.append(handle)
                continue
            if return_code != 0:
                raise RuntimeError(
                    f"Trial {handle.trial_id} in group {concurrency}-way failed with code {return_code}. "
                    f"See log: {handle.log_path}"
                )
            completed.append(handle)
        active = still_active

    wall_sec = time.perf_counter() - group_started_at
    trial_summaries = [_collect_trial_summary(item) for item in sorted(completed, key=lambda x: x.trial_id)]
    elapsed_values = [float(item["elapsed_sec"]) for item in trial_summaries]

    gpu_util_values = [float(item["gpu_util_pct"]) for item in gpu_samples if item["gpu_util_pct"] is not None]
    gpu_mem_values = [float(item["gpu_mem_used_mb"]) for item in gpu_samples if item["gpu_mem_used_mb"] is not None]

    return {
        "concurrency": int(concurrency),
        "total_trials": int(total_trials),
        "wall_sec": float(wall_sec),
        "trials_per_hour": float(total_trials) / (float(wall_sec) / 3600.0),
        "avg_trial_elapsed_sec": float(sum(elapsed_values) / len(elapsed_values)),
        "max_trial_elapsed_sec": float(max(elapsed_values)),
        "gpu_util_avg": None if not gpu_util_values else float(sum(gpu_util_values) / len(gpu_util_values)),
        "gpu_util_max": None if not gpu_util_values else float(max(gpu_util_values)),
        "gpu_mem_used_max_mb": None if not gpu_mem_values else float(max(gpu_mem_values)),
        "trial_summaries": trial_summaries,
        "group_dir": str(group_dir),
    }


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    output_root = _resolve_output_root(args)
    output_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for concurrency in [int(value) for value in args.concurrency]:
        if concurrency < 1:
            raise ValueError(f"Concurrency must be >= 1, got {concurrency}")
        print(
            "PARALLEL_GROUP_START "
            f"concurrency={concurrency} "
            f"total_trials={int(args.total_trials)} "
            f"variant={args.variant} "
            f"algorithm={args.algorithm} "
            f"n_envs={args.n_envs} "
            f"vec_env={args.vec_env}",
            flush=True,
        )
        result = _run_group(
            args=args,
            output_root=output_root,
            concurrency=concurrency,
        )
        results.append(result)
        print(
            "PARALLEL_GROUP_DONE "
            f"concurrency={concurrency} "
            f"wall_sec={result['wall_sec']:.2f} "
            f"trials_per_hour={result['trials_per_hour']:.4f} "
            f"avg_trial_elapsed_sec={result['avg_trial_elapsed_sec']:.2f} "
            f"gpu_util_avg={0.0 if result['gpu_util_avg'] is None else result['gpu_util_avg']:.2f} "
            f"gpu_util_max={0.0 if result['gpu_util_max'] is None else result['gpu_util_max']:.2f}",
            flush=True,
        )

    baseline = next((item for item in results if int(item["concurrency"]) == 1), None)
    if baseline is not None:
        baseline_avg = float(baseline["avg_trial_elapsed_sec"])
        for item in results:
            item["slowdown_vs_1way"] = float(item["avg_trial_elapsed_sec"]) / baseline_avg

    summary = {
        "config": {
            "variant": str(args.variant),
            "algorithm": str(args.algorithm),
            "folds": int(args.folds),
            "n_envs": int(args.n_envs),
            "vec_env": str(args.vec_env),
            "vec_env_start_method": str(args.vec_env_start_method),
            "device": str(args.device),
            "logit_scale": float(args.logit_scale),
            "cash_scale": float(args.cash_scale),
            "topk": int(args.topk),
            "lookback": int(args.lookback),
            "trial_index": int(args.trial_index),
            "total_trials": int(args.total_trials),
            "concurrency": [int(item) for item in args.concurrency],
        },
        "results": results,
        "output_root": str(output_root),
    }
    summary_path = output_root / "parallel_benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"PARALLEL_SUMMARY path={summary_path}", flush=True)


if __name__ == "__main__":
    main()
