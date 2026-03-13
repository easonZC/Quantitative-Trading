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
    parser = argparse.ArgumentParser(description="Benchmark trial-level parallelism for Phase 3-1 diffusion runs.")
    parser.add_argument("--config", default="conf/train/structural_auto_iteration_real.yaml")
    parser.add_argument("--variant", default="Mamba-DeepSets-EntmaxHard")
    parser.add_argument("--algorithm", choices=("diffusion_ql", "dtql", "idql"), default="diffusion_ql")
    parser.add_argument("--folds", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--logit-scale", type=float, default=2.0)
    parser.add_argument("--cash-scale", type=float, default=1.0)
    parser.add_argument("--topk", type=int, default=15)
    parser.add_argument("--lookback", type=int, default=8)
    parser.add_argument("--trial-index", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--diffusion-steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--utd-ratio", type=int, default=1)
    parser.add_argument("--total-trials", type=int, default=3)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument("--output-root", default="")
    return parser


def _resolve_output_root(args: argparse.Namespace) -> Path:
    if args.output_root:
        return Path(args.output_root)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    case_name = (
        f"{args.variant.replace('-', '_')}_{args.algorithm}"
        f"_folds{args.folds}_bs{args.batch_size}_hd{args.hidden_dim}"
        f"_ds{args.diffusion_steps}_ep{args.epochs}"
    )
    return Path("experiments/phase3/benchmarks/parallel_diffusion") / f"{case_name}_{stamp}"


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
        str(ROOT / "scripts/experiments/benchmark_phase3_diffusion_efficiency.py"),
        "--config",
        str(args.config),
        "--variant",
        str(args.variant),
        "--algorithm",
        str(args.algorithm),
        "--folds",
        str(args.folds),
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
        "--batch-size",
        str(args.batch_size),
        "--hidden-dim",
        str(args.hidden_dim),
        "--diffusion-steps",
        str(args.diffusion_steps),
        "--epochs",
        str(args.epochs),
        "--utd-ratio",
        str(args.utd_ratio),
        "--output-dir",
        str(run_dir),
    ]
    log_fp = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        command,
        cwd=Path.cwd(),
        env=env,
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return TrialHandle(
        trial_id=trial_id,
        run_dir=run_dir,
        log_path=log_path,
        process=process,
    )


def _read_summary(summary_path: Path) -> dict[str, Any]:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _run_group(args: argparse.Namespace, output_root: Path, concurrency: int) -> dict[str, Any]:
    group_dir = output_root / f"{concurrency}-way"
    group_dir.mkdir(parents=True, exist_ok=True)
    total_trials = max(1, int(args.total_trials))
    sample_interval = max(0.25, float(args.sample_interval))

    launched = 0
    completed = 0
    active: list[TrialHandle] = []
    trial_summaries: list[dict[str, Any]] = []
    gpu_samples: list[dict[str, float | None]] = []
    started_at = time.perf_counter()

    while completed < total_trials:
        while launched < total_trials and len(active) < concurrency:
            launched += 1
            handle = _launch_trial(args=args, group_dir=group_dir, trial_id=launched)
            active.append(handle)

        gpu_samples.append(_query_gpu_metrics())
        time.sleep(sample_interval)

        still_active: list[TrialHandle] = []
        for handle in active:
            return_code = handle.process.poll()
            if return_code is None:
                still_active.append(handle)
                continue
            if return_code != 0:
                raise RuntimeError(f"Trial {handle.trial_id} failed with return code {return_code}: {handle.log_path}")
            summary_path = handle.run_dir / "benchmark_summary.json"
            if not summary_path.exists():
                raise RuntimeError(f"Trial {handle.trial_id} missing summary file: {summary_path}")
            trial_summaries.append(_read_summary(summary_path))
            completed += 1
        active = still_active

    wall_sec = time.perf_counter() - started_at
    avg_trial_elapsed = sum(float(item.get("elapsed_sec", 0.0)) for item in trial_summaries) / max(1, len(trial_summaries))
    trials_per_hour = float(total_trials) / (wall_sec / 3600.0)

    valid_gpu_util = [float(item["gpu_util_pct"]) for item in gpu_samples if item.get("gpu_util_pct") is not None]
    valid_gpu_mem = [float(item["gpu_mem_used_mb"]) for item in gpu_samples if item.get("gpu_mem_used_mb") is not None]
    result = {
        "concurrency": int(concurrency),
        "total_trials": int(total_trials),
        "wall_sec": float(wall_sec),
        "avg_trial_elapsed_sec": float(avg_trial_elapsed),
        "trials_per_hour": float(trials_per_hour),
        "gpu_avg_util_pct": float(sum(valid_gpu_util) / len(valid_gpu_util)) if valid_gpu_util else None,
        "gpu_max_util_pct": float(max(valid_gpu_util)) if valid_gpu_util else None,
        "gpu_avg_mem_used_mb": float(sum(valid_gpu_mem) / len(valid_gpu_mem)) if valid_gpu_mem else None,
        "gpu_max_mem_used_mb": float(max(valid_gpu_mem)) if valid_gpu_mem else None,
        "trial_summaries": trial_summaries,
    }
    (group_dir / "group_summary.json").write_text(json.dumps(result, ensure_ascii=True, indent=2), encoding="utf-8")
    return result


def main() -> None:
    args = _build_parser().parse_args()
    output_root = _resolve_output_root(args)
    output_root.mkdir(parents=True, exist_ok=True)

    results = []
    for concurrency in args.concurrency:
        print(f"PARALLEL_BENCHMARK_START concurrency={int(concurrency)} output_root={output_root}", flush=True)
        result = _run_group(args, output_root, int(concurrency))
        results.append(result)
        print(
            "PARALLEL_BENCHMARK_DONE "
            f"concurrency={int(concurrency)} "
            f"wall_sec={float(result['wall_sec']):.2f} "
            f"trials_per_hour={float(result['trials_per_hour']):.3f}",
            flush=True,
        )

    baseline_avg = None
    for item in results:
        if int(item["concurrency"]) == 1:
            baseline_avg = float(item["avg_trial_elapsed_sec"])
            break
    if baseline_avg and baseline_avg > 0:
        for item in results:
            item["slowdown_vs_1way"] = float(item["avg_trial_elapsed_sec"]) / baseline_avg

    summary = {
        "config": {
            "variant": str(args.variant),
            "algorithm": str(args.algorithm),
            "folds": int(args.folds),
            "device": str(args.device),
            "logit_scale": float(args.logit_scale),
            "cash_scale": float(args.cash_scale),
            "topk": int(args.topk),
            "lookback": int(args.lookback),
            "trial_index": int(args.trial_index),
            "batch_size": int(args.batch_size),
            "hidden_dim": int(args.hidden_dim),
            "diffusion_steps": int(args.diffusion_steps),
            "epochs": int(args.epochs),
            "utd_ratio": int(args.utd_ratio),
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
