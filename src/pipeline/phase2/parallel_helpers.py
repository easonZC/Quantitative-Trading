from __future__ import annotations

"""Phase 2 matrix parallel scheduling helpers."""

import math
import os
import subprocess
from pathlib import Path
from typing import Any

from src.pipeline.model_runtime_helpers import _resolve_torch_device


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _detect_effective_cpu_cores() -> float | None:
    cpu_max_path = Path("/sys/fs/cgroup/cpu.max")
    if cpu_max_path.exists():
        try:
            raw = cpu_max_path.read_text(encoding="utf-8").strip()
            quota_str, period_str = raw.split(maxsplit=1)
            if quota_str != "max":
                quota = int(quota_str)
                period = int(period_str)
                if quota > 0 and period > 0:
                    return float(quota) / float(period)
        except Exception:
            pass

    quota_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    period_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if quota_path.exists() and period_path.exists():
        try:
            quota = int(quota_path.read_text(encoding="utf-8").strip())
            period = int(period_path.read_text(encoding="utf-8").strip())
            if quota > 0 and period > 0:
                return float(quota) / float(period)
        except Exception:
            pass
    return None


def _detect_gpu_memory_snapshot_mb() -> tuple[int, int] | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except Exception:
        return None

    for line in proc.stdout.splitlines():
        text = line.strip()
        if not text:
            continue
        parts = [item.strip() for item in text.split(",")]
        if len(parts) < 2:
            continue
        try:
            total_mb = int(float(parts[0]))
            used_mb = int(float(parts[1]))
        except (TypeError, ValueError):
            continue
        if total_mb > 0 and used_mb >= 0:
            return total_mb, used_mb
    return None


def _resolve_parallel_trial_workers(
    *,
    matrix_cfg: dict[str, Any],
    runtime_mode: str,
    rl_cfg: dict[str, Any] | None = None,
) -> int:
    raw = matrix_cfg.get("parallel_trials", 1)
    if raw is None:
        return 1

    effective_cores = _detect_effective_cpu_cores()
    if effective_cores is None:
        effective_cores = float(os.cpu_count() or 1)
    max_workers_by_cpu = max(1, int(math.floor(effective_cores)))

    max_workers_cap_raw = matrix_cfg.get("parallel_trials_max")
    if max_workers_cap_raw is not None:
        try:
            max_workers_cap = int(max_workers_cap_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"matrix.parallel_trials_max expects integer or null, got {max_workers_cap_raw!r}",
            ) from exc
        if max_workers_cap < 1:
            raise ValueError(f"matrix.parallel_trials_max must be >= 1, got {max_workers_cap}")
        max_workers_by_cpu = min(max_workers_by_cpu, max_workers_cap)

    use_cuda = False
    if runtime_mode == "REAL":
        try:
            resolved_device = _resolve_torch_device(
                runtime_mode=runtime_mode,
                rl_cfg=rl_cfg or {},
                stage_name="matrix_18_sac.parallel_trials",
            )
            normalized_device = str(resolved_device).strip().lower()
            use_cuda = normalized_device == "cuda" or normalized_device.startswith("cuda:")
        except Exception:
            use_cuda = False

    token = str(raw).strip().lower()
    if token in {"auto", "max", "autotune"}:
        candidate_values = [int(value) for value in _as_list(matrix_cfg.get("parallel_trials_candidates", [3, 6, 9]))]
        normalized_candidates = sorted({value for value in candidate_values if value >= 1})
        if not normalized_candidates:
            normalized_candidates = [max_workers_by_cpu]
        feasible = [value for value in normalized_candidates if value <= max_workers_by_cpu]
        if not feasible:
            feasible = [max_workers_by_cpu]

        default_target = 0.75 if use_cuda else 0.90
        target_util = float(matrix_cfg.get("parallel_trials_target_utilization", default_target))
        target_util = min(max(target_util, 0.10), 1.00)
        target_workers = max(1, int(round(effective_cores * target_util)))
        workers = min(feasible, key=lambda value: (abs(value - target_workers), -value))
        print(
            "MATRIX_PARALLEL_AUTOTUNE "
            f"effective_cores={effective_cores:.2f} "
            f"use_cuda={int(use_cuda)} "
            f"target_util={target_util:.2f} "
            f"target_workers={target_workers} "
            f"candidates={feasible} "
            f"selected={workers}",
            flush=True,
        )
    else:
        try:
            workers = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"matrix.parallel_trials expects integer/auto, got {raw!r}") from exc
        if workers < 1:
            raise ValueError(f"matrix.parallel_trials must be >= 1, got {workers}")
        workers = min(workers, max_workers_by_cpu)

    if runtime_mode == "REAL" and use_cuda:
        gpu_cap_raw = matrix_cfg.get("parallel_trials_gpu_cap")
        if gpu_cap_raw is not None:
            try:
                gpu_cap = int(gpu_cap_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"matrix.parallel_trials_gpu_cap expects integer or null, got {gpu_cap_raw!r}",
                ) from exc
            if gpu_cap < 1:
                raise ValueError(f"matrix.parallel_trials_gpu_cap must be >= 1, got {gpu_cap}")
            previous = workers
            workers = min(workers, gpu_cap)
            print(
                "MATRIX_PARALLEL_GPU_CAP "
                f"mode=explicit "
                f"requested={gpu_cap} "
                f"previous={previous} "
                f"selected={workers}",
                flush=True,
            )
        else:
            snapshot = _detect_gpu_memory_snapshot_mb()
            if snapshot is not None:
                total_mb, used_mb = snapshot
                reserve_mb_raw = matrix_cfg.get("parallel_trials_gpu_reserve_mb", 4096)
                mem_per_worker_raw = matrix_cfg.get("parallel_trials_gpu_mem_per_worker_mb", 4500)
                try:
                    reserve_mb = max(0, int(reserve_mb_raw))
                    mem_per_worker_mb = max(1, int(mem_per_worker_raw))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "matrix.parallel_trials_gpu_reserve_mb and "
                        f"matrix.parallel_trials_gpu_mem_per_worker_mb must be integers, got "
                        f"{reserve_mb_raw!r} / {mem_per_worker_raw!r}",
                    ) from exc
                available_mb = max(0, total_mb - used_mb - reserve_mb)
                gpu_budget_cap = max(1, available_mb // mem_per_worker_mb)
                previous = workers
                workers = min(workers, gpu_budget_cap)
                print(
                    "MATRIX_PARALLEL_GPU_CAP "
                    "mode=budget "
                    f"total_mb={total_mb} "
                    f"used_mb={used_mb} "
                    f"reserve_mb={reserve_mb} "
                    f"mem_per_worker_mb={mem_per_worker_mb} "
                    f"budget_cap={gpu_budget_cap} "
                    f"previous={previous} "
                    f"selected={workers}",
                    flush=True,
                )

    if runtime_mode != "REAL":
        workers = min(workers, 2)

    return max(1, workers)


def _resolve_stage_parallel_trial_workers(
    *,
    matrix_cfg: dict[str, Any],
    runtime_mode: str,
    rl_cfg: dict[str, Any] | None,
    stage_name: str,
    default_workers: int,
) -> int:
    stage = str(stage_name).strip().lower()
    if stage in {"", "none"}:
        return max(1, int(default_workers))

    override_key = f"parallel_trials_{stage}"
    override_value = matrix_cfg.get(override_key)
    if override_value is None:
        return max(1, int(default_workers))

    stage_cfg = dict(matrix_cfg)
    stage_cfg["parallel_trials"] = override_value
    stage_key_map = {
        "candidates": "parallel_trials_candidates",
        "max": "parallel_trials_max",
        "gpu_cap": "parallel_trials_gpu_cap",
        "target_utilization": "parallel_trials_target_utilization",
        "gpu_reserve_mb": "parallel_trials_gpu_reserve_mb",
        "gpu_mem_per_worker_mb": "parallel_trials_gpu_mem_per_worker_mb",
    }
    for suffix, base_key in stage_key_map.items():
        stage_specific_key = f"parallel_trials_{stage}_{suffix}"
        stage_specific_value = matrix_cfg.get(stage_specific_key)
        if stage_specific_value is not None:
            stage_cfg[base_key] = stage_specific_value

    selected = _resolve_parallel_trial_workers(
        matrix_cfg=stage_cfg,
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
    )
    print(
        "MATRIX_PARALLEL_STAGE_OVERRIDE "
        f"stage={stage} "
        f"default={int(default_workers)} "
        f"override_key={override_key} "
        f"override_value={override_value} "
        f"selected={int(selected)}",
        flush=True,
    )
    return max(1, int(selected))


__all__ = [
    "_resolve_parallel_trial_workers",
    "_resolve_stage_parallel_trial_workers",
]
