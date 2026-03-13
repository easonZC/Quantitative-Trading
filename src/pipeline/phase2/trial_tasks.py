from __future__ import annotations

"""Phase 2 matrix trial scheduling helpers."""

import concurrent.futures
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any, Callable

from src.pipeline.phase2.common import MatrixTrialResult, MatrixTrialTask

RunSingleMatrixTrial = Callable[..., MatrixTrialResult]


def _log_matrix_trial_done(
    *,
    task: MatrixTrialTask,
    result: MatrixTrialResult,
    elapsed_sec: float,
) -> None:
    line = (
        "MATRIX_TRIAL "
        f"idx={task.trial_index}/{task.trial_total} "
        f"variant={result.variant.signature} "
        f"seed={result.seed} "
        f"logit_scale={result.logit_scale:.2f} "
        f"cash_scale={result.cash_scale:.2f} "
        f"val_sharpe={result.val_sharpe:.6f} "
        f"total_return={result.total_return:.6f} "
        f"elapsed_sec={elapsed_sec:.2f} "
        f"deploy_trained={int(bool(result.deploy_trained))}"
    )
    if task.stage:
        line += f" stage={task.stage}"
    print(line, flush=True)


def _run_matrix_trial_tasks(
    *,
    tasks: list[MatrixTrialTask],
    parallel_workers: int,
    validation_folds: list[dict[str, str]],
    env_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    rl_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    run_dir: Path,
    dry_run: bool,
    run_single_trial_fn: RunSingleMatrixTrial,
) -> list[MatrixTrialResult]:
    if not tasks:
        return []

    ordered_tasks = sorted(tasks, key=lambda item: int(item.trial_index))
    results_by_index: dict[int, MatrixTrialResult] = {}

    if parallel_workers <= 1 or len(ordered_tasks) <= 1:
        for task in ordered_tasks:
            trial_started_at = time.perf_counter()
            result = run_single_trial_fn(
                variant=task.variant,
                seed=task.seed,
                logit_scale=task.logit_scale,
                cash_scale=task.cash_scale,
                validation_folds=validation_folds,
                env_cfg=env_cfg,
                model_cfg=model_cfg,
                rl_cfg=rl_cfg,
                tiny_paths=tiny_paths,
                run_dir=run_dir,
                dry_run=dry_run,
                trial_index=task.trial_index,
                trial_total=task.trial_total,
                stage=task.stage,
                trial_kwargs=task.trial_kwargs,
            )
            elapsed_sec = time.perf_counter() - trial_started_at
            results_by_index[int(task.trial_index)] = result
            _log_matrix_trial_done(
                task=task,
                result=result,
                elapsed_sec=elapsed_sec,
            )
        return [results_by_index[item.trial_index] for item in ordered_tasks]

    max_workers = max(1, min(int(parallel_workers), len(ordered_tasks)))

    def _is_cuda_oom_error(exc: BaseException) -> bool:
        seen: set[int] = set()
        cursor: BaseException | None = exc
        while cursor is not None and id(cursor) not in seen:
            seen.add(id(cursor))
            message = str(cursor).lower()
            if "cuda out of memory" in message or "cuda error: out of memory" in message:
                return True
            cursor = cursor.__cause__ if cursor.__cause__ is not None else cursor.__context__
        return False

    ctx = mp.get_context("spawn")
    print(
        "MATRIX_PARALLEL_STAGE "
        f"workers={max_workers} "
        f"tasks={len(ordered_tasks)} "
        "start_method=spawn",
        flush=True,
    )

    future_meta: dict[concurrent.futures.Future[MatrixTrialResult], tuple[MatrixTrialTask, float]] = {}
    retry_unresolved_tasks: list[MatrixTrialTask] | None = None
    retry_workers: int | None = None
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=ctx,
    ) as executor:
        for task in ordered_tasks:
            started_at = time.perf_counter()
            future = executor.submit(
                run_single_trial_fn,
                variant=task.variant,
                seed=task.seed,
                logit_scale=task.logit_scale,
                cash_scale=task.cash_scale,
                validation_folds=validation_folds,
                env_cfg=env_cfg,
                model_cfg=model_cfg,
                rl_cfg=rl_cfg,
                tiny_paths=tiny_paths,
                run_dir=run_dir,
                dry_run=dry_run,
                trial_index=task.trial_index,
                trial_total=task.trial_total,
                stage=task.stage,
                trial_kwargs=task.trial_kwargs,
            )
            future_meta[future] = (task, started_at)

        for future in concurrent.futures.as_completed(future_meta):
            task, started_at = future_meta[future]
            try:
                result = future.result()
            except Exception as exc:
                for pending in future_meta:
                    pending.cancel()
                unresolved_tasks = [item for item in ordered_tasks if int(item.trial_index) not in results_by_index]
                if max_workers > 1 and _is_cuda_oom_error(exc):
                    next_workers = max(1, max_workers // 2)
                    print(
                        "MATRIX_PARALLEL_OOM_BACKOFF "
                        f"failed_idx={task.trial_index}/{task.trial_total} "
                        f"failed_variant={task.variant.signature} "
                        f"failed_seed={task.seed} "
                        f"workers={max_workers} "
                        f"next_workers={next_workers} "
                        f"remaining_tasks={len(unresolved_tasks)}",
                        flush=True,
                    )
                    retry_unresolved_tasks = unresolved_tasks
                    retry_workers = next_workers
                    break

                raise RuntimeError(
                    "Matrix trial failed "
                    f"idx={task.trial_index}/{task.trial_total} "
                    f"variant={task.variant.signature} "
                    f"seed={task.seed} "
                    f"logit_scale={task.logit_scale:.2f} "
                    f"cash_scale={task.cash_scale:.2f}",
                ) from exc
            elapsed_sec = time.perf_counter() - started_at
            results_by_index[int(task.trial_index)] = result
            _log_matrix_trial_done(
                task=task,
                result=result,
                elapsed_sec=elapsed_sec,
            )

    if retry_unresolved_tasks is not None:
        assert retry_workers is not None
        retry_results = _run_matrix_trial_tasks(
            tasks=retry_unresolved_tasks,
            parallel_workers=retry_workers,
            validation_folds=validation_folds,
            env_cfg=env_cfg,
            model_cfg=model_cfg,
            rl_cfg=rl_cfg,
            tiny_paths=tiny_paths,
            run_dir=run_dir,
            dry_run=dry_run,
            run_single_trial_fn=run_single_trial_fn,
        )
        retry_by_key: dict[tuple[str, int, float, float], MatrixTrialResult] = {
            (
                item.variant.signature,
                int(item.seed),
                float(item.logit_scale),
                float(item.cash_scale),
            ): item
            for item in retry_results
        }
        for unresolved_task in retry_unresolved_tasks:
            key = (
                unresolved_task.variant.signature,
                int(unresolved_task.seed),
                float(unresolved_task.logit_scale),
                float(unresolved_task.cash_scale),
            )
            retry_item = retry_by_key.get(key)
            if retry_item is None:
                raise RuntimeError(
                    "Matrix trial retry missing result "
                    f"idx={unresolved_task.trial_index}/{unresolved_task.trial_total} "
                    f"variant={unresolved_task.variant.signature} "
                    f"seed={unresolved_task.seed} "
                    f"logit_scale={unresolved_task.logit_scale:.2f} "
                    f"cash_scale={unresolved_task.cash_scale:.2f}",
                )
            results_by_index[int(unresolved_task.trial_index)] = retry_item

    return [results_by_index[item.trial_index] for item in ordered_tasks]


__all__ = [
    "_log_matrix_trial_done",
    "_run_matrix_trial_tasks",
]
