from __future__ import annotations

"""Canonical Phase 2 matrix orchestration implementation."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src import train_impl as _legacy
from src.canonical_layers import write_experiment_phase_index, write_experiment_run_metadata
from src.pipeline.phase2.common import (
    MatrixTrialResult,
    MatrixTrialTask,
    build_matrix_trial_grid,
    build_matrix_variants,
)
from src.pipeline.phase2.parallel_helpers import (
    _resolve_parallel_trial_workers,
    _resolve_stage_parallel_trial_workers,
)
from src.pipeline.phase2.reduction_helpers import (
    _select_best_logit_scale_from_summary,
    _summarize_logit_pilot_results,
)
from src.pipeline.phase2.runtime_helpers import _build_phase2_trial_kwargs_bundle
from src.pipeline.phase2.trial_runner import _run_single_matrix_trial
from src.pipeline.phase2.trial_tasks import _run_matrix_trial_tasks as _run_matrix_trial_tasks_impl
from src.pipeline.phase3.report_payloads import (
    build_phase2_matrix_best_overall_payload as _build_phase2_matrix_best_overall_payload,
    build_phase2_matrix_leaderboard_row_payload as _build_phase2_matrix_leaderboard_row_payload,
    build_phase2_matrix_report_payload as _build_phase2_matrix_report_payload,
)
from src.pipeline.phase3.common_helpers import (
    _assert_real_k_train_locked_to_15,
    _resolve_validation_folds as _phase3_common_resolve_validation_folds,
)
from src.pipeline.phase4.runtime_helpers import (
    _append_local_deps,
    _build_run_manifest,
    _resolve_bool_flag,
    _resolve_dataset_paths,
    _set_seed,
)

# Transitional dependency aliases: canonical orchestration and single-trial
# execution now live under `src.pipeline.phase2`, while some shared Phase 2
# helpers still remain in `src.train_impl`.
MODEL_ALIGNMENT_CONFIG_PATH = _legacy.MODEL_ALIGNMENT_CONFIG_PATH
_build_report_runtime_metadata = _legacy._build_report_runtime_metadata
_load_model_alignment_registry = _legacy._load_model_alignment_registry
_with_report_identity = _legacy._with_report_identity


def _resolve_validation_folds(
    stage_cfg: dict[str, Any],
    *,
    runtime_mode: str,
    stage_name: str,
) -> tuple[str | None, list[dict[str, str]]]:
    return _phase3_common_resolve_validation_folds(
        stage_cfg,
        runtime_mode=runtime_mode,
        stage_name=stage_name,
        project_root=_legacy.PROJECT_ROOT,
    )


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
) -> list[MatrixTrialResult]:
    return _run_matrix_trial_tasks_impl(
        tasks=tasks,
        parallel_workers=parallel_workers,
        validation_folds=validation_folds,
        env_cfg=env_cfg,
        model_cfg=model_cfg,
        rl_cfg=rl_cfg,
        tiny_paths=tiny_paths,
        run_dir=run_dir,
        dry_run=dry_run,
        run_single_trial_fn=_run_single_matrix_trial,
    )


def _build_matrix_trial_task(
    *,
    trial_index: int,
    trial_total: int,
    variant: Any,
    seed: int,
    logit_scale: float,
    cash_scale: float,
    stage: str | None,
    env_cfg: dict[str, Any],
    rl_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
) -> MatrixTrialTask:
    return MatrixTrialTask(
        trial_index=int(trial_index),
        trial_total=int(trial_total),
        variant=variant,
        seed=int(seed),
        logit_scale=float(logit_scale),
        cash_scale=float(cash_scale),
        stage=stage,
        trial_kwargs=_build_phase2_trial_kwargs_bundle(
            variant=variant,
            logit_scale=float(logit_scale),
            cash_scale=float(cash_scale),
            env_cfg=env_cfg,
            rl_cfg=rl_cfg,
            tiny_paths=tiny_paths,
            stage_name="matrix_18_sac",
        ),
    )


def run_matrix_18_sac(config: dict[str, Any], *, dry_run: bool) -> None:
    project_root = _legacy.PROJECT_ROOT

    _append_local_deps()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    seed = int(config.get("seed", 20260303))
    _set_seed(seed)

    env_cfg = dict(config.get("env", {}))
    model_cfg = dict(config.get("model", {}))
    rl_cfg = dict(config.get("rl", {}))
    matrix_cfg = dict(config.get("matrix", {}))
    run_cfg = dict(config.get("run", {}))
    runtime_mode = "SMOKE" if dry_run or bool(env_cfg.get("use_tiny_data", False)) else "REAL"
    _assert_real_k_train_locked_to_15(
        stage_name="Phase2 matrix_18_sac",
        runtime_mode=runtime_mode,
        env_cfg=env_cfg,
    )
    cv_folds_path, validation_folds = _resolve_validation_folds(
        matrix_cfg,
        runtime_mode=runtime_mode,
        stage_name="Phase2 matrix_18_sac",
    )

    variants = build_matrix_variants()
    seed_grid = [seed] if dry_run else [int(v) for v in matrix_cfg.get("seeds", [seed])]
    logit_scales = [float(v) for v in matrix_cfg.get("logit_scales", [1.0, 5.0, 15.0])]
    cash_scales = [float(v) for v in matrix_cfg.get("cash_scales", [1.0])]
    trial_grid = build_matrix_trial_grid(
        variants,
        seeds=seed_grid,
        logit_scales=logit_scales,
        cash_scales=cash_scales,
    )
    reduction_cfg = dict(matrix_cfg.get("reduction", {}))
    reduction_enabled = (
        runtime_mode == "REAL"
        and _resolve_bool_flag(
            reduction_cfg.get("enabled", False),
            stage_name="matrix_18_sac",
            field_name="matrix.reduction.enabled",
            default=False,
        )
    )
    pilot_variant_signature = str(reduction_cfg.get("pilot_variant", "TCN-None-EntmaxOnly"))
    pilot_cash_scale = float(reduction_cfg.get("pilot_cash_scale", cash_scales[0]))
    final_seed = int(reduction_cfg.get("final_seed", seed_grid[0]))
    final_cash_scale = float(reduction_cfg.get("final_cash_scale", pilot_cash_scale))

    pilot_variant = None
    pilot_grid: list[tuple[Any, int, float, float]] = []
    planned_trials = len(trial_grid)
    phase2_deploy_train_enabled = _resolve_bool_flag(
        rl_cfg.get("phase2_deploy_train_enabled", False),
        stage_name="matrix_18_sac",
        field_name="phase2_deploy_train_enabled",
        default=False,
    )
    parallel_trial_workers = _resolve_parallel_trial_workers(
        matrix_cfg=matrix_cfg,
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
    )
    pilot_parallel_workers = _resolve_stage_parallel_trial_workers(
        matrix_cfg=matrix_cfg,
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
        stage_name="pilot",
        default_workers=parallel_trial_workers,
    )
    matrix_parallel_workers = _resolve_stage_parallel_trial_workers(
        matrix_cfg=matrix_cfg,
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
        stage_name="matrix",
        default_workers=parallel_trial_workers,
    )
    full_grid_parallel_workers = _resolve_stage_parallel_trial_workers(
        matrix_cfg=matrix_cfg,
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
        stage_name="full_grid",
        default_workers=parallel_trial_workers,
    )
    if reduction_enabled:
        variants_by_signature = {item.signature: item for item in variants}
        pilot_variant = variants_by_signature.get(pilot_variant_signature)
        if pilot_variant is None:
            known_signatures = sorted(variants_by_signature)
            raise ValueError(
                "matrix.reduction.pilot_variant is not part of the official 18-group roster: "
                f"{pilot_variant_signature}. Known variants={known_signatures}",
            )
        pilot_grid = [
            (pilot_variant, int(seed_item), float(logit_scale_item), float(pilot_cash_scale))
            for seed_item in seed_grid
            for logit_scale_item in logit_scales
        ]
        planned_trials = len(pilot_grid) + len(variants)
    print(
        "MATRIX_RUN_START "
        f"runtime_mode={runtime_mode} "
        f"trials={planned_trials} "
        f"variants={len(variants)} "
        f"seeds={seed_grid} "
        f"logit_scales={logit_scales} "
        f"cash_scales={cash_scales} "
        f"folds={len(validation_folds)} "
        f"parallel_trials={parallel_trial_workers} "
        f"parallel_trials_pilot={pilot_parallel_workers} "
        f"parallel_trials_matrix={matrix_parallel_workers} "
        f"parallel_trials_full_grid={full_grid_parallel_workers} "
        f"phase2_deploy_train_enabled={int(phase2_deploy_train_enabled)} "
        f"reduction_enabled={reduction_enabled}",
        flush=True,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(run_cfg.get("output_dir", "runs/matrix")) / run_id
    if not run_dir.is_absolute():
        run_dir = project_root / run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    data_version = str(run_cfg.get("data_version", "tiny_synth_v1"))
    fee_schedule_id = str(run_cfg.get("fee_schedule_id", "Moomoo_US_2025_08"))
    manifest = _build_run_manifest(
        run_id=run_id,
        seed=seed,
        data_version=data_version,
        model_signature="matrix_3x3x2_sac",
        fee_schedule_id=fee_schedule_id,
        config=config,
        dry_run=dry_run,
    )

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="matrix_18_sac_",
    )

    all_results: list[MatrixTrialResult] = []
    pilot_stage_results: list[MatrixTrialResult] = []
    matrix_stage_results: list[MatrixTrialResult] = []
    reduction_details: dict[str, Any] | None = None
    try:
        if reduction_enabled:
            trial_counter = 0
            pilot_results: list[MatrixTrialResult] = []

            assert pilot_variant is not None
            print(
                "MATRIX_REDUCTION_STAGE "
                "stage=pilot_logit_selection "
                f"pilot_variant={pilot_variant.signature} "
                f"pilot_trials={len(pilot_grid)} "
                f"pilot_cash_scale={pilot_cash_scale:.2f}",
                flush=True,
            )
            pilot_tasks: list[MatrixTrialTask] = []
            for variant, trial_seed, logit_scale, cash_scale in pilot_grid:
                trial_counter += 1
                pilot_tasks.append(
                    _build_matrix_trial_task(
                        trial_index=trial_counter,
                        trial_total=planned_trials,
                        variant=variant,
                        seed=int(trial_seed),
                        logit_scale=float(logit_scale),
                        cash_scale=float(cash_scale),
                        stage="pilot",
                        env_cfg=env_cfg,
                        rl_cfg=rl_cfg,
                        tiny_paths=tiny_paths,
                    )
                )
            pilot_results = _run_matrix_trial_tasks(
                tasks=pilot_tasks,
                parallel_workers=pilot_parallel_workers,
                validation_folds=validation_folds,
                env_cfg=env_cfg,
                model_cfg=model_cfg,
                rl_cfg=rl_cfg,
                tiny_paths=tiny_paths,
                run_dir=run_dir,
                dry_run=dry_run,
            )
            pilot_stage_results = list(pilot_results)
            all_results.extend(pilot_results)

            pilot_logit_summary = _summarize_logit_pilot_results(pilot_results)
            selected_logit_scale = _select_best_logit_scale_from_summary(pilot_logit_summary)
            print(
                "MATRIX_REDUCTION_PICK "
                f"selected_logit_scale={selected_logit_scale:.2f} "
                f"final_seed={final_seed} "
                f"final_cash_scale={final_cash_scale:.2f}",
                flush=True,
            )

            for entry in pilot_logit_summary:
                print(
                    "MATRIX_REDUCTION_LOGIT "
                    f"logit_scale={float(entry['logit_scale']):.2f} "
                    f"n_trials={int(entry['n_trials'])} "
                    f"n_seeds={int(entry['n_unique_seeds'])} "
                    f"val_sharpe_mean={float(entry['val_sharpe_mean']):.6f} "
                    f"total_return_mean={float(entry['total_return_mean']):.6f}",
                    flush=True,
                )

            print(
                "MATRIX_REDUCTION_STAGE "
                "stage=matrix_full_single_seed "
                f"variants={len(variants)} "
                f"final_seed={final_seed} "
                f"selected_logit_scale={selected_logit_scale:.2f} "
                f"final_cash_scale={final_cash_scale:.2f}",
                flush=True,
            )

            matrix_tasks: list[MatrixTrialTask] = []
            for variant in variants:
                trial_counter += 1
                matrix_tasks.append(
                    _build_matrix_trial_task(
                        trial_index=trial_counter,
                        trial_total=planned_trials,
                        variant=variant,
                        seed=int(final_seed),
                        logit_scale=float(selected_logit_scale),
                        cash_scale=float(final_cash_scale),
                        stage="matrix",
                        env_cfg=env_cfg,
                        rl_cfg=rl_cfg,
                        tiny_paths=tiny_paths,
                    )
                )
            matrix_results = _run_matrix_trial_tasks(
                tasks=matrix_tasks,
                parallel_workers=matrix_parallel_workers,
                validation_folds=validation_folds,
                env_cfg=env_cfg,
                model_cfg=model_cfg,
                rl_cfg=rl_cfg,
                tiny_paths=tiny_paths,
                run_dir=run_dir,
                dry_run=dry_run,
            )
            matrix_stage_results = list(matrix_results)
            all_results.extend(matrix_results)

            reduction_details = {
                "enabled": True,
                "pilot_variant": pilot_variant.signature,
                "pilot_trial_count": len(pilot_grid),
                "pilot_cash_scale": float(pilot_cash_scale),
                "pilot_logit_summary": pilot_logit_summary,
                "selected_logit_scale": float(selected_logit_scale),
                "final_seed": int(final_seed),
                "final_cash_scale": float(final_cash_scale),
                "final_variant_count": len(variants),
                "reused_trial_count": 0,
                "matrix_reuse_enabled": False,
                "phase2_deploy_train_enabled": bool(phase2_deploy_train_enabled),
            }
        else:
            full_grid_tasks: list[MatrixTrialTask] = []
            for index, (variant, trial_seed, logit_scale, cash_scale) in enumerate(trial_grid, start=1):
                full_grid_tasks.append(
                    _build_matrix_trial_task(
                        trial_index=index,
                        trial_total=len(trial_grid),
                        variant=variant,
                        seed=int(trial_seed),
                        logit_scale=float(logit_scale),
                        cash_scale=float(cash_scale),
                        stage=None,
                        env_cfg=env_cfg,
                        rl_cfg=rl_cfg,
                        tiny_paths=tiny_paths,
                    )
                )
            full_grid_results = _run_matrix_trial_tasks(
                tasks=full_grid_tasks,
                parallel_workers=full_grid_parallel_workers,
                validation_folds=validation_folds,
                env_cfg=env_cfg,
                model_cfg=model_cfg,
                rl_cfg=rl_cfg,
                tiny_paths=tiny_paths,
                run_dir=run_dir,
                dry_run=dry_run,
            )
            matrix_stage_results = list(full_grid_results)
            all_results.extend(full_grid_results)
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    if not all_results:
        raise RuntimeError("Matrix run did not produce any trial results.")
    if not matrix_stage_results:
        raise RuntimeError("Matrix run did not produce matrix-stage results.")

    # In reduction mode, pilot serves only logit-scale selection and is excluded from matrix ranking.
    ranking_results = matrix_stage_results

    by_variant: dict[str, MatrixTrialResult] = {}
    for result in ranking_results:
        signature = result.variant.signature
        current = by_variant.get(signature)
        if current is None or result.val_sharpe > current.val_sharpe:
            by_variant[signature] = result

    best_overall = max(ranking_results, key=lambda x: x.val_sharpe)
    alignment_registry = _load_model_alignment_registry()
    leaderboard = [
        _with_report_identity(
            _build_phase2_matrix_leaderboard_row_payload(
                item=item,
                checkpoint_path=str(item.checkpoint_path),
            ),
            manifest=manifest,
            algorithm="sac",
            variant=item.variant,
            alignment_registry=alignment_registry,
        )
        for item in sorted(by_variant.values(), key=lambda x: x.val_sharpe, reverse=True)
    ]

    phase2_search_profile = {
        "name": str(matrix_cfg.get("search_profile_name", "default")),
        "objective": str(
            matrix_cfg.get(
                "search_profile_objective",
                "Phase-2 ranking throughput with acceptable ordering stability",
            ),
        ),
        "tradeoff_note": str(
            matrix_cfg.get(
                "search_profile_tradeoff",
                "Lighter widths / critic setup may alter fine-grained ranking; "
                "Phase3+ retrains from its own configs.",
            ),
        ),
        "rl": {
            "net_arch": [int(v) for v in rl_cfg.get("net_arch", [128, 128])],
            "sac_n_critics": int(rl_cfg.get("sac_n_critics", rl_cfg.get("n_critics", 2))),
            "total_timesteps": int(
                rl_cfg.get("dry_run_timesteps", 48)
                if dry_run
                else rl_cfg.get("total_timesteps", 20_000),
            ),
            "train_freq": int(rl_cfg.get("train_freq", 1)),
            "gradient_steps": int(rl_cfg.get("gradient_steps", 1)),
        },
        "model": {
            "tcn_channels": [int(v) for v in dict(model_cfg.get("tcn", {})).get("channels", [32, 32, 32, 32])],
            "mamba_d_model": int(
                dict(dict(model_cfg.get("mamba", {})).get("mamba_ssm", {})).get("d_model", 64),
            ),
            "patchtst_d_model": int(dict(model_cfg.get("patchtst", {})).get("d_model", 64)),
        },
    }

    report_payload = _build_phase2_matrix_report_payload(
        manifest=manifest,
        dry_run=bool(dry_run),
        report_runtime=_build_report_runtime_metadata(manifest=manifest),
        alignment_registry_path=str(alignment_registry.get("_path", MODEL_ALIGNMENT_CONFIG_PATH)),
        n_variants=len(variants),
        n_trials=len(ranking_results),
        n_trials_total=len(all_results),
        n_trials_pilot=len(pilot_stage_results),
        n_trials_matrix_stage=len(matrix_stage_results),
        cv_folds_path=cv_folds_path,
        validation_folds=validation_folds,
        seeds=seed_grid,
        logit_scales=logit_scales,
        cash_scales=cash_scales,
        planned_trials=planned_trials,
        executed_trials=len(ranking_results),
        executed_trials_total=len(all_results),
        executed_trials_pilot=len(pilot_stage_results),
        executed_trials_matrix_stage=len(matrix_stage_results),
        parallel_trials=int(parallel_trial_workers),
        parallel_trials_pilot=int(pilot_parallel_workers),
        parallel_trials_matrix=int(matrix_parallel_workers),
        parallel_trials_full_grid=int(full_grid_parallel_workers),
        phase2_deploy_train_enabled=bool(phase2_deploy_train_enabled),
        reduction_enabled=bool(reduction_enabled),
        reduction_details=reduction_details,
        phase2_search_profile=phase2_search_profile,
        best_overall=_build_phase2_matrix_best_overall_payload(
            item=best_overall,
            checkpoint_path=str(best_overall.checkpoint_path),
        ),
        leaderboard=leaderboard,
    )
    report_payload["best_overall"] = _with_report_identity(
        dict(report_payload["best_overall"]),
        manifest=manifest,
        algorithm="sac",
        variant=best_overall.variant,
        alignment_registry=alignment_registry,
    )

    report_path = run_dir / "matrix_report.json"
    with report_path.open("w", encoding="utf-8") as fp:
        json.dump(report_payload, fp, ensure_ascii=True, indent=2)

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=True, indent=2)

    for signature in sorted(by_variant):
        item = by_variant[signature]
        print(
            "MATRIX_BEST "
            f"variant={signature} "
            f"seed={item.seed} "
            f"logit_scale={item.logit_scale:.2f} "
            f"cash_scale={item.cash_scale:.2f} "
            f"val_sharpe={item.val_sharpe:.6f}",
            flush=True,
        )
    print(
        "MATRIX_DONE "
        f"trials={len(ranking_results)} "
        f"trials_total={len(all_results)} "
        f"best_variant={best_overall.variant.signature} "
        f"val_sharpe={best_overall.val_sharpe:.6f} "
        f"reduction_mode={'two_stage_reduction' if reduction_enabled else 'full_grid'} "
        f"report={report_path}",
        flush=True,
    )
    write_experiment_run_metadata(
        project_root,
        phase="phase2",
        run_id=run_id,
        payload={
            "workflow": "matrix_screening",
            "status": "completed",
            "dry_run": bool(dry_run),
            "run_mode": str(manifest.get("run_mode", "")),
            "run_dir": str(run_dir),
            "primary_legacy_root": str(run_dir),
            "primary_report_path": str(report_path),
            "manifest_path": str(manifest_path),
            "lineage_anchors": {
                "best_variant": str(best_overall.variant.signature),
                "best_checkpoint_path": str(best_overall.checkpoint_path),
            },
        },
    )
    write_experiment_phase_index(
        project_root,
        phase="phase2",
        payload={
            "current_stage": "matrix_screening",
            "matrix_run_dir": str(run_dir),
            "matrix_report_path": str(report_path),
            "manifest_path": str(manifest_path),
        },
    )


__all__ = ["run_matrix_18_sac"]
