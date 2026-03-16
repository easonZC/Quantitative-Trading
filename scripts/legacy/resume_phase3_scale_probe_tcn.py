from __future__ import annotations

import concurrent.futures
import copy
import json
import multiprocessing as mp
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.train_impl import (
    AutoIterationTrialResult,
    MatrixVariant,
    STRUCTURAL_ALGORITHM_OFFSETS,
    _apply_soft_scores_to_auto_iteration_trials,
    _apply_structural_overrides,
    _build_mixer_trial_space,
    _build_phase3_scale_probe_summary,
    _build_temporal_trial_space,
    _infer_temporal_output_dim,
    _load_config,
    _resolve_baseline_report_path,
    _resolve_dataset_paths,
    _resolve_phase3_mode_flags,
    _resolve_phase3_scale_probe_config,
    _resolve_validation_folds,
    _run_single_structural_sb3_trial,
    _select_baselines_with_temporal_family_coverage,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "conf/train/structural_auto_iteration_real.yaml"
RUN_DIR = PROJECT_ROOT / "runs/auto_iteration/20260306-051410"
LOG_PATH = PROJECT_ROOT / "runs/logs/phase3_structural_real_20260306-051409.log"
OUTPUT_PATH = RUN_DIR / "scale_probe_resume_summary.json"
DEFAULT_PARALLEL_WORKERS = 3
DEFAULT_DEVICE = "cuda"
DEFAULT_SAC_TIMESTEPS_OVERRIDE = 2

PROBE_LINE_RE = re.compile(
    r"^AUTO_SCALE_PROBE baseline=(?P<variant>[^ ]+) algorithm=(?P<algorithm>[^ ]+) "
    r"logit_scale=(?P<logit>[-+0-9.]+) cash_scale=(?P<cash>[-+0-9.]+) "
    r"topk=(?P<topk>[^ ]+) val_sharpe=(?P<sharpe>[-+0-9.eE]+) total_return=(?P<ret>[-+0-9.eE]+)$",
)


def _parse_existing_probe_results() -> list[AutoIterationTrialResult]:
    if not LOG_PATH.exists():
        raise FileNotFoundError(f"Missing log file: {LOG_PATH}")
    results: list[AutoIterationTrialResult] = []
    seen: set[tuple[str, str, float, float]] = set()
    for line in LOG_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = PROBE_LINE_RE.match(line.strip())
        if match is None:
            continue
        variant_name = str(match.group("variant"))
        algorithm = str(match.group("algorithm"))
        logit_scale = float(match.group("logit"))
        cash_scale = float(match.group("cash"))
        key = (variant_name, algorithm, logit_scale, cash_scale)
        if key in seen:
            continue
        seen.add(key)
        temporal, mixer, execution_mapping = variant_name.split("-")
        topk_token = str(match.group("topk"))
        topk = None if topk_token in {"None", "none", "null"} else int(topk_token)
        results.append(
            AutoIterationTrialResult(
                variant=MatrixVariant(
                    temporal=temporal,
                    mixer=mixer,
                    execution_mapping=execution_mapping,
                ),
                algorithm=algorithm,
                seed=0,
                structural_id=0,
                logit_scale=logit_scale,
                cash_scale=cash_scale,
                topk=topk,
                val_sharpe=float(match.group("sharpe")),
                total_return=float(match.group("ret")),
                model_overrides={},
                checkpoint_path=Path(""),
                metrics_by_fold=[],
                metrics_agg={},
                val_score=0.0,
            ),
        )
    return results


def _selected_baselines(config: dict[str, Any]) -> list[dict[str, Any]]:
    auto_cfg = dict(config.get("auto_iteration", {}))
    baseline_report_path = _resolve_baseline_report_path(auto_cfg)
    payload = json.loads(Path(baseline_report_path).read_text(encoding="utf-8"))
    baseline_models = list(payload.get("selected_models", []))
    baseline_ranked = sorted(
        baseline_models,
        key=lambda x: float(x.get("val_sharpe", float("-inf"))),
        reverse=True,
    )
    top_architectures = int(auto_cfg.get("top_architectures", len(baseline_ranked)))
    return _select_baselines_with_temporal_family_coverage(
        baseline_ranked,
        top_architectures=top_architectures,
    )


def _run_one_tcn_probe_task(task: dict[str, Any]) -> dict[str, Any]:
    variant = MatrixVariant(**dict(task["variant"]))
    env_cfg = copy.deepcopy(dict(task["env_cfg"]))
    model_cfg = copy.deepcopy(dict(task["model_cfg"]))
    rl_cfg = copy.deepcopy(dict(task["rl_cfg"]))
    validation_folds = copy.deepcopy(list(task["validation_folds"]))
    temporal_override = copy.deepcopy(dict(task["temporal_override"]))
    mixer_override = copy.deepcopy(dict(task["mixer_override"]))
    run_dir = Path(str(task["run_dir"]))
    logit_scale = float(task["logit_scale"])
    cash_scale = float(task["cash_scale"])
    topk_value = task["topk"]
    structural_id = int(task["structural_id"])
    trial_seed = int(task["trial_seed"])
    probe_serial = int(task["probe_serial"])

    def _fold_progress_hook(payload: dict[str, Any]) -> tuple[bool, str | None]:
        fold_index = int(payload.get("fold_index", 0))
        fold_metrics = dict(payload.get("fold_metrics", {}))
        print(
            "RESUME_TCN_FOLD "
            f"serial={probe_serial} "
            f"fold_index={fold_index} "
            f"val_sharpe={float(fold_metrics.get('val_sharpe', 0.0)):.6f} "
            f"total_return={float(fold_metrics.get('total_return', 0.0)):.6f}",
            flush=True,
        )
        return False, None

    trial_model_cfg = _apply_structural_overrides(
        base_model_cfg=model_cfg,
        variant=variant,
        temporal_override=temporal_override,
        mixer_override=mixer_override,
    )

    tiny_paths, dataset_holder = _resolve_dataset_paths(
        env_cfg,
        prefix="structural_auto_iteration_",
    )
    try:
        start_ts = time.perf_counter()
        (
            val_sharpe,
            total_return,
            checkpoint_path,
            metrics_by_fold,
            metrics_agg,
            val_score,
        ) = _run_single_structural_sb3_trial(
            variant=variant,
            algorithm="sac",
            seed=trial_seed,
            structural_id=structural_id,
            logit_scale=logit_scale,
            cash_scale=cash_scale,
            topk=topk_value,
            validation_folds=validation_folds,
            env_cfg=env_cfg,
            model_cfg=trial_model_cfg,
            rl_cfg=rl_cfg,
            tiny_paths=tiny_paths,
            run_dir=run_dir,
            dry_run=False,
            fold_prune_hook=_fold_progress_hook,
        )
        elapsed = time.perf_counter() - start_ts
    finally:
        if dataset_holder is not None:
            dataset_holder.cleanup()

    return {
        "probe_serial": probe_serial,
        "logit_scale": logit_scale,
        "cash_scale": cash_scale,
        "structural_id": structural_id,
        "trial_seed": trial_seed,
        "topk": topk_value,
        "val_sharpe": float(val_sharpe),
        "total_return": float(total_return),
        "checkpoint_path": str(checkpoint_path),
        "metrics_by_fold": copy.deepcopy(metrics_by_fold),
        "metrics_agg": copy.deepcopy(metrics_agg),
        "val_score": float(val_score),
        "elapsed_sec": float(elapsed),
    }


def main() -> None:
    config = _load_config(CONFIG_PATH)
    auto_cfg = dict(config.get("auto_iteration", {}))
    env_cfg = dict(config.get("env", {}))
    model_cfg = dict(config.get("model", {}))
    rl_cfg = dict(config.get("rl", {}))
    search_cfg = dict(config.get("search", {}))
    seed = int(config.get("seed", 20260303))

    # TCN probe previously hung on SubprocVecEnv; force single-env dummy path for stability.
    rl_cfg["n_envs"] = 1
    rl_cfg["vec_env"] = "dummy"
    rl_cfg["vec_env_start_method"] = None
    device = str(os.environ.get("PHASE3_RESUME_DEVICE", DEFAULT_DEVICE)).strip().lower() or DEFAULT_DEVICE
    rl_cfg["device"] = device
    sac_cfg = dict(rl_cfg.get("sac", {}))
    sac_cfg["n_envs"] = 1
    sac_cfg["vec_env"] = "dummy"
    sac_cfg["vec_env_start_method"] = None
    sac_cfg["device"] = device
    raw_timesteps_override = os.environ.get("PHASE3_RESUME_SAC_TOTAL_TIMESTEPS")
    timesteps_override = None
    if raw_timesteps_override is not None and str(raw_timesteps_override).strip():
        timesteps_override = max(1, int(raw_timesteps_override))
    elif DEFAULT_SAC_TIMESTEPS_OVERRIDE > 0:
        timesteps_override = int(DEFAULT_SAC_TIMESTEPS_OVERRIDE)
    if timesteps_override is not None:
        sac_cfg["total_timesteps"] = int(timesteps_override)
        sac_cfg["dry_run_timesteps"] = int(timesteps_override)
    rl_cfg["sac"] = sac_cfg
    parallel_workers = max(1, int(os.environ.get("PHASE3_RESUME_PARALLEL", DEFAULT_PARALLEL_WORKERS)))
    print(
        "RESUME_TCN_RUNTIME "
        f"device={device} n_envs=1 vec_env=dummy parallel_workers={parallel_workers}",
        flush=True,
    )
    if timesteps_override is not None:
        print(
            "RESUME_TCN_SAC_OVERRIDE "
            f"total_timesteps={int(timesteps_override)} "
            f"dry_run_timesteps={int(timesteps_override)}",
            flush=True,
        )

    selected_baselines = _selected_baselines(config)
    tcn_idx = None
    tcn_variant = None
    for baseline_idx, baseline in enumerate(selected_baselines, start=1):
        variant_name = str(baseline["variant"])
        temporal, mixer, execution_mapping = variant_name.split("-")
        if temporal == "TCN":
            tcn_idx = baseline_idx
            tcn_variant = MatrixVariant(
                temporal=temporal,
                mixer=mixer,
                execution_mapping=execution_mapping,
            )
            break
    if tcn_idx is None or tcn_variant is None:
        raise RuntimeError("TCN baseline variant not found in selected baselines.")

    run_mode, _ = _resolve_phase3_mode_flags(config, dry_run=False)
    validation_runtime_mode = "REAL" if run_mode == "REAL" else "SMOKE"
    _, validation_folds = _resolve_validation_folds(
        auto_cfg,
        runtime_mode=validation_runtime_mode,
        stage_name="Phase3 structural_auto_iteration",
    )
    scale_probe_cfg = _resolve_phase3_scale_probe_config(
        auto_cfg=auto_cfg,
        search_cfg=search_cfg,
        dry_run=False,
    )

    existing = _parse_existing_probe_results()
    print(f"RESUME_PROBE existing_results={len(existing)}", flush=True)

    existing_keys = {
        (item.variant.signature, item.algorithm, float(item.logit_scale), float(item.cash_scale))
        for item in existing
    }

    RUN_DIR.mkdir(parents=True, exist_ok=True)

    new_results: list[AutoIterationTrialResult] = []
    temporal_space = _build_temporal_trial_space(
        tcn_variant.temporal,
        search_cfg=search_cfg,
    )
    temporal_override = copy.deepcopy(temporal_space[0])
    d_model = _infer_temporal_output_dim(
        tcn_variant.temporal,
        temporal_cfg=temporal_override,
        model_cfg=model_cfg,
    )
    mixer_space = _build_mixer_trial_space(
        tcn_variant.mixer,
        d_model=d_model,
        search_cfg=search_cfg,
    )
    mixer_override = copy.deepcopy(mixer_space[0])

    tasks: list[dict[str, Any]] = []
    probe_serial = 0
    for logit_scale in scale_probe_cfg["logit_scales"]:
        for cash_scale in scale_probe_cfg["cash_scales"]:
            probe_serial += 1
            key = (tcn_variant.signature, "sac", float(logit_scale), float(cash_scale))
            if key in existing_keys:
                continue
            topk_value = 15 if tcn_variant.execution_mapping == "EntmaxHard" else None
            structural_id = -int((int(tcn_idx) * 10_000) + probe_serial)
            trial_seed = (
                int(seed)
                + int(tcn_idx) * 100_000
                + int(probe_serial) * 37
                + STRUCTURAL_ALGORITHM_OFFSETS.get("sac", 17)
            )
            task = {
                "probe_serial": probe_serial,
                "variant": asdict(tcn_variant),
                "env_cfg": copy.deepcopy(env_cfg),
                "model_cfg": copy.deepcopy(model_cfg),
                "rl_cfg": copy.deepcopy(rl_cfg),
                "validation_folds": copy.deepcopy(validation_folds),
                "temporal_override": copy.deepcopy(temporal_override),
                "mixer_override": copy.deepcopy(mixer_override),
                "run_dir": str(RUN_DIR),
                "logit_scale": float(logit_scale),
                "cash_scale": float(cash_scale),
                "topk": topk_value,
                "structural_id": int(structural_id),
                "trial_seed": int(trial_seed),
            }
            tasks.append(task)
            print(
                "RESUME_TCN_PROBE_START "
                f"serial={probe_serial} "
                f"logit_scale={float(logit_scale):.4f} "
                f"cash_scale={float(cash_scale):.4f} "
                f"seed={trial_seed} "
                f"structural_id={structural_id}",
                flush=True,
            )

    print(
        "RESUME_TCN_PARALLEL "
        f"workers={parallel_workers} tasks={len(tasks)}",
        flush=True,
    )

    if tasks:
        mp_ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(parallel_workers, len(tasks)),
            mp_context=mp_ctx,
        ) as executor:
            future_to_task = {
                executor.submit(_run_one_tcn_probe_task, task): task
                for task in tasks
            }
            for future in concurrent.futures.as_completed(future_to_task):
                payload = future.result()
                print(
                    "RESUME_TCN_PROBE_DONE "
                    f"serial={int(payload['probe_serial'])} "
                    f"seconds={float(payload['elapsed_sec']):.2f} "
                    f"val_sharpe={float(payload['val_sharpe']):.6f} "
                    f"total_return={float(payload['total_return']):.6f} "
                    f"checkpoint={payload['checkpoint_path']}",
                    flush=True,
                )
                new_results.append(
                    AutoIterationTrialResult(
                        variant=tcn_variant,
                        algorithm="sac",
                        seed=int(payload["trial_seed"]),
                        structural_id=int(payload["structural_id"]),
                        logit_scale=float(payload["logit_scale"]),
                        cash_scale=float(payload["cash_scale"]),
                        topk=payload["topk"],
                        val_sharpe=float(payload["val_sharpe"]),
                        total_return=float(payload["total_return"]),
                        model_overrides={
                            "temporal": copy.deepcopy(temporal_override),
                            "mixer": copy.deepcopy(mixer_override),
                            "mapping": {
                                "logit_scale": float(payload["logit_scale"]),
                                "cash_scale": float(payload["cash_scale"]),
                                "topk": payload["topk"],
                            },
                        },
                        checkpoint_path=Path(str(payload["checkpoint_path"])),
                        metrics_by_fold=copy.deepcopy(list(payload["metrics_by_fold"])),
                        metrics_agg=copy.deepcopy(dict(payload["metrics_agg"])),
                        val_score=float(payload["val_score"]),
                    ),
                )

    merged = [*existing, *new_results]
    _apply_soft_scores_to_auto_iteration_trials(merged, score_weights=None)
    summary = _build_phase3_scale_probe_summary(
        scale_probe_results=merged,
        winner_method=str(scale_probe_cfg["winner_method"]),
        std_penalty=float(scale_probe_cfg["std_penalty"]),
    )

    payload = {
        "source_log_path": str(LOG_PATH),
        "run_dir": str(RUN_DIR),
        "existing_results": len(existing),
        "new_results": len(new_results),
        "merged_results": len(merged),
        "default_scale": summary.get("default_scale"),
        "scale_probe_winner_by_baseline": summary.get("scale_probe_winner_by_baseline"),
        "table": summary.get("table"),
    }
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    print(
        "RESUME_PROBE_COMPLETE "
        f"new_results={len(new_results)} merged_results={len(merged)} "
        f"default_scale={payload['default_scale']}",
        flush=True,
    )
    print(f"RESUME_PROBE_OUTPUT {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
