from __future__ import annotations

"""Phase 3 configuration builders for final Optuna and trial runtime assembly."""

import copy
import json
import random
from typing import Any, Callable

from src.pipeline.model_runtime_helpers import MatrixVariant
from src.pipeline.phase3.common_helpers import _as_list, _to_optional_int
from src.pipeline.phase3.structural_helpers import (
    _phase3_format_patchtst_validation_message,
    _phase3_validate_patchtst_trial_config,
    build_structural_trial_specs,
)


def _resolve_phase3_final_optuna_max_trials_per_model(
    *,
    search_cfg: dict[str, Any],
    dry_run: bool,
) -> int:
    max_key = "dry_run_max_trials_per_model" if dry_run else "max_trials_per_model"
    max_trials = int(search_cfg.get(max_key, 1 if dry_run else 6))
    return max(1, max_trials)


def build_final_optuna_trial_specs(
    finalist: Any,
    *,
    model_cfg: dict[str, Any],
    env_cfg: dict[str, Any],
    rl_cfg: dict[str, Any],
    search_cfg: dict[str, Any],
    dry_run: bool,
    seed: int,
) -> list[dict[str, Any]]:
    frontend_cfg = search_cfg.get("frontend")
    if isinstance(frontend_cfg, dict) and frontend_cfg:
        structural_cfg = dict(frontend_cfg)
    else:
        structural_cfg = search_cfg

    structural_candidates = build_structural_trial_specs(
        finalist.variant,
        model_cfg=model_cfg,
        search_cfg=structural_cfg,
        dry_run=dry_run,
        seed=seed,
    )
    default_structural = copy.deepcopy(structural_candidates[0])
    base_temporal = dict(getattr(finalist, "model_overrides", {}).get("temporal", {}))
    base_mixer = dict(getattr(finalist, "model_overrides", {}).get("mixer", {}))

    if not base_temporal:
        base_temporal = copy.deepcopy(default_structural["temporal"])
    if finalist.variant.mixer == "None":
        base_mixer = {}
    elif not base_mixer:
        base_mixer = copy.deepcopy(default_structural["mixer"])

    base_mapping = {
        "logit_scale": float(finalist.logit_scale),
        "cash_scale": float(finalist.cash_scale),
        "topk": _to_optional_int(finalist.topk),
    }
    env_search = dict(search_cfg.get("env", {}))
    lookback_choices = [int(v) for v in _as_list(env_search.get("lookback"))] or [int(env_cfg.get("lookback", 12))]
    base_lookback = int(env_cfg.get("lookback", lookback_choices[0]))
    if lookback_choices and base_lookback not in lookback_choices:
        base_lookback = int(lookback_choices[0])
    base_env = {
        "lookback": int(base_lookback),
        "band_weight": float(env_cfg.get("band_weight", 0.0)),
        "band_notional": float(env_cfg.get("band_notional", 0.0)),
        "min_trade_notional": float(env_cfg.get("min_trade_notional", 0.0)),
        "min_weight": float(env_cfg.get("min_weight", 0.0)),
    }

    algo_cfg = dict(rl_cfg.get(str(finalist.algorithm), {}))
    base_rl: dict[str, Any] = {}
    if finalist.algorithm == "sac":
        for key in ("learning_rate", "batch_size", "gamma", "tau", "train_freq", "gradient_steps"):
            if key in algo_cfg:
                base_rl[key] = algo_cfg[key]
    elif finalist.algorithm == "ppo":
        for key in (
            "learning_rate",
            "n_steps",
            "batch_size",
            "n_epochs",
            "gae_lambda",
            "ent_coef",
            "clip_range",
            "gamma",
        ):
            if key in algo_cfg:
                base_rl[key] = algo_cfg[key]
    elif finalist.algorithm in {"diffusion_ql", "dtql", "idql", "idql_mid", "diffusion_bc_proxy"}:
        for key in (
            "learning_rate",
            "batch_size",
            "hidden_dim",
            "diffusion_steps",
            "reward_weight",
            "weight_decay",
        ):
            if key in algo_cfg:
                base_rl[key] = algo_cfg[key]
        if finalist.algorithm in {"diffusion_ql", "dtql", "idql", "idql_mid"}:
            for key in ("gamma", "tau", "q_weight", "bc_weight"):
                if key in algo_cfg:
                    base_rl[key] = algo_cfg[key]
        if finalist.algorithm == "idql":
            for key in (
                "expectile",
                "temperature",
                "beta",
                "weight_clip_enabled",
                "weight_clip_max",
                "utd_ratio",
                "policy_lr",
                "critic_lr",
                "value_lr",
                "awr_temperature",
                "max_adv_weight",
            ):
                if key in algo_cfg:
                    base_rl[key] = algo_cfg[key]
        if finalist.algorithm == "idql_mid":
            for key in ("expectile", "awr_temperature", "max_adv_weight"):
                if key in algo_cfg:
                    base_rl[key] = algo_cfg[key]
        if finalist.algorithm == "dtql":
            for key in ("trust_region_weight", "trust_noise_std"):
                if key in algo_cfg:
                    base_rl[key] = algo_cfg[key]

    band_weight_choices = [float(v) for v in _as_list(env_search.get("band_weight"))] or [base_env["band_weight"]]
    band_notional_choices = [float(v) for v in _as_list(env_search.get("band_notional"))] or [
        base_env["band_notional"]
    ]
    min_trade_notional_choices = [
        float(v) for v in _as_list(env_search.get("min_trade_notional"))
    ] or [base_env["min_trade_notional"]]
    min_weight_choices = [float(v) for v in _as_list(env_search.get("min_weight"))] or [
        base_env["min_weight"]
    ]

    algo_search = dict(dict(search_cfg.get("rl", {})).get(str(finalist.algorithm), {}))
    rl_choices: dict[str, list[Any]] = {}
    for key, value in algo_search.items():
        values = _as_list(value)
        if values:
            rl_choices[key] = values

    max_trials = _resolve_phase3_final_optuna_max_trials_per_model(
        search_cfg=search_cfg,
        dry_run=dry_run,
    )

    specs: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add_spec(spec: dict[str, Any]) -> None:
        serialized = json.dumps(spec, sort_keys=True, ensure_ascii=True)
        if serialized in seen:
            return
        seen.add(serialized)
        specs.append(spec)

    def maybe_add_spec(spec: dict[str, Any], *, source: str) -> None:
        if finalist.variant.temporal == "PatchTST":
            valid, reason, details = _phase3_validate_patchtst_trial_config(
                lookback=int(dict(spec.get("env", {})).get("lookback", base_env["lookback"])),
                temporal_cfg=dict(spec.get("temporal", {})),
            )
            if not valid and reason is not None:
                message = _phase3_format_patchtst_validation_message(
                    reason=reason,
                    details=details,
                )
                print(
                    "FINAL_OPTUNA_INVALID_PATCH_CONFIG "
                    f"finalist={finalist.finalist_id} "
                    f"source={source} "
                    f"{message}",
                    flush=True,
                )
                return
            if not bool(details.get("preferred", False)):
                message = _phase3_format_patchtst_validation_message(
                    reason="patch_tokens_borderline_preferred_lt_3",
                    details=details,
                )
                print(
                    "FINAL_OPTUNA_BORDERLINE_PATCH_CONFIG "
                    f"finalist={finalist.finalist_id} "
                    f"source={source} "
                    f"{message}",
                    flush=True,
                )
        add_spec(spec)

    maybe_add_spec(
        {
            "temporal": copy.deepcopy(base_temporal),
            "mixer": copy.deepcopy(base_mixer),
            "mapping": copy.deepcopy(base_mapping),
            "env": copy.deepcopy(base_env),
            "rl": copy.deepcopy(base_rl),
        },
        source="base",
    )

    rng = random.Random(seed)
    max_attempts = max_trials * 60
    attempts = 0
    while len(specs) < max_trials and attempts < max_attempts:
        attempts += 1
        env_override = {
            "lookback": int(rng.choice(lookback_choices)),
            "band_weight": float(rng.choice(band_weight_choices)),
            "band_notional": float(rng.choice(band_notional_choices)),
            "min_trade_notional": float(rng.choice(min_trade_notional_choices)),
            "min_weight": float(rng.choice(min_weight_choices)),
        }
        candidate_pool = list(structural_candidates)
        if finalist.variant.temporal == "PatchTST":
            preferred_candidates: list[dict[str, Any]] = []
            legal_candidates: list[dict[str, Any]] = []
            for candidate in structural_candidates:
                valid, _, details = _phase3_validate_patchtst_trial_config(
                    lookback=int(env_override["lookback"]),
                    temporal_cfg=dict(candidate.get("temporal", {})),
                )
                if not valid:
                    continue
                legal_candidates.append(candidate)
                if bool(details.get("preferred", False)):
                    preferred_candidates.append(candidate)
            candidate_pool = preferred_candidates if preferred_candidates else legal_candidates
            if not candidate_pool:
                continue

        structural = copy.deepcopy(rng.choice(candidate_pool))
        mapping = dict(structural.get("mapping", {}))
        mapping.setdefault("logit_scale", base_mapping["logit_scale"])
        mapping.setdefault("cash_scale", base_mapping["cash_scale"])
        mapping.setdefault("topk", base_mapping["topk"])

        rl_override = copy.deepcopy(base_rl)
        for key, candidates in rl_choices.items():
            value = rng.choice(candidates)
            if key in {
                "batch_size",
                "n_steps",
                "n_epochs",
                "train_freq",
                "gradient_steps",
                "hidden_dim",
                "diffusion_steps",
            }:
                rl_override[key] = int(value)
            else:
                rl_override[key] = float(value)

        maybe_add_spec(
            {
                "temporal": copy.deepcopy(structural.get("temporal", base_temporal)),
                "mixer": copy.deepcopy(structural.get("mixer", base_mixer)),
                "mapping": mapping,
                "env": env_override,
                "rl": rl_override,
            },
            source="sampled",
        )

    if not specs:
        raise RuntimeError(
            "No valid final_optuna trial specs remain after PatchTST legality checks "
            f"for finalist={finalist.finalist_id}.",
        )
    return specs[:max_trials]


def _resolve_phase3_final_optuna_sampler_and_pruner(
    *,
    optuna: Any,
    sampler_seed: int,
    finalist_index: int,
    pruner_name: str,
) -> tuple[Any, Any]:
    sampler = optuna.samplers.TPESampler(
        multivariate=True,
        group=True,
        seed=int(sampler_seed + finalist_index),
    )
    if str(pruner_name).strip().lower() in {"successivehalving", "successive_halving", "sha"}:
        pruner = optuna.pruners.SuccessiveHalvingPruner()
    else:
        pruner = optuna.pruners.HyperbandPruner()
    return sampler, pruner


def _build_phase3_trial_runtime_configs(
    *,
    variant: MatrixVariant,
    algorithm: str,
    base_env_cfg: dict[str, Any],
    base_model_cfg: dict[str, Any],
    base_rl_cfg: dict[str, Any],
    temporal_override: dict[str, Any],
    mixer_override: dict[str, Any],
    env_overrides: dict[str, Any] | None,
    rl_overrides: dict[str, Any] | None,
    apply_structural_overrides_fn: Callable[..., dict[str, Any]],
    tiny_days: int | None = None,
    episode_start_date: str | None = None,
    episode_end_date: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    trial_model_cfg = apply_structural_overrides_fn(
        base_model_cfg=base_model_cfg,
        variant=variant,
        temporal_override=copy.deepcopy(dict(temporal_override)),
        mixer_override=copy.deepcopy(dict(mixer_override)),
    )

    trial_env_cfg = copy.deepcopy(base_env_cfg)
    if env_overrides:
        trial_env_cfg.update(copy.deepcopy(dict(env_overrides)))
    if episode_end_date is not None:
        trial_env_cfg["episode_end_date"] = str(episode_end_date)
    if episode_start_date is not None:
        trial_env_cfg["episode_start_date"] = str(episode_start_date)
    if tiny_days is not None and bool(trial_env_cfg.get("use_tiny_data", True)):
        trial_env_cfg["tiny_days"] = int(tiny_days)

    trial_rl_cfg = copy.deepcopy(base_rl_cfg)
    algo_cfg = dict(trial_rl_cfg.get(str(algorithm), {}))
    if rl_overrides:
        algo_cfg.update(copy.deepcopy(dict(rl_overrides)))
    trial_rl_cfg[str(algorithm)] = algo_cfg

    return trial_model_cfg, trial_env_cfg, trial_rl_cfg


def _build_phase3_final_optuna_fold_prune_hook(
    *,
    trial: Any,
    hard_filters: Any,
    best_median_sharpe_ref: dict[str, Any],
    min_completed_folds_before_prune: int,
    fold_prune_decision_fn: Callable[..., tuple[bool, str | None]],
) -> Callable[[dict[str, Any]], tuple[bool, str | None]]:
    def _fold_prune_hook(payload: dict[str, Any]) -> tuple[bool, str | None]:
        return fold_prune_decision_fn(
            trial=trial,
            fold_index=int(payload.get("fold_index", 0)),
            fold_metrics=dict(payload.get("fold_metrics", {})),
            metrics_by_fold=list(payload.get("metrics_by_fold", [])),
            hard_filters=hard_filters,
            best_median_sharpe_so_far=float(best_median_sharpe_ref["value"]),
            min_completed_folds_before_prune=int(min_completed_folds_before_prune),
        )

    return _fold_prune_hook


__all__ = [
    "_build_phase3_final_optuna_fold_prune_hook",
    "_build_phase3_trial_runtime_configs",
    "_resolve_phase3_final_optuna_max_trials_per_model",
    "_resolve_phase3_final_optuna_sampler_and_pruner",
    "build_final_optuna_trial_specs",
]
