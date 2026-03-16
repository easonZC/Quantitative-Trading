from __future__ import annotations

"""Canonical Phase 2 single-trial runner extracted from train_impl."""

import os
import time
from pathlib import Path
from typing import Any

from src import train_impl as _legacy
from src.pipeline.model_runtime_helpers import MatrixVariant
from src.pipeline.phase2.common import MatrixTrialResult
from src.pipeline.phase2.runtime_helpers import (
    Phase2TrialKwargsBundle,
    _build_phase2_trial_kwargs_bundle,
)
from src.pipeline.phase3.common_helpers import (
    _build_metrics_payload_from_folds,
    _evaluate_policy_with_validation_folds,
)

# Transitional dependency aliases: the canonical single-trial runner now lives
# here, while the heavy training/env/runtime helpers still remain in
# `src.train_impl`.
_append_local_deps = _legacy._append_local_deps
_append_timing_event = _legacy._append_timing_event
_build_cross_asset_mixer = _legacy._build_cross_asset_mixer
_build_sb3_vec_env = _legacy._build_sb3_vec_env
_build_temporal_encoder = _legacy._build_temporal_encoder
_configure_subproc_thread_cap = _legacy._configure_subproc_thread_cap
_configure_torch_runtime_acceleration = _legacy._configure_torch_runtime_acceleration
_evaluate_matrix_policy = _legacy._evaluate_matrix_policy
_resolve_bool_flag = _legacy._resolve_bool_flag
_resolve_optional_positive_int = _legacy._resolve_optional_positive_int
_resolve_sb3_n_envs = _legacy._resolve_sb3_n_envs
_resolve_sb3_vec_env_backend = _legacy._resolve_sb3_vec_env_backend
_resolve_sb3_vec_env_start_method = _legacy._resolve_sb3_vec_env_start_method
_resolve_torch_device = _legacy._resolve_torch_device
_set_seed = _legacy._set_seed


def _run_single_matrix_trial(
    *,
    variant: MatrixVariant,
    seed: int,
    logit_scale: float,
    cash_scale: float,
    validation_folds: list[dict[str, str]],
    env_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    rl_cfg: dict[str, Any],
    tiny_paths: dict[str, Path],
    run_dir: Path,
    dry_run: bool,
    trial_index: int | None = None,
    trial_total: int | None = None,
    stage: str | None = None,
    trial_kwargs: Phase2TrialKwargsBundle | None = None,
) -> MatrixTrialResult:
    _append_local_deps()
    # Cap intra-op/inter-op threads inside matrix trial workers as well.
    # n_envs=1 uses DummyVecEnv, so the vec-env thread cap path is not invoked.
    _configure_subproc_thread_cap(
        context="matrix_trial_worker",
        emit_log=True,
        cap_torch_threads=True,
    )
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    import torch
    from gymnasium import spaces
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    from src.envs import StockEnv
    from src.policies import load_policy
    from src.rl_agents.fast_sac import FeatureCachedSAC

    _set_seed(seed)
    torch.manual_seed(seed)
    runtime_mode = "SMOKE" if dry_run or bool(env_cfg.get("use_tiny_data", False)) else "REAL"
    sb3_device = _resolve_torch_device(
        runtime_mode=runtime_mode,
        rl_cfg=rl_cfg,
        stage_name="matrix_18_sac",
    )
    _configure_torch_runtime_acceleration(
        context="matrix_18_sac",
        resolved_device=sb3_device,
    )
    sb3_n_envs = _resolve_sb3_n_envs(
        rl_cfg=rl_cfg,
        stage_name="matrix_18_sac",
    )
    sb3_vec_env_backend = _resolve_sb3_vec_env_backend(
        rl_cfg=rl_cfg,
        stage_name="matrix_18_sac",
    )
    sb3_vec_env_start_method = _resolve_sb3_vec_env_start_method(
        rl_cfg=rl_cfg,
        stage_name="matrix_18_sac",
    )
    trial_label = "?" if trial_index is None or trial_total is None else f"{trial_index}/{trial_total}"
    trial_started_at = time.perf_counter()

    # Compatibility fallback: canonical Phase 2 matrix orchestration now passes
    # a prebuilt kwargs bundle so the trial runner stays focused on execution.
    resolved_trial_kwargs = trial_kwargs or _build_phase2_trial_kwargs_bundle(
        variant=variant,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        env_cfg=env_cfg,
        rl_cfg=rl_cfg,
        tiny_paths=tiny_paths,
        stage_name="matrix_18_sac",
    )
    topk = resolved_trial_kwargs.topk
    env_kwargs = dict(resolved_trial_kwargs.env_kwargs)
    train_env_base_kwargs = dict(resolved_trial_kwargs.train_env_base_kwargs)
    random_reset_start = bool(resolved_trial_kwargs.random_reset_start)
    min_episode_steps = resolved_trial_kwargs.min_episode_steps

    _append_timing_event(
        run_dir,
        {
            "event": "phase2_trial_start",
            "trial_label": trial_label,
            "trial_index": int(trial_index) if trial_index is not None else None,
            "trial_total": int(trial_total) if trial_total is not None else None,
            "variant": variant.signature,
            "seed": int(seed),
            "logit_scale": float(logit_scale),
            "cash_scale": float(cash_scale),
            "stage": stage,
            "device": str(sb3_device),
            "n_envs": int(sb3_n_envs),
            "vec_env": str(sb3_vec_env_backend),
        },
    )

    probe_started_at = time.perf_counter()
    probe_env = StockEnv(**env_kwargs)
    try:
        obs_space = probe_env.observation_space
        input_features = int(obs_space.spaces["x_adj"].shape[-1])
    finally:
        probe_env.close()
    _append_timing_event(
        run_dir,
        {
            "event": "phase2_env_probe_init",
            "trial_label": trial_label,
            "variant": variant.signature,
            "seed": int(seed),
            "elapsed_sec": float(time.perf_counter() - probe_started_at),
        },
    )

    class MatrixFeatureExtractor(BaseFeaturesExtractor):
        def __init__(
            self,
            observation_space: spaces.Dict,
            *,
            temporal_name: str,
            mixer_name: str,
            model_cfg_local: dict[str, Any],
        ) -> None:
            macro_dim = int(observation_space.spaces["macro"].shape[0])
            w_prev_dim = int(observation_space.spaces["w_prev"].shape[0])
            temporal = _build_temporal_encoder(
                temporal_name=temporal_name,
                input_features=input_features,
                model_cfg=model_cfg_local,
                run_mode=runtime_mode,
            )
            d_model = int(temporal.output_dim)
            features_dim = int((2 * d_model) + macro_dim + w_prev_dim + w_prev_dim)
            super().__init__(observation_space, features_dim=features_dim)
            self.temporal = temporal
            self.mixer = _build_cross_asset_mixer(
                mixer_name=mixer_name,
                d_model=d_model,
                model_cfg=model_cfg_local,
            )

        def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
            x_adj = observations["x_adj"]
            tradeable_mask = observations["tradeable_mask"].to(dtype=torch.bool)
            macro = observations["macro"]
            w_prev = observations["w_prev"]
            delta_exec = observations["delta_exec"]

            h_stock = self.temporal(x_adj)
            h_mixed = self.mixer(h_stock, tradeable_mask)
            mask_expanded = tradeable_mask.unsqueeze(-1).to(dtype=h_stock.dtype)
            denom = mask_expanded.sum(dim=1).clamp(min=1.0)
            pooled_stock = (h_stock * mask_expanded).sum(dim=1) / denom
            pooled_mixed = h_mixed.sum(dim=1) / denom
            pooled = torch.cat([pooled_stock, pooled_mixed], dim=-1)
            return torch.cat([pooled, macro, w_prev, delta_exec], dim=-1)

    sac_share_features_extractor = _resolve_bool_flag(
        rl_cfg.get("sac_share_features_extractor", rl_cfg.get("share_features_extractor", True)),
        stage_name="matrix_18_sac",
        field_name="sac_share_features_extractor",
        default=True,
    )
    sac_n_critics_raw = rl_cfg.get("sac_n_critics", rl_cfg.get("n_critics", 2))
    sac_n_critics = _resolve_optional_positive_int(
        sac_n_critics_raw,
        stage_name="matrix_18_sac",
        field_name="sac_n_critics",
    )
    if sac_n_critics is None:
        sac_n_critics = 2
    policy_kwargs = {
        "features_extractor_class": MatrixFeatureExtractor,
        "features_extractor_kwargs": {
            "temporal_name": variant.temporal,
            "mixer_name": variant.mixer,
            "model_cfg_local": model_cfg,
        },
        "net_arch": [int(v) for v in rl_cfg.get("net_arch", [128, 128])],
        "share_features_extractor": sac_share_features_extractor,
        "n_critics": int(sac_n_critics),
    }

    total_timesteps = int(
        rl_cfg.get("dry_run_timesteps", 48) if dry_run else rl_cfg.get("total_timesteps", 20_000),
    )
    phase2_deploy_train_enabled = _resolve_bool_flag(
        rl_cfg.get("phase2_deploy_train_enabled", False),
        stage_name="matrix_18_sac",
        field_name="phase2_deploy_train_enabled",
        default=False,
    )
    fold_progress_report_every = max(
        100,
        int(
            rl_cfg.get(
                "fold_progress_report_every",
                max(200, total_timesteps // 10),
            ),
        ),
    )
    skip_deploy_train = bool(validation_folds) and (
        (not phase2_deploy_train_enabled) or str(stage or "").strip().lower() == "pilot"
    )
    print(
        "MATRIX_TRIAL_START "
        f"idx={trial_label} "
        f"variant={variant.signature} "
        f"seed={seed} "
        f"logit_scale={logit_scale:.2f} "
        f"cash_scale={cash_scale:.2f} "
        f"device={sb3_device} "
        f"n_envs={sb3_n_envs} "
        f"vec_env={sb3_vec_env_backend} "
        f"timesteps={total_timesteps} "
        f"folds={len(validation_folds)} "
        f"random_reset_start={random_reset_start} "
        f"min_episode_steps={min_episode_steps} "
        f"share_features_extractor={sac_share_features_extractor} "
        f"n_critics={int(sac_n_critics)} "
        f"phase2_deploy_train_enabled={int(phase2_deploy_train_enabled)} "
        f"skip_deploy_train={int(skip_deploy_train)}",
        flush=True,
    )

    class _FoldProgressCallback(BaseCallback):
        def __init__(
            self,
            *,
            trial_label_local: str,
            fold_index_local: int,
            fold_total_local: int,
            fold_id_local: str,
            total_timesteps_local: int,
            report_every_local: int,
            stage_local: str | None,
        ) -> None:
            super().__init__(verbose=0)
            self._trial_label = trial_label_local
            self._fold_index = int(fold_index_local)
            self._fold_total = int(fold_total_local)
            self._fold_id = str(fold_id_local)
            self._total_timesteps = max(1, int(total_timesteps_local))
            self._report_every = max(1, int(report_every_local))
            self._next_report = self._report_every
            self._last_reported = 0
            self._started_at = time.perf_counter()
            self._stage = stage_local

        def _on_step(self) -> bool:
            current = min(int(self.num_timesteps), self._total_timesteps)
            should_report = False
            if current >= self._next_report:
                should_report = True
                while self._next_report <= current:
                    self._next_report += self._report_every
            if current >= self._total_timesteps and current != self._last_reported:
                should_report = True
            if not should_report:
                return True

            self._last_reported = current
            pct = 100.0 * float(current) / float(self._total_timesteps)
            elapsed_sec = time.perf_counter() - self._started_at
            print(
                "MATRIX_FOLD_PROGRESS "
                f"idx={self._trial_label} "
                f"fold={self._fold_index}/{self._fold_total} "
                f"fold_id={self._fold_id} "
                f"timesteps={current}/{self._total_timesteps} "
                f"pct={pct:.2f} "
                f"elapsed_sec={elapsed_sec:.2f}",
                flush=True,
            )
            _append_timing_event(
                run_dir,
                {
                    "event": "phase2_fold_progress",
                    "trial_label": self._trial_label,
                    "variant": variant.signature,
                    "seed": int(seed),
                    "fold_index": int(self._fold_index),
                    "fold_total": int(self._fold_total),
                    "fold_id": self._fold_id,
                    "timesteps_done": int(current),
                    "timesteps_total": int(self._total_timesteps),
                    "progress_pct": float(pct),
                    "elapsed_sec": float(elapsed_sec),
                    "stage": self._stage,
                },
            )
            return True

    def _train_sac_model(
        *,
        train_env_kwargs: dict[str, Any],
        train_seed: int,
        fold_index: int | None = None,
        fold_total: int | None = None,
        fold_id: str | None = None,
        phase_tag: str,
    ) -> tuple[Any, dict[str, float]]:
        env_init_started_at = time.perf_counter()

        def make_env() -> StockEnv:
            return StockEnv(**train_env_kwargs)

        vec_env = _build_sb3_vec_env(
            make_env=make_env,
            n_envs=sb3_n_envs,
            backend=sb3_vec_env_backend,
            start_method=sb3_vec_env_start_method,
        )
        env_init_sec = time.perf_counter() - env_init_started_at

        model_init_started_at = time.perf_counter()
        model = FeatureCachedSAC(
            policy="MultiInputPolicy",
            env=vec_env,
            learning_rate=float(rl_cfg.get("learning_rate", 3e-4)),
            buffer_size=int(rl_cfg.get("buffer_size", 512)),
            learning_starts=int(rl_cfg.get("learning_starts", 4)),
            batch_size=int(rl_cfg.get("batch_size", 8)),
            tau=float(rl_cfg.get("tau", 0.005)),
            gamma=float(rl_cfg.get("gamma", 0.99)),
            train_freq=(int(rl_cfg.get("train_freq", 1)), "step"),
            gradient_steps=int(rl_cfg.get("gradient_steps", 1)),
            policy_kwargs=policy_kwargs,
            seed=train_seed,
            device=sb3_device,
            verbose=0,
        )
        model_init_sec = time.perf_counter() - model_init_started_at

        callback = None
        if fold_index is not None and fold_total is not None and fold_id is not None:
            callback = _FoldProgressCallback(
                trial_label_local=trial_label,
                fold_index_local=int(fold_index),
                fold_total_local=int(fold_total),
                fold_id_local=str(fold_id),
                total_timesteps_local=total_timesteps,
                report_every_local=fold_progress_report_every,
                stage_local=stage,
            )

        learn_started_at = time.perf_counter()
        try:
            model.learn(total_timesteps=total_timesteps, progress_bar=False, callback=callback)
        finally:
            vec_env.close()
        learn_sec = time.perf_counter() - learn_started_at
        learn_update_sec = float(getattr(model, "_timing_train_sec", 0.0))
        learn_rollout_sec_est = max(0.0, learn_sec - learn_update_sec)
        timing = {
            "env_init_sec": float(env_init_sec),
            "model_init_sec": float(model_init_sec),
            "learn_sec": float(learn_sec),
            "learn_rollout_sec_est": float(learn_rollout_sec_est),
            "learn_update_sec": float(learn_update_sec),
            "learn_overhead_sec": float(max(0.0, learn_sec - learn_rollout_sec_est - learn_update_sec)),
        }
        # keep phase tag outside numeric timing map to avoid mixed types in typed dict.
        _append_timing_event(
            run_dir,
            {
                "event": "phase2_train_timing",
                "trial_label": trial_label,
                "variant": variant.signature,
                "seed": int(seed),
                "phase_tag": phase_tag,
                "fold_index": None if fold_index is None else int(fold_index),
                "fold_total": None if fold_total is None else int(fold_total),
                "fold_id": fold_id,
                "env_init_sec": float(env_init_sec),
                "model_init_sec": float(model_init_sec),
                "learn_sec": float(learn_sec),
                "learn_rollout_sec_est": float(learn_rollout_sec_est),
                "learn_update_sec": float(learn_update_sec),
                "learn_overhead_sec": float(max(0.0, learn_sec - learn_rollout_sec_est - learn_update_sec)),
            },
        )
        return model, timing

    if validation_folds:
        metrics_by_fold: list[dict[str, Any]] = []
        last_fold_model: Any | None = None
        for idx, fold in enumerate(validation_folds, start=1):
            fold_started_at = time.perf_counter()
            print(
                "MATRIX_FOLD_START "
                f"idx={trial_label} "
                f"fold={idx}/{len(validation_folds)} "
                f"fold_id={fold['fold_id']} "
                f"train_end={fold['train_end']} "
                f"val_start={fold['val_start']} "
                f"val_end={fold['val_end']}",
                flush=True,
            )
            fold_train_env_kwargs = dict(train_env_base_kwargs)
            fold_train_env_kwargs["episode_end_date"] = fold["train_end"]
            fold_model, _ = _train_sac_model(
                train_env_kwargs=fold_train_env_kwargs,
                train_seed=seed + (idx * 1_000),
                fold_index=idx,
                fold_total=len(validation_folds),
                fold_id=fold["fold_id"],
                phase_tag="fold_train",
            )
            last_fold_model = fold_model

            fold_eval_policy = load_policy("sac", checkpoint_path=None, meta={"model": fold_model})
            fold_eval_env_kwargs = dict(env_kwargs)
            fold_eval_env_kwargs["episode_start_date"] = fold["val_start"]
            fold_eval_env_kwargs["episode_end_date"] = fold["val_end"]
            fold_metrics = _evaluate_matrix_policy(
                fold_eval_policy,
                env_kwargs=fold_eval_env_kwargs,
                seed=seed + 17 + idx,
            )
            fold_elapsed_sec = time.perf_counter() - fold_started_at
            _append_timing_event(
                run_dir,
                {
                    "event": "phase2_fold_eval_timing",
                    "trial_label": trial_label,
                    "variant": variant.signature,
                    "seed": int(seed),
                    "fold_index": int(idx),
                    "fold_total": int(len(validation_folds)),
                    "fold_id": fold["fold_id"],
                    "eval_total_sec": float(fold_metrics.get("eval_total_sec", 0.0)),
                    "env_step_sec_total": float(fold_metrics.get("env_step_sec_total", 0.0)),
                    "env_step_count": float(fold_metrics.get("env_step_count", 0.0)),
                    "fold_elapsed_sec": float(fold_elapsed_sec),
                },
            )
            metrics_by_fold.append(
                {
                    "fold_id": fold["fold_id"],
                    "train_end": fold["train_end"],
                    "val_start": fold["val_start"],
                    "val_end": fold["val_end"],
                    "val_sharpe": float(fold_metrics["val_sharpe"]),
                    "total_return": float(fold_metrics["total_return"]),
                    "max_drawdown": float(fold_metrics["max_drawdown"]),
                    "turnover": float(fold_metrics["turnover"]),
                },
            )
            print(
                "MATRIX_FOLD_DONE "
                f"idx={trial_label} "
                f"fold={idx}/{len(validation_folds)} "
                f"fold_id={fold['fold_id']} "
                f"val_sharpe={float(fold_metrics['val_sharpe']):.6f} "
                f"total_return={float(fold_metrics['total_return']):.6f} "
                f"elapsed_sec={fold_elapsed_sec:.2f}",
                flush=True,
            )
            _append_timing_event(
                run_dir,
                {
                    "event": "phase2_fold_done",
                    "trial_label": trial_label,
                    "variant": variant.signature,
                    "seed": int(seed),
                    "fold_index": int(idx),
                    "fold_total": int(len(validation_folds)),
                    "fold_id": fold["fold_id"],
                    "val_sharpe": float(fold_metrics["val_sharpe"]),
                    "total_return": float(fold_metrics["total_return"]),
                    "elapsed_sec": float(fold_elapsed_sec),
                },
            )

        metrics_agg, val_score = _build_metrics_payload_from_folds(metrics_by_fold)
        val_sharpe = float(metrics_agg["val_sharpe_mean"])
        total_return = float(metrics_agg["total_return_mean"])
        if skip_deploy_train:
            if last_fold_model is None:
                raise RuntimeError("Expected at least one fold model before deploy skip path.")
            model = last_fold_model
            deploy_trained = False
            print(
                "MATRIX_DEPLOY_TRAIN_SKIPPED "
                f"idx={trial_label} "
                "reason=pilot_stage",
                flush=True,
            )
        else:
            deploy_env_kwargs = dict(train_env_base_kwargs)
            deploy_env_kwargs["episode_end_date"] = validation_folds[-1]["val_end"]
            deploy_started_at = time.perf_counter()
            print(
                "MATRIX_DEPLOY_TRAIN_START "
                f"idx={trial_label} "
                f"train_end={validation_folds[-1]['val_end']} "
                f"seed={seed + 999_001}",
                flush=True,
            )
            model, _ = _train_sac_model(
                train_env_kwargs=deploy_env_kwargs,
                train_seed=seed + 999_001,
                phase_tag="deploy_train",
            )
            deploy_trained = True
            print(
                "MATRIX_DEPLOY_TRAIN_DONE "
                f"idx={trial_label} "
                f"elapsed_sec={time.perf_counter() - deploy_started_at:.2f}",
                flush=True,
            )
    else:
        model, _ = _train_sac_model(
            train_env_kwargs=train_env_base_kwargs,
            train_seed=seed,
            phase_tag="single_train",
        )
        eval_policy = load_policy("sac", checkpoint_path=None, meta={"model": model})
        metrics_by_fold, metrics_agg, val_score = _evaluate_policy_with_validation_folds(
            eval_policy,
            env_kwargs=env_kwargs,
            seed=seed + 17,
            validation_folds=validation_folds,
            evaluate_policy_fn=_evaluate_matrix_policy,
        )
        val_sharpe = float(metrics_agg["val_sharpe_mean"])
        total_return = float(metrics_agg["total_return_mean"])
        deploy_trained = True

    checkpoint_path = (
        run_dir / "checkpoints" / f"{variant.signature}_seed{seed}_ls{logit_scale:g}_cs{cash_scale:g}.pt"
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_started_at = time.perf_counter()
    torch.save(
        {
            "policy_state_dict": model.policy.state_dict(),
            "seed": seed,
            "variant": variant.signature,
            "logit_scale": logit_scale,
            "cash_scale": cash_scale,
            "val_sharpe": val_sharpe,
            "total_return": total_return,
            "metrics_by_fold": metrics_by_fold,
            "metrics_agg": metrics_agg,
            "val_score": val_score,
            "deploy_trained": bool(deploy_trained),
        },
        checkpoint_path,
    )
    _append_timing_event(
        run_dir,
        {
            "event": "phase2_checkpoint_save",
            "trial_label": trial_label,
            "variant": variant.signature,
            "seed": int(seed),
            "logit_scale": float(logit_scale),
            "cash_scale": float(cash_scale),
            "elapsed_sec": float(time.perf_counter() - checkpoint_started_at),
            "checkpoint_path": str(checkpoint_path),
        },
    )
    _append_timing_event(
        run_dir,
        {
            "event": "phase2_trial_done",
            "trial_label": trial_label,
            "variant": variant.signature,
            "seed": int(seed),
            "logit_scale": float(logit_scale),
            "cash_scale": float(cash_scale),
            "stage": stage,
            "val_sharpe": float(val_sharpe),
            "total_return": float(total_return),
            "deploy_trained": int(bool(deploy_trained)),
            "elapsed_sec": float(time.perf_counter() - trial_started_at),
        },
    )
    return MatrixTrialResult(
        variant=variant,
        seed=seed,
        logit_scale=logit_scale,
        cash_scale=cash_scale,
        val_sharpe=val_sharpe,
        total_return=total_return,
        checkpoint_path=checkpoint_path,
        metrics_by_fold=metrics_by_fold,
        metrics_agg=metrics_agg,
        val_score=val_score,
        deploy_trained=bool(deploy_trained),
    )


__all__ = ["_run_single_matrix_trial"]
