from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _build_smoke_config(*, output_dir: str) -> dict[str, object]:
    return {
        "runner": "matrix_18_sac",
        "seed": 20260314,
        "env": {
            "use_tiny_data": True,
            "tiny_days": 40,
            "tiny_start_date": "2024-01-02",
            "lookback": 8,
            "topk": 15,
            "execution_mode": "EOD",
            "skip_data_valid_mask": True,
        },
        "model": {
            "tcn": {
                "channels": [8, 8],
                "kernel_size": 2,
                "dropout": 0.1,
            },
        },
        "rl": {
            "device": "cpu",
            "n_envs": 1,
            "vec_env": "dummy",
            "vec_env_start_method": None,
            "rich_info": False,
            "train_emit_step_info": False,
            "phase2_deploy_train_enabled": False,
            "random_reset_start": False,
            "dry_run_timesteps": 16,
            "total_timesteps": 16,
            "learning_rate": 3e-4,
            "buffer_size": 128,
            "learning_starts": 2,
            "batch_size": 4,
            "tau": 0.005,
            "gamma": 0.99,
            "train_freq": 1,
            "gradient_steps": 1,
            "net_arch": [16, 16],
            "sac_n_critics": 1,
        },
        "matrix": {
            "parallel_trials": 1,
            "parallel_trials_pilot": 1,
            "parallel_trials_matrix": 1,
            "parallel_trials_full_grid": 1,
            "seeds": [20260314],
            "logit_scales": [5.0],
            "cash_scales": [1.0],
            "reduction": {
                "enabled": False,
            },
        },
        "run": {
            "output_dir": output_dir,
            "data_version": "tiny_synth_v1_smoke",
            "fee_schedule_id": "smoke_fee_schedule",
        },
    }


def _single_fold_validation_window() -> list[dict[str, str]]:
    return [
        {
            "fold_id": "fold_1",
            "train_end": "2024-01-18",
            "val_start": "2024-01-19",
            "val_end": "2024-01-31",
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal Phase2 matrix smoke run.")
    parser.add_argument(
        "--work-root",
        default=None,
        help="Optional isolated project root for smoke artifacts. Defaults to a temp directory.",
    )
    args = parser.parse_args()

    from src import train_impl
    from src.pipeline.model_runtime_helpers import MatrixVariant
    from src.pipeline.phase2 import matrix_18_sac as phase2_matrix
    from src.pipeline.phase2.runtime_helpers import _build_phase2_trial_kwargs_bundle
    from src.pipeline.phase2.trial_runner import _run_single_matrix_trial
    from src.pipeline.phase3.common_helpers import _assert_real_k_train_locked_to_15
    from src.pipeline.phase4.runtime_helpers import _resolve_dataset_paths

    work_root = Path(args.work_root) if args.work_root else Path(tempfile.mkdtemp(prefix="phase2_matrix_smoke_"))
    work_root.mkdir(parents=True, exist_ok=True)

    original_project_root = train_impl.PROJECT_ROOT
    original_variant_builder = phase2_matrix.build_matrix_variants
    train_impl.PROJECT_ROOT = work_root

    try:
        _assert_real_k_train_locked_to_15(
            stage_name="smoke_phase2_matrix_run",
            runtime_mode="REAL",
            env_cfg={"topk": 15},
            search_cfg={"topk": [15]},
            require_search_topk=True,
        )
        try:
            _assert_real_k_train_locked_to_15(
                stage_name="smoke_phase2_matrix_run",
                runtime_mode="REAL",
                env_cfg={"topk": 8},
                search_cfg={"topk": [15]},
                require_search_topk=True,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Expected K_train lock to reject env.topk != 15.")

        single_variant = MatrixVariant(
            temporal="TCN",
            mixer="None",
            execution_mapping="EntmaxHard",
        )
        env_cfg = dict(_build_smoke_config(output_dir="runs/smoke_matrix")["env"])
        rl_cfg = dict(_build_smoke_config(output_dir="runs/smoke_matrix")["rl"])
        model_cfg = dict(_build_smoke_config(output_dir="runs/smoke_matrix")["model"])
        validation_folds = _single_fold_validation_window()
        trial_run_dir = work_root / "runs" / "single_trial_smoke"
        trial_run_dir.mkdir(parents=True, exist_ok=True)

        tiny_paths, dataset_holder = _resolve_dataset_paths(
            env_cfg,
            prefix="phase2_trial_smoke_",
        )
        try:
            trial_kwargs = _build_phase2_trial_kwargs_bundle(
                variant=single_variant,
                logit_scale=5.0,
                cash_scale=1.0,
                env_cfg=env_cfg,
                rl_cfg=rl_cfg,
                tiny_paths=tiny_paths,
            )
            if trial_kwargs.topk != 15:
                raise AssertionError(f"Expected execution_topk=15, got {trial_kwargs.topk!r}")

            trial_result = _run_single_matrix_trial(
                variant=single_variant,
                seed=20260314,
                logit_scale=5.0,
                cash_scale=1.0,
                validation_folds=validation_folds,
                env_cfg=env_cfg,
                model_cfg=model_cfg,
                rl_cfg=rl_cfg,
                tiny_paths=tiny_paths,
                run_dir=trial_run_dir,
                dry_run=True,
                stage="smoke_validation",
                trial_kwargs=trial_kwargs,
            )
        finally:
            if dataset_holder is not None:
                dataset_holder.cleanup()

        if trial_result.metrics_agg.get("n_folds") != 1:
            raise AssertionError(f"Expected single-fold metrics, got {trial_result.metrics_agg!r}")
        if not trial_result.metrics_by_fold:
            raise AssertionError("Expected metrics_by_fold to be populated.")
        if trial_result.deploy_trained:
            raise AssertionError("Expected deploy training to be skipped in smoke fold evaluation path.")
        if not trial_result.checkpoint_path.exists():
            raise AssertionError(f"Missing smoke checkpoint: {trial_result.checkpoint_path}")

        phase2_matrix.build_matrix_variants = lambda: [single_variant]
        phase2_matrix.run_matrix_18_sac(
            config=_build_smoke_config(output_dir="runs/matrix_smoke"),
            dry_run=True,
        )

        run_root = work_root / "runs" / "matrix_smoke"
        run_dirs = sorted(path for path in run_root.iterdir() if path.is_dir())
        if not run_dirs:
            raise AssertionError(f"No smoke matrix run directories created under {run_root}")
        latest_run_dir = run_dirs[-1]
        report_path = latest_run_dir / "matrix_report.json"
        manifest_path = latest_run_dir / "run_manifest.json"
        current_phase_index = work_root / "experiments" / "phase2" / "CURRENT.json"

        report_payload = json.loads(report_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        required_report_keys = {
            "manifest",
            "best_overall",
            "leaderboard",
            "n_trials",
            "n_trials_total",
        }
        missing_report_keys = sorted(required_report_keys - set(report_payload))
        if missing_report_keys:
            raise AssertionError(f"Smoke report missing keys: {missing_report_keys}")
        if not report_payload["leaderboard"]:
            raise AssertionError("Smoke report leaderboard is empty.")
        if report_payload["best_overall"]["variant"] != single_variant.signature:
            raise AssertionError("Smoke report best_overall variant drifted.")
        if manifest.get("run_mode") != "SMOKE":
            raise AssertionError(f"Expected SMOKE manifest, got {manifest.get('run_mode')!r}")
        if not current_phase_index.exists():
            raise AssertionError(f"Missing phase index output: {current_phase_index}")

        print(
            "SMOKE_PHASE2_MATRIX_OK "
            f"work_root={work_root} "
            f"trial_checkpoint={trial_result.checkpoint_path} "
            f"matrix_report={report_path} "
            f"best_variant={report_payload['best_overall']['variant']} "
            f"leaderboard_size={len(report_payload['leaderboard'])} "
            f"single_fold_val_sharpe={trial_result.val_sharpe:.6f}",
            flush=True,
        )
    finally:
        train_impl.PROJECT_ROOT = original_project_root
        phase2_matrix.build_matrix_variants = original_variant_builder


if __name__ == "__main__":
    main()
