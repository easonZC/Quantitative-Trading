from __future__ import annotations

"""Historical smoke harness filename retained for compatibility.

The canonical behavior in this file is a Phase 2 matrix smoke validation flow.
The old `phase23` filename and wrapper function remain only so existing docs and
compatibility checks do not break.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LEGACY_SCRIPT_BASENAME = "smoke_phase23_run.py"
LEGACY_ENTRYPOINT_NAME = "run_smoke_phase23"
CANONICAL_FLOW_NAME = "phase2_matrix_smoke_validation"
CANONICAL_STAGE_NAME = "smoke_phase2_matrix_run"
CANONICAL_MATRIX_RUN_ROOT = "runs/phase2_matrix_smoke"
CANONICAL_SINGLE_TRIAL_RUN_ROOT = "runs/phase2_single_trial_smoke"


@dataclass(frozen=True)
class SmokeRunArtifacts:
    work_root: Path
    single_trial_dir: Path
    single_trial_checkpoint_path: Path
    matrix_run_dir: Path
    matrix_report_path: Path
    manifest_path: Path
    runtime_payload_path: Path
    run_metadata_path: Path
    checkpoint_paths: tuple[Path, ...]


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


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object at {path}, got {type(payload)!r}")
    return payload


def _find_latest_run_dir(run_root: Path) -> Path:
    run_dirs = sorted(path for path in run_root.iterdir() if path.is_dir())
    if not run_dirs:
        raise AssertionError(f"No run directories found under {run_root}")
    return run_dirs[-1]


def _schema_keys(payload: dict[str, Any]) -> set[str]:
    return {str(key) for key in payload}


def _assert_keys_present(payload: dict[str, Any], required: set[str], *, label: str) -> None:
    missing = sorted(required - _schema_keys(payload))
    if missing:
        raise AssertionError(f"{label} missing required keys: {missing}")


def _extract_promotion_payload(
    *,
    manifest: dict[str, Any],
    matrix_report: dict[str, Any],
    matrix_run_dir: Path,
) -> dict[str, Any]:
    from src.pipeline.promotion_payloads import (
        build_phase2_baseline_promotion_record,
        build_phase2_baseline_promotion_report,
    )

    leaderboard = list(matrix_report.get("leaderboard", []))
    if not leaderboard:
        raise AssertionError("Smoke matrix report leaderboard is empty.")
    best_item = dict(leaderboard[0])
    promotion_record = build_phase2_baseline_promotion_record(
        item={
            "group_key": str(best_item["variant"]),
            "group_rank": 1,
            "variant": str(best_item["variant"]),
            "seed": int(best_item["seed"]),
            "logit_scale": float(best_item["logit_scale"]),
            "cash_scale": float(best_item["cash_scale"]),
            "val_sharpe": float(best_item["val_sharpe"]),
            "total_return": float(best_item["total_return"]),
            "checkpoint_path": str(best_item["checkpoint_path"]),
        },
        destination_path=str(matrix_run_dir / "baseline_models" / "baseline_candidate.pt"),
    )
    promotion_report = build_phase2_baseline_promotion_report(
        manifest=manifest,
        source_matrix_report=str(matrix_run_dir / "matrix_report.json"),
        dry_run=True,
        required_variants=[str(best_item["variant"])],
        hard_filters_payload={},
        promoted_records=[promotion_record],
    )
    return {
        "record": promotion_record,
        "report": promotion_report,
    }


def _execute_phase2_matrix_smoke_run(work_root: Path) -> SmokeRunArtifacts:
    from src import train_impl
    from src.pipeline.model_runtime_helpers import MatrixVariant
    from src.pipeline.phase2 import matrix_18_sac as phase2_matrix
    from src.pipeline.phase2.runtime_helpers import _build_phase2_trial_kwargs_bundle
    from src.pipeline.phase2.trial_runner import _run_single_matrix_trial
    from src.pipeline.phase3.common_helpers import _assert_real_k_train_locked_to_15
    from src.pipeline.phase4.runtime_helpers import _resolve_dataset_paths

    work_root.mkdir(parents=True, exist_ok=True)

    original_project_root = train_impl.PROJECT_ROOT
    original_variant_builder = phase2_matrix.build_matrix_variants
    train_impl.PROJECT_ROOT = work_root

    try:
        _assert_real_k_train_locked_to_15(
            stage_name=CANONICAL_STAGE_NAME,
            runtime_mode="REAL",
            env_cfg={"topk": 15},
            search_cfg={"topk": [15]},
            require_search_topk=True,
        )

        single_variant = MatrixVariant(
            temporal="TCN",
            mixer="None",
            execution_mapping="EntmaxHard",
        )
        smoke_config = _build_smoke_config(output_dir=CANONICAL_MATRIX_RUN_ROOT)
        env_cfg = dict(smoke_config["env"])
        rl_cfg = dict(smoke_config["rl"])
        model_cfg = dict(smoke_config["model"])
        validation_folds = _single_fold_validation_window()

        single_trial_dir = work_root / CANONICAL_SINGLE_TRIAL_RUN_ROOT
        single_trial_dir.mkdir(parents=True, exist_ok=True)

        tiny_paths, dataset_holder = _resolve_dataset_paths(
            env_cfg,
            prefix="phase2_matrix_smoke_trial_",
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
                run_dir=single_trial_dir,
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
            raise AssertionError("Expected metrics_by_fold to be populated for validation fold run.")
        if trial_result.deploy_trained:
            raise AssertionError("Expected deploy training to be skipped in smoke validation path.")
        if not trial_result.checkpoint_path.exists():
            raise AssertionError(f"Missing single-trial smoke checkpoint: {trial_result.checkpoint_path}")

        phase2_matrix.build_matrix_variants = lambda: [single_variant]
        phase2_matrix.run_matrix_18_sac(
            config=smoke_config,
            dry_run=True,
        )

        matrix_runs_root = work_root / CANONICAL_MATRIX_RUN_ROOT
        matrix_run_dir = _find_latest_run_dir(matrix_runs_root)
        matrix_report_path = matrix_run_dir / "matrix_report.json"
        manifest_path = matrix_run_dir / "run_manifest.json"
        runtime_payload_path = work_root / "experiments" / "phase2" / "CURRENT.json"
        run_metadata_path = work_root / "experiments" / "phase2" / "runs" / matrix_run_dir.name / "metadata.json"

        for required_path in (matrix_report_path, manifest_path, runtime_payload_path, run_metadata_path):
            if not required_path.exists():
                raise AssertionError(f"Missing smoke artifact: {required_path}")

        checkpoint_paths = tuple(sorted((matrix_run_dir / "checkpoints").glob("*.pt")))
        if not checkpoint_paths:
            raise AssertionError(f"No smoke checkpoints created under {matrix_run_dir / 'checkpoints'}")

        return SmokeRunArtifacts(
            work_root=work_root,
            single_trial_dir=single_trial_dir,
            single_trial_checkpoint_path=trial_result.checkpoint_path,
            matrix_run_dir=matrix_run_dir,
            matrix_report_path=matrix_report_path,
            manifest_path=manifest_path,
            runtime_payload_path=runtime_payload_path,
            run_metadata_path=run_metadata_path,
            checkpoint_paths=checkpoint_paths,
        )
    finally:
        train_impl.PROJECT_ROOT = original_project_root
        phase2_matrix.build_matrix_variants = original_variant_builder


def _execute_canonical_smoke_run(work_root: Path) -> SmokeRunArtifacts:
    """Compatibility alias for older tests and callers."""
    return _execute_phase2_matrix_smoke_run(work_root)


def _validate_artifact_structure(artifacts: SmokeRunArtifacts) -> dict[str, Any]:
    single_trial_files = sorted(
        str(path.relative_to(artifacts.single_trial_dir))
        for path in artifacts.single_trial_dir.rglob("*")
        if path.is_file()
    )
    run_dir_files = sorted(
        str(path.relative_to(artifacts.matrix_run_dir))
        for path in artifacts.matrix_run_dir.rglob("*")
        if path.is_file()
    )
    required_run_dir_files = {
        "matrix_report.json",
        "run_manifest.json",
        "timing.jsonl",
    }
    if not required_run_dir_files.issubset(set(run_dir_files)):
        missing = sorted(required_run_dir_files - set(run_dir_files))
        raise AssertionError(f"Smoke run dir missing required files: {missing}")
    if "timing.jsonl" not in set(single_trial_files):
        raise AssertionError("Single-trial smoke dir missing timing.jsonl")
    if not any(path.startswith("checkpoints/") for path in single_trial_files):
        raise AssertionError("Single-trial smoke dir missing checkpoint artifact")

    return {
        "single_trial_dir": str(artifacts.single_trial_dir),
        "matrix_run_dir": str(artifacts.matrix_run_dir),
        "single_trial_files": single_trial_files,
        "matrix_run_files": run_dir_files,
        "checkpoint_count": len(artifacts.checkpoint_paths),
        "artifact_layout_unchanged": True,
    }


def _validate_payload_schema(artifacts: SmokeRunArtifacts) -> dict[str, Any]:
    matrix_report = _load_json(artifacts.matrix_report_path)
    manifest = _load_json(artifacts.manifest_path)
    runtime_payload = _load_json(artifacts.runtime_payload_path)
    run_metadata = _load_json(artifacts.run_metadata_path)
    promotion_payload = _extract_promotion_payload(
        manifest=manifest,
        matrix_report=matrix_report,
        matrix_run_dir=artifacts.matrix_run_dir,
    )

    _assert_keys_present(
        matrix_report,
        {
            "manifest",
            "best_overall",
            "leaderboard",
            "n_trials",
            "n_trials_total",
            "trial_grid",
            "phase2_structure",
        },
        label="matrix_report",
    )
    best_overall = dict(matrix_report["best_overall"])
    first_fold = dict(best_overall["metrics_by_fold"][0])
    metrics_agg = dict(best_overall["metrics_agg"])
    _assert_keys_present(
        best_overall,
        {"val_sharpe", "total_return", "metrics_by_fold", "metrics_agg", "checkpoint_path"},
        label="matrix_report.best_overall",
    )
    _assert_keys_present(
        first_fold,
        {
            "val_sharpe",
            "total_return",
            "turnover",
            "cash_ratio",
            "avg_net_stock_exposure",
            "avg_gross_stock_exposure",
        },
        label="matrix_report.best_overall.metrics_by_fold[0]",
    )
    _assert_keys_present(
        metrics_agg,
        {
            "val_sharpe_mean",
            "total_return_mean",
            "turnover_mean",
            "cash_ratio_mean",
            "avg_net_stock_exposure",
            "avg_gross_stock_exposure",
        },
        label="matrix_report.best_overall.metrics_agg",
    )
    _assert_keys_present(
        runtime_payload,
        {"current_stage", "matrix_run_dir", "matrix_report_path", "manifest_path"},
        label="experiments.phase2.CURRENT",
    )
    _assert_keys_present(
        run_metadata,
        {"workflow", "status", "run_dir", "primary_report_path", "manifest_path"},
        label="experiments.phase2.runs.metadata",
    )
    _assert_keys_present(
        promotion_payload["record"],
        {
            "group_key",
            "variant",
            "val_sharpe",
            "total_return",
            "source_checkpoint_path",
            "baseline_checkpoint_path",
        },
        label="promotion_record",
    )
    _assert_keys_present(
        promotion_payload["report"],
        {"manifest", "source_matrix_report", "selection_rule", "selected_models"},
        label="promotion_report",
    )

    return {
        "report_top_level_keys": sorted(matrix_report),
        "manifest_top_level_keys": sorted(manifest),
        "runtime_payload_keys": sorted(runtime_payload),
        "run_metadata_keys": sorted(run_metadata),
        "promotion_record_keys": sorted(promotion_payload["record"]),
        "promotion_report_keys": sorted(promotion_payload["report"]),
        "core_metric_fields_validated": {
            "return": True,
            "sharpe": True,
            "turnover": True,
            "cash_ratio": True,
            "exposure": True,
        },
    }


def _run_retention_audit_script(work_root: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "maintenance" / "audit_runs_retention.py"),
            "--project-root",
            str(work_root),
            "--runs-root",
            "runs",
            "--format",
            "json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    if not isinstance(payload, dict):
        raise TypeError("Retention audit script returned non-object JSON payload.")
    return payload


def _validate_retention_classification(
    *,
    artifacts: SmokeRunArtifacts,
    retention_summary: dict[str, Any],
) -> dict[str, Any]:
    records = list(retention_summary.get("records", []))
    by_path = {
        str(item["run_path"]): dict(item)
        for item in records
        if isinstance(item, dict) and "run_path" in item
    }
    matrix_record = by_path.get(str(artifacts.matrix_run_dir.relative_to(artifacts.work_root)))
    single_trial_record = by_path.get(str(artifacts.single_trial_dir.relative_to(artifacts.work_root)))
    if matrix_record is None:
        raise AssertionError("Retention audit did not include matrix smoke run.")
    if single_trial_record is None:
        raise AssertionError("Retention audit did not include single-trial smoke run.")

    return {
        "matrix_run_category": str(matrix_record["category"]),
        "matrix_run_reason_flags": list(matrix_record.get("reason_flags", [])),
        "matrix_run_referenced_by": list(matrix_record.get("referenced_by", [])),
        "single_trial_category": str(single_trial_record["category"]),
        "single_trial_reason_flags": list(single_trial_record.get("reason_flags", [])),
        "single_trial_referenced_by": list(single_trial_record.get("referenced_by", [])),
    }


def _resolve_baseline_run_dir(project_root: Path, baseline_run_dir: Path | None) -> Path:
    if baseline_run_dir is not None:
        return baseline_run_dir.resolve()
    candidates = sorted(path for path in (project_root / "runs" / "matrix").iterdir() if path.is_dir())
    if not candidates:
        raise FileNotFoundError("No baseline matrix run directories found under runs/matrix.")
    return candidates[-1].resolve()


def _compare_baseline(
    *,
    artifacts: SmokeRunArtifacts,
    baseline_run_dir: Path,
) -> dict[str, Any]:
    baseline_report_path = baseline_run_dir / "matrix_report.json"
    baseline_manifest_path = baseline_run_dir / "run_manifest.json"
    if not baseline_report_path.exists() or not baseline_manifest_path.exists():
        raise FileNotFoundError(f"Baseline run is missing report/manifest files: {baseline_run_dir}")

    smoke_report = _load_json(artifacts.matrix_report_path)
    smoke_manifest = _load_json(artifacts.manifest_path)
    baseline_report = _load_json(baseline_report_path)
    baseline_manifest = _load_json(baseline_manifest_path)

    smoke_layout = {path.name for path in artifacts.matrix_run_dir.iterdir()}
    baseline_layout = {path.name for path in baseline_run_dir.iterdir()}
    required_layout = {"checkpoints", "matrix_report.json", "run_manifest.json", "timing.jsonl"}
    if not required_layout.issubset(smoke_layout):
        raise AssertionError(f"Smoke run missing required layout entries: {sorted(required_layout - smoke_layout)}")
    if not required_layout.issubset(baseline_layout):
        raise AssertionError(
            f"Baseline run missing required layout entries: {sorted(required_layout - baseline_layout)}",
        )

    missing_report_keys = sorted(_schema_keys(baseline_report) - _schema_keys(smoke_report))
    if missing_report_keys:
        raise AssertionError(f"Smoke report dropped baseline keys: {missing_report_keys}")
    missing_best_overall_keys = sorted(
        _schema_keys(dict(baseline_report["best_overall"])) - _schema_keys(dict(smoke_report["best_overall"])),
    )
    if missing_best_overall_keys:
        raise AssertionError(f"Smoke best_overall payload dropped baseline keys: {missing_best_overall_keys}")
    missing_manifest_keys = sorted(_schema_keys(baseline_manifest) - _schema_keys(smoke_manifest))
    if missing_manifest_keys:
        raise AssertionError(f"Smoke manifest dropped baseline keys: {missing_manifest_keys}")

    return {
        "baseline_run_dir": str(baseline_run_dir),
        "comparison_mode": "artifact_layout + no-missing-keys",
        "baseline_report_additive_gap": sorted(_schema_keys(smoke_report) - _schema_keys(baseline_report)),
        "baseline_best_overall_additive_gap": sorted(
            _schema_keys(dict(smoke_report["best_overall"])) - _schema_keys(dict(baseline_report["best_overall"])),
        ),
        "manifest_key_parity": sorted(_schema_keys(smoke_manifest)) == sorted(_schema_keys(baseline_manifest)),
        "artifact_structure_match": True,
    }


def run_phase2_matrix_smoke_validation(
    *,
    work_root: Path,
    baseline_run_dir: Path | None = None,
) -> dict[str, Any]:
    artifacts = _execute_phase2_matrix_smoke_run(work_root.resolve())
    artifact_check = _validate_artifact_structure(artifacts)
    payload_check = _validate_payload_schema(artifacts)
    retention_summary = _run_retention_audit_script(artifacts.work_root)
    retention_check = _validate_retention_classification(
        artifacts=artifacts,
        retention_summary=retention_summary,
    )
    baseline_check = _compare_baseline(
        artifacts=artifacts,
        baseline_run_dir=_resolve_baseline_run_dir(PROJECT_ROOT, baseline_run_dir),
    )

    result = {
        "status": "ok",
        "work_root": str(artifacts.work_root),
        "canonical_flow_name": CANONICAL_FLOW_NAME,
        "legacy_entrypoint_name": LEGACY_ENTRYPOINT_NAME,
        "smoke_run_script": str(PROJECT_ROOT / "scripts" / "pipeline" / LEGACY_SCRIPT_BASENAME),
        "single_trial_checkpoint_path": str(artifacts.single_trial_checkpoint_path),
        "matrix_run_dir": str(artifacts.matrix_run_dir),
        "matrix_report_path": str(artifacts.matrix_report_path),
        "artifact_check": artifact_check,
        "payload_check": payload_check,
        "retention_check": retention_check,
        "baseline_check": baseline_check,
    }
    print(json.dumps(result, ensure_ascii=True, indent=2), flush=True)
    return result


def run_smoke_phase23(
    *,
    work_root: Path,
    baseline_run_dir: Path | None = None,
) -> dict[str, Any]:
    """Legacy wrapper retained for compatibility with the historical filename."""
    return run_phase2_matrix_smoke_validation(
        work_root=work_root,
        baseline_run_dir=baseline_run_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Canonical Phase2 matrix smoke validation via the historical smoke_phase23 wrapper.",
    )
    parser.add_argument(
        "--work-root",
        default=None,
        help="Optional isolated project root for smoke artifacts. Defaults to a temp directory.",
    )
    parser.add_argument(
        "--baseline-run-dir",
        default=None,
        help="Optional baseline matrix run directory for artifact/schema comparison.",
    )
    args = parser.parse_args()

    work_root = (
        Path(args.work_root)
        if args.work_root
        else Path(tempfile.mkdtemp(prefix="phase2_matrix_smoke_run_"))
    )
    baseline_run_dir = None if args.baseline_run_dir is None else Path(args.baseline_run_dir)
    run_phase2_matrix_smoke_validation(
        work_root=work_root,
        baseline_run_dir=baseline_run_dir,
    )


if __name__ == "__main__":
    main()
