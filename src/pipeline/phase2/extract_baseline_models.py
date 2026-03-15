from __future__ import annotations

"""Canonical Phase 2 baseline-promotion orchestration implementation."""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src import train_impl as _legacy
from src.artifact_sidecars import (
    materialize_baseline_model_spec_sidecars,
    normalize_repo_payload_paths,
)
from src.canonical_layers import (
    sync_promoted_artifact_metadata,
    write_experiment_phase_index,
    write_experiment_run_metadata,
    write_phase3_active_baseline_state,
)
from src.pipeline.model_runtime_helpers import _parse_variant_signature
from src.pipeline.phase2.common import build_matrix_variants
from src.pipeline.phase3.active_state_payloads import _build_phase3_active_baseline_payload
from src.pipeline.phase4.paths import resolve_matrix_report_path
from src.pipeline.phase4.runtime_helpers import _build_run_manifest
from src.pipeline.promotion_payloads import (
    build_phase2_baseline_promotion_record as _build_phase2_baseline_promotion_record,
    build_phase2_baseline_promotion_report as _build_phase2_baseline_promotion_report,
)

# Transitional dependency aliases: canonical orchestration lives here, while
# some Phase 2 helpers still remain in `src.train_impl`.
_hard_filter_rule_payload = _legacy._hard_filter_rule_payload
_load_promotion_hard_filters = _legacy._load_promotion_hard_filters
_normalize_checkpoint_path = _legacy._normalize_checkpoint_path


def run_extract_baseline_models(config: dict[str, Any], *, dry_run: bool) -> None:
    project_root = _legacy.PROJECT_ROOT
    promotion_cfg = dict(config.get("promotion", {}))
    hard_filters = _load_promotion_hard_filters(promotion_cfg)

    report_path = resolve_matrix_report_path(project_root, promotion_cfg)
    with report_path.open("r", encoding="utf-8") as fp:
        matrix_report = json.load(fp)
    source_manifest = dict(matrix_report.get("manifest", {}))
    source_run_mode = str(source_manifest.get("run_mode", "SMOKE")).strip().upper()
    if source_run_mode not in {"SMOKE", "REAL"}:
        source_run_mode = "SMOKE"

    leaderboard_raw = list(matrix_report.get("leaderboard", []))
    if not leaderboard_raw:
        raise RuntimeError(f"Matrix report has empty leaderboard: {report_path}")

    leaderboard = sorted(
        leaderboard_raw,
        key=lambda x: float(x.get("val_sharpe", float("-inf"))),
        reverse=True,
    )

    required_variants = build_matrix_variants()
    required_signatures = [variant.signature for variant in required_variants]
    required_signature_set = set(required_signatures)

    selected_by_variant: dict[str, dict[str, Any]] = {}
    for item in leaderboard:
        signature = str(item["variant"])
        if signature in selected_by_variant:
            continue
        if signature not in required_signature_set:
            raise RuntimeError(
                "Matrix report contains variant outside the official 18-group roster: "
                f"{signature}",
            )
        temporal, mixer, execution_mapping = _parse_variant_signature(signature)

        val_sharpe = float(item.get("val_sharpe", float("-inf")))
        total_return = float(item.get("total_return", float("-inf")))

        checkpoint_path = _normalize_checkpoint_path(item["checkpoint_path"])
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint missing for {signature}: {checkpoint_path}")

        selected_by_variant[signature] = {
            "group_key": signature,
            "group_rank": 1,
            "variant": signature,
            "temporal": temporal,
            "mixer": mixer,
            "execution_mapping": execution_mapping,
            "seed": int(item["seed"]),
            "logit_scale": float(item["logit_scale"]),
            "cash_scale": float(item["cash_scale"]),
            "val_sharpe": val_sharpe,
            "total_return": total_return,
            "checkpoint_path": checkpoint_path,
        }

    missing_signatures = [sig for sig in required_signatures if sig not in selected_by_variant]
    if missing_signatures:
        raise RuntimeError(
            "Baseline archiving requires all 18 matrix variants; missing variants: "
            f"{missing_signatures}",
        )
    selected = [selected_by_variant[sig] for sig in required_signatures]

    output_dir = Path(promotion_cfg.get("output_dir", "baseline_models"))
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    promoted_records: list[dict[str, Any]] = []
    for item in selected:
        destination_name = f"{item['temporal']}_{item['mixer']}_{item['execution_mapping']}_SAC_base.pth"
        destination_path = output_dir / destination_name

        if not dry_run:
            shutil.copy2(item["checkpoint_path"], destination_path)
            if not destination_path.exists():
                raise FileNotFoundError(f"Baseline checkpoint copy failed: {destination_path}")

        promoted_records.append(
            _build_phase2_baseline_promotion_record(
                item=item,
                destination_path=str(destination_path),
            ),
        )
        print(
            "BASELINE_PROMOTE "
            f"group={item['group_key']} "
            f"rank={item['group_rank']} "
            f"variant={item['variant']} "
            f"val_sharpe={item['val_sharpe']:.6f} "
            f"dst={destination_path}",
        )

    baseline_run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    source_seed = int(source_manifest.get("seed", config.get("seed", 20260303)))
    source_data_version = str(source_manifest.get("data_version", "unknown"))
    source_fee_schedule_id = str(source_manifest.get("fee_schedule_id", "unknown"))
    source_run_mode_raw = source_manifest.get("run_mode")
    manifest = _build_run_manifest(
        run_id=baseline_run_id,
        seed=source_seed,
        data_version=source_data_version,
        model_signature="phase3_extract_baseline_models",
        fee_schedule_id=source_fee_schedule_id,
        config=config,
        dry_run=dry_run,
        start_date=source_manifest.get("start_date"),
        end_date=source_manifest.get("end_date"),
        lookback=source_manifest.get("lookback"),
        trading_days_per_year=source_manifest.get("trading_days_per_year"),
        run_mode=None if source_run_mode_raw is None else str(source_run_mode_raw),
    )

    report = _build_phase2_baseline_promotion_report(
        manifest=manifest,
        source_matrix_report=str(report_path),
        dry_run=bool(dry_run),
        required_variants=required_signatures,
        hard_filters_payload=_hard_filter_rule_payload(hard_filters),
        promoted_records=promoted_records,
    )
    report = normalize_repo_payload_paths(project_root, report)
    baseline_report_path = output_dir / "baseline_report.json"
    with baseline_report_path.open("w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=True, indent=2)
    if not dry_run:
        materialize_baseline_model_spec_sidecars(
            project_root,
            baseline_report_path=baseline_report_path,
        )

    print(
        "BASELINE_DONE "
        f"selected={len(promoted_records)} "
        "group_by=variant "
        f"output={output_dir} "
        f"report={baseline_report_path}",
    )
    if not dry_run:
        active_baseline_payload = _build_phase3_active_baseline_payload(
            baseline_report=report,
            source_baseline_report=baseline_report_path,
        )
        active_state_paths = write_phase3_active_baseline_state(
            project_root,
            payload=active_baseline_payload,
            compatibility_legacy_copy=True,
        )
        sync_promoted_artifact_metadata(
            project_root,
            category="phase2_baselines",
            canonical_role="phase2_baselines_current",
            canonical_report_path=str(baseline_report_path),
            legacy_payload_root=str(output_dir),
            payload_summary={
                "generated_at_utc": report.get("generated_at_utc"),
                "manifest_run_id": dict(report.get("manifest", {})).get("run_id"),
                "manifest_model_signature": dict(report.get("manifest", {})).get("model_signature"),
                "manifest_run_mode": dict(report.get("manifest", {})).get("run_mode"),
                "selected_models_count": len(report.get("selected_models", []) or []),
            },
            source_lineage={
                "source_matrix_report": report.get("source_matrix_report"),
                "phase3_active_state_path": str(active_state_paths["canonical_state_path"]),
            },
            notes=[
                "Canonical metadata now lives under artifacts/promoted/phase2_baselines/current/.",
                "Payload checkpoints remain under baseline_models/ for compatibility.",
            ],
        )
        write_experiment_phase_index(
            project_root,
            phase="phase2",
            payload={
                "current_stage": "baseline_promotion",
                "source_run_dir": str(Path(str(report.get("source_matrix_report", baseline_report_path))).parent),
                "promoted_report_path": str(baseline_report_path),
                "active_runtime_state_path": str(active_state_paths["canonical_state_path"]),
            },
        )
        write_experiment_run_metadata(
            project_root,
            phase="phase2",
            run_id=str(dict(report.get("manifest", {})).get("run_id", "unknown")),
            payload={
                "workflow": "baseline_promotion",
                "status": "completed",
                "dry_run": bool(dry_run),
                "run_mode": str(dict(report.get("manifest", {})).get("run_mode", "")),
                "primary_legacy_root": str(output_dir),
                "primary_report_path": str(baseline_report_path),
                "promoted_artifact_path": str(baseline_report_path),
                "lineage_anchors": {
                    "source_matrix_report": report.get("source_matrix_report"),
                    "active_runtime_state_path": str(active_state_paths["canonical_state_path"]),
                },
            },
        )


__all__ = ["run_extract_baseline_models"]
