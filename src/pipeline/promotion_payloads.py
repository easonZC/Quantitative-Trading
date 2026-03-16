from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_phase2_baseline_promotion_record(
    *,
    item: dict[str, Any],
    destination_path: str,
) -> dict[str, Any]:
    return {
        "group_key": item["group_key"],
        "group_rank": item["group_rank"],
        "variant": item["variant"],
        "seed": item["seed"],
        "logit_scale": item["logit_scale"],
        "cash_scale": item["cash_scale"],
        "val_sharpe": item["val_sharpe"],
        "total_return": item["total_return"],
        "source_checkpoint_path": str(item["checkpoint_path"]),
        "baseline_checkpoint_path": str(destination_path),
    }


def build_phase2_baseline_promotion_report(
    *,
    manifest: dict[str, Any],
    source_matrix_report: str,
    dry_run: bool,
    required_variants: list[str],
    hard_filters_payload: dict[str, Any],
    promoted_records: list[dict[str, Any]],
    generated_at_utc: str | None = None,
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "source_matrix_report": str(source_matrix_report),
        "generated_at_utc": str(generated_at_utc or _utc_now()),
        "dry_run": bool(dry_run),
        "selection_rule": {
            "rule_name": "archive_all_matrix_18_variants_hardcoded",
            "required_variant_count": len(required_variants),
            "required_variants": list(required_variants),
            "checkpoint_metric": "val_sharpe",
            "hard_filters": dict(hard_filters_payload),
            "hard_filters_applied": False,
            "hard_filters_note": "Phase 5.6.1 requires full 18-variant baseline archiving without shrinkage.",
        },
        "selected_models": list(promoted_records),
    }


def build_phase3_best_model_promotion_record(
    *,
    finalist: Any,
    best_item: Any,
    destination_path: str,
) -> dict[str, Any]:
    return {
        "finalist_id": finalist.finalist_id,
        "group": finalist.group,
        "group_rank": finalist.rank,
        "variant": finalist.variant.signature,
        "encoder": finalist.variant.temporal,
        "mixer": finalist.variant.mixer,
        "mapping": finalist.variant.execution_mapping,
        "algorithm": finalist.algorithm,
        "source_metrics_by_fold": finalist.metrics_by_fold,
        "source_metrics_agg": finalist.metrics_agg,
        "source_val_score": finalist.val_score,
        "metrics_by_fold": best_item.metrics_by_fold,
        "metrics_agg": best_item.metrics_agg,
        "val_score": best_item.val_score,
        "seed": best_item.seed,
        "trial_id": best_item.trial_id,
        "val_sharpe": best_item.val_sharpe,
        "total_return": best_item.total_return,
        "logit_scale": best_item.logit_scale,
        "cash_scale": best_item.cash_scale,
        "topk": best_item.topk,
        "lookback": best_item.lookback,
        "band_weight": best_item.band_weight,
        "band_notional": best_item.band_notional,
        "min_trade_notional": best_item.min_trade_notional,
        "min_weight": best_item.min_weight,
        "rl_overrides": best_item.rl_overrides,
        "source_checkpoint_path": str(best_item.checkpoint_path),
        "checkpoint_path": str(destination_path),
        "best_model_path": str(destination_path),
    }


def build_phase3_best_models_report(
    *,
    manifest: dict[str, Any],
    dry_run: bool,
    run_mode: str,
    real_mode_enabled: bool,
    formal_promotion_enabled: bool,
    report_runtime: dict[str, Any],
    alignment_registry_path: str,
    source_final_optuna_report: str,
    trial_registry_path: Any,
    selected_models: list[dict[str, Any]],
    generated_at_utc: str | None = None,
) -> dict[str, Any]:
    return {
        "manifest": manifest,
        "generated_at_utc": str(generated_at_utc or _utc_now()),
        "dry_run": bool(dry_run),
        "run_mode": str(run_mode),
        "real_mode_enabled": bool(real_mode_enabled),
        "formal_promotion_enabled": bool(formal_promotion_enabled),
        "report_runtime": dict(report_runtime),
        "alignment_registry_path": str(alignment_registry_path),
        "source_final_optuna_report": str(source_final_optuna_report),
        "trial_registry_path": trial_registry_path,
        "selected_models": list(selected_models) if formal_promotion_enabled else [],
    }
