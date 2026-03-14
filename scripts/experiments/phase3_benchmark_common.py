from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.artifact_resolver import resolve_phase3_active_baseline_report_path
from src.pipeline.model_runtime_helpers import MatrixVariant, _parse_variant_signature


def sanitize_thread_env() -> None:
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        current = os.environ.get(key, "").strip()
        try:
            parsed = int(current)
        except Exception:
            parsed = None
        if parsed is None or parsed <= 0:
            os.environ[key] = "1"


def load_baseline_variant(auto_cfg: dict[str, Any], variant_name: str) -> MatrixVariant:
    report_path = resolve_phase3_active_baseline_report_path(
        PROJECT_ROOT,
        auto_cfg.get("baseline_report_path"),
    )
    with report_path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp) or {}
    selected_models = list(payload.get("selected_models", []))
    if not selected_models:
        raise RuntimeError(f"Baseline report has no selected models: {report_path}")

    available = {str(item.get("variant", "")): item for item in selected_models}
    if variant_name not in available:
        raise RuntimeError(
            f"Variant {variant_name!r} is not present in baseline report {report_path}. "
            f"Available: {sorted(available)}",
        )

    temporal, mixer, execution_mapping = _parse_variant_signature(variant_name)
    return MatrixVariant(
        temporal=temporal,
        mixer=mixer,
        execution_mapping=execution_mapping,
    )


def query_gpu_metrics() -> dict[str, float | None]:
    try:
        line = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip().splitlines()[0]
        gpu_util, mem_used, mem_total = [float(item.strip()) for item in line.split(",")[:3]]
        return {
            "gpu_util_pct": gpu_util,
            "gpu_mem_used_mb": mem_used,
            "gpu_mem_total_mb": mem_total,
        }
    except Exception:
        return {
            "gpu_util_pct": None,
            "gpu_mem_used_mb": None,
            "gpu_mem_total_mb": None,
        }


def build_trial_process_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    return env


def read_json_dict(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp) or {}
    return payload if isinstance(payload, dict) else {}


@dataclass
class TrialHandle:
    trial_id: int
    run_dir: Path
    log_path: Path
    process: subprocess.Popen[str]
