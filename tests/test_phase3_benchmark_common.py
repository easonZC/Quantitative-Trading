from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.experiments.phase3_benchmark_common as common


def test_sanitize_thread_env_sets_defaults_for_missing_or_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("MKL_NUM_THREADS", "0")

    common.sanitize_thread_env()

    assert common.os.environ["OMP_NUM_THREADS"] == "1"
    assert common.os.environ["MKL_NUM_THREADS"] == "1"


def test_sanitize_thread_env_preserves_positive_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("MKL_NUM_THREADS", "8")

    common.sanitize_thread_env()

    assert common.os.environ["OMP_NUM_THREADS"] == "4"
    assert common.os.environ["MKL_NUM_THREADS"] == "8"


def test_load_baseline_variant_reads_selected_signature(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "baseline_report.json"
    report_path.write_text(
        json.dumps(
            {
                "selected_models": [
                    {"variant": "Mamba-DeepSets-EntmaxHard"},
                    {"variant": "TCN-None-Softmax"},
                ],
            },
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        common,
        "resolve_phase3_active_baseline_report_path",
        lambda project_root, override_path: report_path,
    )

    variant = common.load_baseline_variant({}, "Mamba-DeepSets-EntmaxHard")

    assert variant.signature == "Mamba-DeepSets-EntmaxHard"


def test_load_baseline_variant_rejects_unknown_signature(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "baseline_report.json"
    report_path.write_text(
        json.dumps({"selected_models": [{"variant": "TCN-None-Softmax"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        common,
        "resolve_phase3_active_baseline_report_path",
        lambda project_root, override_path: report_path,
    )

    with pytest.raises(RuntimeError, match="Variant 'Mamba-DeepSets-EntmaxHard' is not present"):
        common.load_baseline_variant({}, "Mamba-DeepSets-EntmaxHard")


def test_query_gpu_metrics_parses_nvidia_smi_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        common.subprocess,
        "check_output",
        lambda *args, **kwargs: "12, 345, 678\n",
    )

    metrics = common.query_gpu_metrics()

    assert metrics == {
        "gpu_util_pct": 12.0,
        "gpu_mem_used_mb": 345.0,
        "gpu_mem_total_mb": 678.0,
    }


def test_build_trial_process_env_uses_project_root_and_unbuffered_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EXISTING_FLAG", "keep")

    env = common.build_trial_process_env()

    assert env["EXISTING_FLAG"] == "keep"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["PYTHONPATH"] == str(common.PROJECT_ROOT)


def test_read_json_dict_returns_empty_dict_for_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "payload.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")

    assert common.read_json_dict(path) == {}
