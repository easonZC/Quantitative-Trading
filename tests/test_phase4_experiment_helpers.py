from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import scripts.experiments.phase4_experiment_helpers as helpers
from scripts.experiments.phase4_experiment_helpers import (
    build_execution_env_kwargs,
    build_phase4_track_row,
    configure_true_lean_process_env,
    compute_holdings_summary,
    require_real_lean_runtime,
    resolve_phase4_eval_window,
    resolve_track_artifact,
    resolve_target_profile,
    resolve_target_profiles,
    run_phase4_track,
    select_true_lean_candidates,
    tracking_flag,
)


def test_compute_holdings_summary_returns_expected_superset_metrics() -> None:
    ledger = pd.DataFrame(
        {
            "weights_cash": [0.2, 0.1],
            "weights_assets": ["[0.8, 0.0, 0.0]", "[0.2, 0.3, 0.4]"],
        },
    )

    summary = compute_holdings_summary(ledger)

    assert summary["avg_cash_weight"] > 0.0
    assert summary["avg_holdings"] == 2.0
    assert summary["avg_top1_weight"] > 0.0
    assert summary["avg_top5_weight"] > 0.0
    assert summary["avg_top10_weight"] > 0.0
    assert summary["effective_holdings"] > 0.0
    assert summary["zero_stock_days"] == 0.0


def test_tracking_flag_uses_warning_and_veto_thresholds() -> None:
    assert tracking_flag(5.0) == "ok"
    assert tracking_flag(15.0) == "warning"
    assert tracking_flag(30.0) == "veto"


def test_resolve_track_artifact_prefers_base_dir_then_project_root(tmp_path: Path) -> None:
    project_root = tmp_path / "repo"
    base_dir = tmp_path / "run_dir"
    project_root.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)

    relative_under_base = base_dir / "local_ledger.parquet"
    relative_under_base.write_text("base", encoding="utf-8")
    resolved = resolve_track_artifact(
        "local_ledger.parquet",
        base_dir=base_dir,
        project_root=project_root,
        label="local_ledger",
    )
    assert resolved == relative_under_base

    fallback_under_project = project_root / "shared" / "lean_ledger.parquet"
    fallback_under_project.parent.mkdir(parents=True, exist_ok=True)
    fallback_under_project.write_text("project", encoding="utf-8")
    resolved = resolve_track_artifact(
        "shared/lean_ledger.parquet",
        base_dir=base_dir,
        project_root=project_root,
        label="lean_ledger",
    )
    assert resolved == fallback_under_project


def test_resolve_target_profiles_preserves_requested_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    report_path = tmp_path / "best_models_report.json"
    report_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        helpers.impl,
        "_load_final_backtest_model_profiles",
        lambda best_models_report, dry_run, max_tracks: [
            {"model_id": "model_b", "rank": 2},
            {"model_id": "model_a", "rank": 1},
        ],
    )

    profiles = resolve_target_profiles(report_path, model_ids=["model_a", "model_b"])

    assert [profile["model_id"] for profile in profiles] == ["model_a", "model_b"]
    assert resolve_target_profile(report_path, model_id="model_b")["rank"] == 2


def test_build_execution_env_kwargs_applies_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        helpers.impl,
        "_build_env_kwargs",
        lambda env_cfg, tiny_paths, fee_schedule, *, logit_scale, cash_scale, topk: {
            "seed": "base",
            "topk": topk,
            "logit_scale": logit_scale,
            "cash_scale": cash_scale,
        },
    )

    env_kwargs = build_execution_env_kwargs(
        {"foo": "bar"},
        {"tiny": Path("tiny")},
        fee_schedule={"fee": "schedule"},
        profile={"logit_scale": 1.5, "cash_scale": 0.25},
        topk=12,
        band_weight=0.01,
        band_notional=50.0,
        min_weight=0.02,
        min_trade_notional=15.0,
        force_stock_exposure=0.9,
    )

    assert env_kwargs["topk"] == 12
    assert env_kwargs["band_weight"] == 0.01
    assert env_kwargs["band_notional"] == 50.0
    assert env_kwargs["min_weight"] == 0.02
    assert env_kwargs["min_trade_notional"] == 15.0
    assert env_kwargs["force_stock_exposure"] == 0.9


def test_select_true_lean_candidates_keeps_baseline_and_ranked_nonbaseline() -> None:
    local_df = pd.DataFrame(
        [
            {"setting_id": "baseline", "sharpe": 1.0, "total_return": 0.10, "max_drawdown": 0.20},
            {"setting_id": "s1", "sharpe": 1.5, "total_return": 0.08, "max_drawdown": 0.15},
            {"setting_id": "s2", "sharpe": 1.2, "total_return": 0.14, "max_drawdown": 0.10},
            {"setting_id": "s3", "sharpe": 1.3, "total_return": 0.12, "max_drawdown": 0.09},
        ],
    )

    candidates = select_true_lean_candidates(local_df)

    assert candidates[0] == "baseline"
    assert len(candidates) == 3
    assert set(candidates[1:]) <= {"s1", "s2", "s3"}


def test_build_phase4_track_row_merges_metrics_holdings_and_paths(tmp_path: Path) -> None:
    track = helpers.Phase4TrackRun(
        track_id="track_a",
        track_dir=tmp_path / "track_a",
        report_path=tmp_path / "track_a" / "report.json",
        track_payload={"metrics": {}},
        local_ledger_path=tmp_path / "track_a" / "local_ledger.parquet",
        lean_ledger_path=tmp_path / "shared" / "lean_ledger.parquet",
        tracking_error_pct=7.5,
        tracking_flag="ok",
    )

    row = build_phase4_track_row(
        base_fields={"backend": "true_lean", "setting_id": "baseline"},
        metrics={"sharpe": 1.23, "turnover": 0.45},
        holdings={"avg_holdings": 8.0},
        track=track,
        include_lean_ledger_path=True,
    )

    assert row["backend"] == "true_lean"
    assert row["setting_id"] == "baseline"
    assert row["sharpe"] == 1.23
    assert row["avg_holdings"] == 8.0
    assert row["tracking_error_pct"] == 7.5
    assert row["tracking_flag"] == "ok"
    assert row["track_report_path"].endswith("report.json")
    assert row["local_ledger_path"].endswith("local_ledger.parquet")
    assert row["lean_ledger_path"].endswith("lean_ledger.parquet")


def test_configure_true_lean_process_env_sets_default_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/usr/bin")
    lean_cfg: dict[str, str] = {}

    configure_true_lean_process_env(
        lean_cfg,
        dotnet_path="/tmp/dotnet/dotnet",
        pythonnet_pydll="/tmp/libpython3.11.so",
    )

    assert lean_cfg["dotnet_path"] == "/tmp/dotnet/dotnet"
    assert os.environ["PATH"] == "/tmp/dotnet:/usr/bin"
    assert os.environ["PYTHONNET_PYDLL"] == "/tmp/libpython3.11.so"


def test_resolve_phase4_eval_window_returns_indices_and_dates(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeEnv:
        def __init__(self, **kwargs: object) -> None:
            captured["env_kwargs"] = kwargs
            self.calendar = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"])

        def close(self) -> None:
            captured["closed"] = True

    monkeypatch.setattr(
        helpers.impl,
        "_build_env_kwargs",
        lambda env_cfg, tiny_paths, fee_schedule, *, logit_scale, cash_scale, topk: {"topk": topk},
    )
    monkeypatch.setattr(
        helpers.impl,
        "_parse_calendar_date",
        lambda raw, field_name: raw,
    )
    monkeypatch.setattr(
        helpers.impl,
        "_resolve_eval_window_indices",
        lambda calendar, start_date, end_date: (1, 2),
    )

    start_idx, end_idx, resolved_start, resolved_end = resolve_phase4_eval_window(
        {"env": "cfg"},
        {"tiny": Path("tiny")},
        fee_schedule={"fee": "schedule"},
        profile={"logit_scale": 1.0, "cash_scale": 0.5},
        phase_cfg={"blind_start_date": "2026-01-02", "blind_end_date": "2026-01-03"},
        env_class=FakeEnv,
    )

    assert start_idx == 1
    assert end_idx == 2
    assert str(resolved_start) == "2026-01-02"
    assert str(resolved_end) == "2026-01-03"
    assert captured["env_kwargs"] == {"topk": 8}
    assert captured["closed"] is True


def test_require_real_lean_runtime_checks_proxy_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        helpers.impl,
        "_assert_real_lean_runtime_available",
        lambda lean_cfg, stage_name: {"execution_mode": "lean_real", "stage": stage_name},
    )

    def _fake_assert_no_proxy_backend(*, stage_name: str, execution_mode: str) -> None:
        captured["stage_name"] = stage_name
        captured["execution_mode"] = execution_mode

    monkeypatch.setattr(
        helpers.impl,
        "_assert_real_stage_no_proxy_backend",
        _fake_assert_no_proxy_backend,
    )

    runtime_state = require_real_lean_runtime({"lean": "cfg"}, stage_name="phase4_helper_test")

    assert runtime_state["stage"] == "phase4_helper_test"
    assert captured == {
        "stage_name": "phase4_helper_test",
        "execution_mode": "lean_real",
    }


def test_run_phase4_track_resolves_local_replay_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "outputs"
    captured: dict[str, object] = {}

    monkeypatch.setattr(helpers.impl, "_sanitize_track_token", lambda model_id: "trackslug")

    def _fake_run_single_final_backtest_track(**kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        track_dir = Path(str(kwargs["track_dir"]))
        report_path = track_dir / "track_report.json"
        local_ledger = track_dir / "local_ledger.parquet"
        local_ledger.write_text("local", encoding="utf-8")
        report_path.write_text(
            json.dumps(
                {
                    "artifacts": {"local_ledger": "local_ledger.parquet"},
                    "tracking": {"metrics": {"max_abs_tracking_error_pct": 12.5}},
                },
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(report_path=report_path)

    monkeypatch.setattr(
        helpers.impl,
        "_run_single_final_backtest_track",
        _fake_run_single_final_backtest_track,
    )

    track = run_phase4_track(
        profile={"model_id": "model_x"},
        env_kwargs={"env": "kwargs"},
        fee_schedule={"fee": "schedule"},
        start_idx=10,
        end_idx=20,
        output_root=output_root,
        track_token="baseline_local",
        manifest={"kind": "local"},
        use_true_lean=False,
        project_root=tmp_path,
    )

    assert track.track_id == "trackslug_baseline_local"
    assert track.track_dir == output_root / "trackslug_baseline_local"
    assert track.local_ledger_path == track.track_dir / "local_ledger.parquet"
    assert track.lean_ledger_path is None
    assert track.tracking_error_pct == 12.5
    assert track.tracking_flag == "warning"
    assert captured["track_id"] == "trackslug_baseline_local"
    assert captured["manifest"] == {"kind": "local"}
    assert captured["use_true_lean"] is False


def test_run_phase4_track_resolves_true_lean_outputs_via_project_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "repo"
    output_root = tmp_path / "outputs"
    project_root.mkdir(parents=True, exist_ok=True)
    (project_root / "shared").mkdir(parents=True, exist_ok=True)
    shared_lean_ledger = project_root / "shared" / "lean_ledger.parquet"
    shared_lean_ledger.write_text("lean", encoding="utf-8")

    monkeypatch.setattr(helpers.impl, "_sanitize_track_token", lambda model_id: "trackslug")

    def _fake_run_single_final_backtest_track(**kwargs: object) -> SimpleNamespace:
        track_dir = Path(str(kwargs["track_dir"]))
        report_path = track_dir / "track_report.json"
        local_ledger = track_dir / "local_ledger.parquet"
        local_ledger.write_text("local", encoding="utf-8")
        report_path.write_text(
            json.dumps(
                {
                    "artifacts": {
                        "local_ledger": "local_ledger.parquet",
                        "lean_ledger": "shared/lean_ledger.parquet",
                    },
                    "tracking": {"metrics": {"max_abs_tracking_error_pct": 3.0}},
                },
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(report_path=report_path)

    monkeypatch.setattr(
        helpers.impl,
        "_run_single_final_backtest_track",
        _fake_run_single_final_backtest_track,
    )

    track = run_phase4_track(
        profile={"model_id": "model_x"},
        env_kwargs={"env": "kwargs"},
        fee_schedule={"fee": "schedule"},
        start_idx=10,
        end_idx=20,
        output_root=output_root,
        track_token="baseline_lean",
        manifest={"kind": "lean"},
        lean_cfg={"lean": "cfg"},
        lean_runtime_state={"execution_mode": "lean_real"},
        use_true_lean=True,
        project_root=project_root,
    )

    assert track.track_id == "trackslug_baseline_lean"
    assert track.local_ledger_path == track.track_dir / "local_ledger.parquet"
    assert track.lean_ledger_path == shared_lean_ledger
    assert track.tracking_error_pct == 3.0
    assert track.tracking_flag == "ok"
