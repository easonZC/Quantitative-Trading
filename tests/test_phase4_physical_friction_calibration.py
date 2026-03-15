from __future__ import annotations

import json
from types import SimpleNamespace

from src.train import run_physical_friction_calibration


class _FakeDatasetHolder:
    def cleanup(self) -> None:
        return None


class _FakeEnv:
    def __init__(self, **kwargs):
        self.calendar = ["2023-01-03", "2023-01-04", "2023-01-05"]

    def close(self) -> None:
        return None


def test_run_physical_friction_calibration_smoke(tmp_path, monkeypatch) -> None:
    import src.envs as envs
    import src.pipeline.phase4.physical_friction_calibration as module

    candidate = SimpleNamespace(
        k_live=8,
        band_weight=0.005,
        band_notional=25.0,
        min_weight=0.0,
        min_trade_notional=0.0,
    )

    monkeypatch.setattr(module, "_append_local_deps", lambda: None)
    monkeypatch.setattr(module, "_set_seed", lambda seed: None)
    monkeypatch.setattr(module, "_parse_calendar_date", lambda value, field_name: value if hasattr(value, "date") else __import__("pandas").Timestamp(value))
    monkeypatch.setattr(module, "build_friction_candidates", lambda **kwargs: [candidate])
    monkeypatch.setattr(module, "_resolve_best_models_report_path", lambda input_cfg: tmp_path / "best_models_report.json")
    monkeypatch.setattr(
        module,
        "_load_calibration_model_profiles",
        lambda report_path, dry_run, max_models: [{"model_id": "m1", "logit_scale": 5.0, "cash_scale": 1.0}],
    )
    monkeypatch.setattr(module, "_resolve_dataset_paths", lambda env_cfg, prefix: ({"prices": "dummy"}, _FakeDatasetHolder()))
    monkeypatch.setattr(module, "_build_fee_schedule_from_env_cfg", lambda env_cfg: {"fee": 0.001})
    monkeypatch.setattr(
        module,
        "_build_env_kwargs",
        lambda env_cfg, tiny_paths, fee_schedule, logit_scale, cash_scale, topk: {
            "env_cfg": env_cfg,
            "tiny_paths": tiny_paths,
            "fee_schedule": fee_schedule,
            "logit_scale": logit_scale,
            "cash_scale": cash_scale,
            "topk": topk,
        },
    )
    monkeypatch.setattr(envs, "StockEnv", _FakeEnv)
    monkeypatch.setattr(module, "_resolve_eval_window_indices", lambda calendar, start_date, end_date: (0, 2))
    monkeypatch.setattr(
        module,
        "_run_single_friction_trial",
        lambda env_kwargs, profile, candidate, start_idx, end_idx, max_steps: {
            "model_id": profile["model_id"],
            "k_live": candidate.k_live,
        },
    )
    monkeypatch.setattr(
        module,
        "select_friction_best_candidate",
        lambda results, order_weight, failure_weight: (
            {
                "k_live": 8,
                "band_weight": 0.005,
                "band_notional": 25.0,
                "min_weight": 0.0,
                "min_trade_notional": 0.0,
                "avg_orders_per_day": 0.8,
                "execution_failure_rate": 0.0,
                "score": 1.0,
            },
            [{"k_live": 8, "score": 1.0}],
        ),
    )
    monkeypatch.setattr(module, "_build_phase4_friction_per_model_results", lambda results: list(results))
    monkeypatch.setattr(
        module,
        "_build_phase4_friction_report_payload",
        lambda **kwargs: {
            "manifest": kwargs["manifest"],
            "best_candidate": kwargs["best_candidate"],
            "aggregate_results": kwargs["aggregate_results"],
            "per_model_results": kwargs["per_model_results"],
        },
    )
    monkeypatch.setattr(
        module,
        "_build_run_manifest",
        lambda **kwargs: {
            "run_id": kwargs["run_id"],
            "model_signature": kwargs["model_signature"],
            "dry_run": kwargs["dry_run"],
        },
    )

    output_dir = tmp_path / "friction"
    config = {
        "seed": 1,
        "run": {"output_dir": str(output_dir)},
        "input": {},
        "env": {},
        "calibration": {
            "val_start_date": "2023-01-03",
            "val_end_date": "2023-01-05",
        },
    }

    run_physical_friction_calibration(config=config, dry_run=False)

    run_dirs = sorted(output_dir.iterdir())
    assert len(run_dirs) == 1

    report_path = run_dirs[0] / "friction_calibration_report.json"
    manifest_path = run_dirs[0] / "run_manifest.json"
    aggregate_path = run_dirs[0] / "friction_calibration_aggregate.csv"
    per_model_path = run_dirs[0] / "friction_calibration_per_model.csv"
    assert report_path.exists()
    assert manifest_path.exists()
    assert aggregate_path.exists()
    assert per_model_path.exists()

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["best_candidate"]["k_live"] == 8
    assert payload["aggregate_results"][0]["score"] == 1.0
