from __future__ import annotations

import json
from types import SimpleNamespace

from src.train import run_local_lean_sanity


class _FakeDatasetHolder:
    def cleanup(self) -> None:
        return None


class _FakeEnv:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.initial_cash = 100000.0
        self.min_trade_notional = 25.0
        self.num_assets = 2
        self.tickers = ["AAPL", "MSFT"]

    def close(self) -> None:
        return None


def test_run_local_lean_sanity_smoke(tmp_path, monkeypatch) -> None:
    import src.backtest.quantconnect as qc
    import src.envs as envs
    import src.pipeline.phase4_local_lean_sanity as module

    monkeypatch.setattr(module, "_append_local_deps", lambda: None)
    monkeypatch.setattr(module, "_set_seed", lambda seed: None)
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
    monkeypatch.setattr(
        module,
        "_build_run_manifest",
        lambda **kwargs: {
            "run_id": kwargs["run_id"],
            "model_signature": kwargs["model_signature"],
            "dry_run": kwargs["dry_run"],
        },
    )
    monkeypatch.setattr(envs, "StockEnv", _FakeEnv)
    monkeypatch.setattr(
        qc,
        "rollout_local_env",
        lambda env, seed, max_steps: [
            SimpleNamespace(date="2024-01-02"),
            SimpleNamespace(date="2024-01-03"),
        ],
    )
    monkeypatch.setattr(
        qc,
        "replay_lean_ledger",
        lambda local_steps, initial_cash, fee_schedule, min_trade_notional, num_assets: [
            {"date": "2024-01-02"},
            {"date": "2024-01-03"},
        ],
    )
    monkeypatch.setattr(
        qc,
        "compute_tracking_metrics",
        lambda local_steps, lean_rows: {
            "n_steps": 2,
            "local_final_nav": 101000.0,
            "lean_final_nav": 100900.0,
            "max_abs_tracking_error_pct": 5.0,
        },
    )
    monkeypatch.setattr(
        qc,
        "export_reconciliation_artifacts",
        lambda run_dir, tickers, local_steps, lean_rows, metrics: {
            "local_ledger": str(run_dir / "local_ledger.csv"),
            "lean_ledger": str(run_dir / "lean_ledger.csv"),
        },
    )

    output_dir = tmp_path / "lean_sanity"
    config = {
        "seed": 1,
        "run": {"output_dir": str(output_dir)},
        "env": {"topk": 8},
        "lean_sanity": {"max_tracking_error_pct": 10.0},
        "lean": {"root_dir": str(tmp_path / "Lean")},
    }

    run_local_lean_sanity(config=config, dry_run=False)

    run_dirs = sorted(output_dir.iterdir())
    assert len(run_dirs) == 1

    report_path = run_dirs[0] / "lean_sanity_report.json"
    manifest_path = run_dirs[0] / "run_manifest.json"
    instructions_path = run_dirs[0] / "lean_bridge_instructions.txt"
    assert report_path.exists()
    assert manifest_path.exists()
    assert instructions_path.exists()

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["metrics"]["n_steps"] == 2
    assert payload["lean_runtime"]["execution_mode"] == "proxy_ledger_replay"
