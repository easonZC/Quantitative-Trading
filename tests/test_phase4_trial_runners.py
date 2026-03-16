from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.pipeline.phase4.trial_runners import (
    FrictionCandidate,
    _run_single_final_backtest_track,
    _run_single_friction_trial,
)


class _FakePolicy:
    def predict(self, observation, deterministic=True):
        return np.asarray([0.1, -0.2, 0.3], dtype=np.float32), None


class _FakeFinalEnv:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.initial_cash = 100000.0
        self.min_trade_notional = 25.0
        self.num_assets = 2
        self.tickers = ["AAPL", "MSFT"]
        self.action_space = SimpleNamespace(shape=(3,))

    def reset(self, seed: int, options: dict[str, int]):
        return {"w_prev": np.asarray([0.4, 0.4, 0.2], dtype=np.float64)}, {}

    def step(self, action):
        info = {
            "date": "2024-01-02",
            "nav_before_trade": 100000.0,
            "nav": 101000.0,
            "turnover_dollar": 1000.0,
            "fees_dollar": 5.0,
            "w_target": np.asarray([0.5, 0.3, 0.2], dtype=np.float64),
            "w_hard": np.asarray([0.5, 0.3, 0.2], dtype=np.float64),
            "fill_prices": np.asarray([100.0, 200.0], dtype=np.float64),
            "tradeable_mask": np.asarray([True, True], dtype=bool),
            "turnover_ratio": 0.01,
        }
        next_obs = {"w_prev": info["w_hard"]}
        return next_obs, 0.01, True, False, info

    def close(self) -> None:
        return None


class _FakeFrictionEnv:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.initial_cash = 100000.0
        self.min_trade_notional = 25.0

    def reset(self, seed: int, options: dict[str, int]):
        return {"w_prev": np.asarray([0.4, 0.4, 0.2], dtype=np.float64)}, {}

    def step(self, action):
        info = {
            "nav_before_trade": 100000.0,
            "nav": 100500.0,
            "w_target": np.asarray([0.45, 0.35, 0.2], dtype=np.float64),
            "w_hard": np.asarray([0.45, 0.35, 0.2], dtype=np.float64),
            "turnover_ratio": 0.02,
        }
        next_obs = {"w_prev": info["w_hard"]}
        return next_obs, 0.005, True, False, info

    def close(self) -> None:
        return None


def test_run_single_final_backtest_track_smoke(tmp_path, monkeypatch) -> None:
    import src.backtest.quantconnect as qc
    import src.envs as envs
    import src.pipeline.phase4.trial_runners as module

    monkeypatch.setattr(envs, "StockEnv", _FakeFinalEnv)
    monkeypatch.setattr(module, "_load_phase4_track_policy", lambda profile, env: (_FakePolicy(), Path("/tmp/model.zip")))
    monkeypatch.setattr(
        qc,
        "replay_lean_ledger",
        lambda local_steps, initial_cash, fee_schedule, min_trade_notional, num_assets: [{"date": "2024-01-02"}],
    )
    monkeypatch.setattr(
        qc,
        "compute_tracking_metrics",
        lambda local_steps, lean_rows: {"max_abs_tracking_error_pct": 1.0},
    )
    monkeypatch.setattr(
        qc,
        "export_reconciliation_artifacts",
        lambda run_dir, tickers, local_steps, lean_rows, metrics: {
            "local_ledger": str(run_dir / "local_ledger.csv"),
            "lean_ledger": str(run_dir / "lean_ledger.csv"),
        },
    )
    monkeypatch.setattr(module, "_build_phase4_track_report_payload", lambda **kwargs: {"track_id": kwargs["track_id"]})

    track_dir = tmp_path / "track"
    track_dir.mkdir()
    result = _run_single_final_backtest_track(
        track_id="track_01",
        profile={
            "model_id": "m1",
            "variant": "PatchTST-None-EntmaxHard",
            "algorithm": "sac",
            "seed": 1,
            "logit_scale": 5.0,
            "cash_scale": 1.0,
            "profile_topk": 8,
        },
        env_kwargs={"topk": 8, "band_weight": 0.005, "band_notional": 25.0},
        fee_schedule={"mock": True},
        start_idx=0,
        end_idx=0,
        max_steps=None,
        tracking_threshold_pct=10.0,
        track_dir=track_dir,
        manifest={"run_id": "test"},
    )

    assert result.track_id == "track_01"
    assert result.model_id == "m1"
    assert result.total_return > 0.0
    assert result.report_path.exists()
    payload = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert payload["track_id"] == "track_01"


def test_run_single_friction_trial_smoke(tmp_path, monkeypatch) -> None:
    import src.envs as envs
    import src.pipeline.phase4.trial_runners as module

    monkeypatch.setattr(envs, "StockEnv", _FakeFrictionEnv)
    monkeypatch.setattr(
        module,
        "_build_calibration_action",
        lambda observation, step, profile_key, cash_bias: np.asarray([0.1, -0.2, 0.3], dtype=np.float32),
    )

    result = _run_single_friction_trial(
        env_kwargs={},
        profile={
            "model_id": "m1",
            "variant": "PatchTST-None-EntmaxHard",
            "algorithm": "sac",
            "seed": 1,
            "cash_scale": 1.0,
        },
        candidate=FrictionCandidate(
            k_live=8,
            band_weight=0.005,
            band_notional=25.0,
            min_weight=0.0,
            min_trade_notional=0.0,
        ),
        start_idx=0,
        end_idx=0,
        max_steps=None,
        fold_id="fold_a",
    )

    assert result.model_id == "m1"
    assert result.k_live == 8
    assert result.total_return > 0.0
    assert result.fold_id == "fold_a"
