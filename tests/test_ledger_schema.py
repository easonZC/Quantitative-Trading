from __future__ import annotations

from pathlib import Path

import numpy as np

from src.backtest.quantconnect import LedgerStep, export_reconciliation_artifacts
from src.metrics import LEDGER_REQUIRED_COLUMNS, read_ledger


def test_phase4_artifacts_export_standardized_ledger_parquet(tmp_path: Path) -> None:
    local_steps = [
        LedgerStep(
            step=0,
            date="2025-01-02",
            nav_before_trade=1000.0,
            nav_after_trade=1002.0,
            turnover_dollar=120.0,
            fees_dollar=1.2,
            w_target=np.array([0.4, 0.2, 0.4], dtype=np.float64),
            w_hard=np.array([0.39, 0.21, 0.40], dtype=np.float64),
            fill_prices=np.array([100.0, 50.0], dtype=np.float64),
            tradeable_mask=np.array([True, True]),
            action=np.array([0.1, -0.2, 0.0], dtype=np.float64),
        ),
        LedgerStep(
            step=1,
            date="2025-01-03",
            nav_before_trade=1002.0,
            nav_after_trade=1008.0,
            turnover_dollar=80.0,
            fees_dollar=0.8,
            w_target=np.array([0.38, 0.22, 0.40], dtype=np.float64),
            w_hard=np.array([0.37, 0.23, 0.40], dtype=np.float64),
            fill_prices=np.array([101.0, 49.0], dtype=np.float64),
            tradeable_mask=np.array([True, True]),
            action=np.array([0.05, -0.1, 0.0], dtype=np.float64),
        ),
    ]
    lean_rows = [
        {
            "step": 0,
            "date": "2025-01-02",
            "nav_before_trade": 1000.0,
            "nav_after_trade": 1001.0,
            "turnover_dollar": 118.0,
            "fees_dollar": 1.1,
            "w_hard": np.array([0.40, 0.20, 0.40], dtype=np.float64),
        },
        {
            "step": 1,
            "date": "2025-01-03",
            "nav_before_trade": 1001.0,
            "nav_after_trade": 1007.0,
            "turnover_dollar": 79.0,
            "fees_dollar": 0.7,
            "w_hard": np.array([0.38, 0.22, 0.40], dtype=np.float64),
        },
    ]

    artifacts = export_reconciliation_artifacts(
        run_dir=tmp_path,
        tickers=["AAA", "BBB"],
        local_steps=local_steps,
        lean_rows=lean_rows,
        metrics={"n_steps": 2.0},
    )

    local_path = Path(artifacts["local_ledger"])
    lean_path = Path(artifacts["lean_ledger"])
    assert local_path.suffix == ".parquet"
    assert lean_path.suffix == ".parquet"
    assert local_path.parent.name == "ledger"
    assert lean_path.parent.name == "ledger"

    local_ledger = read_ledger(local_path)
    lean_ledger = read_ledger(lean_path)
    for column in LEDGER_REQUIRED_COLUMNS:
        assert column in local_ledger.columns
        assert column in lean_ledger.columns

    assert float(local_ledger["nav"].iloc[-1]) == 1008.0
    assert float(lean_ledger["nav"].iloc[-1]) == 1007.0
    assert Path(artifacts["local_ledger_legacy_csv"]).exists()
    assert Path(artifacts["lean_ledger_legacy_csv"]).exists()
