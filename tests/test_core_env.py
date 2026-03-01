from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.envs.core import CoreTradingEnv, EnvConfig


def _build_env(
    *,
    entmax_mode: str = "entmax15",
    topk: int | None = 2,
    band_weight: float = 0.0,
    band_notional: float = 0.0,
    min_trade_notional: float = 0.0,
    min_notional: float = 0.0,
    min_weight: float = 0.0,
    portfolio_value: float = 1.0,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
    impact_bps: float = 0.0,
) -> CoreTradingEnv:
    x_adj = np.arange(3 * 3 * 2 * 2, dtype=np.float32).reshape(3, 3, 2, 2)
    tradeable_mask = np.array(
        [
            [True, False, True],
            [True, True, False],
            [False, True, True],
        ],
        dtype=bool,
    )
    macro = np.array(
        [
            [0.1, 0.2],
            [0.3, 0.4],
            [0.5, 0.6],
        ],
        dtype=np.float32,
    )
    asset_returns = np.array(
        [
            [0.01, -0.03, 0.02],
            [0.00, 0.01, -0.02],
            [0.03, -0.01, 0.01],
        ],
        dtype=np.float32,
    )
    return CoreTradingEnv(
        x_adj,
        tradeable_mask,
        macro=macro,
        asset_returns=asset_returns,
        config=EnvConfig(
            logit_scale=5.0,
            cash_scale=3.0,
            entmax_mode=entmax_mode,
            topk=topk,
            band_weight=band_weight,
            band_notional=band_notional,
            min_trade_notional=min_trade_notional,
            min_notional=min_notional,
            min_weight=min_weight,
            portfolio_value=portfolio_value,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            impact_bps=impact_bps,
        ),
    )


def test_reset_builds_observation_shapes():
    env = _build_env()
    obs, info = env.reset(seed=7)

    assert info["t"] == 0
    assert set(obs.keys()) == {"x_adj", "tradeable_mask", "macro", "w_prev", "delta_exec"}
    assert obs["x_adj"].shape == (3, 2, 2)
    assert obs["tradeable_mask"].shape == (3,)
    assert obs["macro"].shape == (2,)
    assert obs["w_prev"].shape == (4,)
    assert obs["delta_exec"].shape == (4,)
    np.testing.assert_allclose(obs["w_prev"], np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(obs["tradeable_mask"], np.array([1, 0, 1], dtype=np.int8))


def test_step_applies_tradeable_mask_before_weight_mapping():
    env = _build_env()
    env.reset()

    action = np.array([0.0, -0.9, 1.0, -0.9], dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(action)

    assert isinstance(reward, float)
    assert not terminated
    assert not truncated
    assert info["t"] == 1
    assert info["w_target"].shape == (4,)
    assert info["w_exec"].shape == (4,)
    assert info["w_target"][2] == 0.0
    np.testing.assert_allclose(info["w_exec"], info["w_target"])
    np.testing.assert_allclose(obs["delta_exec"], np.zeros(4, dtype=np.float32))
    assert np.isclose(np.sum(info["w_target"]), 1.0, atol=1e-6)
    assert np.all(info["w_target"][1:] >= 0.0)


def test_step_reset_minimal_loop_and_terminal_behavior():
    env = _build_env()
    env.reset()

    action = np.zeros(4, dtype=np.float32)
    _, _, terminated_1, truncated_1, info_1 = env.step(action)
    assert not terminated_1
    assert not truncated_1
    assert info_1["t"] == 1

    _, _, terminated_2, truncated_2, info_2 = env.step(action)
    assert terminated_2
    assert not truncated_2
    assert info_2["t"] == 2

    with pytest.raises(RuntimeError, match="Episode is done"):
        env.step(action)


@pytest.mark.parametrize("entmax_mode", ["entmax15", "sparsemax"])
def test_action_mapping_respects_cash_stock_simplex(entmax_mode: str):
    env = _build_env(entmax_mode=entmax_mode, topk=2)
    env.reset()

    action = np.array([0.2, 0.5, -0.4, 0.1], dtype=np.float32)
    _, _, _, _, info = env.step(action)

    weights = info["w_target"]
    stock_weights = weights[1:]
    mask = info["tradeable_mask"]

    assert np.isclose(np.sum(weights), 1.0, atol=1e-6)
    assert 0.0 <= weights[0] <= 1.0
    assert np.all(stock_weights >= 0.0)
    np.testing.assert_allclose(stock_weights[~mask], 0.0, atol=1e-8)
    assert np.isclose(np.sum(stock_weights), 1.0 - weights[0], atol=1e-6)


def test_action_mapping_applies_hard_topk_constraint():
    env = _build_env(entmax_mode="sparsemax", topk=1)
    env.reset()

    action = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    _, _, _, _, info = env.step(action)

    stock_weights = info["w_target"][1:]
    assert np.count_nonzero(stock_weights > 1e-8) <= 1
    assert stock_weights[1] == 0.0
    assert np.isclose(np.sum(info["w_target"]), 1.0, atol=1e-6)


def test_execution_constraints_band_weight_holds_small_rebalance():
    env = _build_env(band_weight=0.06)
    env.reset()

    env._w_prev = np.array([0.20, 0.40, 0.0, 0.40], dtype=np.float32)
    w_target = np.array([0.25, 0.35, 0.0, 0.40], dtype=np.float32)

    w_exec = env._apply_execution_constraints(w_target, env.tradeable_mask[0])
    np.testing.assert_allclose(w_exec, env._w_prev, atol=1e-6)


def test_execution_constraints_min_trade_notional_holds_small_orders():
    env = _build_env(min_trade_notional=30.0, portfolio_value=1000.0)
    env.reset()

    env._w_prev = np.array([0.20, 0.40, 0.0, 0.40], dtype=np.float32)
    w_target = np.array([0.22, 0.38, 0.0, 0.40], dtype=np.float32)

    w_exec = env._apply_execution_constraints(w_target, env.tradeable_mask[0])
    np.testing.assert_allclose(w_exec, env._w_prev, atol=1e-6)


def test_execution_constraints_min_notional_alias_holds_small_orders():
    env = _build_env(min_notional=30.0, portfolio_value=1000.0)
    env.reset()

    env._w_prev = np.array([0.20, 0.40, 0.0, 0.40], dtype=np.float32)
    w_target = np.array([0.22, 0.38, 0.0, 0.40], dtype=np.float32)

    w_exec, report = env._apply_execution_constraints(
        w_target, env.tradeable_mask[0], return_report=True
    )
    np.testing.assert_allclose(w_exec, env._w_prev, atol=1e-6)
    np.testing.assert_array_equal(
        report["min_trade_notional_hit_mask"],
        np.array([True, True, False, False], dtype=bool),
    )
    np.testing.assert_array_equal(
        report["min_notional_hit_mask"],
        report["min_trade_notional_hit_mask"],
    )
    assert report["hit_counts"]["min_trade_notional"] == 2
    assert report["hit_counts"]["min_notional"] == 2


def test_execution_constraints_band_notional_holds_small_rebalance():
    env = _build_env(band_notional=25.0, portfolio_value=1000.0)
    env.reset()

    env._w_prev = np.array([0.20, 0.40, 0.0, 0.40], dtype=np.float32)
    w_target = np.array([0.22, 0.38, 0.0, 0.40], dtype=np.float32)

    w_exec, report = env._apply_execution_constraints(
        w_target, env.tradeable_mask[0], return_report=True
    )
    np.testing.assert_allclose(w_exec, env._w_prev, atol=1e-6)
    np.testing.assert_array_equal(
        report["band_notional_hit_mask"], np.array([True, True, False, False], dtype=bool)
    )
    assert report["hit_counts"]["band_notional"] == 2


def test_execution_constraints_min_trade_notional_layering_over_band_notional():
    env = _build_env(band_notional=25.0, min_trade_notional=35.0, portfolio_value=1000.0)
    env.reset()

    env._w_prev = np.array([0.20, 0.40, 0.0, 0.40], dtype=np.float32)
    w_target = np.array([0.23, 0.37, 0.0, 0.40], dtype=np.float32)

    w_exec, report = env._apply_execution_constraints(
        w_target, env.tradeable_mask[0], return_report=True
    )
    np.testing.assert_allclose(w_exec, env._w_prev, atol=1e-6)
    np.testing.assert_array_equal(
        report["band_notional_hit_mask"], np.array([False, False, False, False], dtype=bool)
    )
    np.testing.assert_array_equal(
        report["min_trade_notional_hit_mask"], np.array([True, True, False, False], dtype=bool)
    )
    assert report["hit_counts"]["band_notional"] == 0
    assert report["hit_counts"]["min_trade_notional"] == 2
    assert report["hit_counts"]["total"] == 2


def test_execution_constraints_hit_stats_are_stable_across_repeated_calls():
    env = _build_env(band_notional=25.0, min_trade_notional=35.0, portfolio_value=1000.0)
    env.reset()

    env._w_prev = np.array([0.20, 0.40, 0.0, 0.40], dtype=np.float32)
    w_target = np.array([0.23, 0.37, 0.0, 0.40], dtype=np.float32)

    w_exec_1, report_1 = env._apply_execution_constraints(
        w_target, env.tradeable_mask[0], return_report=True
    )
    w_exec_2, report_2 = env._apply_execution_constraints(
        w_target, env.tradeable_mask[0], return_report=True
    )

    np.testing.assert_allclose(w_exec_1, w_exec_2, atol=1e-6)
    np.testing.assert_array_equal(report_1["hit_mask"], report_2["hit_mask"])
    np.testing.assert_array_equal(
        report_1["min_trade_notional_hit_mask"], report_2["min_trade_notional_hit_mask"]
    )
    assert report_1["hit_counts"] == report_2["hit_counts"]


def test_step_returns_constraint_hit_report():
    env = _build_env(band_notional=25.0, portfolio_value=1000.0)
    env.reset()

    prev = np.array([0.20, 0.40, 0.0, 0.40], dtype=np.float32)
    forced_target = np.array([0.22, 0.38, 0.0, 0.40], dtype=np.float32)
    env._w_prev = prev.copy()
    env._map_action_to_target_weights = lambda _action, _mask: forced_target.copy()  # type: ignore[method-assign]

    _, _, _, _, info = env.step(np.zeros(4, dtype=np.float32))

    np.testing.assert_allclose(info["w_target"], forced_target, atol=1e-6)
    np.testing.assert_allclose(info["w_exec"], prev, atol=1e-6)
    np.testing.assert_array_equal(
        info["constraint_hit_mask"], np.array([True, True, False, False], dtype=bool)
    )
    assert info["constraint_report"]["hit_counts"]["band_notional"] == 2
    assert info["constraint_report"]["hit_counts"]["total"] == 2
    assert info["constraint_report"]["hit_ratios"]["total"] == 0.5
    assert info["constraint_report"]["active_order_hit_ratios"]["total"] == 1.0
    assert info["constraint_report"]["n_active_orders"] == 2

    assert np.isclose(info["turnover"], 0.0, atol=1e-8)
    assert np.isclose(info["constraint_hit_ratio"], 0.5, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["turnover_target"], 0.02, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["turnover_exec"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["turnover_gap"], 0.02, atol=1e-8)
    assert np.isclose(
        info["execution_diagnostics"]["constraint_active_order_hit_ratio"], 1.0, atol=1e-8
    )


def test_step_info_diagnostics_stable_when_no_active_orders():
    env = _build_env(fee_bps=10.0, slippage_bps=5.0, impact_bps=2.0)
    env.reset()

    prev = np.array([0.20, 0.40, 0.0, 0.40], dtype=np.float32)
    env._w_prev = prev.copy()
    env._map_action_to_target_weights = lambda _action, _mask: prev.copy()  # type: ignore[method-assign]

    _, _, _, _, info = env.step(np.zeros(4, dtype=np.float32))

    assert info["constraint_report"]["n_active_orders"] == 0
    assert info["constraint_report"]["hit_counts"]["total"] == 0
    assert info["constraint_report"]["hit_ratios"]["total"] == 0.0
    assert info["constraint_report"]["active_order_hit_ratios"]["total"] == 0.0
    assert np.isclose(info["execution_diagnostics"]["turnover_target"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["turnover_exec"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["constraint_hit_ratio"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["trade_notional_exec"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_fee"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_slippage"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_impact"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_fee_ratio"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_slippage_ratio"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_impact_ratio"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_total"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_total_ratio"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_fee_per_notional"], 0.0, atol=1e-8)
    assert np.isclose(
        info["execution_diagnostics"]["cost_slippage_per_notional"], 0.0, atol=1e-8
    )
    assert np.isclose(info["execution_diagnostics"]["cost_impact_per_notional"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_total_per_notional"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_fee_per_turnover"], 0.0, atol=1e-8)
    assert np.isclose(
        info["execution_diagnostics"]["cost_slippage_per_turnover"], 0.0, atol=1e-8
    )
    assert np.isclose(info["execution_diagnostics"]["cost_impact_per_turnover"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_total_per_turnover"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_breakdown"]["total"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_diagnostics"]["cost_breakdown"]["fee_ratio"], 0.0, atol=1e-8)
    assert np.isclose(
        info["execution_diagnostics"]["cost_breakdown"]["slippage_ratio"], 0.0, atol=1e-8
    )
    assert np.isclose(info["execution_diagnostics"]["cost_breakdown"]["impact_ratio"], 0.0, atol=1e-8)
    assert np.isclose(
        info["execution_diagnostics"]["cost_breakdown"]["total_per_notional"], 0.0, atol=1e-8
    )
    assert np.isclose(
        info["execution_diagnostics"]["cost_breakdown"]["total_per_turnover"], 0.0, atol=1e-8
    )
    assert np.isclose(info["execution_cost"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_ratio"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_fee"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_slippage"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_impact"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_fee_ratio"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_slippage_ratio"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_impact_ratio"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_per_notional"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_fee_per_notional"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_slippage_per_notional"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_impact_per_notional"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_per_turnover"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_fee_per_turnover"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_slippage_per_turnover"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_impact_per_turnover"], 0.0, atol=1e-8)
    assert np.isclose(info["execution_cost_breakdown"]["total"], 0.0, atol=1e-8)
    assert np.isclose(
        info["execution_diagnostics"]["constraint_active_order_hit_ratio"], 0.0, atol=1e-8
    )


def test_step_info_reports_execution_cost_breakdown_placeholders():
    env = _build_env(portfolio_value=1000.0, fee_bps=10.0, slippage_bps=5.0, impact_bps=2.0)
    env.reset()

    prev = np.array([1.00, 0.00, 0.0, 0.00], dtype=np.float32)
    forced_target = np.array([0.50, 0.50, 0.0, 0.00], dtype=np.float32)
    env._w_prev = prev.copy()
    env._map_action_to_target_weights = lambda _action, _mask: forced_target.copy()  # type: ignore[method-assign]

    _, _, _, _, info = env.step(np.zeros(4, dtype=np.float32))
    diagnostics = info["execution_diagnostics"]

    assert np.isclose(diagnostics["trade_notional_target"], 1000.0, atol=1e-8)
    assert np.isclose(diagnostics["trade_notional_exec"], 1000.0, atol=1e-8)
    assert np.isclose(diagnostics["cost_fee"], 1.0, atol=1e-8)
    assert np.isclose(diagnostics["cost_slippage"], 0.5, atol=1e-8)
    assert np.isclose(diagnostics["cost_impact"], 0.2, atol=1e-8)
    assert np.isclose(diagnostics["cost_fee_ratio"], 0.001, atol=1e-8)
    assert np.isclose(diagnostics["cost_slippage_ratio"], 0.0005, atol=1e-8)
    assert np.isclose(diagnostics["cost_impact_ratio"], 0.0002, atol=1e-8)
    assert np.isclose(diagnostics["cost_total"], 1.7, atol=1e-8)
    assert np.isclose(diagnostics["cost_total_ratio"], 0.0017, atol=1e-8)
    assert np.isclose(diagnostics["cost_fee_per_notional"], 0.001, atol=1e-8)
    assert np.isclose(diagnostics["cost_slippage_per_notional"], 0.0005, atol=1e-8)
    assert np.isclose(diagnostics["cost_impact_per_notional"], 0.0002, atol=1e-8)
    assert np.isclose(diagnostics["cost_total_per_notional"], 0.0017, atol=1e-8)
    assert np.isclose(diagnostics["cost_fee_per_turnover"], 2.0, atol=1e-8)
    assert np.isclose(diagnostics["cost_slippage_per_turnover"], 1.0, atol=1e-8)
    assert np.isclose(diagnostics["cost_impact_per_turnover"], 0.4, atol=1e-8)
    assert np.isclose(diagnostics["cost_total_per_turnover"], 3.4, atol=1e-8)
    assert np.isclose(diagnostics["cost_breakdown"]["fee_ratio"], 0.001, atol=1e-8)
    assert np.isclose(diagnostics["cost_breakdown"]["slippage_ratio"], 0.0005, atol=1e-8)
    assert np.isclose(diagnostics["cost_breakdown"]["impact_ratio"], 0.0002, atol=1e-8)
    assert np.isclose(diagnostics["cost_breakdown"]["total_per_notional"], 0.0017, atol=1e-8)
    assert np.isclose(diagnostics["cost_breakdown"]["total_per_turnover"], 3.4, atol=1e-8)
    assert np.isclose(diagnostics["cost_breakdown"]["total_bps"], 17.0, atol=1e-8)
    assert np.isclose(info["execution_cost"], 1.7, atol=1e-8)
    assert np.isclose(info["execution_cost_ratio"], 0.0017, atol=1e-8)
    assert np.isclose(info["execution_cost_fee"], 1.0, atol=1e-8)
    assert np.isclose(info["execution_cost_slippage"], 0.5, atol=1e-8)
    assert np.isclose(info["execution_cost_impact"], 0.2, atol=1e-8)
    assert np.isclose(info["execution_cost_fee_ratio"], 0.001, atol=1e-8)
    assert np.isclose(info["execution_cost_slippage_ratio"], 0.0005, atol=1e-8)
    assert np.isclose(info["execution_cost_impact_ratio"], 0.0002, atol=1e-8)
    assert np.isclose(info["execution_cost_per_notional"], 0.0017, atol=1e-8)
    assert np.isclose(info["execution_cost_fee_per_notional"], 0.001, atol=1e-8)
    assert np.isclose(info["execution_cost_slippage_per_notional"], 0.0005, atol=1e-8)
    assert np.isclose(info["execution_cost_impact_per_notional"], 0.0002, atol=1e-8)
    assert np.isclose(info["execution_cost_per_turnover"], 3.4, atol=1e-8)
    assert np.isclose(info["execution_cost_fee_per_turnover"], 2.0, atol=1e-8)
    assert np.isclose(info["execution_cost_slippage_per_turnover"], 1.0, atol=1e-8)
    assert np.isclose(info["execution_cost_impact_per_turnover"], 0.4, atol=1e-8)
    assert np.isclose(info["execution_cost_breakdown"]["total"], 1.7, atol=1e-8)
