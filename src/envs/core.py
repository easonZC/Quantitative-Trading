from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ModuleNotFoundError:
    class _FallbackEnv:
        metadata: dict[str, list[str]] = {}

        def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> None:
            self.np_random = np.random.default_rng(seed)
            return None

    class _FallbackBox:
        def __init__(self, low: float, high: float, shape: tuple[int, ...], dtype: Any) -> None:
            self.low = low
            self.high = high
            self.shape = tuple(shape)
            self.dtype = np.dtype(dtype)

    class _FallbackMultiBinary:
        def __init__(self, n: int) -> None:
            self.n = int(n)
            self.shape = (self.n,)
            self.dtype = np.dtype(np.int8)

    class _FallbackDict:
        def __init__(self, mapping: dict[str, Any]) -> None:
            self.spaces = dict(mapping)

    class _FallbackSpaces:
        Box = _FallbackBox
        MultiBinary = _FallbackMultiBinary
        Dict = _FallbackDict

    class _FallbackGym:
        Env = _FallbackEnv

    gym = _FallbackGym()
    spaces = _FallbackSpaces()


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + float(np.exp(-value)))


@dataclass(frozen=True)
class EnvConfig:
    logit_scale: float = 5.0
    cash_scale: float = 3.0
    entmax_mode: str = "entmax15"
    entmax_alpha: float = 1.5
    entmax_n_iter: int = 50
    topk: int | None = None
    band_weight: float = 0.0
    band_notional: float = 0.0
    min_trade_notional: float = 0.0
    min_notional: float = 0.0
    min_weight: float = 0.0
    portfolio_value: float = 1.0
    fee_bps: float = 0.0
    slippage_bps: float = 0.0
    impact_bps: float = 0.0


class CoreTradingEnv(gym.Env):
    """
    Phase 1.3 Gymnasium env skeleton.

    Action semantics follow Scheme A:
      - action is logits preference vector [cash + N assets]
      - env applies tradeable mask at action endpoint
      - env maps logits to long-only simplex weights
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        x_adj: np.ndarray,
        tradeable_mask: np.ndarray,
        *,
        macro: np.ndarray | None = None,
        asset_returns: np.ndarray | None = None,
        config: EnvConfig | None = None,
    ) -> None:
        self.x_adj = np.asarray(x_adj, dtype=np.float32)
        if self.x_adj.ndim != 4:
            raise ValueError("x_adj must be 4D: [T, N, L, F].")

        self.tradeable_mask = np.asarray(tradeable_mask, dtype=bool)
        if self.tradeable_mask.ndim != 2:
            raise ValueError("tradeable_mask must be 2D: [T, N].")
        if self.tradeable_mask.shape != self.x_adj.shape[:2]:
            raise ValueError("tradeable_mask shape must match x_adj[:2] == [T, N].")

        self.time_steps, self.n_assets, self.lookback, self.n_features = self.x_adj.shape
        if self.time_steps < 2:
            raise ValueError("x_adj must contain at least 2 timesteps for step/reset loop.")

        if macro is None:
            self.macro = np.zeros((self.time_steps, 1), dtype=np.float32)
        else:
            self.macro = np.asarray(macro, dtype=np.float32)
            if self.macro.ndim != 2 or self.macro.shape[0] != self.time_steps:
                raise ValueError("macro must be 2D with shape [T, D_macro].")
        self.n_macro = self.macro.shape[1]

        if asset_returns is None:
            self.asset_returns = np.zeros((self.time_steps, self.n_assets), dtype=np.float32)
        else:
            self.asset_returns = np.asarray(asset_returns, dtype=np.float32)
            if self.asset_returns.shape != (self.time_steps, self.n_assets):
                raise ValueError("asset_returns must have shape [T, N].")

        self.config = config or EnvConfig()
        if self.config.topk is not None and (self.config.topk <= 0 or self.config.topk > self.n_assets):
            raise ValueError("config.topk must be in [1, N] when provided.")
        if self.config.entmax_mode not in {"entmax15", "sparsemax", "entmax_bisect"}:
            raise ValueError("config.entmax_mode must be one of: entmax15, sparsemax, entmax_bisect.")
        if self.config.entmax_alpha <= 1.0:
            raise ValueError("config.entmax_alpha must be > 1.0.")
        if self.config.entmax_n_iter <= 0:
            raise ValueError("config.entmax_n_iter must be >= 1.")
        if self.config.band_weight < 0.0:
            raise ValueError("config.band_weight must be >= 0.0.")
        if self.config.band_notional < 0.0:
            raise ValueError("config.band_notional must be >= 0.0.")
        if self.config.min_trade_notional < 0.0:
            raise ValueError("config.min_trade_notional must be >= 0.0.")
        if self.config.min_notional < 0.0:
            raise ValueError("config.min_notional must be >= 0.0.")
        if (
            self.config.min_trade_notional > 0.0
            and self.config.min_notional > 0.0
            and not np.isclose(self.config.min_trade_notional, self.config.min_notional)
        ):
            raise ValueError(
                "config.min_trade_notional and config.min_notional must match when both are set."
            )
        if self.config.min_weight < 0.0 or self.config.min_weight >= 1.0:
            raise ValueError("config.min_weight must be in [0.0, 1.0).")
        if self.config.portfolio_value <= 0.0:
            raise ValueError("config.portfolio_value must be > 0.0.")
        if self.config.fee_bps < 0.0:
            raise ValueError("config.fee_bps must be >= 0.0.")
        if self.config.slippage_bps < 0.0:
            raise ValueError("config.slippage_bps must be >= 0.0.")
        if self.config.impact_bps < 0.0:
            raise ValueError("config.impact_bps must be >= 0.0.")

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_assets + 1,), dtype=np.float32
        )
        self.observation_space = spaces.Dict(
            {
                "x_adj": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(self.n_assets, self.lookback, self.n_features),
                    dtype=np.float32,
                ),
                "tradeable_mask": spaces.MultiBinary(self.n_assets),
                "macro": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(self.n_macro,), dtype=np.float32
                ),
                "w_prev": spaces.Box(
                    low=0.0, high=1.0, shape=(self.n_assets + 1,), dtype=np.float32
                ),
                "delta_exec": spaces.Box(
                    low=-1.0, high=1.0, shape=(self.n_assets + 1,), dtype=np.float32
                ),
            }
        )

        self._t = 0
        self._w_prev = np.zeros(self.n_assets + 1, dtype=np.float32)
        self._delta_exec = np.zeros(self.n_assets + 1, dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        self._t = 0
        self._w_prev = np.zeros(self.n_assets + 1, dtype=np.float32)
        self._w_prev[0] = 1.0
        self._delta_exec = np.zeros(self.n_assets + 1, dtype=np.float32)
        return self._build_obs(self._t), {"t": self._t}

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self._t >= self.time_steps - 1:
            raise RuntimeError("Episode is done. Call reset() before next step().")

        action_arr = np.asarray(action, dtype=np.float32)
        expected_shape = (self.n_assets + 1,)
        if action_arr.shape != expected_shape:
            raise ValueError(f"action must have shape {expected_shape}.")
        action_arr = np.clip(action_arr, -1.0, 1.0)

        current_t = self._t
        mask_t = self.tradeable_mask[current_t]
        w_prev_before_step = self._w_prev.astype(np.float64, copy=True)

        w_target = self._map_action_to_target_weights(action_arr, mask_t)
        w_exec, constraint_report = self._apply_execution_constraints(
            w_target, mask_t, return_report=True
        )
        execution_diagnostics = self._build_execution_diagnostics(
            w_prev_before_step,
            w_target,
            w_exec,
            constraint_report,
        )
        reward = self._compute_reward(w_exec, current_t)

        self._delta_exec = (w_exec - w_target).astype(np.float32)
        self._w_prev = w_exec.astype(np.float32)
        self._t = current_t + 1

        terminated = self._t >= self.time_steps - 1
        truncated = False
        obs = self._build_obs(self._t)
        info = {
            "t": self._t,
            "w_target": w_target.copy(),
            "w_exec": w_exec.copy(),
            "tradeable_mask": mask_t.copy(),
            "constraint_hit_mask": constraint_report["hit_mask"].copy(),
            "constraint_report": constraint_report,
            "turnover": execution_diagnostics["turnover_exec"],
            "constraint_hit_ratio": execution_diagnostics["constraint_hit_ratio"],
            "execution_cost": execution_diagnostics["cost_total"],
            "execution_cost_ratio": execution_diagnostics["cost_total_ratio"],
            "execution_cost_fee": execution_diagnostics["cost_fee"],
            "execution_cost_slippage": execution_diagnostics["cost_slippage"],
            "execution_cost_impact": execution_diagnostics["cost_impact"],
            "execution_cost_fee_ratio": execution_diagnostics["cost_fee_ratio"],
            "execution_cost_slippage_ratio": execution_diagnostics["cost_slippage_ratio"],
            "execution_cost_impact_ratio": execution_diagnostics["cost_impact_ratio"],
            "execution_cost_per_notional": execution_diagnostics["cost_total_per_notional"],
            "execution_cost_fee_per_notional": execution_diagnostics["cost_fee_per_notional"],
            "execution_cost_slippage_per_notional": execution_diagnostics[
                "cost_slippage_per_notional"
            ],
            "execution_cost_impact_per_notional": execution_diagnostics[
                "cost_impact_per_notional"
            ],
            "execution_cost_per_turnover": execution_diagnostics["cost_total_per_turnover"],
            "execution_cost_fee_per_turnover": execution_diagnostics["cost_fee_per_turnover"],
            "execution_cost_slippage_per_turnover": execution_diagnostics[
                "cost_slippage_per_turnover"
            ],
            "execution_cost_impact_per_turnover": execution_diagnostics[
                "cost_impact_per_turnover"
            ],
            "execution_cost_breakdown": execution_diagnostics["cost_breakdown"].copy(),
            "execution_diagnostics": execution_diagnostics,
        }
        return obs, reward, terminated, truncated, info

    def _build_obs(self, t: int) -> dict[str, np.ndarray]:
        return {
            "x_adj": self.x_adj[t].astype(np.float32, copy=True),
            "tradeable_mask": self.tradeable_mask[t].astype(np.int8, copy=True),
            "macro": self.macro[t].astype(np.float32, copy=True),
            "w_prev": self._w_prev.astype(np.float32, copy=True),
            "delta_exec": self._delta_exec.astype(np.float32, copy=True),
        }

    def _map_action_to_target_weights(
        self, action: np.ndarray, tradeable_mask_t: np.ndarray
    ) -> np.ndarray:
        logits = action * float(self.config.logit_scale)
        cash_logit = float(logits[0]) * float(self.config.cash_scale)
        logits_stock = logits[1:].copy()

        masked_logits_stock = np.where(tradeable_mask_t, logits_stock, -1e9)
        w_stock_soft = self._map_stock_logits_to_simplex(masked_logits_stock, tradeable_mask_t)
        w_stock_target = self._apply_hard_topk(w_stock_soft)

        if not np.any(tradeable_mask_t):
            weights = np.zeros(self.n_assets + 1, dtype=np.float32)
            weights[0] = 1.0
            return weights

        w_cash = _sigmoid(cash_logit)
        weights = np.zeros(self.n_assets + 1, dtype=np.float32)
        weights[0] = w_cash
        weights[1:] = (1.0 - w_cash) * w_stock_target
        total = float(np.sum(weights))
        if total > 0.0:
            weights /= total
        else:
            weights[0] = 1.0
        return weights

    def _map_stock_logits_to_simplex(self, logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
        output = np.zeros_like(logits, dtype=np.float32)
        if not np.any(mask):
            return output

        if self.config.entmax_mode == "sparsemax":
            mapped = self._sparsemax(logits.astype(np.float64, copy=False))
        elif self.config.entmax_mode == "entmax15":
            mapped = self._entmax_bisect(
                logits.astype(np.float64, copy=False), alpha=1.5, n_iter=self.config.entmax_n_iter
            )
        else:
            mapped = self._entmax_bisect(
                logits.astype(np.float64, copy=False),
                alpha=float(self.config.entmax_alpha),
                n_iter=self.config.entmax_n_iter,
            )

        mapped = np.where(mask, mapped, 0.0)
        denom = float(np.sum(mapped))
        if denom <= 0.0:
            output[mask] = 1.0 / float(np.sum(mask))
            return output

        output[mask] = (mapped[mask] / denom).astype(np.float32, copy=False)
        return output

    def _apply_hard_topk(self, stock_weights: np.ndarray) -> np.ndarray:
        topk = self.config.topk
        if topk is None or topk >= self.n_assets:
            return stock_weights.astype(np.float32, copy=False)

        positive_count = int(np.count_nonzero(stock_weights > 0.0))
        if positive_count == 0:
            return np.zeros_like(stock_weights, dtype=np.float32)

        k = min(topk, positive_count)
        topk_idx = np.argpartition(stock_weights, -k)[-k:]
        keep = np.zeros_like(stock_weights, dtype=bool)
        keep[topk_idx] = True
        pruned = np.where(keep, stock_weights, 0.0).astype(np.float32, copy=False)
        total = float(np.sum(pruned))
        if total > 0.0:
            pruned /= total
        return pruned

    @staticmethod
    def _sparsemax(logits: np.ndarray) -> np.ndarray:
        logits = np.asarray(logits, dtype=np.float64)
        sorted_logits = np.sort(logits)[::-1]
        k = np.arange(1, logits.size + 1, dtype=np.float64)
        partial_sum = np.cumsum(sorted_logits) - 1.0
        support = sorted_logits - (partial_sum / k) > 0.0
        if not np.any(support):
            return np.zeros_like(logits, dtype=np.float64)
        k_z = int(np.count_nonzero(support))
        tau = partial_sum[k_z - 1] / float(k_z)
        return np.maximum(logits - tau, 0.0)

    @staticmethod
    def _entmax_bisect(logits: np.ndarray, alpha: float, n_iter: int = 50) -> np.ndarray:
        """
        Numpy bisection implementation of alpha-entmax over a single vector.
        """

        if alpha <= 1.0:
            raise ValueError("alpha must be > 1.0 for entmax.")
        if np.isclose(alpha, 2.0):
            return CoreTradingEnv._sparsemax(logits)

        z = np.asarray(logits, dtype=np.float64)
        z = z - np.max(z)
        power = 1.0 / (alpha - 1.0)
        scaled = (alpha - 1.0) * z

        tau_lo = float(np.min(scaled) - 1.0)
        tau_hi = float(np.max(scaled))
        for _ in range(n_iter):
            tau_mid = 0.5 * (tau_lo + tau_hi)
            probs = np.maximum(scaled - tau_mid, 0.0) ** power
            if float(np.sum(probs)) > 1.0:
                tau_lo = tau_mid
            else:
                tau_hi = tau_mid

        probs = np.maximum(scaled - tau_hi, 0.0) ** power
        total = float(np.sum(probs))
        if total <= 0.0:
            output = np.zeros_like(z, dtype=np.float64)
            output[int(np.argmax(z))] = 1.0
            return output
        return probs / total

    def _apply_execution_constraints(
        self,
        w_target: np.ndarray,
        tradeable_mask_t: np.ndarray,
        *,
        return_report: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        """
        Configurable execution-constraint skeleton.

        Current entry points:
          - band_weight: hold rebalance when |w_target - w_prev| is below threshold.
          - band_notional: hold rebalance when implied order notional is below threshold.
          - min_trade_notional: hold rebalance when implied order notional is too small.
            (backward alias: min_notional)
          - min_weight: prune tiny stock legs after constraint projection.

        This keeps a deterministic local closed loop; richer microstructure mechanics
        (partial fills, queue priority, multi-try execution windows) remain Phase 4 work.
        """
        w_target_arr = np.asarray(w_target, dtype=np.float64)
        w_prev = np.asarray(self._w_prev, dtype=np.float64)
        w_exec = w_target_arr.copy()
        order_eps = 1e-12
        portfolio_value = float(self.config.portfolio_value)
        min_trade_notional = self._resolve_min_trade_notional()

        delta_target = w_target_arr - w_prev
        delta_target_abs = np.abs(delta_target)
        has_order_target = delta_target_abs > order_eps

        band_weight_hit = np.zeros_like(delta_target, dtype=bool)
        band_notional_hit = np.zeros_like(delta_target, dtype=bool)
        min_trade_notional_hit = np.zeros_like(delta_target, dtype=bool)
        min_weight_hit = np.zeros_like(delta_target, dtype=bool)
        mask_enforced_hit = np.zeros_like(delta_target, dtype=bool)

        eligible_notional_band = has_order_target.copy()

        if self.config.band_weight > 0.0:
            band_weight_hit = eligible_notional_band & (
                delta_target_abs < float(self.config.band_weight)
            )
            eligible_notional_band &= ~band_weight_hit

        if self.config.band_notional > 0.0:
            delta_notional = delta_target_abs * portfolio_value
            band_notional_hit = eligible_notional_band & (
                delta_notional < float(self.config.band_notional)
            )
            eligible_notional_band &= ~band_notional_hit

        no_trade = band_weight_hit | band_notional_hit
        if np.any(no_trade):
            w_exec = np.where(no_trade, w_prev, w_exec)

        if self.config.min_weight > 0.0:
            stock_weights = w_exec[1:]
            tiny_positions = (stock_weights > order_eps) & (
                stock_weights < float(self.config.min_weight)
            )
            if np.any(tiny_positions):
                min_weight_hit[1:] = tiny_positions
                w_exec[1:] = np.where(tiny_positions, 0.0, stock_weights)

        if min_trade_notional > 0.0:
            delta_exec = w_exec - w_prev
            delta_exec_abs = np.abs(delta_exec)
            has_order_exec = delta_exec_abs > order_eps
            delta_exec_notional = delta_exec_abs * portfolio_value
            min_trade_notional_hit = has_order_exec & (
                delta_exec_notional < min_trade_notional
            )
            if np.any(min_trade_notional_hit):
                w_exec = np.where(min_trade_notional_hit, w_prev, w_exec)

        if np.any(min_weight_hit):
            surviving_delta = np.abs(w_exec - w_prev) > order_eps
            min_weight_hit &= surviving_delta

        stock_before_mask = w_exec[1:].copy()
        w_exec[1:] = np.where(tradeable_mask_t, w_exec[1:], 0.0)
        mask_enforced_hit[1:] = (~tradeable_mask_t) & (np.abs(stock_before_mask) > order_eps)
        w_exec = np.clip(w_exec, 0.0, None)

        total = float(np.sum(w_exec))
        if total <= 0.0:
            w_exec = np.zeros(self.n_assets + 1, dtype=np.float64)
            w_exec[0] = 1.0
        else:
            w_exec /= total

        w_exec_out = w_exec.astype(np.float32, copy=False)
        hit_mask = (
            band_weight_hit
            | band_notional_hit
            | min_trade_notional_hit
            | min_weight_hit
            | mask_enforced_hit
        )
        hit_counts = {
            "band_weight": int(np.count_nonzero(band_weight_hit)),
            "band_notional": int(np.count_nonzero(band_notional_hit)),
            "min_trade_notional": int(np.count_nonzero(min_trade_notional_hit)),
            "min_notional": int(np.count_nonzero(min_trade_notional_hit)),
            "min_weight": int(np.count_nonzero(min_weight_hit)),
            "mask_enforced": int(np.count_nonzero(mask_enforced_hit)),
            "total": int(np.count_nonzero(hit_mask)),
        }
        active_order_hit_counts = {
            "band_weight": int(np.count_nonzero(band_weight_hit & has_order_target)),
            "band_notional": int(np.count_nonzero(band_notional_hit & has_order_target)),
            "min_trade_notional": int(
                np.count_nonzero(min_trade_notional_hit & has_order_target)
            ),
            "min_notional": int(np.count_nonzero(min_trade_notional_hit & has_order_target)),
            "min_weight": int(np.count_nonzero(min_weight_hit & has_order_target)),
            "mask_enforced": int(np.count_nonzero(mask_enforced_hit & has_order_target)),
            "total": int(np.count_nonzero(hit_mask & has_order_target)),
        }
        n_legs = int(hit_mask.size)
        n_active_orders = int(np.count_nonzero(has_order_target))

        hit_ratios = {
            key: (float(count) / float(n_legs) if n_legs > 0 else 0.0)
            for key, count in hit_counts.items()
        }
        active_order_hit_ratios = {
            key: (float(count) / float(n_active_orders) if n_active_orders > 0 else 0.0)
            for key, count in active_order_hit_counts.items()
        }

        report: dict[str, Any] = {
            "hit_mask": hit_mask.astype(bool, copy=False),
            "band_weight_hit_mask": band_weight_hit.astype(bool, copy=False),
            "band_notional_hit_mask": band_notional_hit.astype(bool, copy=False),
            "min_trade_notional_hit_mask": min_trade_notional_hit.astype(bool, copy=False),
            "min_notional_hit_mask": min_trade_notional_hit.astype(bool, copy=False),
            "min_weight_hit_mask": min_weight_hit.astype(bool, copy=False),
            "mask_enforced_hit_mask": mask_enforced_hit.astype(bool, copy=False),
            "effective_min_trade_notional": float(min_trade_notional),
            "n_legs": n_legs,
            "n_active_orders": n_active_orders,
            "hit_counts": hit_counts,
            "hit_ratios": hit_ratios,
            "active_order_hit_counts": active_order_hit_counts,
            "active_order_hit_ratios": active_order_hit_ratios,
        }

        if return_report:
            return w_exec_out, report
        return w_exec_out

    def _resolve_min_trade_notional(self) -> float:
        if self.config.min_trade_notional > 0.0:
            return float(self.config.min_trade_notional)
        return float(self.config.min_notional)

    def _build_execution_diagnostics(
        self,
        w_prev: np.ndarray,
        w_target: np.ndarray,
        w_exec: np.ndarray,
        constraint_report: dict[str, Any],
    ) -> dict[str, Any]:
        w_prev_arr = np.asarray(w_prev, dtype=np.float64)
        w_target_arr = np.asarray(w_target, dtype=np.float64)
        w_exec_arr = np.asarray(w_exec, dtype=np.float64)
        order_eps = 1e-12

        delta_target_abs = np.abs(w_target_arr - w_prev_arr)
        delta_exec_abs = np.abs(w_exec_arr - w_prev_arr)
        active_order_mask = delta_target_abs > order_eps
        executed_order_mask = delta_exec_abs > order_eps
        portfolio_value = float(self.config.portfolio_value)
        executed_notional = float(np.sum(delta_exec_abs)) * portfolio_value
        target_notional = float(np.sum(delta_target_abs)) * portfolio_value
        turnover_target = 0.5 * float(np.sum(delta_target_abs))
        turnover_exec = 0.5 * float(np.sum(delta_exec_abs))
        turnover_gap = 0.5 * float(np.sum(np.abs(w_target_arr - w_exec_arr)))
        stock_turnover_target = 0.5 * float(np.sum(delta_target_abs[1:]))
        stock_turnover_exec = 0.5 * float(np.sum(delta_exec_abs[1:]))

        fee_bps = float(self.config.fee_bps)
        slippage_bps = float(self.config.slippage_bps)
        impact_bps = float(self.config.impact_bps)
        fee_cost = executed_notional * fee_bps * 1e-4
        slippage_cost = executed_notional * slippage_bps * 1e-4
        impact_cost = executed_notional * impact_bps * 1e-4
        total_cost = fee_cost + slippage_cost + impact_cost
        fee_cost_ratio = fee_cost / portfolio_value if portfolio_value > 0.0 else 0.0
        slippage_cost_ratio = slippage_cost / portfolio_value if portfolio_value > 0.0 else 0.0
        impact_cost_ratio = impact_cost / portfolio_value if portfolio_value > 0.0 else 0.0
        total_cost_ratio = total_cost / portfolio_value if portfolio_value > 0.0 else 0.0
        fee_cost_per_notional = fee_cost / executed_notional if executed_notional > order_eps else 0.0
        slippage_cost_per_notional = (
            slippage_cost / executed_notional if executed_notional > order_eps else 0.0
        )
        impact_cost_per_notional = (
            impact_cost / executed_notional if executed_notional > order_eps else 0.0
        )
        total_cost_per_notional = (
            total_cost / executed_notional if executed_notional > order_eps else 0.0
        )
        fee_cost_per_turnover = fee_cost / turnover_exec if turnover_exec > order_eps else 0.0
        slippage_cost_per_turnover = (
            slippage_cost / turnover_exec if turnover_exec > order_eps else 0.0
        )
        impact_cost_per_turnover = (
            impact_cost / turnover_exec if turnover_exec > order_eps else 0.0
        )
        total_cost_per_turnover = (
            total_cost / turnover_exec if turnover_exec > order_eps else 0.0
        )

        return {
            "turnover_target": turnover_target,
            "turnover_exec": turnover_exec,
            "turnover_gap": turnover_gap,
            "stock_turnover_target": stock_turnover_target,
            "stock_turnover_exec": stock_turnover_exec,
            "active_order_count": int(np.count_nonzero(active_order_mask)),
            "executed_order_count": int(np.count_nonzero(executed_order_mask)),
            "constraint_hit_ratio": float(constraint_report["hit_ratios"]["total"]),
            "constraint_active_order_hit_ratio": float(
                constraint_report["active_order_hit_ratios"]["total"]
            ),
            "trade_notional_target": target_notional,
            "trade_notional_exec": executed_notional,
            "cost_fee": fee_cost,
            "cost_slippage": slippage_cost,
            "cost_impact": impact_cost,
            "cost_fee_ratio": fee_cost_ratio,
            "cost_slippage_ratio": slippage_cost_ratio,
            "cost_impact_ratio": impact_cost_ratio,
            "cost_total": total_cost,
            "cost_total_ratio": total_cost_ratio,
            "cost_fee_per_notional": fee_cost_per_notional,
            "cost_slippage_per_notional": slippage_cost_per_notional,
            "cost_impact_per_notional": impact_cost_per_notional,
            "cost_total_per_notional": total_cost_per_notional,
            "cost_fee_per_turnover": fee_cost_per_turnover,
            "cost_slippage_per_turnover": slippage_cost_per_turnover,
            "cost_impact_per_turnover": impact_cost_per_turnover,
            "cost_total_per_turnover": total_cost_per_turnover,
            "cost_breakdown": {
                "fee": fee_cost,
                "slippage": slippage_cost,
                "impact": impact_cost,
                "fee_ratio": fee_cost_ratio,
                "slippage_ratio": slippage_cost_ratio,
                "impact_ratio": impact_cost_ratio,
                "total": total_cost,
                "fee_per_notional": fee_cost_per_notional,
                "slippage_per_notional": slippage_cost_per_notional,
                "impact_per_notional": impact_cost_per_notional,
                "total_per_notional": total_cost_per_notional,
                "fee_per_turnover": fee_cost_per_turnover,
                "slippage_per_turnover": slippage_cost_per_turnover,
                "impact_per_turnover": impact_cost_per_turnover,
                "total_per_turnover": total_cost_per_turnover,
                "fee_bps": fee_bps,
                "slippage_bps": slippage_bps,
                "impact_bps": impact_bps,
                "total_bps": fee_bps + slippage_bps + impact_bps,
            },
        }

    def _compute_reward(self, w_exec: np.ndarray, t: int) -> float:
        stock_return_t = self.asset_returns[t]
        return float(np.dot(w_exec[1:], stock_return_t))
