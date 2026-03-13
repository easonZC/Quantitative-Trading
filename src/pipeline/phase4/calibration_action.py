from __future__ import annotations

"""Shared calibration action builder for Phase 4 friction trials."""

import hashlib

import numpy as np


def _build_calibration_action(
    observation: dict[str, np.ndarray],
    *,
    step: int,
    profile_key: str,
    cash_bias: float,
) -> np.ndarray:
    x_adj = np.asarray(observation["x_adj"], dtype=np.float64)
    mask = np.asarray(observation["tradeable_mask"], dtype=np.float64) > 0.5
    macro = np.asarray(observation["macro"], dtype=np.float64)
    w_prev = np.asarray(observation["w_prev"], dtype=np.float64)

    profile_hash = int(hashlib.sha256(profile_key.encode("utf-8")).hexdigest()[:8], 16)
    phase = float((profile_hash % 360) * np.pi / 180.0)
    inertia = 0.12 + 0.03 * float((profile_hash >> 4) % 5)
    micro_wave = 0.06 + 0.02 * float((profile_hash >> 9) % 4)

    close_feature = x_adj[:, -1, 3]
    mean_feature = x_adj[:, :, 3].mean(axis=1)
    macro_bias = 0.0 if macro.size == 0 else float(np.clip(np.nanmean(macro), -3.0, 3.0))

    score = close_feature + 0.35 * mean_feature - inertia * w_prev[:-1]
    score = score + micro_wave * np.sin((step / 4.0) + phase)
    score = score + 0.03 * np.cos(np.arange(score.shape[0], dtype=np.float64) * 0.17 + phase)

    centered = score - float(np.nanmean(score)) if score.size > 0 else score
    scale = float(np.nanstd(centered))
    if scale > 1e-12:
        centered = centered / scale
    centered = np.clip(centered, -4.0, 4.0)

    stock_action = np.tanh(centered + 0.1 * np.sin(step / 3.0 + phase))
    stock_action = np.where(mask, stock_action, -1.0)

    cash_action = float(
        np.tanh((-0.20 * macro_bias) + (0.10 * np.cos(step / 5.0 + phase)) + cash_bias),
    )
    action = np.concatenate([stock_action, np.array([cash_action], dtype=np.float64)])
    return np.clip(action, -1.0, 1.0).astype(np.float32)
