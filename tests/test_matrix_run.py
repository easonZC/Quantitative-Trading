from __future__ import annotations

from src.train import build_matrix_trial_grid, build_matrix_variants


def test_matrix_variants_cover_3x3x2_space() -> None:
    variants = build_matrix_variants()
    signatures = {variant.signature for variant in variants}
    assert len(variants) == 18
    assert len(signatures) == 18


def test_matrix_trial_grid_expands_seed_and_temperature_axes() -> None:
    variants = build_matrix_variants()
    grid = build_matrix_trial_grid(
        variants,
        seeds=[1, 2],
        logit_scales=[1.0, 5.0, 15.0],
        cash_scales=[1.0, 3.0],
    )
    assert len(grid) == 18 * 2 * 3 * 2
