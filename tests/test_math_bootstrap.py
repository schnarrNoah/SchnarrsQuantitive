"""Moving-Block-Bootstrap — Kalibrierung und Randfälle."""
from __future__ import annotations

import numpy as np


def test_zero_mean_noise_is_not_significant():
    rng = np.random.default_rng(100)
    values = rng.normal(0.0, 1.0, size=500)
    from src.core.math.bootstrap import block_bootstrap_mean_test
    result = block_bootstrap_mean_test(values, block_length=5, seed=42)
    assert result.p_value > 0.05
    assert result.ci_low <= result.mean <= result.ci_high


def test_strong_shift_is_significant():
    rng = np.random.default_rng(7)
    values = rng.normal(1.0, 0.1, size=200)
    from src.core.math.bootstrap import block_bootstrap_mean_test
    result = block_bootstrap_mean_test(values, block_length=5, seed=42)
    assert result.p_value < 0.01
    assert result.mean > 0.9


def test_short_input_returns_degenerate_result():
    from src.core.math.bootstrap import block_bootstrap_mean_test
    result = block_bootstrap_mean_test([0.1, 0.2, 0.3], block_length=5, seed=42)
    assert result.p_value == 1.0
    assert result.n_resamples == 0


def test_nan_values_are_dropped():
    values = [0.5] * 50 + [float("nan")] * 5
    from src.core.math.bootstrap import block_bootstrap_mean_test
    result = block_bootstrap_mean_test(values, block_length=3, seed=42)
    assert abs(result.mean - 0.5) < 1e-9


def test_seed_makes_result_deterministic():
    rng = np.random.default_rng(3)
    values = rng.normal(0.01, 0.5, size=300)
    from src.core.math.bootstrap import block_bootstrap_mean_test
    a = block_bootstrap_mean_test(values, block_length=10, seed=1)
    b = block_bootstrap_mean_test(values, block_length=10, seed=1)
    assert a.p_value == b.p_value and a.ci_low == b.ci_low


def test_block_length_longer_than_series_is_clamped():
    rng = np.random.default_rng(5)
    values = rng.normal(0.0, 1.0, size=30)
    from src.core.math.bootstrap import block_bootstrap_mean_test
    result = block_bootstrap_mean_test(values, block_length=100, seed=42)
    assert 0.0 <= result.p_value <= 1.0
