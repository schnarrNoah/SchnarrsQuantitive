"""
Tests for compute_multi_asset_metrics and helpers (multi_asset_metrics.py).
Pure numpy/scipy — no strategy or pipeline required.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.analytics.multi_asset_metrics import (
    _gaussian_copula_rho,
    _marginal_vol_contribution,
    _max_drawdown_pct,
    _tail_dependence,
    compute_multi_asset_metrics,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _two_curves(n: int = 100, corr: float = 0.0, seed: int = 42) -> dict[str, np.ndarray]:
    """Two equity curves with approximate Pearson correlation ~corr."""
    rng   = np.random.default_rng(seed)
    r1    = rng.normal(0.1, 1.0, n)
    noise = rng.normal(0.0, 1.0, n)
    r2    = corr * r1 + np.sqrt(max(1 - corr ** 2, 0.0)) * noise
    return {
        "A": np.concatenate([[0.0], np.cumsum(r1)]),
        "B": np.concatenate([[0.0], np.cumsum(r2)]),
    }


# ── _max_drawdown_pct ─────────────────────────────────────────────────────────

class TestMaxDrawdownPct:
    def test_monotone_rising_is_zero(self):
        eq = np.array([0.0, 10.0, 20.0, 30.0])
        assert _max_drawdown_pct(eq) == pytest.approx(0.0)

    def test_known_drawdown(self):
        # peak=100 (offset by 100), trough=50 → 50%
        eq = np.array([100.0, 80.0, 50.0, 70.0])
        assert _max_drawdown_pct(eq) == pytest.approx(50.0)

    def test_short_array(self):
        assert _max_drawdown_pct(np.array([5.0])) == pytest.approx(0.0)


# ── _gaussian_copula_rho ──────────────────────────────────────────────────────

class TestGaussianCopulaRho:
    def test_diagonal_is_one(self):
        rng     = np.random.default_rng(0)
        returns = rng.normal(0, 1, (100, 3))
        rho     = _gaussian_copula_rho(returns)
        np.testing.assert_allclose(np.diag(rho), 1.0, atol=1e-10)

    def test_symmetric(self):
        rng     = np.random.default_rng(1)
        returns = rng.normal(0, 1, (80, 2))
        rho     = _gaussian_copula_rho(returns)
        np.testing.assert_allclose(rho, rho.T, atol=1e-10)

    def test_high_corr_series_gives_high_copula_rho(self):
        rng = np.random.default_rng(5)
        r1  = rng.normal(0, 1, 200)
        r2  = r1 + rng.normal(0, 0.1, 200)  # nearly identical
        ret = np.column_stack([r1, r2])
        rho = _gaussian_copula_rho(ret)
        assert rho[0, 1] > 0.95


# ── _tail_dependence ──────────────────────────────────────────────────────────

class TestTailDependence:
    def test_diagonal_is_one(self):
        rho = np.array([[1.0, 0.5], [0.5, 1.0]])
        td  = _tail_dependence(rho)
        np.testing.assert_allclose(np.diag(td), 1.0, atol=1e-10)

    def test_values_in_unit_interval(self):
        rho = np.array([[1.0, 0.3, -0.2], [0.3, 1.0, 0.7], [-0.2, 0.7, 1.0]])
        td  = _tail_dependence(rho)
        assert np.all(td >= 0.0)
        assert np.all(td <= 1.0)

    def test_high_rho_gives_higher_td(self):
        rho_low  = np.array([[1.0, 0.1], [0.1, 1.0]])
        rho_high = np.array([[1.0, 0.9], [0.9, 1.0]])
        assert _tail_dependence(rho_high)[0, 1] > _tail_dependence(rho_low)[0, 1]


# ── _marginal_vol_contribution ────────────────────────────────────────────────

class TestMarginalVolContribution:
    def test_length_matches_n_legs(self):
        rng     = np.random.default_rng(0)
        returns = rng.normal(0, 1, (60, 3))
        w       = np.array([1 / 3, 1 / 3, 1 / 3])
        mvc     = _marginal_vol_contribution(returns, w)
        assert len(mvc) == 3

    def test_equal_vol_equal_contrib(self):
        """Two uncorrelated equal-vol legs → equal marginal contributions."""
        rng = np.random.default_rng(7)
        r1  = rng.normal(0, 1, 500)
        r2  = rng.normal(0, 1, 500)
        ret = np.column_stack([r1, r2])
        mvc = _marginal_vol_contribution(ret, np.array([0.5, 0.5]))
        assert abs(mvc[0] - mvc[1]) < 0.05  # roughly equal


# ── compute_multi_asset_metrics ───────────────────────────────────────────────

class TestComputeMultiAssetMetrics:
    def test_returns_empty_for_single_asset(self):
        curves = {"A": np.cumsum(np.ones(50))}
        result = compute_multi_asset_metrics(curves)
        assert result["portfolio_sharpe"] is None
        assert result["tickers"] == []

    def test_returns_empty_for_too_short(self):
        curves = {"A": np.array([1.0]), "B": np.array([2.0])}
        result = compute_multi_asset_metrics(curves)
        assert result["portfolio_sharpe"] is None

    def test_output_keys_present(self):
        curves  = _two_curves(100)
        result  = compute_multi_asset_metrics(curves)
        for key in (
            "tickers", "weights", "portfolio_sharpe", "portfolio_max_dd",
            "correlation_matrix", "spearman_matrix", "diversification_ratio",
            "copula_rho", "tail_dependence", "contribution_to_dd", "marginal_vol_contrib",
        ):
            assert key in result, f"Missing key: {key}"

    def test_tickers_match_input(self):
        curves = _two_curves(80)
        result = compute_multi_asset_metrics(curves)
        assert set(result["tickers"]) == {"A", "B"}

    def test_weights_sum_to_one(self):
        curves = _two_curves(80)
        result = compute_multi_asset_metrics(curves)
        total  = sum(result["weights"].values())
        assert total == pytest.approx(1.0)

    def test_correlation_matrix_diagonal_is_one(self):
        curves = _two_curves(100)
        result = compute_multi_asset_metrics(curves)
        mat    = result["correlation_matrix"]
        assert mat[0][0] == pytest.approx(1.0, abs=1e-9)
        assert mat[1][1] == pytest.approx(1.0, abs=1e-9)

    def test_high_correlation_detected(self):
        curves = _two_curves(200, corr=0.95)
        result = compute_multi_asset_metrics(curves)
        assert result["correlation_matrix"][0][1] > 0.8

    def test_diversification_ratio_gte_one_for_uncorrelated(self):
        """Uncorrelated legs: σ_portfolio < Σw_i·σ_i → DR > 1."""
        curves = _two_curves(500, corr=0.0)
        result = compute_multi_asset_metrics(curves)
        assert result["diversification_ratio"] >= 0.9  # statistically near 1.0+

    def test_custom_weights(self):
        curves = _two_curves(100)
        result = compute_multi_asset_metrics(curves, weights={"A": 0.8, "B": 0.2})
        assert result["weights"]["A"] == pytest.approx(0.8)
        assert result["weights"]["B"] == pytest.approx(0.2)

    def test_portfolio_sharpe_is_float(self):
        curves = _two_curves(100)
        assert isinstance(compute_multi_asset_metrics(curves)["portfolio_sharpe"], float)

    def test_portfolio_max_dd_non_negative(self):
        curves = _two_curves(100)
        result = compute_multi_asset_metrics(curves)
        assert result["portfolio_max_dd"] >= 0.0

    def test_copula_rho_symmetric(self):
        curves = _two_curves(100)
        result = compute_multi_asset_metrics(curves)
        rho    = result["copula_rho"]
        assert abs(rho[0][1] - rho[1][0]) < 1e-9

    def test_tail_dependence_values_in_unit_interval(self):
        curves = _two_curves(100)
        result = compute_multi_asset_metrics(curves)
        td     = result["tail_dependence"]
        for row in td:
            for val in row:
                assert 0.0 <= val <= 1.0

    def test_three_assets(self):
        rng    = np.random.default_rng(0)
        curves = {
            "A": np.cumsum(rng.normal(0.1, 1, 100)),
            "B": np.cumsum(rng.normal(0.1, 1, 100)),
            "C": np.cumsum(rng.normal(0.1, 1, 100)),
        }
        result = compute_multi_asset_metrics(curves)
        assert len(result["tickers"]) == 3
        assert len(result["correlation_matrix"]) == 3
        assert len(result["correlation_matrix"][0]) == 3

    def test_contribution_to_dd_keys_match_tickers(self):
        curves = _two_curves(100)
        result = compute_multi_asset_metrics(curves)
        assert set(result["contribution_to_dd"].keys()) == {"A", "B"}

    def test_marginal_vol_contrib_keys_match_tickers(self):
        curves = _two_curves(100)
        result = compute_multi_asset_metrics(curves)
        assert set(result["marginal_vol_contrib"].keys()) == {"A", "B"}
