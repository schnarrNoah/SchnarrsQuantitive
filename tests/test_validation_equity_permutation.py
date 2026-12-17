"""
Tests for EquityPermutationTest (equity_permutation.py).
Pure numpy — no src.core imports in the module under test.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.validation.equity_permutation import EquityPermutationTest


class TestStaticHelpers:
    def test_max_drawdown_monotone_rising(self):
        equity = np.array([100.0, 105.0, 110.0, 115.0, 120.0])
        assert EquityPermutationTest._max_drawdown(equity) == pytest.approx(0.0)

    def test_max_drawdown_monotone_falling(self):
        equity = np.array([100.0, 90.0, 80.0, 50.0])
        # peak stays 100, trough 50 → (100-50)/100 = 50%
        assert EquityPermutationTest._max_drawdown(equity) == pytest.approx(50.0)

    def test_max_drawdown_v_shape(self):
        equity = np.array([100.0, 80.0, 120.0])
        # peak=100, trough=80 → 20%
        assert EquityPermutationTest._max_drawdown(equity) == pytest.approx(20.0)

    def test_max_drawdown_non_negative(self):
        rng = np.random.default_rng(0)
        equity = np.cumsum(rng.normal(0, 10, 100)) + 1000.0
        assert EquityPermutationTest._max_drawdown(equity) >= 0.0

    def test_calmar_no_drawdown_positive_return_is_inf(self):
        equity = np.array([100.0, 110.0, 120.0])
        assert EquityPermutationTest._calmar(equity, initial_balance=100.0) == float("inf")

    def test_calmar_with_known_values(self):
        equity = np.array([100.0, 80.0, 110.0])
        # total_ret = 10%, max_dd = 20% → calmar = 0.5
        assert EquityPermutationTest._calmar(equity, initial_balance=100.0) == pytest.approx(0.5)

    def test_calmar_flat_equity(self):
        equity = np.array([100.0, 100.0, 100.0])
        assert EquityPermutationTest._calmar(equity, initial_balance=100.0) == 0.0

    def test_gain_to_pain_all_gains(self):
        pnl = np.array([100.0, 50.0, 80.0])
        assert EquityPermutationTest._gain_to_pain(pnl) == float("inf")

    def test_gain_to_pain_all_losses(self):
        pnl = np.array([-10.0, -20.0, -5.0])
        assert EquityPermutationTest._gain_to_pain(pnl) == 0.0

    def test_gain_to_pain_known_ratio(self):
        pnl = np.array([100.0, -50.0, 50.0])
        # gains=150, losses=50 → 3.0
        assert EquityPermutationTest._gain_to_pain(pnl) == pytest.approx(3.0)

    def test_gain_to_pain_all_zeros(self):
        pnl = np.zeros(5)
        assert EquityPermutationTest._gain_to_pain(pnl) == 0.0


class TestRun:
    def test_too_few_days_returns_na(self):
        pnl = np.ones(19) * 10.0
        result = EquityPermutationTest(pnl).run()
        assert result["verdict"] == "NA"
        assert result["n_days"] == 19

    def test_exactly_20_days_runs(self):
        pnl = np.ones(20) * 10.0
        result = EquityPermutationTest(pnl, n_simulations=100).run()
        assert result.get("verdict") in ("PASS", "WARN", "FAIL")

    def test_output_keys_present(self):
        pnl = np.random.default_rng(42).normal(10.0, 5.0, 100)
        result = EquityPermutationTest(pnl, n_simulations=200).run()
        for key in (
            "p_calmar", "p_maxdd", "p_gtp", "p_combined",
            "verdict", "real_equity",
            "p05", "p25", "p75", "p95",
            "n_days", "n_simulations",
        ):
            assert key in result

    def test_p_values_in_unit_interval(self):
        pnl = np.random.default_rng(7).normal(5.0, 3.0, 60)
        result = EquityPermutationTest(pnl, n_simulations=300).run()
        for key in ("p_calmar", "p_maxdd", "p_gtp", "p_combined"):
            assert 0.0 <= result[key] <= 1.0

    def test_p_combined_equals_max_of_three(self):
        pnl = np.random.default_rng(7).normal(5.0, 3.0, 60)
        result = EquityPermutationTest(pnl, n_simulations=200).run()
        assert result["p_combined"] == pytest.approx(
            max(result["p_calmar"], result["p_maxdd"], result["p_gtp"])
        )

    def test_verdict_consistent_with_p_combined(self):
        pnl = np.random.default_rng(99).normal(5.0, 3.0, 60)
        result = EquityPermutationTest(pnl, n_simulations=300).run()
        p = result["p_combined"]
        if p < 0.05:
            assert result["verdict"] == "PASS"
        elif p < 0.10:
            assert result["verdict"] == "WARN"
        else:
            assert result["verdict"] == "FAIL"

    def test_strongly_profitable_strategy_passes(self):
        """High mean / low noise → genuinely better than Gaussian random walks → PASS."""
        rng = np.random.default_rng(42)
        pnl = rng.normal(200.0, 5.0, 100)   # signal >> noise
        result = EquityPermutationTest(pnl, n_simulations=1000).run()
        assert result["verdict"] == "PASS"

    def test_band_shapes_match_n_days(self):
        n = 50
        pnl = np.random.default_rng(1).normal(5.0, 3.0, n)
        result = EquityPermutationTest(pnl, n_simulations=100).run()
        assert len(result["real_equity"]) == n
        assert len(result["p05"])         == n
        assert len(result["p95"])         == n

    def test_n_simulations_reported_correctly(self):
        pnl = np.ones(30) * 5.0
        result = EquityPermutationTest(pnl, n_simulations=123).run()
        assert result["n_simulations"] == 123
