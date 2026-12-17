"""
Tests for _deflated_sharpe_ratio and _pareto_utility (optimizer.py).
Pure-function tests — no strategy run needed.
"""
from __future__ import annotations

import math
import pytest

from src.validation.optimizer import _deflated_sharpe_ratio, _pareto_utility


class TestDeflatedSharpeRatio:
    def test_invalid_n_is_days(self):
        assert math.isnan(_deflated_sharpe_ratio(1.5, 1, 100))

    def test_invalid_n_trials(self):
        assert math.isnan(_deflated_sharpe_ratio(1.5, 252, 1))

    def test_nan_sharpe(self):
        assert math.isnan(_deflated_sharpe_ratio(float("nan"), 252, 100))

    def test_inf_sharpe(self):
        assert math.isnan(_deflated_sharpe_ratio(float("inf"), 252, 100))

    def test_result_in_unit_interval(self):
        dsr = _deflated_sharpe_ratio(1.5, 252, 100)
        assert 0.0 <= dsr <= 1.0

    def test_higher_sharpe_gives_higher_dsr(self):
        dsr_low  = _deflated_sharpe_ratio(0.5, 252, 100)
        dsr_high = _deflated_sharpe_ratio(3.0, 252, 100)
        assert dsr_high > dsr_low

    def test_more_trials_lowers_dsr(self):
        """More trials = more multiple testing inflation → harder to beat H0."""
        dsr_few  = _deflated_sharpe_ratio(2.0, 252, 10)
        dsr_many = _deflated_sharpe_ratio(2.0, 252, 1000)
        assert dsr_few > dsr_many

    def test_very_high_sharpe_dsr_near_one(self):
        dsr = _deflated_sharpe_ratio(10.0, 252, 10)
        assert dsr > 0.99

    def test_near_zero_sharpe_with_many_trials_dsr_near_zero(self):
        dsr = _deflated_sharpe_ratio(0.01, 252, 1000)
        assert dsr < 0.1

    def test_negative_sharpe_dsr_near_zero(self):
        dsr = _deflated_sharpe_ratio(-1.0, 252, 100)
        assert 0.0 <= dsr <= 1.0
        assert dsr < 0.1

    def test_longer_is_window_raises_dsr(self):
        """More IS days → lower SE → higher DSR when sharpe > e_max.
        Use n_trials=2 so e_max ≈ 0.5 and sharpe=1.5 clearly exceeds it.
        """
        dsr_short = _deflated_sharpe_ratio(1.5, 63, 2)
        dsr_long  = _deflated_sharpe_ratio(1.5, 504, 2)
        assert dsr_long > dsr_short


class TestParetoUtility:
    def test_best_sharpe_returns_sharpe(self):
        assert _pareto_utility(2.5, 10.0, "best_sharpe") == 2.5

    def test_best_sharpe_ignores_drawdown(self):
        u1 = _pareto_utility(2.5, 50.0, "best_sharpe")
        u2 = _pareto_utility(2.5, 10.0, "best_sharpe")
        assert u1 == u2

    def test_min_dd_positive_sharpe(self):
        assert _pareto_utility(1.0, 15.0, "min_dd") == pytest.approx(-15.0)

    def test_min_dd_negative_sharpe_returns_neg_inf(self):
        assert _pareto_utility(-0.5, 10.0, "min_dd") == float("-inf")

    def test_min_dd_zero_sharpe_returns_neg_inf(self):
        assert _pareto_utility(0.0, 10.0, "min_dd") == float("-inf")

    def test_best_calmar_formula(self):
        result   = _pareto_utility(2.0, 20.0, "best_calmar")
        expected = 2.0 / (1.0 + 20.0 / 100.0)
        assert result == pytest.approx(expected)

    def test_best_calmar_zero_drawdown(self):
        assert _pareto_utility(2.0, 0.0, "best_calmar") == pytest.approx(2.0)

    def test_best_calmar_negative_sharpe_returns_neg_inf(self):
        assert _pareto_utility(-1.0, 10.0, "best_calmar") == float("-inf")

    def test_best_calmar_zero_sharpe_returns_neg_inf(self):
        assert _pareto_utility(0.0, 10.0, "best_calmar") == float("-inf")

    def test_unknown_mode_defaults_to_calmar(self):
        """Unknown mode falls through to best_calmar branch."""
        result   = _pareto_utility(2.0, 20.0, "nonexistent_mode")
        expected = _pareto_utility(2.0, 20.0, "best_calmar")
        assert result == pytest.approx(expected)

    def test_higher_dd_lowers_calmar_score(self):
        u_low_dd  = _pareto_utility(2.0, 10.0, "best_calmar")
        u_high_dd = _pareto_utility(2.0, 50.0, "best_calmar")
        assert u_low_dd > u_high_dd
