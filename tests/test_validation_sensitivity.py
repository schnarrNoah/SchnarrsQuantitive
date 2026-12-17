"""
Tests for standalone sensitivity functions and threshold constants (sensitivity.py).
Does NOT test SensitivityAnalyzer / SensitivityRefiner class internals —
those require a live strategy + OHLCV data.
"""
from __future__ import annotations

import pytest

from src.validation.sensitivity import (
    CLIFF_THRESHOLD,
    IRRELEVANT_THRESHOLD,
    SENSITIVE_THRESHOLD,
    STABLE_THRESHOLD,
    interpret_sensitivity,
    stable_zone,
)


class TestThresholdConstants:
    def test_stable_threshold_value(self):
        assert STABLE_THRESHOLD == pytest.approx(0.20)

    def test_irrelevant_threshold_value(self):
        assert IRRELEVANT_THRESHOLD == pytest.approx(0.10)

    def test_cliff_threshold_value(self):
        assert CLIFF_THRESHOLD == pytest.approx(0.50)

    def test_sensitive_threshold_value(self):
        assert SENSITIVE_THRESHOLD == pytest.approx(0.40)

    def test_ordering(self):
        assert IRRELEVANT_THRESHOLD < STABLE_THRESHOLD < SENSITIVE_THRESHOLD < CLIFF_THRESHOLD


def _param_result(
    base_val: float,
    sharpes: dict,
    low: float = 0.7,
    high: float = 1.3,
    dtype: str = "float",
) -> dict:
    """Minimal param_result dict matching the shape produced by SensitivityAnalyzer."""
    return {
        "results":    {d: {"sharpe": s} for d, s in sharpes.items()},
        "base_value": base_val,
        "dtype":      dtype,
        "low":        low,
        "high":       high,
    }


class TestStableZone:
    def test_flat_sharpe_returns_original_bounds(self):
        sharpes = {-0.3: 1.5, -0.2: 1.5, -0.1: 1.5, 0.0: 1.5, 0.1: 1.5, 0.2: 1.5, 0.3: 1.5}
        lo, hi = stable_zone(_param_result(1.0, sharpes, low=0.7, high=1.3))
        assert lo == pytest.approx(0.7)
        assert hi == pytest.approx(1.3)

    def test_cliff_on_upper_side_tightens_high(self):
        """Sharp drop at delta=+0.20 → upper_bound shrinks below high=1.3."""
        sharpes = {
            -0.3: 1.9, -0.2: 1.95, -0.1: 1.98, 0.0: 2.0,
            0.1: 1.9, 0.2: 0.5, 0.3: 0.3,
        }
        _, hi = stable_zone(_param_result(1.0, sharpes, low=0.7, high=1.3))
        assert hi is not None
        assert hi < 1.3

    def test_cliff_on_lower_side_tightens_low(self):
        sharpes = {
            -0.3: 0.3, -0.2: 0.5, -0.1: 1.9, 0.0: 2.0,
            0.1: 1.9, 0.2: 1.95, 0.3: 1.98,
        }
        lo, _ = stable_zone(_param_result(1.0, sharpes, low=0.7, high=1.3))
        assert lo is not None
        assert lo > 0.7

    def test_categorical_returns_low_high_unchanged(self):
        result = _param_result(1.0, {}, dtype="categorical", low=None, high=None)
        lo, hi = stable_zone(result)
        assert lo is None
        assert hi is None

    def test_missing_base_result_returns_bounds(self):
        """If neither key 0 nor 0.0 exists, base_sh is None → fallback to bounds."""
        result = {
            "results":    {0.1: {"sharpe": 1.5}},
            "base_value": 1.0,
            "dtype":      "float",
            "low":        0.7,
            "high":       1.3,
        }
        lo, hi = stable_zone(result)
        assert lo == pytest.approx(0.7)
        assert hi == pytest.approx(1.3)


class TestInterpretSensitivity:
    def test_irrelevant_label(self):
        """< 10% variance → IRRELEVANT."""
        sharpes = {-0.3: 2.01, -0.2: 2.0, -0.1: 2.0, 0.0: 2.0, 0.1: 2.0, 0.2: 2.01, 0.3: 2.0}
        out = interpret_sensitivity("p", _param_result(1.0, sharpes))
        assert out["label"] == "IRRELEVANT"

    def test_robust_label(self):
        """10–20% variance, no cliff → ROBUST."""
        base_sh = 2.0
        sharpes = {-0.3: 1.75, -0.2: 1.80, -0.1: 1.90, 0.0: base_sh,
                   0.1: 1.90, 0.2: 1.80, 0.3: 1.75}
        out = interpret_sensitivity("p", _param_result(1.0, sharpes))
        assert out["label"] == "ROBUST"

    def test_cliff_edge_positive(self):
        """Cliff only on upper side → CLIFF-EDGE +."""
        sharpes = {-0.3: 1.9, -0.2: 1.95, -0.1: 1.98, 0.0: 2.0,
                   0.1: 1.9, 0.2: 0.5, 0.3: 0.2}
        out = interpret_sensitivity("p", _param_result(1.0, sharpes))
        assert "CLIFF" in out["label"]

    def test_cliff_edge_negative(self):
        """Cliff only on lower side → CLIFF-EDGE −."""
        sharpes = {-0.3: 0.2, -0.2: 0.5, -0.1: 1.9, 0.0: 2.0,
                   0.1: 1.95, 0.2: 1.98, 0.3: 1.9}
        out = interpret_sensitivity("p", _param_result(1.0, sharpes))
        assert "CLIFF" in out["label"]

    def test_schmales_fenster_both_sides(self):
        """Cliff both sides → SCHMALES FENSTER."""
        sharpes = {-0.3: 0.2, -0.2: 0.5, -0.1: 1.5, 0.0: 2.0,
                   0.1: 1.5, 0.2: 0.5, 0.3: 0.2}
        out = interpret_sensitivity("p", _param_result(1.0, sharpes))
        assert "FENSTER" in out["label"]

    def test_sensitiv_label(self):
        """~35% variance, no cliff → SENSITIV."""
        sharpes = {-0.3: 1.3, -0.2: 1.4, -0.1: 1.6, 0.0: 2.0,
                   0.1: 1.6, 0.2: 1.4, 0.3: 1.3}
        out = interpret_sensitivity("p", _param_result(1.0, sharpes))
        assert out["label"] == "SENSITIV"

    def test_categorical_optimal(self):
        result = {
            "results":    {"fast": {"sharpe": 2.0}, "slow": {"sharpe": 1.5}},
            "base_value": "fast",
            "dtype":      "categorical",
            "low":        None,
            "high":       None,
        }
        out = interpret_sensitivity("style", result)
        assert out["label"] == "OPTIMAL"

    def test_categorical_suboptimal(self):
        result = {
            "results":    {"fast": {"sharpe": 2.0}, "slow": {"sharpe": 1.5}},
            "base_value": "slow",
            "dtype":      "categorical",
            "low":        None,
            "high":       None,
        }
        out = interpret_sensitivity("style", result)
        assert out["label"] == "SUBOPTIMAL"

    def test_output_has_required_keys(self):
        sharpes = {-0.3: 1.9, -0.2: 1.95, -0.1: 1.98, 0.0: 2.0,
                   0.1: 1.9, 0.2: 1.85, 0.3: 1.8}
        out = interpret_sensitivity("p", _param_result(1.0, sharpes))
        assert "label" in out
        assert "color" in out
        assert "text" in out

    def test_no_data_on_missing_base_sharpe(self):
        """No base result → KEINE DATEN."""
        result = {
            "results":    {0.1: {"sharpe": 1.5}, 0.2: {"sharpe": 1.3}},
            "base_value": 1.0,
            "dtype":      "float",
            "low":        0.7,
            "high":       1.3,
        }
        out = interpret_sensitivity("p", result)
        assert "DATEN" in out["label"]
