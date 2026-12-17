"""
Tests for compute_pbo, _interpret_pbo, compute_pbo_all_strategies (pbo.py).
Pure numpy/itertools — no strategy runs.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from src.validation.pbo import compute_pbo, _interpret_pbo, compute_pbo_all_strategies


def _make_splits(
    is_sharpes: list[float],
    oos_sharpes: list[float],
    key: str = "strat_a",
) -> list[dict]:
    return [
        {
            "is_metrics":  {key: {"sharpe": is_s}},
            "oos_metrics": {key: {"sharpe": oos_s}},
        }
        for is_s, oos_s in zip(is_sharpes, oos_sharpes)
    ]


class TestComputePbo:
    def test_too_few_splits_returns_nan(self):
        splits = _make_splits([1.0, 2.0, 1.5], [0.5, 1.0, 0.8])
        result = compute_pbo(splits, "strat_a")
        assert math.isnan(result["pbo"])
        assert result["n_splits"] == 3

    def test_output_keys_present(self):
        splits = _make_splits([1.0, 2.0, 1.5, 0.8], [0.9, 1.5, 0.6, 0.4])
        result = compute_pbo(splits, "strat_a")
        for key in ("pbo", "omega", "n_combinations", "n_splits", "interpretation"):
            assert key in result

    def test_n_combinations_c4_2(self):
        """C(4, 2) = 6."""
        splits = _make_splits([1.0, 2.0, 1.5, 0.8], [0.9, 1.5, 0.6, 0.4])
        result = compute_pbo(splits, "strat_a")
        assert result["n_combinations"] == 6
        assert result["n_splits"] == 4

    def test_n_combinations_c6_3(self):
        """C(6, 3) = 20."""
        splits = _make_splits(
            [1.0, 2.0, 1.5, 0.8, 1.2, 0.9],
            [0.9, 1.5, 0.6, 0.4, 1.0, 0.7],
        )
        result = compute_pbo(splits, "strat_a")
        assert result["n_combinations"] == 20

    def test_pbo_in_unit_interval(self):
        splits = _make_splits([1.0, 2.0, 1.5, 0.8], [0.9, 1.5, 0.6, 0.4])
        result = compute_pbo(splits, "strat_a")
        assert 0.0 <= result["pbo"] <= 1.0

    def test_omega_length_matches_combinations(self):
        splits = _make_splits([1.0, 2.0, 1.5, 0.8], [0.9, 1.5, 0.6, 0.4])
        result = compute_pbo(splits, "strat_a")
        assert len(result["omega"]) == result["n_combinations"]

    def test_perfect_edge_gives_low_pbo(self):
        """IS winner is always also OOS winner → omega ≥ 0.5 always → PBO near 0."""
        splits = _make_splits(
            [3.0, 2.0, 1.5, 0.5],
            [3.0, 2.0, 1.5, 0.5],
        )
        result = compute_pbo(splits, "strat_a")
        assert result["pbo"] < 0.5

    def test_pure_overfitting_gives_high_pbo(self):
        """IS and OOS rankings exactly inverted over 6 splits → PBO > 0.5.
        IS leader (rank 0) scores worst OOS in every combination.
        """
        splits = _make_splits(
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        )
        result = compute_pbo(splits, "strat_a")
        assert result["pbo"] > 0.5

    def test_interpretation_is_string(self):
        splits = _make_splits([1.0, 2.0, 1.5, 0.8], [0.9, 1.5, 0.6, 0.4])
        result = compute_pbo(splits, "strat_a")
        assert isinstance(result["interpretation"], str)
        assert len(result["interpretation"]) > 0


class TestInterpretPbo:
    @pytest.mark.parametrize("val,expected_fragment", [
        (float("nan"), "Nicht"),
        (0.05,         "Sehr"),
        (0.09,         "Sehr"),
        (0.15,         "Gering"),
        (0.24,         "Gering"),
        (0.35,         "Moderat"),
        (0.49,         "Moderat"),
        (0.60,         "ht"),     # "Erhöhtes" contains "ht"
        (0.74,         "ht"),
        (0.80,         "Hohe"),
        (0.99,         "Hohe"),
    ])
    def test_thresholds(self, val: float, expected_fragment: str):
        text = _interpret_pbo(val)
        assert expected_fragment in text, f"Expected '{expected_fragment}' in '{text}' for pbo={val}"

    def test_boundary_0_is_very_low(self):
        assert "Sehr" in _interpret_pbo(0.0)

    def test_boundary_1_is_high(self):
        result = _interpret_pbo(1.0)
        assert "Hohe" in result


class TestComputePboAllStrategies:
    def test_empty_returns_empty(self):
        assert compute_pbo_all_strategies([]) == {}

    def test_single_strategy_matches_direct_call(self):
        splits = _make_splits([1.0, 2.0, 1.5, 0.8], [0.9, 1.5, 0.6, 0.4])
        all_result = compute_pbo_all_strategies(splits)
        direct     = compute_pbo(splits, "strat_a")
        assert all_result["strat_a"]["pbo"] == pytest.approx(direct["pbo"])

    def test_multi_strategy_keys(self):
        splits = [
            {"is_metrics":  {"a": {"sharpe": 1.0}, "b": {"sharpe": 2.0}},
             "oos_metrics": {"a": {"sharpe": 0.9}, "b": {"sharpe": 1.5}}},
            {"is_metrics":  {"a": {"sharpe": 1.5}, "b": {"sharpe": 1.0}},
             "oos_metrics": {"a": {"sharpe": 0.7}, "b": {"sharpe": 0.8}}},
            {"is_metrics":  {"a": {"sharpe": 0.8}, "b": {"sharpe": 1.2}},
             "oos_metrics": {"a": {"sharpe": 1.0}, "b": {"sharpe": 1.0}}},
            {"is_metrics":  {"a": {"sharpe": 1.2}, "b": {"sharpe": 0.9}},
             "oos_metrics": {"a": {"sharpe": 0.5}, "b": {"sharpe": 0.6}}},
        ]
        result = compute_pbo_all_strategies(splits)
        assert set(result.keys()) == {"a", "b"}
        assert "pbo" in result["a"]
        assert "pbo" in result["b"]

    def test_sorted_keys(self):
        """Keys returned in sorted order."""
        splits = [
            {"is_metrics":  {"z": {"sharpe": 1.0}, "a": {"sharpe": 2.0}},
             "oos_metrics": {"z": {"sharpe": 0.9}, "a": {"sharpe": 1.5}}},
        ] * 4
        result = compute_pbo_all_strategies(splits)
        assert list(result.keys()) == sorted(result.keys())
