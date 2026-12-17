"""
Tests for MonteCarloValidator (montecarlo.py).
Does NOT test run_regime_mc (requires RegimeValidator + real OHLCV data).
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from src.validation.montecarlo import MonteCarloValidator


def _log(pnl: list[float], cost_notional: list[float] | None = None) -> pl.DataFrame:
    data: dict = {"pnl": pnl}
    if cost_notional is not None:
        data["cost_notional"] = cost_notional
    return pl.DataFrame(data)


_GOOD_PNL = [50.0, 30.0, -10.0, 60.0, 20.0, 40.0, 10.0, 50.0, 30.0, -5.0]

_SHARED_KEYS = {
    "real_equity", "p05", "p25", "p75", "p95",
    "best_trail", "worst_trail",
    "density", "density_bins",
    "ruin_probability", "percentile_rank",
    "n_trades", "n_simulations",
}


class TestPermutationMode:
    def test_output_keys(self):
        mc = MonteCarloValidator(_log(_GOOD_PNL), 10_000, n_simulations=100)
        assert _SHARED_KEYS <= set(mc.run().keys())

    def test_ruin_probability_in_range(self):
        mc = MonteCarloValidator(_log(_GOOD_PNL), 10_000, n_simulations=100)
        assert 0.0 <= mc.run()["ruin_probability"] <= 1.0

    def test_percentile_rank_in_range(self):
        mc = MonteCarloValidator(_log(_GOOD_PNL), 10_000, n_simulations=100)
        assert 0.0 <= mc.run()["percentile_rank"] <= 100.0

    def test_n_trades_matches(self):
        mc = MonteCarloValidator(_log(_GOOD_PNL), 10_000, n_simulations=100)
        assert mc.run()["n_trades"] == len(_GOOD_PNL)

    def test_band_shapes_match_n_trades(self):
        n  = len(_GOOD_PNL)
        mc = MonteCarloValidator(_log(_GOOD_PNL), 10_000, n_simulations=50)
        r  = mc.run()
        for key in ("p05", "p25", "p75", "p95", "real_equity"):
            assert len(r[key]) == n

    def test_percentile_bands_ordered(self):
        mc = MonteCarloValidator(_log(_GOOD_PNL * 5), 10_000, n_simulations=200)
        r  = mc.run()
        np.testing.assert_array_less(r["p05"], r["p25"] + 1e-10)
        np.testing.assert_array_less(r["p25"], r["p75"] + 1e-10)
        np.testing.assert_array_less(r["p75"], r["p95"] + 1e-10)


class TestResampleMode:
    def test_output_keys(self):
        mc = MonteCarloValidator(_log(_GOOD_PNL), 10_000,
                                 n_simulations=100, mode="resample")
        assert _SHARED_KEYS <= set(mc.run().keys())

    def test_ruin_in_range(self):
        mc = MonteCarloValidator(_log(_GOOD_PNL), 10_000,
                                 n_simulations=100, mode="resample")
        assert 0.0 <= mc.run()["ruin_probability"] <= 1.0

    def test_n_simulations_reported(self):
        mc = MonteCarloValidator(_log(_GOOD_PNL), 10_000,
                                 n_simulations=77, mode="resample")
        assert mc.run()["n_simulations"] == 77


class TestBlockBootstrapMode:
    def test_output_keys(self):
        mc = MonteCarloValidator(_log(_GOOD_PNL * 3), 10_000,
                                 n_simulations=50, mode="block_bootstrap")
        assert _SHARED_KEYS <= set(mc.run().keys())

    def test_explicit_block_length(self):
        mc = MonteCarloValidator(_log(_GOOD_PNL * 3), 10_000,
                                 n_simulations=50, mode="block_bootstrap",
                                 block_length=3)
        assert mc.run()["n_trades"] == len(_GOOD_PNL) * 3

    def test_small_log_falls_back_to_resample(self):
        """block_length ≥ n_trades → fallback to resample (still returns valid keys)."""
        small = [10.0, 20.0, 5.0, 15.0, 8.0, 12.0]
        mc = MonteCarloValidator(_log(small), 10_000,
                                 n_simulations=50, mode="block_bootstrap",
                                 block_length=10)
        r = mc.run()
        assert _SHARED_KEYS <= set(r.keys())


class TestCostStressMode:
    def test_output_structure(self):
        pnl  = _GOOD_PNL
        cost = [abs(p) * 0.01 for p in pnl]
        mc   = MonteCarloValidator(_log(pnl, cost), 10_000, mode="cost_stress")
        r    = mc.run()
        assert "multipliers" in r and "results" in r
        for mult in [1.0, 1.5, 2.0, 3.0]:
            assert mult in r["results"]
            for key in ("equity", "net", "roi", "max_dd"):
                assert key in r["results"][mult]

    def test_no_cost_column_returns_empty(self):
        mc = MonteCarloValidator(_log(_GOOD_PNL), 10_000, mode="cost_stress")
        assert mc.run() == {}

    def test_higher_multiplier_reduces_net(self):
        pnl  = _GOOD_PNL
        cost = [abs(p) * 0.05 for p in pnl]
        mc   = MonteCarloValidator(_log(pnl, cost), 10_000, mode="cost_stress")
        r    = mc.run()
        assert r["results"][3.0]["net"] <= r["results"][1.0]["net"]

    def test_custom_multipliers(self):
        pnl  = _GOOD_PNL
        cost = [1.0] * len(pnl)
        mc   = MonteCarloValidator(_log(pnl, cost), 10_000, mode="cost_stress",
                                   cost_multipliers=[1.0, 2.0])
        r = mc.run()
        assert set(r["results"].keys()) == {1.0, 2.0}


class TestEdgeCases:
    def test_fewer_than_5_trades_returns_empty(self):
        mc = MonteCarloValidator(_log([10.0, 20.0, 5.0, 15.0]), 10_000)
        assert mc.run() == {}

    def test_unknown_mode_raises_value_error(self):
        mc = MonteCarloValidator(_log(_GOOD_PNL), 10_000, mode="invalid_mode")
        with pytest.raises(ValueError, match="Unbekannter MC-Modus"):
            mc.run()

    def test_deterministic_output_with_fixed_seed(self):
        """The RNG seed is hard-coded (42) — two runs must produce identical output."""
        log = _log(_GOOD_PNL)
        r1  = MonteCarloValidator(log, 10_000, n_simulations=100).run()
        r2  = MonteCarloValidator(log, 10_000, n_simulations=100).run()
        np.testing.assert_array_equal(r1["p05"], r2["p05"])
        np.testing.assert_array_equal(r1["real_equity"], r2["real_equity"])
