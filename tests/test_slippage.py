"""
Tests für src/execution/slippage.py und dynamisches Slippage im JIT.
"""

import numpy as np
import pytest
from src.simulation.slippage import SlippageModel
from src.simulation.executor import _slip, jit_simulator


# ─────────────────────────────────────────────────────────────
# SlippageModel
# ─────────────────────────────────────────────────────────────

class TestSlippageModel:
    def test_flat_factory(self):
        m = SlippageModel.flat(0.0002)
        assert m.model == "flat"
        assert m.flat_rate == 0.0002

    def test_linear_factory(self):
        m = SlippageModel.linear(spread_rate=0.0005, impact_factor=0.01)
        assert m.model == "linear_impact"
        assert m.spread_rate == 0.0005

    def test_sqrt_factory(self):
        m = SlippageModel.sqrt(spread_rate=0.0003, impact_factor=0.005)
        assert m.model == "sqrt_impact"

    def test_invalid_model_raises(self):
        with pytest.raises(ValueError):
            SlippageModel(model="unknown")

    def test_negative_rate_raises(self):
        with pytest.raises(ValueError):
            SlippageModel(model="flat", flat_rate=-0.001)

    def test_flat_jit_params(self):
        p = SlippageModel.flat(0.0001).jit_params
        assert p["slippage"] == 0.0001
        assert p["spread_rate"] == 0.0
        assert p["impact_factor"] == 0.0
        assert p["sqrt_mode"] == 0

    def test_linear_jit_params(self):
        p = SlippageModel.linear(spread_rate=0.0005, impact_factor=0.01).jit_params
        assert p["slippage"] == 0.0
        assert p["spread_rate"] == 0.0005
        assert p["impact_factor"] == 0.01
        assert p["sqrt_mode"] == 0

    def test_sqrt_jit_params(self):
        p = SlippageModel.sqrt(spread_rate=0.0003, impact_factor=0.005).jit_params
        assert p["sqrt_mode"] == 1

    def test_from_config_flat(self):
        m = SlippageModel.from_config({"model": "flat", "flat_rate": 0.0002})
        assert m.model == "flat"
        assert m.flat_rate == 0.0002

    def test_from_config_linear(self):
        m = SlippageModel.from_config({
            "model": "linear_impact",
            "spread_rate": 0.0005,
            "impact_factor": 0.01,
        })
        assert m.model == "linear_impact"
        assert m.impact_factor == 0.01

    def test_describe_flat(self):
        assert "flat" in SlippageModel.flat(0.0001).describe()

    def test_describe_linear(self):
        assert "linear" in SlippageModel.linear().describe()


# ─────────────────────────────────────────────────────────────
# _slip Numba-Helper
# ─────────────────────────────────────────────────────────────

class TestSlipHelper:
    def test_flat_mode(self):
        # spread_rate=0, impact_factor=0 → flat_rate zurück
        result = _slip(100.0, 1000.0, 0.0001, 0.0, 0.0, 0)
        assert result == pytest.approx(0.0001)

    def test_linear_no_spread(self):
        # spread_rate=0, impact_factor=0.01, amount=10, vol=100 → 10/100 * 0.01 = 0.001
        result = _slip(10.0, 100.0, 0.0, 0.0, 0.01, 0)
        assert result == pytest.approx(0.001)

    def test_linear_with_spread(self):
        # spread=0.0005, impact=0.01, amount=10, vol=100
        # → 0.0005 + 0.1 * 0.01 = 0.0015
        result = _slip(10.0, 100.0, 0.0, 0.0005, 0.01, 0)
        assert result == pytest.approx(0.0015)

    def test_sqrt_mode(self):
        # spread=0, impact=0.01, amount=100, vol=100 → sqrt(1) * 0.01 = 0.01
        result = _slip(100.0, 100.0, 0.0, 0.0, 0.01, 1)
        assert result == pytest.approx(0.01)

    def test_larger_trade_higher_slip(self):
        small = _slip(10.0,  1000.0, 0.0, 0.0005, 0.01, 0)
        large = _slip(100.0, 1000.0, 0.0, 0.0005, 0.01, 0)
        assert large > small

    def test_zero_volume_graceful(self):
        # vol=0 → safe_vol=1 → kein Division-by-Zero
        result = _slip(100.0, 0.0, 0.0, 0.0005, 0.01, 0)
        assert np.isfinite(result)
        assert result > 0.0

    def test_sqrt_grows_slower_than_linear_for_large_orders(self):
        # Sqrt < Linear nur wenn ratio = amount/vol > 1 (großer Trade relativ zu Volumen)
        # amount=5000, vol=1000 → ratio=5 → linear=0.05, sqrt≈0.022
        amount = 5000.0
        vol    = 1000.0
        linear = _slip(amount, vol, 0.0, 0.0, 0.01, 0)
        sqrt   = _slip(amount, vol, 0.0, 0.0, 0.01, 1)
        assert sqrt < linear


# ─────────────────────────────────────────────────────────────
# JIT-Integration: dynamisches Slippage erhöht Kosten
# ─────────────────────────────────────────────────────────────

def _make_arrays(n=10, entry=100.0, sl_long=90.0, tp_long=130.0, volume=1000.0):
    o  = np.full(n, entry, dtype=np.float64)
    h  = np.full(n, entry + 2, dtype=np.float64)
    l  = np.full(n, entry - 2, dtype=np.float64)
    c  = np.full(n, entry, dtype=np.float64)
    v  = np.full(n, volume, dtype=np.float64)
    h[5] = tp_long + 1.0   # TP trifft bei Kerze 5

    bv = np.zeros(n, dtype=np.float64)   # buy_vol
    sv = np.zeros(n, dtype=np.float64)   # sell_vol
    le = np.zeros(n, dtype=np.bool_); le[0] = True
    se = np.zeros(n, dtype=np.bool_)
    el = np.full(n, entry, dtype=np.float64)
    es = np.full(n, entry, dtype=np.float64)
    sl = np.full(n, sl_long, dtype=np.float64)
    ss = np.full(n, 110.0,   dtype=np.float64)
    tl = np.full(n, tp_long, dtype=np.float64)
    ts = np.full(n, 80.0,    dtype=np.float64)
    no_limit = np.zeros(n, dtype=np.int32)
    return o, h, l, c, v, bv, sv, le, se, el, es, sl, ss, tl, ts, no_limit


class TestJITSlippageIntegration:
    def test_flat_and_linear_same_when_no_impact(self):
        # linear mit impact_factor=0 und spread_rate=flat_rate → identische Ergebnisse
        args = _make_arrays()
        _, log_flat   = jit_simulator(*args, 10_000.0, 0.01, slippage=0.0005)
        _, log_linear = jit_simulator(*args, 10_000.0, 0.01,
                                      slippage=0.0,
                                      spread_rate=0.0005, impact_factor=0.0)
        assert log_flat[0, 4] == pytest.approx(log_linear[0, 4], rel=1e-6)

    def test_dynamic_slippage_worse_than_flat(self):
        # Linear-Impact mit volumeabhängigem Impact → Entry-Preis ungünstiger
        args = _make_arrays(volume=500.0)
        _, log_flat    = jit_simulator(*args, 10_000.0, 0.02, slippage=0.0001)
        _, log_dynamic = jit_simulator(*args, 10_000.0, 0.02,
                                       slippage=0.0, spread_rate=0.0005, impact_factor=0.05)
        # Dynamisches Modell hat höhere Slippage → ungünstigerer Entry
        entry_flat    = log_flat[0, 3]
        entry_dynamic = log_dynamic[0, 3]
        assert entry_dynamic > entry_flat   # Long: höherer Entry-Preis = mehr Slippage

    def test_higher_volume_less_impact(self):
        # Bei mehr Volumen → geringerer Market-Impact → besserer Entry
        args_thin  = _make_arrays(volume=100.0)
        args_thick = _make_arrays(volume=10_000.0)

        kw = dict(balance=10_000.0, risk_pc=0.02,
                  slippage=0.0, spread_rate=0.0005, impact_factor=0.01)
        _, log_thin  = jit_simulator(*args_thin,  **kw)
        _, log_thick = jit_simulator(*args_thick, **kw)

        # Dünner Markt → höherer Entry-Preis für Long
        assert log_thin[0, 3] > log_thick[0, 3]

    def test_cost_notional_higher_with_dynamic(self):
        # cost_notional muss mit dynamischem Modell höher sein
        args = _make_arrays(volume=200.0)
        _, log_flat    = jit_simulator(*args, 10_000.0, 0.02, slippage=0.0001)
        _, log_dynamic = jit_simulator(*args, 10_000.0, 0.02,
                                       slippage=0.0, spread_rate=0.0005, impact_factor=0.05)
        assert log_dynamic[0, 11] > log_flat[0, 11]
