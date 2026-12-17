"""
Tests für src/simulation/executor.py — _validate_sim_inputs()

Stellt sicher dass der JIT-Wrapper alle kaputten Inputs abfängt
bevor Numba sie still falsch verarbeitet.
"""

import numpy as np
import pytest
from src.core.errors import ValidationError
from src.simulation.executor import (
    _validate_sim_inputs, SimInput, OHLCVArrays, SignalArrays,
)


def _make_sim(n=100, c=None, balance=10_000.0, risk_pc=0.01) -> SimInput:
    c   = c if c is not None else np.ones(n)
    z   = np.zeros(n, dtype=np.float64)
    zb  = np.zeros(n, dtype=np.bool_)
    zi  = np.zeros(n, dtype=np.int32)
    return SimInput(
        ohlcv=OHLCVArrays(o=c.copy(), h=c.copy(), l=c.copy(), c=c, v=np.ones(n),
                           buy_vol=z, sell_vol=z),
        signals=SignalArrays(long_entries=zb, short_entries=zb,
                             entry_long=c.copy(), entry_short=c.copy(),
                             sl_long=c.copy() * 0.9, sl_short=c.copy() * 1.1,
                             tp_long=c.copy() * 1.1, tp_short=c.copy() * 0.9,
                             limit_wait_bars=zi),
        balance=balance,
        risk_pc=risk_pc,
    )


def _call(c=None, arrays=None, balance=10_000.0, risk_pc=0.01,
          entry_fee_rate=0.0005, exit_fee_rate=0.0005,
          slippage=0.0001, spread_rate=0.0, impact_factor=0.0,
          max_leverage=10.0, max_concurrent=1, max_trade_candles=390):
    n   = len(c) if c is not None else 100
    sim = _make_sim(n=n, c=c, balance=balance, risk_pc=risk_pc)
    # Überschreibe spezifische Arrays (für Längen-Tests)
    if arrays:
        for name, arr in arrays.items():
            if hasattr(sim.ohlcv, name):
                setattr(sim.ohlcv, name, arr)
            elif hasattr(sim.signals, name):
                setattr(sim.signals, name, arr)
    _validate_sim_inputs(
        sim,
        entry_fee_rate=entry_fee_rate, exit_fee_rate=exit_fee_rate,
        slippage=slippage, spread_rate=spread_rate, impact_factor=impact_factor,
        max_leverage=max_leverage, max_concurrent=max_concurrent,
        max_trade_candles=max_trade_candles,
    )


# ── Gültige Inputs ────────────────────────────────────────────────────────────

def test_valid_inputs_pass():
    _call()


def test_valid_risk_pc_boundary():
    _call(risk_pc=1.0)   # Maximum erlaubt


def test_valid_minimal_candles():
    _call(c=np.ones(1), max_trade_candles=1)


# ── Leere Arrays ─────────────────────────────────────────────────────────────

def test_empty_close_raises():
    with pytest.raises(ValidationError, match="leer"):
        _call(c=np.array([]))


# ── Skalare Parameter ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("balance", [0, -1, -1000.0])
def test_balance_not_positive(balance):
    with pytest.raises(ValidationError, match="balance"):
        _call(balance=balance)


@pytest.mark.parametrize("rp", [0, -0.01, 1.01, 2.0])
def test_risk_pc_out_of_range(rp):
    with pytest.raises(ValidationError, match="risk_pc"):
        _call(risk_pc=rp)


@pytest.mark.parametrize("entry_fee,exit_fee", [(-0.001, 0.0005), (0.0005, -0.001)])
def test_negative_fee_raises(entry_fee, exit_fee):
    with pytest.raises(ValidationError, match="Fee"):
        _call(entry_fee_rate=entry_fee, exit_fee_rate=exit_fee)


@pytest.mark.parametrize("slip,spread,impact", [
    (-0.001, 0.0, 0.0),
    (0.0, -0.001, 0.0),
    (0.0, 0.0, -0.001),
])
def test_negative_slippage_raises(slip, spread, impact):
    with pytest.raises(ValidationError, match="Slippage"):
        _call(slippage=slip, spread_rate=spread, impact_factor=impact)


@pytest.mark.parametrize("leverage", [0, -1.0])
def test_max_leverage_not_positive(leverage):
    with pytest.raises(ValidationError, match="max_leverage"):
        _call(max_leverage=leverage)


def test_max_concurrent_zero_raises():
    with pytest.raises(ValidationError, match="max_concurrent"):
        _call(max_concurrent=0)


def test_max_trade_candles_zero_raises():
    with pytest.raises(ValidationError, match="max_trade_candles"):
        _call(max_trade_candles=0)


# ── NaN / Inf im Close-Array ──────────────────────────────────────────────────

def test_nan_in_close_raises():
    c = np.ones(100)
    c[50] = float("nan")
    with pytest.raises(ValidationError, match="NaN"):
        _call(c=c)


def test_inf_in_close_raises():
    c = np.ones(100)
    c[10] = float("inf")
    with pytest.raises(ValidationError, match="NaN"):
        _call(c=c)


def test_multiple_nan_reports_count():
    c = np.ones(100)
    c[[10, 20, 30]] = float("nan")
    with pytest.raises(ValidationError, match="3"):
        _call(c=c)


# ── Array-Längen ──────────────────────────────────────────────────────────────

def test_wrong_length_array_raises():
    with pytest.raises(ValidationError, match="sl_long"):
        _call(arrays={"sl_long": np.ones(50)})   # c hat 100 Elemente


def test_multiple_wrong_length_raises():
    # Erste fehlerhafte Array wird gemeldet
    with pytest.raises(ValidationError):
        _call(arrays={"o": np.ones(99), "h": np.ones(50)})


def test_correct_length_arrays_pass():
    _call(arrays={"o": np.ones(100), "sl_long": np.ones(100)})


# ── Fehlermeldungen enthalten Kontext ─────────────────────────────────────────

def test_balance_error_shows_value():
    with pytest.raises(ValidationError, match="-500"):
        _call(balance=-500)


def test_nan_error_shows_filename_hint():
    c = np.ones(100)
    c[0] = float("nan")
    with pytest.raises(ValidationError, match="Datenlücken"):
        _call(c=c)
