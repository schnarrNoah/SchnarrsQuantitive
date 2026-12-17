"""
warmup.py — Numba JIT Warm-up

Ruft alle @njit-Funktionen einmal mit minimalen Dummy-Daten auf.
Muss vor dem ersten fork() im Parent-Prozess ausgeführt werden, damit:
  1. Alle Kompilierungen in einem einzigen Thread stattfinden (kein LLVM-Lock-Problem).
  2. Der kompilierte Code via COW in Kind-Prozesse vererbt wird (kein Re-Compile).
  3. Cache-Schreibkonflikte zwischen Prozessen entfallen.

Typischer Aufruf (vor ProcessPoolExecutor):
    from src.simulation.warmup import warmup_jit
    warmup_jit()
"""

from __future__ import annotations

import numpy as np

_warmed_up = False


def warmup_jit() -> None:
    """
    Kompiliert alle @njit-Funktionen im Parent-Prozess.

    Idempotent — zweiter Aufruf ist ein No-op (Cache-Hit, < 1 ms).
    """
    global _warmed_up
    if _warmed_up:
        return

    _warm_simulator()
    _warm_metrics()
    _warm_hurst()

    _warmed_up = True


def _warm_simulator() -> None:
    from src.simulation.executor import jit_simulator

    n    = 5
    ones = np.ones(n, dtype=np.float64)
    base = np.full(n, 100.0, dtype=np.float64)
    sl   = np.full(n, 99.0,  dtype=np.float64)
    tp   = np.full(n, 101.0, dtype=np.float64)
    sigs = np.zeros(n, dtype=np.bool_)

    jit_simulator(
        o=base, h=base, l=base, c=base, v=ones,
        buy_vol=ones, sell_vol=ones,
        long_entries=sigs, short_entries=sigs,
        entry_long=base, entry_short=base,
        sl_long=sl, sl_short=tp,
        tp_long=tp, tp_short=sl,
        limit_wait_bars_arr=np.zeros(n, dtype=np.int64),
        balance=10_000.0,
        risk_pc=0.01,
    )


def _warm_metrics() -> None:
    from src.analytics.metrics import _metrics_core

    vals = np.linspace(100.0, 110.0, 10, dtype=np.float64)
    _metrics_core(vals, vals)


def _warm_hurst() -> None:
    from src.indicators.momentum import _hurst_numba

    dummy = np.log(np.linspace(100.0, 110.0, 120, dtype=np.float64))
    _hurst_numba(dummy, 50)
