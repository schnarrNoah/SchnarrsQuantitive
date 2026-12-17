"""
M6: Live-Trade-Statistiken — pure Funktionen auf dem persistierten
Live-Trade-Schema (entry_t, exit_t, pnl, ...).
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest


def _trades(pnls: list[float]) -> pl.DataFrame:
    base = datetime(2026, 7, 12, 10, 0, 0)
    return pl.DataFrame({
        "entry_t": [base + timedelta(minutes=5 * i) for i in range(len(pnls))],
        "exit_t":  [base + timedelta(minutes=5 * i + 3) for i in range(len(pnls))],
        "pnl":     pnls,
        "direction": [1] * len(pnls),
    })


def test_live_equity_points_cumulative_over_exit_time():
    from src.live.stats import live_equity_points
    points = live_equity_points(trades=_trades([10.0, -5.0, 20.0]))
    assert points.columns == ["t", "equity"]
    assert points["equity"].to_list() == pytest.approx([10.0, 5.0, 25.0])
    assert points["t"].is_sorted()


def test_live_equity_points_empty():
    from src.live.stats import live_equity_points
    points = live_equity_points(trades=pl.DataFrame())
    assert points.is_empty()


def test_live_metrics_values():
    from src.live.stats import live_metrics
    metrics = live_metrics(trades=_trades([10.0, -5.0, 20.0, -5.0, 30.0]),
                           initial_balance=1000.0)
    assert metrics["n_trades"] == 5
    assert metrics["win_rate"] == pytest.approx(0.6)
    assert metrics["total_pnl"] == pytest.approx(50.0)
    assert metrics["avg_pnl"] == pytest.approx(10.0)
    # Equity: 1010, 1005, 1025, 1020, 1050 — größter relativer Drawdown ist
    # der frühe Dip 1010 → 1005 (0.495 %), nicht 1025 → 1020 (0.488 %).
    assert metrics["max_drawdown_percent"] == pytest.approx(
        (1010.0 - 1005.0) / 1010.0 * 100.0)
    assert metrics["trade_sharpe"] > 0


def test_live_metrics_empty_and_zero_std():
    from src.live.stats import live_metrics
    empty = live_metrics(trades=pl.DataFrame(), initial_balance=1000.0)
    assert empty["n_trades"] == 0
    assert empty["win_rate"] == 0.0
    assert empty["trade_sharpe"] == 0.0
    constant = live_metrics(trades=_trades([5.0, 5.0]), initial_balance=1000.0)
    assert constant["trade_sharpe"] == 0.0
