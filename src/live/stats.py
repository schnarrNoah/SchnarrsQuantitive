"""
stats.py — Live-Trade-Statistiken (M6), pure Funktionen.

Arbeitet auf dem persistierten Live-Trade-Schema aus results/live/<slug>/
trades.parquet (entry_t, exit_t, pnl, ...). Der View ruft nur diese
Funktionen — keine Berechnungslogik in den Tabs.
"""
from __future__ import annotations

import numpy as np
import polars as pl

_EMPTY_EQUITY = pl.DataFrame(schema={"t": pl.Datetime("ms"), "equity": pl.Float64})


def live_equity_points(*, trades: pl.DataFrame) -> pl.DataFrame:
    """Kumulierte PnL-Kurve über die Exit-Zeit — ein Punkt pro Trade."""
    if trades.is_empty() or "pnl" not in trades.columns:
        return _EMPTY_EQUITY.clone()
    return (
        trades.sort("exit_t")
        .select(
            pl.col("exit_t").alias("t"),
            pl.col("pnl").cum_sum().cast(pl.Float64).alias("equity"),
        )
    )


def live_metrics(*, trades: pl.DataFrame, initial_balance: float) -> dict:
    """Kennzahlen des Live-Tests. trade_sharpe = mean/std der Per-Trade-PnL
    (bewusst nicht annualisiert — als 'Trade-Sharpe' ausgewiesen)."""
    empty = {
        "n_trades": 0, "win_rate": 0.0, "total_pnl": 0.0, "avg_pnl": 0.0,
        "max_drawdown_percent": 0.0, "trade_sharpe": 0.0, "last_trade_t": None,
    }
    if trades.is_empty() or "pnl" not in trades.columns:
        return empty

    ordered = trades.sort("exit_t")
    pnl = ordered["pnl"].cast(pl.Float64).to_numpy()
    equity = initial_balance + np.cumsum(pnl)
    peaks = np.maximum.accumulate(np.concatenate([[initial_balance], equity]))[1:]
    drawdowns = (peaks - equity) / peaks

    std = float(np.std(pnl, ddof=1)) if len(pnl) > 1 else 0.0
    return {
        "n_trades": int(len(pnl)),
        "win_rate": float(np.mean(pnl > 0)),
        "total_pnl": float(np.sum(pnl)),
        "avg_pnl": float(np.mean(pnl)),
        "max_drawdown_percent": float(np.max(drawdowns) * 100.0),
        "trade_sharpe": float(np.mean(pnl) / std) if std > 0 else 0.0,
        "last_trade_t": ordered["exit_t"][-1],
    }
