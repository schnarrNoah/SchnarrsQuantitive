from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np
import polars as pl


@dataclass
class BacktestResult:
    """
    Rückgabewert von run_strategy() und run_backtest().

    equity_df:  Vollständiger verarbeiteter DataFrame inkl. pnl_col.
                Enthält alle Signal-, Indikator- und OHLCV-Spalten.
    trade_log:  Eine Zeile pro Trade (entry/exit/pnl/mae/mfe/…).
    pnl_col:    Name der PnL-Spalte in equity_df (z.B. "pnl_london").
    """
    equity_df: pl.DataFrame
    trade_log: pl.DataFrame
    pnl_col:   str


class Executor(ABC):
    """Interface für alle Backtest-Simulation-Backends."""

    @abstractmethod
    def run(
        self,
        signals: pl.DataFrame,
        initial_balance: float,
        risk_percent: float,
        fee_rate: float,
        **kwargs,
    ) -> tuple[np.ndarray, pl.DataFrame]:
        """Führt die Simulation aus.

        Returns:
            (equity_curve, trade_log)
        """