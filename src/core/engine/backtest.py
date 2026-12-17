"""
backtest.py — _BacktestMixin

JIT-Simulator-Aufruf und Trade-Log-Anreicherung.
Wird von BaseStrategy geerbt — greift via self auf __init__-Attribute zu.
"""
from __future__ import annotations


import logging

import numpy as np
import polars as pl

from src.simulation.executor import (
    run_simulation, SimInput, OHLCVArrays, SignalArrays, TRADE_LOG_COLS,
)
from src.core.errors import SimulationIndexError
from src.simulation.interfaces import BacktestResult

_TL_INT_COLS = frozenset({"entry_idx", "exit_idx", "direction", "exit_reason"})

# Spalten die niemals in den Signal-Snapshot wandern:
# raw OHLCV, Execution-Outputs (bereits in trade_log), interne Spalten
_SNAPSHOT_SKIP = frozenset({
    "o", "h", "l", "c", "v", "t", "buy_vol", "sell_vol",
    "long_sig", "short_sig",
    "entry_long", "entry_short",
    "sl_long", "sl_short",
    "tp_long", "tp_short",
    "_limit_wait_bars",
    "force_exit_sig",
})


class _BacktestMixin:
    """JIT-Simulator-Aufruf und Trade-Log-Anreicherung."""

    def run_backtest(self, df: pl.DataFrame) -> BacktestResult:
        """Übergabe an JIT-Simulator, Trade-Log aufbauen."""
        n        = len(df)
        v        = df["v"].to_numpy()        if "v"        in df.columns else np.ones(n)
        buy_vol  = df["buy_vol"].to_numpy()  if "buy_vol"  in df.columns else np.zeros(n)
        sell_vol = df["sell_vol"].to_numpy() if "sell_vol" in df.columns else np.zeros(n)
        slip = self.slippage_model.jit_params

        limit_wait_arr = (
            df["_limit_wait_bars"].to_numpy().astype(np.int32)
            if "_limit_wait_bars" in df.columns
            else np.zeros(n, dtype=np.int32)
        )

        if "force_exit_sig" in df.columns:
            force_exit_arr = df["force_exit_sig"].to_numpy().astype(np.bool_)
            df = df.drop("force_exit_sig")
        else:
            force_exit_arr = np.zeros(n, dtype=np.bool_)

        sim = SimInput(
            ohlcv=OHLCVArrays(
                o=df["o"].to_numpy(),
                h=df["h"].to_numpy(),
                l=df["l"].to_numpy(),
                c=df["c"].to_numpy(),
                v=v,
                buy_vol=buy_vol.astype(np.float64),
                sell_vol=sell_vol.astype(np.float64),
            ),
            signals=SignalArrays(
                long_entries=df["long_sig"].to_numpy(),
                short_entries=df["short_sig"].to_numpy(),
                entry_long=df["entry_long"].to_numpy(),
                entry_short=df["entry_short"].to_numpy(),
                sl_long=df["sl_long"].to_numpy(),
                sl_short=df["sl_short"].to_numpy(),
                tp_long=df["tp_long"].to_numpy(),
                tp_short=df["tp_short"].to_numpy(),
                limit_wait_bars=limit_wait_arr,
            ),
            balance=self.initial_balance,
            risk_pc=self.risk.sizer.risk_percent,
        )

        sim_params = self.risk.build_sim_params(df, force_exit_arr)

        pnl_curve, trade_log_raw = run_simulation(
            sim,
            params=sim_params,
            slippage=slip["slippage"],
            spread_rate=slip["spread_rate"],
            impact_factor=slip["impact_factor"],
            sqrt_mode=slip["sqrt_mode"],
            entry_fee_rate=self.entry_fee_rate,
            exit_fee_rate=self.exit_fee_rate,
            limit_entry_fee_rate=self.limit_entry_fee_rate,
        )

        if trade_log_raw.shape[0] > 0:
            trade_log = pl.DataFrame({
                col: (trade_log_raw[:, idx].astype(np.int64) if col in _TL_INT_COLS
                      else trade_log_raw[:, idx])
                for col, idx in TRADE_LOG_COLS.items()
            })
        else:
            trade_log = pl.DataFrame()

        equity_df = df.with_columns(pl.Series(self.pnl_col, pnl_curve))

        # Backwards-compat: self.trade_log / self.signal_df bleiben gesetzt,
        # damit Formatter und Webviewer ohne sofortige Migration funktionieren.
        self.trade_log = trade_log
        self.signal_df = equity_df

        self._enrich_trade_log(df, trade_log)

        return BacktestResult(
            equity_df=equity_df,
            trade_log=self.trade_log,
            pnl_col=self.pnl_col,
        )

    def _enrich_trade_log(self, df: pl.DataFrame, trade_log: pl.DataFrame) -> None:
        """
        Reichert trade_log in-place an (Timestamps, Signal-Snapshot, DEBUG-Log).
        Setzt self.trade_log auf das angereicherte Ergebnis.
        """
        if trade_log.is_empty():
            return

        n          = df.height
        entry_idxs = trade_log["entry_idx"].to_numpy().astype(int)
        exit_idxs  = trade_log["exit_idx"].to_numpy().astype(int)

        if entry_idxs.min() < 0 or entry_idxs.max() >= n:
            raise SimulationIndexError(
                f"entry_idx out of bounds: min={entry_idxs.min()}, max={entry_idxs.max()}, n={n}"
            )
        if exit_idxs.min() < 0 or exit_idxs.max() >= n:
            raise SimulationIndexError(
                f"exit_idx out of bounds: min={exit_idxs.min()}, max={exit_idxs.max()}, n={n}"
            )

        # ── 1. Timestamps ─────────────────────────────────────────────────────
        if "t" in df.columns:
            t_arr      = df["t"].to_numpy()
            trade_log  = trade_log.with_columns([
                pl.Series("entry_t", t_arr[entry_idxs]),
                pl.Series("exit_t",  t_arr[exit_idxs]),
            ])

        # ── 2. Signal-Snapshot ────────────────────────────────────────────────
        skip = _SNAPSHOT_SKIP | {self.pnl_col}
        signal_cols = [
            c for c in df.columns
            if c not in skip and not c.startswith("_")
        ]
        if signal_cols:
            snapshot  = df.select(signal_cols)[entry_idxs]
            trade_log = trade_log.hstack(snapshot)

        self.trade_log = trade_log

        # ── 3. DEBUG-Log ──────────────────────────────────────────────────────
        if self._log.isEnabledFor(logging.DEBUG) and signal_cols:
            for i, row in enumerate(trade_log.iter_rows(named=True)):
                direction = "LONG" if row["direction"] == 1 else "SHORT"
                sig_str   = "  ".join(
                    f"{k}={row[k]}" for k in signal_cols
                    if row.get(k) is not None
                )
                self._log.debug(
                    "Trade %d  %s  entry=%.5f  sl=%.5f  tp=%.5f  pnl=%+.2f  |  %s",
                    i + 1, direction,
                    row["entry_price"], row["sl_price"], row["tp_price"], row["pnl"],
                    sig_str,
                )
