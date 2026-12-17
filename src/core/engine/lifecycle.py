"""
lifecycle.py — _LifecycleMixin

run_strategy()-Pipeline und alle _apply_*-Guards.
Wird von BaseStrategy geerbt — greift via self auf __init__-Attribute zu.
"""
from __future__ import annotations


import polars as pl

from src.indicators.time_filter import session, exclude
from src.simulation.interfaces import BacktestResult


class _LifecycleMixin:
    """run_strategy()-Pipeline: prepare → logic → filter → guards → simulate."""

    def run_strategy(self, df: pl.DataFrame, settings: dict) -> BacktestResult:
        """
        Wird NIEMALS in der Unterklasse überschrieben.
        Regelt den Sicherheits-Workflow und den Bias-Schutz.

        Reihenfolge (Architektur-Invariante):
          1. prepare_features — Indikatoren auf ALLEN Kerzen (voller Lookback)
          2. logic            — Signale auf ALLEN Kerzen (voller Lookback)
          3. trade_window     — erst DANACH Zeilen entfernen (self.trade_window)
          4. Warmup-Guard     — erste N Signale unterdrücken
          5. Security-Layer   — shift(1) auf alle Exec-Spalten

        Returns:
            BacktestResult mit equity_df, trade_log, pnl_col.
            Bei leerem DataFrame: BacktestResult mit leeren Feldern.
        """
        self._log.debug("run_strategy gestartet — %d Kerzen.", df.height)
        try:
            lf = df.lazy()
            for sess in self.sessions():
                lf = sess._compute(lf)
            lf = self.prepare_features(lf)
            lf = self.logic(lf)
            lf = session(lf, self.trade_window)
            lf = exclude(lf, self.exclude_times)
            lf = self._apply_warmup_guard(lf)
            lf = self._apply_security_shift(lf)
            final_df = lf.collect()
        except Exception as e:
            self._log.error(
                "run_strategy fehlgeschlagen (prepare/logic/shift): %s", e, exc_info=True
            )
            raise

        if final_df.height == 0:
            self._log.warning("run_strategy: DataFrame nach Filterung leer — kein Backtest.")
            return BacktestResult(
                equity_df=final_df,
                trade_log=pl.DataFrame(),
                pnl_col=self.pnl_col,
            )

        try:
            final_df = self._apply_max_trades_per_day(final_df)
            final_df = self._apply_portfolio_filter(final_df)
            result   = self.run_backtest(final_df)
        except Exception as e:
            self._log.error("run_backtest fehlgeschlagen: %s", e, exc_info=True)
            raise

        self._log.debug(
            "run_strategy abgeschlossen — %d Trades.", result.trade_log.height
        )
        return result

    def _apply_warmup_guard(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        # WARMUP_BARS (class variable) hat Vorrang — kein .lookback_for() nötig.
        # Fallback: 3 × max(lookback_periods) aus .lookback_for()-Params.
        if hasattr(self, "WARMUP_BARS") and self.WARMUP_BARS:
            _warmup = int(self.WARMUP_BARS)
        else:
            periods = self.get_lookback_periods()
            _warmup = 3 * max(periods) if periods else 0
        if _warmup > 0:
            schema = lf.collect_schema().names()
            wcols  = [c for c in ["long_sig", "short_sig"] if c in schema]
            if wcols:
                lf = lf.with_row_index("_wi").with_columns([
                    pl.when(pl.col("_wi") >= _warmup)
                      .then(pl.col(c))
                      .otherwise(False)
                      .alias(c)
                    for c in wcols
                ]).drop("_wi")
        return lf

    def _apply_security_shift(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        # Shift all execution columns by 1 candle — signals observed on candle N
        # can only be acted on at the open of candle N+1 (no look-ahead bias).
        # _limit_wait_bars ist per-Signal: wird zusammen mit den Exec-Spalten geshiftet.
        exec_cols    = ["long_sig", "short_sig",
                        "entry_long", "entry_short",
                        "sl_long", "sl_short",
                        "tp_long", "tp_short",
                        "_limit_wait_bars"]
        schema_names = lf.collect_schema().names()
        return lf.with_columns([
            pl.col(c).shift(1).fill_null(0 if "sig" not in c else False)
            for c in exec_cols if c in schema_names
        ])

    def _apply_max_trades_per_day(self, df: pl.DataFrame) -> pl.DataFrame:
        # Limits signal attempts to max_trades_per_day per calendar day.
        # Counts attempts (not confirmed fills) — counts all original signals,
        # which equals allowed signals because blocking is monotonic per day.
        if getattr(self, "max_trades_per_day", 0) <= 0 or "t" not in df.columns:
            return df
        limit = self.max_trades_per_day
        # prev_count = number of signals fired BEFORE this row within the same day
        # = cum_sum(any_sig).over(date) - any_sig_at_this_row
        any_sig = (pl.col("long_sig") | pl.col("short_sig")).cast(pl.Int32)
        prev_count = (any_sig.cum_sum().over("_d") - any_sig).alias("_cnt")
        return (
            df.with_columns(pl.col("t").dt.date().alias("_d"))
            .with_columns(prev_count)
            .with_columns(
                pl.when(pl.col("_cnt") < limit)
                  .then(pl.col("long_sig")).otherwise(False).alias("long_sig"),
                pl.when(pl.col("_cnt") < limit)
                  .then(pl.col("short_sig")).otherwise(False).alias("short_sig"),
            )
            .drop("_d", "_cnt")
        )

    def _apply_portfolio_filter(self, df: pl.DataFrame) -> pl.DataFrame:
        # Korrelations-Blocking: wenn Gate gesetzt und False → alle Signale unterdrücken.
        if self._corr_block_gate is not None and not self._corr_block_gate():
            return df.with_columns([
                pl.lit(False).alias("long_sig"),
                pl.lit(False).alias("short_sig"),
            ])
        # Block signals that would breach asset-level or global concurrent-trade limits.
        # avg_hold_candles = max_trade_candles // 2 is a conservative hold-duration estimate.
        if self._portfolio_manager is None:
            return df
        long_np  = df["long_sig"].to_numpy()
        short_np = df["short_sig"].to_numpy()
        long_np, short_np = self._portfolio_manager.apply_signal_filter(
            long_sig=long_np,
            short_sig=short_np,
            asset=self.name,
            risk_fraction=self.risk_percent,
            avg_hold_candles=max(1, self.max_trade_candles // 2),
        )
        return df.with_columns([
            pl.Series("long_sig",  long_np),
            pl.Series("short_sig", short_np),
        ])
