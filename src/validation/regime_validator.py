"""
Regime-konditionierte Validierung — src/validation/regime_validator.py

Beantwortet: "In welchen Marktphasen funktioniert die Strategie?"

Regime-Klassifikation via Rolling Realized Volatility (20T-Fenster):
  low_vol   — rvol < 33. Perzentile
  mid_vol   — rvol 33–67. Perzentile
  high_vol  — rvol > 67. Perzentile

Jeder Trade wird anhand seines Entry-Datums einem Regime zugewiesen.
Metrics je Regime: Anzahl Trades, Win-Rate, Avg-PnL, Total-PnL,
                   Sharpe (trade-basiert), Profit-Faktor.

Verwendung:
    from src.validation.regime_validator import RegimeValidator

    rv = RegimeValidator(ohlcv=ohlcv_df, vol_window=20)
    result = rv.run(trade_log=strat.trade_log)
    # result["low_vol"]["sharpe_trades"]  → Sharpe in Low-Vol-Märkten
"""
from __future__ import annotations


import numpy as np
import polars as pl


_REGIME_ORDER = ("low_vol", "mid_vol", "high_vol")
_LABELS       = {"low_vol": "Low-Vol", "mid_vol": "Mid-Vol", "high_vol": "High-Vol"}


class RegimeValidator:
    """
    Klassifiziert Trades nach Marktregime und berechnet Metrics je Phase.

    Args:
        ohlcv:      OHLCV-DataFrame mit Spalte "t" (datetime) und Preisspalte.
        vol_window: Fenstergröße für die Rolling-Realized-Volatility (Tage).
        price_col:  Preisspalte für Return-Berechnung (Default "c" = Close).
    """

    def __init__(
        self,
        ohlcv: pl.DataFrame,
        vol_window: int = 20,
        price_col: str = "c",
    ):
        self.ohlcv      = ohlcv
        self.vol_window = vol_window
        self.price_col  = price_col
        self._regime_df: pl.DataFrame | None = None  # lazy cache

    # ── Regime-Berechnung ──────────────────────────────────────────────────────

    def _build_regime_df(self) -> pl.DataFrame:
        """
        Berechnet tägliche Realized Volatility und leitet Regime-Labels ab.
        Ergebnis wird gecacht — wird nur einmal pro Instanz berechnet.
        """
        # Tägliche Closes → tägliche Returns → Rolling-Std
        daily = (
            self.ohlcv
            .with_columns(pl.col("t").dt.date().alias("_date"))
            .group_by("_date")
            .agg(pl.col(self.price_col).last().alias("close"))
            .sort("_date")
            .with_columns(
                (pl.col("close").pct_change()).alias("ret")
            )
            .with_columns(
                pl.col("ret")
                  .rolling_std(window_size=self.vol_window, min_samples=2)
                  .alias("rvol")
            )
            .drop_nulls("rvol")
        )

        if daily.is_empty():
            return daily.with_columns(pl.lit("unknown").alias("regime"))

        p33 = float(daily["rvol"].quantile(0.33))
        p67 = float(daily["rvol"].quantile(0.67))

        return daily.with_columns(
            pl.when(pl.col("rvol") <= p33)
              .then(pl.lit("low_vol"))
              .when(pl.col("rvol") >= p67)
              .then(pl.lit("high_vol"))
              .otherwise(pl.lit("mid_vol"))
              .alias("regime")
        ).select("_date", "regime", "rvol")

    @property
    def regime_df(self) -> pl.DataFrame:
        if self._regime_df is None:
            self._regime_df = self._build_regime_df()
        return self._regime_df

    # ── Haupt-Analyse ──────────────────────────────────────────────────────────

    def enrich_trades(self, trade_log: pl.DataFrame) -> pl.DataFrame:
        """
        Reichert den Trade-Log mit einer "regime"-Spalte an.

        Voraussetzung: trade_log hat Spalte "entry_time" (datetime).
        Gibt trade_log + "regime"-Spalte zurück ("low_vol"/"mid_vol"/"high_vol"/"unknown").
        """
        rdf = self.regime_df
        if rdf.is_empty():
            return trade_log.with_columns(pl.lit("unknown").alias("regime"))
        return (
            trade_log
            .with_columns(pl.col("entry_time").dt.date().alias("_date"))
            .join(rdf.select("_date", "regime"), on="_date", how="left")
            .with_columns(pl.col("regime").fill_null("unknown"))
            .drop("_date")
        )

    def run(self, trade_log: pl.DataFrame) -> dict:
        """
        Berechnet Metrics je Marktregime für den übergebenen Trade-Log.

        Args:
            trade_log: DataFrame mit mind. den Spalten "entry_time" und "pnl".
                       "entry_time" muss datetime sein (wie aus BaseStrategy).

        Returns:
            Dict mit Schlüsseln "low_vol", "mid_vol", "high_vol" (+ "summary").
            Je Regime: n_trades, win_rate, avg_pnl, total_pnl,
                       sharpe_trades, profit_factor.
            Gibt {} zurück wenn Trade-Log leer oder kein Regime-Match.
        """
        if trade_log.height < 3:
            return {}
        if "entry_time" not in trade_log.columns or "pnl" not in trade_log.columns:
            return {}

        enriched = self.enrich_trades(trade_log)

        results: dict = {}
        for regime in _REGIME_ORDER:
            subset = enriched.filter(pl.col("regime") == regime)
            n      = subset.height
            if n < 3:
                results[regime] = {
                    "label":         _LABELS[regime],
                    "n_trades":      n,
                    "note":          "Zu wenige Trades",
                }
                continue

            pnl = subset["pnl"].to_numpy().astype(np.float64)

            wins        = pnl > 0
            win_rate    = float(np.mean(wins))
            avg_pnl     = float(np.mean(pnl))
            total_pnl   = float(np.sum(pnl))
            std_pnl     = float(np.std(pnl, ddof=1)) if n > 1 else 0.0

            # Trade-basierter Sharpe (annualisiert: sqrt(252) Trades/Jahr-Annahme)
            sharpe_trades = float(avg_pnl / std_pnl * (252 ** 0.5)) if std_pnl > 0 else 0.0

            # Profit-Faktor: Summe Gewinne / |Summe Verluste|
            gross_win  = float(np.sum(pnl[pnl > 0])) if np.any(pnl > 0) else 0.0
            gross_loss = float(abs(np.sum(pnl[pnl < 0]))) if np.any(pnl < 0) else 0.0
            profit_factor = (gross_win / gross_loss) if gross_loss > 0 else float("inf")

            # Max Drawdown auf kumulativer Trade-PnL-Kurve
            cum   = np.cumsum(pnl)
            peak  = np.maximum.accumulate(cum)
            dd    = (peak - cum) / np.where(peak == 0, 1.0, peak)
            max_dd = float(np.max(dd)) * 100.0

            results[regime] = {
                "label":         _LABELS[regime],
                "n_trades":      n,
                "win_rate":      win_rate,
                "avg_pnl":       avg_pnl,
                "total_pnl":     total_pnl,
                "sharpe_trades": sharpe_trades,
                "profit_factor": profit_factor,
                "max_dd":        max_dd,
                "pnl_arr":       pnl,
            }

        # Zusammenfassung: welches Regime hat den besten Edge?
        valid = {k: v for k, v in results.items() if "sharpe_trades" in v}
        if valid:
            best_regime = max(valid, key=lambda k: valid[k]["sharpe_trades"])
            worst_regime = min(valid, key=lambda k: valid[k]["sharpe_trades"])
            results["summary"] = {
                "best_regime":  best_regime,
                "worst_regime": worst_regime,
                "regime_edge":  "generell" if all(
                    v.get("sharpe_trades", -999) > 0 for v in valid.values()
                ) else "regime-spezifisch",
            }

        return results

    # ── Hilfsmethode: Zusammenfassung drucken ──────────────────────────────────

    @staticmethod
    def print_summary(result: dict, strategy_name: str = "") -> None:
        """Druckt eine kompakte Regime-Tabelle in die Konsole."""
        prefix = f"  {strategy_name}  " if strategy_name else "  "
        print(f"\n{prefix}Regime-Analyse:")
        print(f"  {'Regime':<12} {'Trades':>7} {'WR':>7} {'Avg PnL':>10} {'Sharpe':>8} {'PF':>6} {'MaxDD':>7}")
        print("  " + "─" * 62)
        for regime in _REGIME_ORDER:
            r = result.get(regime, {})
            if "sharpe_trades" not in r:
                print(f"  {_LABELS[regime]:<12} {r.get('n_trades', 0):>7}  (zu wenige Trades)")
                continue
            print(
                f"  {_LABELS[regime]:<12}"
                f" {r['n_trades']:>7}"
                f" {r['win_rate']:>7.1%}"
                f" {r['avg_pnl']:>10.2f}"
                f" {r['sharpe_trades']:>8.2f}"
                f" {min(r['profit_factor'], 99.9):>6.2f}"
                f" {r['max_dd']:>6.1f}%"
            )
        if "summary" in result:
            s = result["summary"]
            print(f"\n  Edge: {s['regime_edge']}"
                  f"\tbestes Regime: {_LABELS.get(s['best_regime'], s['best_regime'])}"
                  f"\tschwächstes: {_LABELS.get(s['worst_regime'], s['worst_regime'])}")
