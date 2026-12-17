"""
heat.py — Account-Heat-Grenzen und Backtest-Analyse

HeatManager:     Konfiguriert tägliche/wöchentliche Verlust-Bremsen.
                 Wird vom RiskManager als self.heat bereitgestellt.
                 Grenzen sind Python-seitig — kein JIT-Parameter.

AccountHeatAnalyzer: Post-hoc-Analyse eines Backtest-Trade-Logs.

AccountHeatAnalyzer zeigt post-hoc für ein abgeschlossenes Backtest:
  - Wie viele Handelstage wären von daily_loss_limit geblockt worden?
  - Welcher Anteil des Verlusts entsteht nach dem Limit?
  - Wie ändert sich die Performance wenn geblockte Trades entfernt werden?

Verwendung:
    strat.run_strategy(df, settings)
    analyzer = AccountHeatAnalyzer(strat.trade_log, df["t"])

    result = analyzer.analyze(daily_loss_limit=0.05, initial_balance=100_000)
    print(result["blocked_days"])           # Anzahl geblockte Tage
    print(result["avoided_loss"])           # Verlorenes Kapital das vermieden worden wäre
    print(result["filtered_sharpe"])        # Sharpe ohne geblockte Trades
"""

from __future__ import annotations

import polars as pl
import numpy as np


class HeatManager:
    """
    Konfiguriert Account-Heat-Grenzen für eine Strategie.

    Wird vom RiskManager als self.heat bereitgestellt.
    Strategien konfigurieren via self.risk.daily_loss_limit() / weekly_drawdown_limit() —
    das fluente API in RiskManager leitet an self.heat weiter.

    Grenzen sind Python-seitig (kein JIT) und werden VOR einem Entry geprüft.

    Live-Trading:
        if not strat.risk.heat.can_enter(daily_pnl, day_open_balance):
            skip_entry()
    """

    def __init__(self):
        self._daily_loss_limit:  float = 0.0
        self._weekly_loss_limit: float = 0.0

    def daily_loss_limit(self, max_loss_pct: float) -> "HeatManager":
        """
        Tägliche Verlust-Bremse: keine neuen Entries wenn Tagesverlust
        max_loss_pct × Tagesstart-Kapital überschreitet.

        Args:
            max_loss_pct: z.B. 0.05 = 5%
        """
        if not 0 < max_loss_pct <= 1.0:
            raise ValueError(f"daily_loss_limit: max_loss_pct muss in (0, 1] liegen, got {max_loss_pct}")
        self._daily_loss_limit = float(max_loss_pct)
        return self

    def weekly_drawdown_limit(self, max_dd_pct: float) -> "HeatManager":
        """
        Wöchentliche Drawdown-Bremse.

        Args:
            max_dd_pct: z.B. 0.10 = 10%
        """
        if not 0 < max_dd_pct <= 1.0:
            raise ValueError(f"weekly_drawdown_limit: max_dd_pct muss in (0, 1] liegen, got {max_dd_pct}")
        self._weekly_loss_limit = float(max_dd_pct)
        return self

    def can_enter(
        self,
        daily_pnl: float,
        day_open_balance: float,
        weekly_pnl: float = 0.0,
        week_open_balance: float = 0.0,
    ) -> bool:
        """
        Live-Trading-Check: True wenn noch innerhalb der Heat-Grenzen.

        Args:
            daily_pnl:          Kumulierter PnL seit Tagesbeginn (negativ = Verlust)
            day_open_balance:   Kontostand zum Tagesbeginn
            weekly_pnl:         Kumulierter PnL seit Wochenbeginn (optional)
            week_open_balance:  Kontostand zum Wochenbeginn (optional)
        """
        if self._daily_loss_limit > 0.0 and day_open_balance > 0.0:
            if daily_pnl < -self._daily_loss_limit * day_open_balance:
                return False
        if self._weekly_loss_limit > 0.0 and week_open_balance > 0.0:
            if weekly_pnl < -self._weekly_loss_limit * week_open_balance:
                return False
        return True

    def params(self) -> dict[str, float]:
        """Gibt Heat-Grenzen zurück — für Analyse und Live-Trading."""
        return {
            "daily_loss_limit":  self._daily_loss_limit,
            "weekly_loss_limit": self._weekly_loss_limit,
        }

    def __repr__(self) -> str:
        parts = []
        if self._daily_loss_limit:
            parts.append(f"daily={self._daily_loss_limit:.1%}")
        if self._weekly_loss_limit:
            parts.append(f"weekly={self._weekly_loss_limit:.1%}")
        return f"HeatManager({', '.join(parts) or 'off'})"


class AccountHeatAnalyzer:
    """
    Analysiert einen Backtest-Trade-Log auf Account-Heat-Verletzungen.

    Berechnet post-hoc wie viele Tage die tägliche/wöchentliche Verlust-Bremse
    ausgelöst hätte, und wie viel Kapital dadurch hätte gerettet werden können.

    Args:
        trade_log:    BaseStrategy.trade_log (Polars DataFrame mit Spalten
                      entry_idx, exit_idx, pnl, etc.)
        timestamps:   Timestamp-Spalte des originalen DataFrames (df["t"])
                      zum Mappen von Kerzen-Indices auf Datumswerte.
        initial_balance: Startkapital (für Prozent-Berechnungen)
    """

    def __init__(
        self,
        trade_log:        pl.DataFrame,
        timestamps:       pl.Series,
        initial_balance:  float = 100_000.0,
    ):
        self._log       = trade_log
        self._ts        = timestamps
        self._balance0  = float(initial_balance)

        # Datum für jeden Kerzen-Index vorberechnen
        self._candle_date = timestamps.dt.date()

    def analyze(
        self,
        *,
        daily_loss_limit:  float = 0.05,
        weekly_loss_limit: float = 0.0,
    ) -> dict:
        """
        Analysiert wie Account-Heat-Grenzen den Backtest beeinflusst hätten.

        Args:
            daily_loss_limit:  Maximaler Tagesverlust als Anteil des
                               Tagesstart-Kapitals (0.05 = 5%)
            weekly_loss_limit: Maximaler Wochenverlust (0.0 = deaktiviert)

        Returns:
            dict mit:
                blocked_days (int):       Tage an denen die Verlust-Bremse ausgelöst hätte
                total_trading_days (int): Gesamtzahl der Handelstage mit mindestens 1 Trade
                blocked_pct (float):      Anteil geblockte Tage
                avoided_loss (float):     Verlorenes Kapital das nach Limit-Auslösung entstand
                blocked_trades (int):     Anzahl Trades die geblockt worden wären
                total_trades (int):       Gesamt-Trades
                filtered_pnl (float):     Kumulierter PnL ohne geblockte Trades
                original_pnl (float):     Kumulierter PnL aller Trades
                pnl_improvement (float):  Verbesserung durch Filterung (kann auch negativ sein)
        """
        if self._log.height == 0:
            return self._empty_result()

        log = self._log
        dates = self._candle_date

        # Datum für jeden Trade (Entry-Datum)
        entry_dates = dates[log["entry_idx"].to_numpy().astype(int)].to_list()

        result_rows = []
        balance            = self._balance0
        day_open_balance   = self._balance0
        week_open_balance  = self._balance0
        current_day        = None
        current_week       = None
        daily_pnl          = 0.0
        weekly_pnl         = 0.0
        daily_blocked      = False
        weekly_blocked     = False

        blocked_days_set = set()
        blocked_trades   = 0
        avoided_loss     = 0.0

        for i, row in enumerate(log.iter_rows(named=True)):
            trade_date = entry_dates[i]
            trade_week = (trade_date.year, trade_date.isocalendar()[1])
            pnl        = float(row["pnl"])

            # Neue Handelswoche
            if trade_week != current_week:
                current_week      = trade_week
                week_open_balance = balance
                weekly_pnl        = 0.0
                weekly_blocked    = False

            # Neuer Handelstag
            if trade_date != current_day:
                current_day      = trade_date
                day_open_balance = balance
                daily_pnl        = 0.0
                daily_blocked    = False

            # Prüfe ob dieser Trade geblockt worden wäre
            if daily_blocked or weekly_blocked:
                blocked_trades += 1
                avoided_loss   += min(pnl, 0.0)  # nur Verluste zählen
                blocked_days_set.add(trade_date)
                continue   # Trade wird nicht in gefilterten PnL gezählt

            # Trade ausführen
            balance    += pnl
            daily_pnl  += pnl
            weekly_pnl += pnl
            result_rows.append(pnl)

            # Nach diesem Trade: prüfe ob tägliches Limit erreicht
            if daily_loss_limit > 0.0 and day_open_balance > 0.0:
                if -daily_pnl / day_open_balance >= daily_loss_limit:
                    daily_blocked = True
                    blocked_days_set.add(trade_date)

            # Prüfe ob wöchentliches Limit erreicht
            if weekly_loss_limit > 0.0 and week_open_balance > 0.0:
                if -weekly_pnl / week_open_balance >= weekly_loss_limit:
                    weekly_blocked = True
                    blocked_days_set.add(trade_date)

        original_pnl  = float(log["pnl"].sum())
        filtered_pnl  = float(sum(result_rows)) if result_rows else 0.0
        total_days    = len(set(entry_dates))
        blocked_days  = len(blocked_days_set)
        total_trades  = log.height

        return {
            "blocked_days":       blocked_days,
            "total_trading_days": total_days,
            "blocked_pct":        round(blocked_days / max(1, total_days), 4),
            "avoided_loss":       round(avoided_loss, 2),
            "blocked_trades":     blocked_trades,
            "total_trades":       total_trades,
            "filtered_pnl":       round(filtered_pnl, 2),
            "original_pnl":       round(original_pnl, 2),
            "pnl_improvement":    round(filtered_pnl - original_pnl, 2),
        }

    def summary(self, *, daily_loss_limit: float = 0.05) -> str:
        """Gibt einen lesbaren Summary-String zurück."""
        r = self.analyze(daily_loss_limit=daily_loss_limit)
        lines = [
            f"── Account Heat Analyse (daily_loss_limit={daily_loss_limit:.0%}) ──",
            f"  Geblockte Tage:  {r['blocked_days']} / {r['total_trading_days']} ({r['blocked_pct']:.1%})",
            f"  Geblockte Trades: {r['blocked_trades']} / {r['total_trades']}",
            f"  Vermiedener Verlust: {r['avoided_loss']:+.2f}",
            f"  PnL original:   {r['original_pnl']:+.2f}",
            f"  PnL gefiltert:  {r['filtered_pnl']:+.2f}  ({r['pnl_improvement']:+.2f})",
        ]
        return "\n".join(lines)

    def _empty_result(self) -> dict:
        return {
            "blocked_days": 0, "total_trading_days": 0, "blocked_pct": 0.0,
            "avoided_loss": 0.0, "blocked_trades": 0, "total_trades": 0,
            "filtered_pnl": 0.0, "original_pnl": 0.0, "pnl_improvement": 0.0,
        }
