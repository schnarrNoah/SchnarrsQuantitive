"""
portfolio_validator.py — PortfolioValidator

Wertet das kombinierte Portfolio nach Backtestende aus.
Läuft nach allen AssetContext-Runs, nicht pro Strategie.

Algorithmus:
  1. Pro Strategie: OOS-Trade-Log extrahieren
       → bevorzuge wfo_result["oos_trade_logs"][key] (>= 5 Trades, ehrliches OOS)
       → Fallback: strategy.trade_log (IS+OOS gemischt — wird als "full" markiert)
  2. Trade-Log → tägliche PnL-Serie (exit_t als Datum)
  3. Alle Serien auf Datums-Achse alignieren (outer join, zero-fill)
  4. Capital-Weight: capital_slices[name] / total_capital
  5. Kombinierte Portfolio-PnL = gewichtete Summe der täglichen PnL
  6. Portfolio-Metriken: Sharpe, Sortino, MaxDD, Calmar (sqrt(252)-Annualisierung)
  7. Portfolio-MC: MonteCarloValidator(mode="permutation") auf täglicher PnL
  8. Paarweise Korrelation der täglichen PnL-Serien
  9. Diversification Ratio: DR = Σ(w_i × vol_i) / portfolio_vol
"""

from __future__ import annotations

import numpy as np
import polars as pl

from src.core.log import get_logger
from src.core.math_utils import SQRT252

_log = get_logger("pipeline.portfolio_validator")


def _daily_sharpe(daily_pnl: np.ndarray) -> float:
    if len(daily_pnl) < 5:
        return float("nan")
    std = float(np.std(daily_pnl, ddof=1))
    if std < 1e-12:
        return float("nan")
    return float(np.mean(daily_pnl) / std * SQRT252)


def _daily_sortino(daily_pnl: np.ndarray) -> float:
    if len(daily_pnl) < 5:
        return float("nan")
    neg = daily_pnl[daily_pnl < 0]
    if len(neg) == 0:
        return float("inf")
    down_std = float(np.std(neg, ddof=1))
    if down_std < 1e-12:
        return float("nan")
    return float(np.mean(daily_pnl) / down_std * SQRT252)


def _max_drawdown(equity: np.ndarray) -> float:
    if len(equity) < 2:
        return 0.0
    peak  = np.maximum.accumulate(equity)
    dd    = (peak - equity) / np.where(peak > 0, peak, 1.0)
    return float(np.max(dd))


def _annualized_return(daily_pnl: np.ndarray, initial_equity: float) -> float:
    if initial_equity <= 0 or len(daily_pnl) == 0:
        return float("nan")
    total_return = float(np.sum(daily_pnl)) / initial_equity
    n_years      = len(daily_pnl) / 252.0
    if n_years <= 0:
        return float("nan")
    return total_return / n_years


class PortfolioValidator:
    """
    Kombinierte Portfolio-Evaluation über alle Strategien.

    Args:
        asset_results:  list[AssetContext] — Ergebnisse aller Strategie-Runs
        total_capital:  Startkapital gesamt
        capital_slices: {strategy_name: absolutes Kapital} — von Pipeline._initial_allocs
        n_mc_simulations: MC-Simulationen für Portfolio-MC
    """

    def __init__(
        self,
        asset_results: list,
        total_capital: float,
        capital_slices: dict[str, float],
        n_mc_simulations: int = 1000,
    ) -> None:
        self._results    = asset_results
        self._total      = total_capital
        self._slices     = capital_slices
        self._n_mc       = n_mc_simulations

    def run(self) -> dict | None:
        """
        Berechnet Portfolio-Level-Metriken.

        Returns None wenn keine Strategie mit Trade-Daten vorhanden ist.
        Läuft auch mit genau 1 Strategie (Portfolio-Metriken = Strategie-Metriken,
        Diversification Ratio = 1.0, Korrelationsmatrix leer — kein Sonderfall nötig,
        die Formeln unten degradieren korrekt).

        Rückgabe-Dict:
        {
          "n_strategies":           int,
          "strategies_included":    list[str],
          "strategies_oos_sourced": list[str],
          "strategies_full_sourced": list[str],
          "daily_pnl_df":           pl.DataFrame,   # date + strat-Spalten + "portfolio"
          "portfolio_sharpe":       float,
          "portfolio_sortino":      float,
          "portfolio_max_dd":       float,
          "portfolio_calmar":       float,
          "portfolio_roi":          float,
          "mc_result":              dict | None,
          "correlation_matrix":     dict[tuple[str,str], float],
          "diversification_ratio":  float,
          "individual_sharpes":     dict[str, float],
          "individual_vols":        dict[str, float],
          "weights":                dict[str, float],
        }
        """
        if len(self._results) < 1:
            _log.info("[PortfolioValidator] keine Strategie-Ergebnisse — übersprungen.")
            return None

        oos_sourced:  list[str] = []
        full_sourced: list[str] = []
        daily_series: dict[str, pl.DataFrame] = {}  # name → DataFrame(date, pnl)

        for ctx in self._results:
            name = ctx.strategy_name
            tlog, source = self._get_oos_trade_log(ctx)
            if tlog is None or tlog.height == 0:
                _log.warning("[PortfolioValidator] '%s' hat keinen Trade-Log — übersprungen.", name)
                continue

            daily = self._extract_daily_pnl(tlog, name)
            if daily is None or daily.height == 0:
                _log.warning("[PortfolioValidator] '%s' hat keine tägliche PnL — übersprungen.", name)
                continue

            daily_series[name] = daily
            (oos_sourced if source == "wfo_oos" else full_sourced).append(name)

        if len(daily_series) < 1:
            _log.warning("[PortfolioValidator] Keine Strategie mit Daten — übersprungen.")
            return None

        # ── Datums-Alignment (outer join, zero-fill) ───────────────────────────
        aligned = self._align_daily_series(daily_series)
        strategy_names = list(daily_series.keys())

        # ── Capital Weights ────────────────────────────────────────────────────
        weights = {
            n: self._slices.get(n, self._total / len(strategy_names)) / self._total
            for n in strategy_names
        }

        # ── Kombinierte Portfolio-PnL ──────────────────────────────────────────
        portfolio_pnl = np.zeros(aligned.height)
        individual_vols: dict[str, float] = {}

        for name in strategy_names:
            if name not in aligned.columns:
                continue
            pnl_arr  = aligned[name].fill_null(0.0).to_numpy().astype(np.float64)
            w        = weights.get(name, 0.0)
            portfolio_pnl += pnl_arr * w
            std = float(np.std(pnl_arr, ddof=1)) if len(pnl_arr) > 1 else 0.0
            individual_vols[name] = std * SQRT252

        # Portfolio-Spalte zum DataFrame hinzufügen
        final_df = aligned.with_columns(
            pl.Series("portfolio", portfolio_pnl)
        )

        # ── Portfolio-Metriken ─────────────────────────────────────────────────
        port_sharpe  = _daily_sharpe(portfolio_pnl)
        port_sortino = _daily_sortino(portfolio_pnl)
        equity       = self._total + np.cumsum(portfolio_pnl)
        port_max_dd  = _max_drawdown(equity)
        ann_ret      = _annualized_return(portfolio_pnl, self._total)
        port_calmar  = (ann_ret / port_max_dd) if (port_max_dd > 1e-6 and np.isfinite(ann_ret)) else float("nan")
        port_roi     = float(np.sum(portfolio_pnl)) / self._total if self._total > 0 else float("nan")

        # ── Individuelle Sharpes ───────────────────────────────────────────────
        individual_sharpes: dict[str, float] = {}
        for name in strategy_names:
            if name in aligned.columns:
                pnl = aligned[name].fill_null(0.0).to_numpy().astype(np.float64)
                individual_sharpes[name] = _daily_sharpe(pnl)

        # ── Portfolio MC ───────────────────────────────────────────────────────
        mc_result: dict | None = None
        try:
            from src.validation.montecarlo import MonteCarloValidator
            # Tägliche PnL als "Trade-Log" — jeder Tag = ein "Trade"
            mc_tlog = pl.DataFrame({"pnl": portfolio_pnl})
            mc_result = MonteCarloValidator(
                trade_log=mc_tlog,
                initial_balance=self._total,
                n_simulations=self._n_mc,
                mode="permutation",
            ).run()
        except Exception as exc:
            _log.warning("[PortfolioValidator] Portfolio-MC fehlgeschlagen: %s", exc)

        # ── Paarweise Korrelation ──────────────────────────────────────────────
        correlation_matrix: dict[tuple[str, str], float] = {}
        for i, n1 in enumerate(strategy_names):
            for n2 in strategy_names[i + 1:]:
                if n1 in aligned.columns and n2 in aligned.columns:
                    a1 = aligned[n1].fill_null(0.0).to_numpy().astype(np.float64)
                    a2 = aligned[n2].fill_null(0.0).to_numpy().astype(np.float64)
                    if np.std(a1) > 1e-12 and np.std(a2) > 1e-12:
                        corr = float(np.corrcoef(a1, a2)[0, 1])
                    else:
                        corr = float("nan")
                    correlation_matrix[(n1, n2)] = corr

        # ── Diversification Ratio ──────────────────────────────────────────────
        port_vol = float(np.std(portfolio_pnl, ddof=1)) * SQRT252 if len(portfolio_pnl) > 1 else 0.0
        weighted_avg_vol = sum(weights.get(n, 0.0) * individual_vols.get(n, 0.0) for n in strategy_names)
        div_ratio = (weighted_avg_vol / port_vol) if port_vol > 1e-6 else float("nan")

        n_strats = len(strategy_names)

        return {
            "n_strategies":            n_strats,
            "strategies_included":     strategy_names,
            "strategies_oos_sourced":  oos_sourced,
            "strategies_full_sourced": full_sourced,
            "daily_pnl_df":            final_df,
            "portfolio_sharpe":        port_sharpe,
            "portfolio_sortino":       port_sortino,
            "portfolio_max_dd":        port_max_dd,
            "portfolio_calmar":        port_calmar,
            "portfolio_roi":           port_roi,
            "mc_result":               mc_result,
            "correlation_matrix":      correlation_matrix,
            "diversification_ratio":   div_ratio,
            "individual_sharpes":      individual_sharpes,
            "individual_vols":         individual_vols,
            "weights":                 weights,
        }

    # ── Hilfsmethoden ──────────────────────────────────────────────────────────

    def _get_oos_trade_log(
        self,
        ctx,
    ) -> tuple[pl.DataFrame | None, str]:
        """
        Gibt (trade_log, source) zurück.
        source: "wfo_oos" wenn WFO-OOS-Log genutzt, sonst "full_tlog".
        Bevorzugt WFO-OOS-Log wenn >= 5 Trades vorhanden.
        """
        name = ctx.strategy_name
        key  = ctx.strategy.pnl_col.removeprefix("pnl_") if hasattr(ctx.strategy, "pnl_col") else name.lower()

        wfo = ctx.wfo_result or {}
        oos_logs = wfo.get("oos_trade_logs", {})
        oos_tlog = oos_logs.get(key)
        if oos_tlog is not None and hasattr(oos_tlog, "height") and oos_tlog.height >= 5:
            return oos_tlog, "wfo_oos"

        full_tlog = getattr(ctx.strategy, "trade_log", None)
        if full_tlog is not None and hasattr(full_tlog, "height") and full_tlog.height > 0:
            return full_tlog, "full_tlog"

        return None, "none"

    def _extract_daily_pnl(
        self,
        trade_log: pl.DataFrame,
        strategy_name: str,
    ) -> pl.DataFrame | None:
        """
        Konvertiert Trade-Log in tägliche PnL-Serie.
        Nutzt exit_t für Datums-Zuordnung (kein Look-Ahead).
        Rückgabe: pl.DataFrame mit Spalten ["date", strategy_name].
        """
        if "exit_t" not in trade_log.columns or "pnl" not in trade_log.columns:
            _log.warning(
                "[PortfolioValidator] '%s' Trade-Log fehlt exit_t oder pnl — übersprungen.",
                strategy_name,
            )
            return None

        try:
            daily = (
                trade_log
                .with_columns(
                    pl.col("exit_t").cast(pl.Date).alias("date")
                )
                .group_by("date")
                .agg(pl.col("pnl").sum().alias(strategy_name))
                .sort("date")
            )
            return daily
        except Exception as exc:
            _log.warning("[PortfolioValidator] Tägliche PnL für '%s' fehlgeschlagen: %s", strategy_name, exc)
            return None

    def _align_daily_series(
        self,
        daily_series: dict[str, pl.DataFrame],
    ) -> pl.DataFrame:
        """
        Aligniert alle täglichen PnL-Serien auf eine gemeinsame Datums-Achse.
        Fehlende Tage werden mit 0.0 gefüllt.
        Rückgabe: pl.DataFrame mit Spalten ["date", strat_1, strat_2, ...].
        """
        names = list(daily_series.keys())
        if not names:
            return pl.DataFrame()

        aligned = daily_series[names[0]]
        for name in names[1:]:
            aligned = aligned.join(
                daily_series[name],
                on="date",
                how="full",
                coalesce=True,
            )

        # Null-Werte = kein Trade an diesem Tag → 0.0
        for name in names:
            if name in aligned.columns:
                aligned = aligned.with_columns(
                    pl.col(name).fill_null(0.0)
                )

        return aligned.sort("date")
