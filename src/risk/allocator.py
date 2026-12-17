"""
allocator.py — Kapitalallokation zwischen Strategien

Zwei Allokationsmodi:

  "sharpe"      (default)   weight_i = max(0, sharpe_i) / Σ max(0, sharpe_j)
                             Schnell reagiert, aber instabil wenn wenig Daten.
                             Sharpe-Schätzung braucht viele Trades für Präzision.

  "inverse_vol"              weight_i = (1/vol_i) / Σ (1/vol_j)
                             Robuster — basiert nur auf Volatilität, nicht auf
                             Rendite-Schätzung. Weniger anfällig für Overfitting.
                             Gut für frühe Phasen wo Sharpe noch unsicher ist.

  "equal"                    weight_i = 1/N (Benchmark, immer als Fallback)

Empfehlung:
  - Erst: inverse_vol — robust, wenig Schätzfehler
  - Später (wenn genug OOS-Daten): sharpe
  - Nie: Sharpe optimieren BEVOR die Strategie selbst stabil ist

Professionelle Denkweise: Kapital ist ein Risikobudget, nicht ein Vehikel
für maximale Rendite. inverse_vol hält die realisierte Volatilität
jeder Strategie konstant — was bei unbekannten Regime-Shifts robuster ist.

Typische Nutzung:
    alloc = StrategyAllocator(total_capital=100_000, mode="inverse_vol")
    alloc.update_from_equity("LondonBreakout", equity_df)
    alloc.update_from_equity("NYSEOpeningRange", equity_df)
    capital = alloc.capital_allocations()
"""

from __future__ import annotations

import polars as pl
import numpy as np

from src.core.math_utils import SQRT252 as _SQRT252


class StrategyAllocator:
    """
    Verteilt Kapital zwischen Strategien nach Sharpe oder Inverse-Volatilität.

    Args:
        total_capital: Gesamtkapital in USD/EUR/etc.
        mode:          Allokationsmodus:
                         "sharpe"       — Sharpe-gewichtet (instabiler bei wenig Daten)
                         "inverse_vol"  — Inverse-Volatilität (robuster, empfohlen)
                         "equal"        — Gleichgewichtig (1/N Benchmark)
        min_sharpe:    Mindest-Sharpe-Schwelle für "sharpe"-Modus (default 0.0).
                       Strategien darunter bekommen 0%.
        lookback_days: Fenster für rolling Sharpe/Vol aus Equity-Kurven.
    """

    def __init__(
        self,
        *,
        total_capital: float = 100_000.0,
        mode:          str   = "inverse_vol",
        min_sharpe:    float = 0.0,
        lookback_days: int   = 30,
    ):
        if total_capital <= 0:
            raise ValueError(f"total_capital muss > 0 sein, got {total_capital}")
        if mode not in ("sharpe", "inverse_vol", "equal"):
            raise ValueError(f"mode muss 'sharpe', 'inverse_vol' oder 'equal' sein, got {mode!r}")
        if lookback_days < 5:
            raise ValueError(f"lookback_days muss >= 5 sein, got {lookback_days}")

        self.total_capital = float(total_capital)
        self.mode          = mode
        self.min_sharpe    = float(min_sharpe)
        self.lookback_days = int(lookback_days)

        # strategy_name → (sharpe, vol) — beides für flexible Moduswechsel
        self._sharpes: dict[str, float] = {}
        self._vols:    dict[str, float] = {}

    # ── Aktualisierung ────────────────────────────────────────────────────────

    def update(
        self,
        strategy_name: str,
        *,
        oos_sharpe: float,
        oos_vol:    float | None = None,
    ) -> "StrategyAllocator":
        """
        Setzt Sharpe (und optional Volatilität) für eine Strategie direkt.

        Typisch nach einem WFO-Split.

        Args:
            strategy_name: Name der Strategie
            oos_sharpe:    OOS-Sharpe des letzten Splits (annualisiert)
            oos_vol:       OOS-Volatilität (annualisiert, optional).
                           Falls None: aus oos_sharpe geschätzt (Näherung).
        """
        self._sharpes[strategy_name] = float(oos_sharpe)
        if oos_vol is not None:
            self._vols[strategy_name] = float(oos_vol)
        return self

    def update_from_equity(
        self,
        strategy_name: str,
        equity_df:     pl.DataFrame,
        *,
        pnl_col:       str = "pnl",
    ) -> "StrategyAllocator":
        """
        Berechnet rolling Sharpe und Volatilität aus einer Equity-Kurve.

        Nutzt die letzten lookback_days Handelstage.

        Args:
            strategy_name: Name der Strategie
            equity_df:     DataFrame mit "t" (Timestamp) und pnl_col
            pnl_col:       Name der PnL-Spalte
        """
        if equity_df.height == 0 or pnl_col not in equity_df.columns:
            self._sharpes[strategy_name] = float("nan")
            self._vols[strategy_name]    = float("nan")
            return self

        daily = (
            equity_df
            .with_columns(pl.col("t").dt.date().alias("_date"))
            .group_by("_date")
            .agg(pl.col(pnl_col).last())
            .sort("_date")
            .tail(self.lookback_days)
        )

        if daily.height < 5:
            self._sharpes[strategy_name] = float("nan")
            self._vols[strategy_name]    = float("nan")
            return self

        returns = daily[pnl_col].to_numpy()
        mean_r  = float(np.mean(returns))
        std_r   = float(np.std(returns, ddof=1))

        sharpe = (mean_r / std_r * _SQRT252) if std_r > 1e-10 else 0.0
        vol    = std_r * _SQRT252   # annualisierte Volatilität

        self._sharpes[strategy_name] = float(sharpe)
        self._vols[strategy_name]    = float(vol)
        return self

    def remove(self, strategy_name: str) -> "StrategyAllocator":
        """Entfernt eine Strategie aus der Allokation."""
        self._sharpes.pop(strategy_name, None)
        self._vols.pop(strategy_name, None)
        return self

    # ── Allokation ────────────────────────────────────────────────────────────

    def allocations(self) -> dict[str, float]:
        """
        Berechnet Kapitalgewichte für alle registrierten Strategien.

        Returns:
            {strategy_name: weight} — Gewichte summieren zu 1.0.
            Fallback auf equal-weighted wenn keine Strategie die Kriterien erfüllt.
        """
        if not self._sharpes:
            return {}

        if self.mode == "equal":
            return self._equal_weights()

        if self.mode == "inverse_vol":
            return self._inverse_vol_weights()

        # "sharpe" mode
        return self._sharpe_weights()

    def _equal_weights(self) -> dict[str, float]:
        n = len(self._sharpes)
        w = round(1.0 / n, 6)
        return {name: w for name in self._sharpes}

    def _inverse_vol_weights(self) -> dict[str, float]:
        """
        Inverse-Volatilität: weight_i = (1/vol_i) / Σ(1/vol_j)

        Strategien mit unbekannter Volatilität (nan) bekommen Durchschnitts-Vol.
        Logik: Bei unbekanntem Risk nimm den konservativen Mittelwert.
        """
        names  = list(self._sharpes.keys())
        vols   = {n: self._vols.get(n, float("nan")) for n in names}

        # Durchschnitts-Vol für nan-Werte (konservativer Fallback)
        known_vols = [v for v in vols.values() if np.isfinite(v) and v > 1e-10]
        fallback   = float(np.mean(known_vols)) if known_vols else 1.0

        inv_vols = {
            n: 1.0 / (v if np.isfinite(v) and v > 1e-10 else fallback)
            for n, v in vols.items()
        }
        total = sum(inv_vols.values())
        if total <= 0:
            return self._equal_weights()

        return {n: round(iv / total, 6) for n, iv in inv_vols.items()}

    def _sharpe_weights(self) -> dict[str, float]:
        """
        Sharpe-gewichtet: weight_i = max(0, sharpe_i) / Σ max(0, sharpe_j)

        Strategien unter min_sharpe bekommen 0%.
        Fallback auf equal-weighted wenn alle unter min_sharpe.
        """
        eligible = {
            n: s for n, s in self._sharpes.items()
            if np.isfinite(s) and s > self.min_sharpe
        }
        if not eligible:
            return self._equal_weights()

        total = sum(eligible.values())
        weights = {}
        for name in self._sharpes:
            weights[name] = round(eligible[name] / total, 6) if name in eligible else 0.0
        return weights

    def capital_allocations(self) -> dict[str, float]:
        """
        Absolutes Kapital pro Strategie (gleiche Einheit wie total_capital).

        Returns:
            {strategy_name: capital_amount}
        """
        return {
            name: round(w * self.total_capital, 2)
            for name, w in self.allocations().items()
        }

    # ── Diagnostik ────────────────────────────────────────────────────────────

    def summary(self) -> str:
        """Lesbare Übersicht der Allokation."""
        weights = self.allocations()
        capital = self.capital_allocations()
        lines   = [
            f"── StrategyAllocator (mode={self.mode}, total={self.total_capital:,.0f}) ──"
        ]
        for name in sorted(self._sharpes):
            sharpe = self._sharpes[name]
            vol    = self._vols.get(name, float("nan"))
            w      = weights.get(name, 0.0)
            cap    = capital.get(name, 0.0)
            blocked = w == 0.0 and self.mode == "sharpe"
            s_str  = f"{sharpe:+.2f}" if np.isfinite(sharpe) else "n/a"
            v_str  = f"{vol:.1%}"     if np.isfinite(vol)    else "n/a"
            note   = "  [BLOCKED]" if blocked else ""
            lines.append(
                f"  {name:<30} Sharpe={s_str}  Vol={v_str}  "
                f"{w:.1%}  → {cap:>12,.0f}{note}"
            )
        return "\n".join(lines)

    def sharpes(self) -> dict[str, float]:
        """Aktueller Sharpe-Stand aller Strategien."""
        return dict(self._sharpes)

    def vols(self) -> dict[str, float]:
        """Aktueller Volatilitäts-Stand aller Strategien."""
        return dict(self._vols)

    def __repr__(self) -> str:
        return (
            f"StrategyAllocator(mode={self.mode!r}, "
            f"total={self.total_capital:,.0f}, "
            f"strategies={len(self._sharpes)})"
        )


# Rückwärtskompatibilität: SharpeAllocator → StrategyAllocator(mode="sharpe")
class SharpeAllocator(StrategyAllocator):
    """
    Rückwärtskompatible Subklasse — nutze StrategyAllocator(mode="sharpe") direkt.

    Empfehlung: StrategyAllocator(mode="inverse_vol") ist robuster.
    """
    def __init__(self, *, total_capital=100_000.0, min_sharpe=0.0, lookback_days=30):
        super().__init__(
            total_capital=total_capital,
            mode="sharpe",
            min_sharpe=min_sharpe,
            lookback_days=lookback_days,
        )
