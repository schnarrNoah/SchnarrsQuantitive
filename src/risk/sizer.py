"""
sizer.py — Position-Sizing für den Backtesting-Simulator

Bestimmt WIE GROSS eine Position ist:
  - risk_percent:   Risiko pro Trade als Anteil des Kapitals (z.B. 0.01 = 1%)
  - max_leverage:   Maximaler Leverage-Multiplikator (begrenzt Positionsgröße)
  - max_concurrent: Maximale Anzahl gleichzeitig offener Positionen

Kelly-Integration:
  kelly_fraction > 0 aktiviert adaptives Sizing via apply_kelly().
  Typischer WFO-Workflow: IS-Trade-Log → apply_kelly() → OOS nutzt neues risk_percent.
"""

from __future__ import annotations

import polars as pl


class PositionSizer:
    """
    Konfiguriert das Position-Sizing für eine Strategie.

    Wird vom RiskManager verwaltet und via build_sim_params() an den
    JIT-Simulator übergeben.

    Kelly-Integration:
        sizer = PositionSizer(risk_percent=0.01, kelly_fraction=0.5)
        sizer.apply_kelly(is_trade_log)   # WFO: nach IS-Lauf aufrufen
        # → risk_percent wird automatisch angepasst

    Args:
        risk_percent:   Risiko pro Trade als Fraktion des Kapitals (0.01 = 1%)
        max_leverage:   Max. Leverage-Multiplikator (10.0 = 10× Kapital)
        max_concurrent: Max. gleichzeitig offene Positionen
        kelly_fraction: Kelly-Fraktion für adaptives Sizing (0 = deaktiviert,
                        0.5 = Half-Kelly empfohlen)
    """

    def __init__(
        self,
        risk_percent:       float,
        *,
        max_leverage:       float = 10.0,
        max_concurrent:     int   = 1,
        kelly_fraction:     float = 0.0,
        risk_per_trade_cap: float = 0.0,
    ):
        if not 0 < risk_percent <= 1.0:
            raise ValueError(f"risk_percent muss in (0, 1] liegen, got {risk_percent}")
        if max_leverage < 1.0:
            raise ValueError(f"max_leverage muss >= 1.0 sein, got {max_leverage}")
        if max_concurrent < 1:
            raise ValueError(f"max_concurrent muss >= 1 sein, got {max_concurrent}")
        if not 0.0 <= kelly_fraction <= 1.0:
            raise ValueError(f"kelly_fraction muss in [0, 1] liegen, got {kelly_fraction}")
        if risk_per_trade_cap < 0.0:
            raise ValueError(f"risk_per_trade_cap muss >= 0 sein, got {risk_per_trade_cap}")

        self.risk_percent       = float(risk_percent)
        self.max_leverage       = float(max_leverage)
        self.max_concurrent     = int(max_concurrent)
        self._kelly_fraction    = float(kelly_fraction)
        self.risk_per_trade_cap = float(risk_per_trade_cap)

    # ── Kelly-Integration ─────────────────────────────────────────────────────

    def apply_kelly(
        self,
        trade_log: pl.DataFrame | None,
        *,
        min_trades: int   = 30,
        max_f:      float = 0.25,
        min_f:      float = 0.005,
    ) -> bool:
        """
        WFO-Hook: Berechnet Kelly-optimales risk_percent aus dem IS-Trade-Log
        und aktualisiert self.risk_percent.

        Nur aktiv wenn kelly_fraction > 0. Gibt False zurück wenn nicht genug
        Trades vorhanden — risk_percent bleibt dann unverändert (Fallback).

        Args:
            trade_log:  IS-Trade-Log (aus BaseStrategy.trade_log)
            min_trades: Mindest-Trades für reliable Schätzung
            max_f:      Maximale risk_percent (Safety-Cap)
            min_f:      Minimale risk_percent (Floor)

        Returns:
            True  wenn Kelly erfolgreich angewendet wurde
            False wenn Fallback auf unverändertes risk_percent
        """
        if self._kelly_fraction <= 0.0:
            return False

        from src.risk.kelly import compute_kelly
        kelly_f = compute_kelly(
            trade_log,
            fraction=self._kelly_fraction,
            min_trades=min_trades,
            max_f=max_f,
            min_f=min_f,
        )
        if kelly_f is None:
            return False

        self.risk_percent = kelly_f
        return True

    # ── Sizing API ────────────────────────────────────────────────────────────

    def use_kelly(self, fraction: float = 0.5) -> "PositionSizer":
        """
        Aktiviert Kelly-basiertes adaptives Sizing für WFO.

        Args:
            fraction: Kelly-Fraktion (0.5 = Half-Kelly empfohlen)
        """
        if not 0 < fraction <= 1.0:
            raise ValueError(f"fraction muss in (0, 1] liegen, got {fraction}")
        self._kelly_fraction = float(fraction)
        return self

    def __repr__(self) -> str:
        kelly = f", kelly={self._kelly_fraction:.0%}" if self._kelly_fraction > 0 else ""
        return (
            f"PositionSizer(risk={self.risk_percent:.1%}, "
            f"leverage={self.max_leverage}×, "
            f"concurrent={self.max_concurrent}{kelly})"
        )
