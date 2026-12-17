"""
slippage.py — Slippage-Modelle für den Backtesting-Simulator

Drei Modelle:

  flat            Pauschale (bisheriges Verhalten):
                    slip = flat_rate
                  Einfachste Annahme — kein Bezug zu Trade-Größe oder Volumen.

  linear_impact   Spread + lineare Markttiefe:
                    slip = spread_rate + (order_size / candle_volume) * impact_factor
                  Realistisch für kleine bis mittlere Positionen.
                  Je größer der Trade relativ zum Kerzvolumen, desto mehr Slippage.

  sqrt_impact     Spread + Wurzel-Markttiefe (Almgren-Chriss):
                    slip = spread_rate + sqrt(order_size / candle_volume) * impact_factor
                  Realistischer für große Orders — wächst langsamer als linear.
                  Industrie-Standard bei institutionellen Execution-Modellen.

Verwendung in config.yaml:

    backtest:
      slippage_model:
        model: "linear_impact"
        spread_rate: 0.0005      # 0.05% Bid/Ask-Spread-Komponente
        impact_factor: 0.01      # Markttiefe-Koeffizient

    # oder einfach flat (bisheriges Verhalten):
      slippage_model:
        model: "flat"
        flat_rate: 0.0001

Verwendung in Code (Notebook / QuickBacktest):

    from src.simulation.slippage import SlippageModel

    model = SlippageModel.linear(spread_rate=0.0005, impact_factor=0.01)
    qb = QuickBacktest("data/BTCUSDT", ..., slippage_model=model)
"""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class SlippageModel:
    """
    Konfiguriert das Slippage-Modell für den JIT-Simulator.

    Attributes:
        model:         "flat" | "linear_impact" | "sqrt_impact"
        flat_rate:     Slippage-Fraction bei model="flat"
        spread_rate:   Fixer Spread-Anteil bei Impact-Modellen (Bid/Ask-Spread)
        impact_factor: Markttiefe-Koeffizient (Stärke des Market-Impact)
    """

    model:         str   = "flat"
    flat_rate:     float = 0.0001
    spread_rate:   float = 0.0
    impact_factor: float = 0.0

    def __post_init__(self):
        valid = ("flat", "linear_impact", "sqrt_impact")
        if self.model not in valid:
            raise ValueError(
                f"SlippageModel.model muss einer von {valid} sein, got {self.model!r}"
            )
        if self.flat_rate < 0 or self.spread_rate < 0 or self.impact_factor < 0:
            raise ValueError("Alle Slippage-Parameter müssen >= 0 sein.")

    # ── JIT-Parameter ─────────────────────────────────────────────────────────

    @property
    def jit_params(self) -> dict:
        """
        Parameter-Dict für jit_simulator.
        Extrahiert die drei Skalare die der JIT braucht.
        """
        if self.model == "flat":
            return dict(slippage=self.flat_rate,  spread_rate=0.0,              impact_factor=0.0, sqrt_mode=0)
        if self.model == "linear_impact":
            return dict(slippage=0.0,             spread_rate=self.spread_rate, impact_factor=self.impact_factor, sqrt_mode=0)
        # sqrt_impact
        return         dict(slippage=0.0,         spread_rate=self.spread_rate, impact_factor=self.impact_factor, sqrt_mode=1)

    # ── Factory-Methoden ─────────────────────────────────────────────────────

    @classmethod
    def flat(cls, rate: float = 0.0001) -> "SlippageModel":
        """Pauschale Slippage. Kein Volumenbezug."""
        return cls(model="flat", flat_rate=rate)

    @classmethod
    def linear(cls, *, spread_rate: float = 0.0005, impact_factor: float = 0.01) -> "SlippageModel":
        """
        Lineares Impact-Modell.

        Formel: slip = spread_rate + (order_size / candle_volume) * impact_factor

        Typische Werte für Binance BTC/USDT:
          spread_rate=0.0005  (0.05% Taker-Spread)
          impact_factor=0.01  (bei 1% des Kerzvolumens → 0.01% zusätzliche Slippage)
        """
        return cls(model="linear_impact", spread_rate=spread_rate, impact_factor=impact_factor)

    @classmethod
    def sqrt(cls, *, spread_rate: float = 0.0005, impact_factor: float = 0.005) -> "SlippageModel":
        """
        Square-Root Impact-Modell (Almgren-Chriss).

        Formel: slip = spread_rate + sqrt(order_size / candle_volume) * impact_factor

        Realistischer für größere Orders — Markttiefe wächst sublinear.
        """
        return cls(model="sqrt_impact", spread_rate=spread_rate, impact_factor=impact_factor)

    @classmethod
    def from_config(cls, cfg: dict) -> "SlippageModel":
        """Lädt SlippageModel aus einem config.yaml-Dict."""
        return cls(
            model=cfg.get("model", "flat"),
            flat_rate=cfg.get("flat_rate", 0.0001),
            spread_rate=cfg.get("spread_rate", 0.0),
            impact_factor=cfg.get("impact_factor", 0.0),
        )

    # ── Darstellung ───────────────────────────────────────────────────────────

    def describe(self) -> str:
        if self.model == "flat":
            return f"flat({self.flat_rate*100:.4f}%)"
        tag = "linear" if self.model == "linear_impact" else "sqrt"
        return f"{tag}(spread={self.spread_rate*100:.4f}%, impact={self.impact_factor})"
