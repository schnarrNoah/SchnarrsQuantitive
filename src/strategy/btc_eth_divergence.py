"""
BTC/ETH Divergence — Liquidity Sweep Divergenz + FVG Mean Reversion (Lehrbeispiel)

Zeigt im Unterschied zu london_breakout.py: Multi-Asset-Kontext (mehrere
Einträge unter `assets` in config.yaml, TRADE_ASSETS wählt das Handels-Asset),
Sequence über mehrere Bedingungen, VWAP-Filter als Mean-Reversion-Bias.

Setup:
  1. Beide Assets (ETH + BTC) bauen denselben Swing High/Low auf.
  2. ETH bricht den Swing (Breaker), BTC scheitert (Failing) → Divergenz.
  3. ETH retraced mit FVG-Bildung, beide Assets pendeln align_tf-konform ein
     → Entry an der FVG-Mitte.

  Richtung: High gesweept → Short. Low gesweept → Long.
  SL: Swing-Level + ATR-Puffer. TP: fixes RRR.
"""
from __future__ import annotations

from src.core.engine.base import BaseStrategy, Param
from src.core.errors import PipelineConfigError
from src.signals.asset import Asset
from src.signals.builder import Signal, RiskProfile
from src.signals.sequence import Sequence


class EthBreakesDivergence(BaseStrategy):
    """ETH sweept Swing High/Low, BTC scheitert (Divergenz) → Trade: ETH."""

    TRADE_ASSETS = ["ETHUSDT"]

    PARAMS = {
        "swing_bars"   : Param(5,    low=1,    high=8 ).lookback_for(),
        "swing_tf"     : Param("15", choices=["5", "10", "15", "30", "1h"]),
        "setup_window" : Param(18,   low=5,    high=60).remember_for(),
        "align_tf"     : Param("15", choices=["3", "5", "10", "15"]),
        "atr_period"   : Param(12,   low=7,    high=21).lookback_for(),
        "sl_buffer"    : Param(1.6,  low=0.0,  high=2.0, step=0.1),
        "rrr"          : Param(4.0,  low=2.0,  high=6.0, step=0.5),
        "break_even_r" : Param(1.5,  low=0.5,  high=2.0, step=0.5),
        "tp1_r"        : Param(1.5,  low=1.0,  high=3.0, step=0.5),
        "tp1_size"     : Param(0.5,  low=0.25, high=0.75, step=0.25),
        "session"      : Param("ny", choices=["as", "lo", "ny", None]),
    }

    def entry_rules(self, lf):
        eth = Asset()
        btc = getattr(self, "btcusdt", None)
        if btc is None:
            raise PipelineConfigError(
                f"{type(self).__name__}: BTCUSDT ist nicht als Kontext-Asset geladen. "
                "Füge 'data/BTCUSDT' zu assets in der Config hinzu."
            )
        strat = Signal(lf)

        divergence_short    = eth.breaks_above(eth.swing_high) & btc.is_below(btc.swing_high)
        divergence_long     = eth.breaks_below(eth.swing_low)  & btc.is_above(btc.swing_low)
        confirmation_short  = eth.in_bear_fvg(mode="wick")
        confirmation_long   = eth.in_bull_fvg(mode="wick")

        short_setup = (
            Sequence()
            .then(divergence_short)
            .then(confirmation_short, within=self.setup_window)
            .build()
        )
        long_setup = (
            Sequence()
            .then(divergence_long)
            .then(confirmation_long, within=self.setup_window)
            .build()
        )

        # VWAP-Filter: Short nur über fairem Wert, Long nur darunter — verstärkt
        # den Mean-Reversion-Bias der Divergenz-Strategie.
        trade_risk = RiskProfile(
            break_even_at=self.break_even_r,
            partial_tp=(self.tp1_r, self.tp1_size),
        )
        strat.short(
            when   = eth.above_vwap() & short_setup & eth.aligned_bearish_with(btc, tf=int(self.align_tf)),
            at     = eth.bear_fvg_midpoint,
            sl     = eth.swing_sl(side="short", atr_period=self.atr_period, buffer=self.sl_buffer),
            tp_rrr = self.rrr,
            risk   = trade_risk,
        )
        strat.long(
            when   = eth.below_vwap() & long_setup & eth.aligned_bullish_with(btc, tf=int(self.align_tf)),
            at     = eth.bull_fvg_midpoint,
            sl     = eth.swing_sl(side="long",  atr_period=self.atr_period, buffer=self.sl_buffer),
            tp_rrr = self.rrr,
            risk   = trade_risk,
        )
        strat.one_signal_per_epoch(long_col="_bull_epoch", short_col="_bear_epoch")
        return strat
