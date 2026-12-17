"""
LondonBreakout — Asia Range Breakout zu London Open

Hypothese:
  Die Asia-Session (00:00–06:00 UTC) bildet eine Konsolidierungsrange.
  Zu Beginn der London-Session (08:00 UTC) bricht der Markt typischerweise
  aus dieser Range heraus. Der erste Close über asia.high triggert Long,
  der erste Close unter asia.low triggert Short.

Logik:
  Long  : lo.is_active()                              [innerhalb des Trading-Fensters]
           + asia.range_is_wide(min_range)             [dünne Ranges filtern]
           + asset.breaks_above(asia.high)             [Ausbruch über Asia-High]
           + asset.above_sma(bias_sma_period)          [1-Min SMA als Richtungsbias]
           + asset.trending()                          [Hurst: persistentes Regime]
           + real_buy()                                [Delta-Bestätigung, nur Tick-Daten]
  Short : symmetrisch

  SL    : gegenüberliegende Asia-Seite (asia.low / asia.high)
  TP1   : partial close bei tp1_r × Risk → Rest läuft weiter
  Trail : Trailing Stop nach break_even_r
  Dedup : max 1 Long-, 1 Short-Signal pro Kalendertag

SMA-Bias statt HTF-Kerzenfarbe:
  Der frühere bias_tf-Filter ("4h Kerze grün") prüfte nur die Farbe einer
  einzelnen Kerze — sehr rauschy. asset.above_sma(period) misst ob der Preis
  strukturell über dem gleitenden Mittelwert liegt — robusterer Richtungsbias.

Regime-Filter (Hurst):
  Breakouts haben die höchste Trefferquote in trendenden Märkten (H > threshold).
  In Range-Phasen entstehen die meisten False Breakouts. Der Hurst-Filter
  unterdrückt diese direkt an der Quelle.
"""
from __future__ import annotations


from src.core.engine.base import BaseStrategy, Param
from src.signals.asset import Asset
from src.signals.session import Session
from src.signals.builder import Signal, RiskProfile


class LondonBreakoutStrategy(BaseStrategy):

    PARAMS = {
        "window":               Param(15,    low=10,  high=20).lookback_for(),
        "min_range":            Param(1.0,   low=0.5, high=3.0,  step=0.1),
        "atr_period":           Param(200,   low=100, high=400,  step=50).lookback_for(),
        "rrr":                  Param(2.0,   low=1.5, high=4.0,  step=0.5),
        "bias_sma_period":      Param(200,   low=100, high=500,  step=50).lookback_for(),
        "hurst_period":         Param(100,   low=50,  high=200,  step=25).lookback_for(),
        "hurst_thresh":         Param(0.55,  low=0.50, high=0.65, step=0.05),
        # Risk Management
        "break_even_r":         Param(1.0),
        "trailing_r":           Param(1.0),
        "tp1_r":                Param(1.0,   low=0.5, high=2.0,  step=0.5),
        "tp1_size":             Param(0.5,   low=0.3, high=0.7,  step=0.1),
        "stagnation_exit_bars": Param(30,    low=10,  high=90).remember_for(),
        "delta_exit_bars":      Param(15,    low=5,   high=60).remember_for(),
    }

    def configure_risk(self):
        (self.risk
            .exit_on_stagnation(self.stagnation_exit_bars)
            .exit_on_adverse_delta(self.delta_exit_bars))

    def entry_rules(self, lf):
        lo   = Session("lo").first(self.window)
        asia = Session("as")
        asset = Asset()
        strat = Signal(lf)

        wide     = asia.range_is_wide(min_atr=self.min_range, atr_period=self.atr_period)
        trending = asset.trending(period=self.hurst_period, threshold=self.hurst_thresh)
        bull     = asset.above_sma(self.bias_sma_period)
        bear     = asset.below_sma(self.bias_sma_period)

        trade_risk = RiskProfile(
            break_even_at=self.break_even_r,
            trailing_stop=self.trailing_r,
            partial_tp=(self.tp1_r, self.tp1_size),
        )

        strat.long(
            when = lo.is_active() & wide & trending & bull & asset.breaks_above(asia.high),
            sl   = asia.low,
            tp_rrr = self.rrr,
            risk = trade_risk,
        )
        strat.short(
            when = lo.is_active() & wide & trending & bear & asset.breaks_below(asia.low),
            sl   = asia.high,
            tp_rrr = self.rrr,
            risk = trade_risk,
        )
        strat.trades_per_day(1)
        strat.confirm_with_delta()
        return strat
