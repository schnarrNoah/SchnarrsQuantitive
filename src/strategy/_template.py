"""
StrategyName — Kurzbeschreibung

Hypothese:
  Was ist der Edge? Warum sollte dieser Setup funktionieren?

Logik:
  Long  : Bedingung A + Bedingung B + ...
  Short : symmetrisch / anders

  SL    : Wo?
  TP    : RRR x oder fixes Level
"""
from __future__ import annotations


from src.core.engine.base import BaseStrategy, Param
from src.signals.asset import Asset
from src.signals.builder import Signal, RiskProfile
# from src.signals.session import Session
# from src.signals.sequence import Sequence
# from src.signals.tf import TF


class StrategyNameStrategy(BaseStrategy):

    # ── Assets ────────────────────────────────────────────────────────────────
    # Config (config.yaml) listet alle Assets die geladen werden:
    #   assets: ["data/BTCUSDT", "data/ETHUSDT", "data/SOLUSDT"]
    #
    # TRADE_ASSETS — auf diesen Assets wird run_strategy() ausgeführt (je 1 Leg).
    # Leer = erstes Asset aus config.
    # Alle geladenen Assets sind in entry_rules() als self.{ticker} verfügbar.
    #
    # Beispiel Basket:
    #   TRADE_ASSETS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    #
    # Beispiel Signal-Kontext:
    #   TRADE_ASSETS = ["ETHUSDT"]   # ETH tradet, BTC/SOL als self.btcusdt / self.solusdt

    # ── Parameter ─────────────────────────────────────────────────────────────
    # Param(default, low=..., high=..., step=...)   → wird von Optuna optimiert
    # Param(default)                                → fester Wert, nicht optimiert
    # .lookback_for()  → Warmup-Berechnung: rollierende Fenster (z.B. ATR-Periode)
    # .remember_for()  → Warmup-Berechnung: Event-Persistence (z.B. remember_bars)

    PARAMS = {
        # "rrr":           Param(2.0, low=1.5, high=4.0, step=0.5),
        # "atr_period":    Param(14,  low=7,   high=28).lookback_for(),
        # "swing_bars":    Param(5,   low=3,   high=10).lookback_for(),
        # "remember_bars": Param(5,   low=2,   high=10).remember_for(),
    }

    # ── Account-Heat (optional) ───────────────────────────────────────────────
    # Nur für Account-Level-Limits — Trade-Risiko (break_even, trailing) direkt
    # in strat.long(risk=...) / strat.short(risk=...) setzen.

    def configure_risk(self):
        pass
        # self.risk.daily_loss_limit(0.03)
        # self.risk.weekly_drawdown_limit(0.10)

    # ── Phase 1: Vor dem Trade ────────────────────────────────────────────────

    def entry_rules(self, lf):
        asset = Asset()
        strat = Signal(lf)

        # ── Sessions (lokal, kein sessions() Override nötig) ──────────────────
        # Session.high / Session.low registrieren Compute-Dep automatisch.
        # ny   = Session("ny")         # Zeitfilter + Extrema
        # lo   = Session("lo")
        # asia = Session("as")

        # ── Kontext-Asset ──────────────────────────────────────────────────────
        # btc = Asset("btcusdt")

        # ── HTF-Richtung (MTF auto-registriert) ───────────────────────────────
        # htf_bull = asset.tf("1h").is_bullish()
        # htf_bear = asset.tf("4h").is_bearish()

        # ── Regime-Filter ─────────────────────────────────────────────────────
        # mr   = asset.mean_reverting()          # Hurst < 0.45
        # tr   = asset.trending()                # Hurst > 0.55
        # rng  = asset.is_ranging()              # Bias ≈ 0

        # ── Candlestick-Patterns ───────────────────────────────────────────────
        # setup   = asset.is_inside_bar().remember_for(bars=self.remember_bars)
        # trigger = asset.is_engulfing_bull()

        # ── FVG (auto-registriert) ─────────────────────────────────────────────
        # in_fvg = asset.in_bull_fvg()

        # ── CVD / VWAP (auto-registriert — kein prepare_features nötig) ───────
        # bias = asset.above_vwap() & asset.cvd_rising()

        # ── N-Candle Scanner (auto-registriert) ───────────────────────────────
        # ref = asset.highest_high_ref(window=3)

        # ── Sequenz (mehrstufige Setups — kein .build() nötig) ────────────────
        # long_setup = (
        #     Sequence()
        #     .then(asset.swept_low(),         within=30)
        #     .then(asset.absorbed_sellers(),   within=10)   # CVD auto-registriert
        # )
        # strat.long(when=ny.is_active() & long_setup, sl=asset.swing_low, tp_rrr=self.rrr)

        # ── Market Orders ─────────────────────────────────────────────────────
        strat.long(
            when   = asset.is_bullish(),   # ← ersetzen
            sl     = asset.swing_low,      # SwingDetector auto-registriert
            tp_rrr = 2.0,
            risk   = RiskProfile(break_even_at=1.0),   # ← optional, entfernen wenn nicht nötig
        )
        strat.short(
            when   = asset.is_bearish(),   # ← ersetzen
            sl     = asset.swing_high,
            tp_rrr = 2.0,
            risk   = RiskProfile(break_even_at=1.0),
        )

        # ── Limit Orders ──────────────────────────────────────────────────────
        # strat.long(when=setup, at=asset.bear_fvg_top, expires_after=5,
        #            sl=asset.swing_low, tp_rrr=self.rrr, risk=RiskProfile(break_even_at=1.0))

        # ── Dedup ──────────────────────────────────────────────────────────────
        # strat.trades_per_day(1)

        return strat

    # ── Phase 3: Exit-Plan ────────────────────────────────────────────────────
    # Default: ruft strat.build() auf. Nur überschreiben wenn Exit-Settings
    # nicht bereits in entry_rules via long(sl=..., tp_rrr=...) gesetzt wurden.

    def exit_rules(self, strat):
        return strat.build()
