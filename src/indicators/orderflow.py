"""
orderflow.py — Taker Order Flow & Delta-Analyse

Analysiert den Kauf-/Verkaufsdruck auf Basis von Tick-Daten.

Binance-Konvention:
  is_buyer_maker=False → Taker Buy  → buy_vol
  is_buyer_maker=True  → Taker Sell → sell_vol
  Delta = buy_vol - sell_vol

Interpretation:
  Delta > 0  → Taker Buyer dominant (Kaufdruck)
  Delta < 0  → Taker Seller dominant (Verkaufsdruck)

Voraussetzung: TickReader (Tick-Parquets mit buy_vol + sell_vol).
Graceful: Funktionen die buy_vol/sell_vol brauchen sollten in prepare_features()
          hinter einer Null-Prüfung stehen, wenn OHLCV-Only möglich ist.
"""
from __future__ import annotations


import polars as pl
from src.indicators.candle import is_bullish, is_bearish


# ─────────────────────────────────────────────
# DELTA BASICS
# ─────────────────────────────────────────────

def delta() -> pl.Expr:
    """
    Taker-Delta pro Kerze: buy_vol − sell_vol.
    Positiv = mehr Kaufdruck, Negativ = mehr Verkaufsdruck.
    """
    return pl.col("buy_vol") - pl.col("sell_vol")


def delta_norm() -> pl.Expr:
    """
    Normalisiertes Delta: delta / volume. Wertebereich [−1, +1].
    Unabhängig von absoluter Kerzengröße — über Zeiträume vergleichbar.
    """
    return delta() / pl.col("v").replace(0, None)


def delta_ema(n: int = 14) -> pl.Expr:
    """EMA des Deltas über N Kerzen. Glättet Rauschen für Trendfilter."""
    return delta().ewm_mean(span=n, adjust=False)


def cumulative_delta(window: int = 20) -> pl.Expr:
    """
    Rollierendes Summen-Delta über `window` Kerzen (Fenster-CVD).
    Positiv = Netto-Kaufdruck über das Fenster.
    """
    return delta().rolling_sum(window_size=window)


def delta_positive() -> pl.Expr:
    """True wenn buy_vol > sell_vol (Netto-Kaufdruck)."""
    return delta() > 0


def delta_negative() -> pl.Expr:
    """True wenn sell_vol > buy_vol (Netto-Verkaufsdruck)."""
    return delta() < 0


# ─────────────────────────────────────────────
# DIVERGENZ
# ─────────────────────────────────────────────

def delta_divergence_bull(lookback: int = 10) -> pl.Expr:
    """
    Bullische Delta-Divergenz: Price macht tieferes Tief, Delta macht höheres Tief.
    Zeigt versteckten Kaufdruck — Seller können den Preis nicht weiter drücken.
    """
    price_lower_low   = pl.col("l") < pl.col("l").shift(lookback)
    delta_higher_low  = delta() > delta().shift(lookback)
    return price_lower_low & delta_higher_low


def delta_divergence_bear(lookback: int = 10) -> pl.Expr:
    """
    Bärische Delta-Divergenz: Price macht höheres Hoch, Delta macht tieferes Hoch.
    Zeigt versteckten Verkaufsdruck — Buyer können den Preis nicht weiter treiben.
    """
    price_higher_high = pl.col("h") > pl.col("h").shift(lookback)
    delta_lower_high  = delta() < delta().shift(lookback)
    return price_higher_high & delta_lower_high


# ─────────────────────────────────────────────
# ABSORPTION
# ─────────────────────────────────────────────

def delta_absorption_bull() -> pl.Expr:
    """
    Bullische Absorption: negativer Delta (Taker Sells dominieren),
    aber Kerze schließt bullisch. Limit Buyers absorbieren alle Market Sells.
    Starkes Kaufsignal — kein Follow-through trotz Verkaufsdruck.
    """
    return delta_negative() & is_bullish()


def delta_absorption_bear() -> pl.Expr:
    """
    Bärische Absorption: positiver Delta (Taker Buys dominieren),
    aber Kerze schließt bärisch. Limit Sellers absorbieren alle Market Buys.
    Starkes Verkaufssignal — kein Follow-through trotz Kaufdruck.
    """
    return delta_positive() & is_bearish()


# ─────────────────────────────────────────────
# CONFIRMED FLOW
# ─────────────────────────────────────────────

def real_buy() -> pl.Expr:
    """
    Echter Kaufdruck: positiver Delta UND bullische Kerze.
    Delta und Preis bestätigen sich — kein Absorption-Widerspruch.
    """
    return delta_positive() & is_bullish()


def real_sell() -> pl.Expr:
    """
    Echter Verkaufsdruck: negativer Delta UND bärische Kerze.
    Delta und Preis bestätigen sich — kein Absorption-Widerspruch.
    """
    return delta_negative() & is_bearish()
