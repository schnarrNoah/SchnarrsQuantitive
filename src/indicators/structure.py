"""
structure.py — Marktstruktur, Crossover, Level-Checks, HTF-Helpers

Enthält:
  - Rolling High / Low (rollierende Maxima/Minima — kein bestätigter Pivot)
  - Higher High / Lower Low (rolling-basiert, für einfache Breakout-Signale)
  - Break of Structure (BOS, rolling-basiert — für bestätigte Pivots: Asset.break_of_structure_bull())
  - Generische Crossover- und Level-Signale
  - HTF-Spalten-Accessor (nach MTFProcessor.resample())
  - trigger_long / trigger_short (Signal-Registration)

Alle Funktionen geben pl.Expr zurück — kein Look-Ahead.
"""
from __future__ import annotations


import polars as pl


# ─────────────────────────────────────────────
# ROLLING HIGH / LOW
# (rollierende Extrema — kein beidseitig bestätigter Swing-Pivot)
# ─────────────────────────────────────────────

def rolling_high(lookback: int = 10) -> pl.Expr:
    """Höchstes High der letzten N Kerzen (exkl. aktuelle)."""
    return pl.col("h").shift(1).rolling_max(lookback)


def rolling_low(lookback: int = 10) -> pl.Expr:
    """Tiefstes Low der letzten N Kerzen (exkl. aktuelle)."""
    return pl.col("l").shift(1).rolling_min(lookback)


# Aliases für Rückwärtskompatibilität
swing_high = rolling_high
swing_low = rolling_low


def higher_high(lookback: int = 10) -> pl.Expr:
    """True wenn aktuelles High > rollendes Maximum der letzten N Kerzen."""
    return pl.col("h") > rolling_high(lookback)


def lower_low(lookback: int = 10) -> pl.Expr:
    """True wenn aktuelles Low < rollendes Minimum der letzten N Kerzen."""
    return pl.col("l") < rolling_low(lookback)


# ─────────────────────────────────────────────
# BREAK OF STRUCTURE
# ─────────────────────────────────────────────

def break_of_structure_bull(lookback: int = 20) -> pl.Expr:
    """Bullischer BOS: Close bricht über das rollende High (kein bestätigter Pivot).
    Für bestätigte Swings: Asset.break_of_structure_bull()."""
    return pl.col("c") > rolling_high(lookback)


def break_of_structure_bear(lookback: int = 20) -> pl.Expr:
    """Bärischer BOS: Close bricht unter das rollende Low (kein bestätigter Pivot).
    Für bestätigte Swings: Asset.break_of_structure_bear()."""
    return pl.col("c") < rolling_low(lookback)


def bos_bull_active(lookback: int = 20, window: int = 10) -> pl.Expr:
    """
    True wenn ein bullischer BOS in den letzten `window` Kerzen aufgetreten ist.
    Bleibt aktiv damit der Preis nach dem Strukturbruch in eine FVG retracieren kann.
    """
    return (
        break_of_structure_bull(lookback)
        .cast(pl.Int32)
        .fill_null(0)
        .rolling_sum(window_size=window) > 0
    )


def bos_bear_active(lookback: int = 20, window: int = 10) -> pl.Expr:
    """
    True wenn ein bärischer BOS in den letzten `window` Kerzen aufgetreten ist.
    """
    return (
        break_of_structure_bear(lookback)
        .cast(pl.Int32)
        .fill_null(0)
        .rolling_sum(window_size=window) > 0
    )


# ─────────────────────────────────────────────
# CROSSOVER & LEVEL-CHECKS
# ─────────────────────────────────────────────

def crossed_above(fast: pl.Expr, slow: pl.Expr) -> pl.Expr:
    """True wenn `fast` in dieser Kerze erstmals über `slow` kreuzt."""
    return (fast > slow) & (fast.shift(1) <= slow.shift(1))


def crossed_below(fast: pl.Expr, slow: pl.Expr) -> pl.Expr:
    """True wenn `fast` in dieser Kerze erstmals unter `slow` kreuzt."""
    return (fast < slow) & (fast.shift(1) >= slow.shift(1))


def above_level(price_col: str, level_col: str) -> pl.Expr:
    """True wenn `price_col` über `level_col` liegt."""
    return pl.col(price_col) > pl.col(level_col)


def below_level(price_col: str, level_col: str) -> pl.Expr:
    """True wenn `price_col` unter `level_col` liegt."""
    return pl.col(price_col) < pl.col(level_col)


def in_zone(price_col: str, top_col: str, bottom_col: str) -> pl.Expr:
    """True wenn `price_col` zwischen `bottom_col` und `top_col` liegt."""
    return (pl.col(price_col) >= pl.col(bottom_col)) & (
        pl.col(price_col) <= pl.col(top_col)
    )


def price_broke_above(level_col: str, price_col: str = "c") -> pl.Expr:
    """
    True wenn Close diese Kerze über `level_col` schließt,
    vorherige Kerze aber noch darunter war.
    """
    return (pl.col(price_col) > pl.col(level_col)) & (
        pl.col(price_col).shift(1) <= pl.col(level_col).shift(1)
    )


def price_broke_below(level_col: str, price_col: str = "c") -> pl.Expr:
    """
    True wenn Close diese Kerze unter `level_col` schließt,
    vorherige Kerze aber noch darüber war.
    """
    return (pl.col(price_col) < pl.col(level_col)) & (
        pl.col(price_col).shift(1) >= pl.col(level_col).shift(1)
    )


# ─────────────────────────────────────────────
# HTF — Multi-Timeframe Helpers
#
# Voraussetzung: MTFProcessor.resample(lf, tf) in prepare_features().
# ─────────────────────────────────────────────

def htf_bull(timeframe: str) -> pl.Expr:
    """True wenn der letzte abgeschlossene HTF-Candle bullisch ist."""
    return pl.col(f"htf_{timeframe}_bull")


def htf_bear(timeframe: str) -> pl.Expr:
    """True wenn der letzte abgeschlossene HTF-Candle bärisch ist."""
    return pl.col(f"htf_{timeframe}_bull").not_()


def htf_open(timeframe: str) -> pl.Expr:
    """Open des letzten abgeschlossenen HTF-Candles."""
    return pl.col(f"htf_{timeframe}_open")


def htf_close(timeframe: str) -> pl.Expr:
    """Close des letzten abgeschlossenen HTF-Candles."""
    return pl.col(f"htf_{timeframe}_close")


def htf_high(timeframe: str) -> pl.Expr:
    """High des letzten abgeschlossenen HTF-Candles."""
    return pl.col(f"htf_{timeframe}_high")


def htf_low(timeframe: str) -> pl.Expr:
    """Low des letzten abgeschlossenen HTF-Candles."""
    return pl.col(f"htf_{timeframe}_low")


def htf_level_swept_high(timeframe: str, window: int = 10) -> pl.Expr:
    """
    True wenn der Preis in den letzten `window` Kerzen das HTF-High überschritten hat.
    Voraussetzung: MTFProcessor.resample(lf, timeframe).
    """
    swept = (pl.col("h") > pl.col(f"htf_{timeframe}_high")).fill_null(False)
    return swept.cast(pl.Int32).rolling_sum(window_size=window) > 0


def htf_level_swept_low(timeframe: str, window: int = 10) -> pl.Expr:
    """
    True wenn der Preis in den letzten `window` Kerzen das HTF-Low unterschritten hat.
    Voraussetzung: MTFProcessor.resample(lf, timeframe).
    """
    swept = (pl.col("l") < pl.col(f"htf_{timeframe}_low")).fill_null(False)
    return swept.cast(pl.Int32).rolling_sum(window_size=window) > 0


# ─────────────────────────────────────────────
# SIGNAL REGISTRATION
# ─────────────────────────────────────────────

def trigger_long(lf: pl.LazyFrame, signal: pl.Expr) -> pl.LazyFrame:
    """Registriert ein Long-Signal (setzt long_sig-Spalte)."""
    return lf.with_columns(signal.fill_null(False).alias("long_sig"))


def trigger_short(lf: pl.LazyFrame, signal: pl.Expr) -> pl.LazyFrame:
    """Registriert ein Short-Signal (setzt short_sig-Spalte)."""
    return lf.with_columns(signal.fill_null(False).alias("short_sig"))
