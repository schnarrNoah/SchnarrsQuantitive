"""
liquidity.py — Smart Money Concepts & Liquidität

Fair Value Gaps (FVG), Liquidity Sweeps, SL/TP-Helfer.

SMC-Konzepte:
  - FVG (Fair Value Gap): Ungleichgewicht zwischen drei Kerzen, das als
    Magnet für zukünftige Preisbewegungen gilt.
  - Liquidity Sweep: institutionelles Abräumen von Stop-Orders über/unter
    bekannten Swing-Niveaus, bevor der echte Move startet.
  - SL/TP: Unified-Helper für ATR-, Swing- und Session-basierte Stops.

Voraussetzungen:
  - FVG-Funktionen: filter_fvg.fvg_1min() + fvg_zones() in prepare_features()
  - sl(session=): SessionProcessor.extrema() in prepare_features()
  - Liquidity Sweeps: keine Voraussetzung (rollierend berechnet)
"""
from __future__ import annotations


import polars as pl
from src.indicators.momentum import atr as _atr
from src.indicators.structure import rolling_high, rolling_low


# ─────────────────────────────────────────────
# FAIR VALUE GAP (FVG)
# ─────────────────────────────────────────────

def touched_bull_fvg() -> pl.Expr:
    """
    True wenn der aktuelle Low-Preis in eine bullische FVG-Zone eintritt.
    Voraussetzung: filter_fvg.fvg_1min() — Spalten bull_fvg_top / bull_fvg_bottom.
    """
    return (
        (pl.col("l") >= pl.col("bull_fvg_bottom"))
        & (pl.col("l") <= pl.col("bull_fvg_top"))
    )


def touched_bear_fvg() -> pl.Expr:
    """
    True wenn der aktuelle High-Preis in eine bärische FVG-Zone eintritt.
    Voraussetzung: filter_fvg.fvg_1min() — Spalten bear_fvg_top / bear_fvg_bottom.
    """
    return (
        (pl.col("h") >= pl.col("bear_fvg_bottom"))
        & (pl.col("h") <= pl.col("bear_fvg_top"))
    )


def in_active_fvg(direction: str, *, mode: str = "close") -> pl.Expr:
    """
    True wenn der Preis in der aktiven (forward-gefüllten + mitigation-bereinigten)
    FVG-Zone liegt.

    Voraussetzung: prepare_features() hat active_bull_fvg_top / active_bull_fvg_bottom
    (bzw. bear) gesetzt.

    direction : "bull" → Long-Setup (Retracement in Bullish FVG)
                "bear" → Short-Setup (Retracement in Bearish FVG)
    mode      : "close" → Schlusskurs muss innerhalb der Zone liegen
                "wick"  → Wick berührt Zone (low für bull, high für bear)
    """
    if direction == "bull":
        top    = pl.col("active_bull_fvg_top")
        bottom = pl.col("active_bull_fvg_bottom")
        price  = pl.col("l") if mode == "wick" else pl.col("c")
    elif direction == "bear":
        top    = pl.col("active_bear_fvg_top")
        bottom = pl.col("active_bear_fvg_bottom")
        price  = pl.col("h") if mode == "wick" else pl.col("c")
    else:
        raise ValueError("direction muss 'bull' oder 'bear' sein")

    return (price >= bottom) & (price <= top)


# ─────────────────────────────────────────────
# LIQUIDITY SWEEPS
# ─────────────────────────────────────────────

def liquidity_sweep_high(lookback: int = 20) -> pl.Expr:
    """
    Bullischer Liquidity Sweep: Wick bricht über Swing-High,
    Close schließt darunter zurück (Rejection).

    Zeigt institutionelles Abräumen von Sell-Stops über den Hochs.
    """
    prev_swing = rolling_high(lookback)
    return (pl.col("h") > prev_swing) & (pl.col("c") < prev_swing)


def liquidity_sweep_low(lookback: int = 20) -> pl.Expr:
    """
    Bärischer Liquidity Sweep: Wick bricht unter Swing-Low,
    Close schließt darüber zurück (Rejection).

    Zeigt institutionelles Abräumen von Buy-Stops unter den Tiefs.
    """
    prev_swing = rolling_low(lookback)
    return (pl.col("l") < prev_swing) & (pl.col("c") > prev_swing)


# ─────────────────────────────────────────────
# SL / TP HELPERS
# ─────────────────────────────────────────────

def sl(
    direction: str,
    *,
    atr: float | None = None,
    swing: int | None = None,
    session: str | None = None,
    buffer: float = 0.0,
    period: int = 14,
) -> pl.Expr:
    """
    Unified Stop-Loss Expression. Genau ein Modus muss gesetzt sein:

      atr=<mult>      → entry ± ATR(period) × mult
      swing=<bars>    → rolling_min/max(swing) ± buffer
      session=<name>  → session_low / session_high  (z.B. "lo", "as")

    Verwendung in logic():
      lf = lf.with_columns([
          sl("long",  atr=1.5, period=14).alias("sl_long"),
          sl("short", swing=120, buffer=0.5).alias("sl_short"),
          sl("long",  session="as").alias("sl_long"),
      ])
    """
    n_modes = (atr is not None) + (swing is not None) + (session is not None)
    if n_modes != 1:
        raise ValueError("sl(): genau ein Modus muss gesetzt sein — atr=, swing= oder session=.")
    if direction not in ("long", "short"):
        raise ValueError("sl(): direction muss 'long' oder 'short' sein.")

    if atr is not None:
        atr_expr = _atr(period)
        if direction == "long":
            return pl.col("entry_long") - atr_expr * atr
        return pl.col("entry_short") + atr_expr * atr

    if swing is not None:
        if direction == "long":
            return pl.col("l").rolling_min(swing) - buffer
        return pl.col("h").rolling_max(swing) + buffer

    # session mode
    if direction == "long":
        return pl.col(f"{session}_low") - _atr(period) * buffer
    return pl.col(f"{session}_high") + _atr(period) * buffer


def tp(
    direction: str,
    rrr: float = 2.0,
    *,
    session: str | None = None,
    htf: str | None = None,
) -> pl.Expr:
    """
    Unified Take-Profit Expression.

    Modi (höchstens einer):
      (kein Kwarg)    → fixes RRR aus entry und sl_long/sl_short
      session=<name>  → nächstes Session-Hoch/Tief (z.B. "lo")
      htf=<tf>        → HTF-Extremum (z.B. "1h")

    Voraussetzung bei RRR-Modus: sl_long/sl_short bereits als Spalten gesetzt.
    """
    if session is not None and htf is not None:
        raise ValueError("tp(): maximal ein Modus (session= oder htf=) darf gesetzt sein.")
    if direction not in ("long", "short"):
        raise ValueError("tp(): direction muss 'long' oder 'short' sein.")

    if session is not None:
        if direction == "long":
            return pl.col(f"{session}_high")
        return pl.col(f"{session}_low")

    if htf is not None:
        if direction == "long":
            return pl.col(f"htf_{htf}_high")
        return pl.col(f"htf_{htf}_low")

    # fixed RRR
    if direction == "long":
        return pl.col("entry_long") + (pl.col("entry_long") - pl.col("sl_long")) * rrr
    return pl.col("entry_short") - (pl.col("sl_short") - pl.col("entry_short")) * rrr
