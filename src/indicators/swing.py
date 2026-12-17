"""
SwingDetector — Kausal korrekte Swing High / Low Erkennung

Erkennt lokale Hochs (Pivot Highs) und Tiefs (Pivot Lows) auf einem beliebigen
Timeframe und stellt den jeweils letzten bestätigten Swing-Level auf dem
1-Min-Frame bereit.

Swing High bei HTF-Bar i:
    h[i] > max(h[i-left .. i-1])   ← linke Seite
    h[i] > max(h[i+1  .. i+right]) ← rechte Seite (Bestätigung)

Kausalitäts-Garantie:
    Die rechte Seite braucht `right` zukünftige Bars zur Bestätigung.
    Das Signal wird daher um `right` Bars nach hinten verschoben:
        confirmed_swing_high[i + right] = is_swing_high[i]
    → Kein Look-Ahead-Bias. Dieselbe Methode wie MTFProcessor.

    Formel für max(h[i+1 .. i+right]) ohne Lookahead-Zugriff:
        h.shift(-right).rolling_max(right) bei Index i
        = max(shifted[i-right+1 .. i])
        = max(h[i+1], h[i+2], ..., h[i+right])
    Korrekt für i >= right-1. Die ersten (right-1) Bars liegen im Warmup.

Verwendung in prepare_features():
    from src.indicators.swing import SwingDetector

    # Primäres Asset (ETH) — Spalten h, l
    lf = SwingDetector.compute(lf, left=3, right=3, tf="10m")
    # → Spalten: last_swing_high, last_swing_low

    # Kontext-Asset (BTC) — Spalten btcusdt_h, btcusdt_l
    lf = SwingDetector.compute_context(lf, context_prefix="btcusdt", left=3, right=3, tf="10m")
    # → Spalten: btcusdt_last_swing_high, btcusdt_last_swing_low

Unterstützte Timeframe-Formate (wie MTFProcessor):
    "15s"  "30s"  (Sekunden)
    "5"  "10"  "15"  "30"  (Minuten, bare Zahl)
    "1h"  "2h"  "4h"  "1d"  (Stunden / Tag)
"""
from __future__ import annotations


import polars as pl
from src.indicators.mtf import _to_pl_duration


def _swing_levels(
    htf: pl.LazyFrame,
    *,
    high_col: str,
    low_col: str,
    left: int,
    right: int,
    out_high: str,
    out_low: str,
) -> pl.LazyFrame:
    """
    Berechnet last_swing_high und last_swing_low auf einem HTF-LazyFrame.

    Args:
        htf      : HTF-LazyFrame mit high_col und low_col (sortiert nach t)
        high_col : Name der High-Spalte
        low_col  : Name der Low-Spalte
        left     : Anzahl Bars links (Voraussetzung)
        right    : Anzahl Bars rechts (Bestätigung, erzeugt Shift)
        out_high : Name der Ausgabe-Spalte für letztes Swing High
        out_low  : Name der Ausgabe-Spalte für letztes Swing Low

    Returns:
        HTF-LazyFrame mit zusätzlichen Spalten out_high und out_low.
        Werte werden forward-gefüllt — jede Bar kennt den letzten Swing-Level.
    """
    h = pl.col(high_col)
    l = pl.col(low_col)

    # ── Linke Seite: max/min der `left` vorangehenden Bars (kausal) ──────────
    # shift(1) schließt die aktuelle Bar aus → nur echte Vorgänger
    left_high_max = h.shift(1).rolling_max(left)
    left_low_min  = l.shift(1).rolling_min(left)

    # ── Rechte Seite: max/min der nächsten `right` Bars ──────────────────────
    # h.shift(-right).rolling_max(right) bei Index i
    #   = max(h[i+1], h[i+2], ..., h[i+right])
    # Beweis: shifted[j] = h[j+right]; rolling_max(right) bei i
    #   = max(shifted[i-right+1..i]) = max(h[i+1..i+right]) ✓
    right_high_max = h.shift(-right).rolling_max(right)
    right_low_min  = l.shift(-right).rolling_min(right)

    # ── Swing-Erkennung (noch lookahead-behaftet durch rechte Seite) ─────────
    is_swing_high = (h > left_high_max) & (h > right_high_max)
    is_swing_low  = (l < left_low_min)  & (l < right_low_min)

    # ── Kausal machen: shift(right) → erst nach Bestätigung sichtbar ─────────
    # confirmed_high[i] = True  →  Swing High bei Bar i-right bestätigt
    # swing_high_lvl[i] = h[i-right]  →  Level des Swing Highs bei Bar i-right
    confirmed_high = is_swing_high.shift(right).fill_null(False)
    confirmed_low  = is_swing_low.shift(right).fill_null(False)
    swing_high_lvl = h.shift(right)
    swing_low_lvl  = l.shift(right)

    # ── Forward-fill: letzter bekannter Swing-Level an jeder Bar ─────────────
    return htf.with_columns([
        pl.when(confirmed_high)
          .then(swing_high_lvl)
          .otherwise(None)
          .forward_fill()
          .alias(out_high),
        pl.when(confirmed_low)
          .then(swing_low_lvl)
          .otherwise(None)
          .forward_fill()
          .alias(out_low),
    ])


class SwingDetector:
    """
    Fügt last_swing_high / last_swing_low (kausal) zum 1-Min-LazyFrame hinzu.

    Beide Methoden teilen dieselbe interne Implementierung (_join_swings).
    Column-Guard: bereits vorhandene Spalten werden nicht neu berechnet.
    """

    @staticmethod
    def compute(
        lf: pl.LazyFrame,
        *,
        left: int,
        right: int,
        tf: str,
    ) -> pl.LazyFrame:
        """
        Swing-Levels für das primäre Asset (Spalten h, l).

        Args:
            lf    : 1-Min LazyFrame mit Spalten t, h, l (sortiert nach t)
            left  : Bars links des Pivot für Bestätigung (≥ 1)
            right : Bars rechts des Pivot für Bestätigung (≥ 1)
            tf    : Timeframe-String, z.B. "10m", "15m", "1h"

        Fügt hinzu:
            last_swing_high — Level des letzten bestätigten Swing Highs
            last_swing_low  — Level des letzten bestätigten Swing Lows
        """
        if "last_swing_high" in lf.collect_schema().names():
            return lf

        return SwingDetector._join_swings(
            lf,
            high_col="h",
            low_col="l",
            left=left,
            right=right,
            tf=tf,
            out_high="last_swing_high",
            out_low="last_swing_low",
        )

    @staticmethod
    def compute_context(
        lf: pl.LazyFrame,
        *,
        context_prefix: str,
        left: int,
        right: int,
        tf: str,
    ) -> pl.LazyFrame:
        """
        Swing-Levels für ein Kontext-Asset (Spalten {prefix}_h, {prefix}_l).

        Args:
            lf             : 1-Min LazyFrame mit gejointen Kontext-Spalten
            context_prefix : Ticker-Prefix, z.B. "btcusdt"
            left           : Bars links des Pivot für Bestätigung (≥ 1)
            right          : Bars rechts des Pivot für Bestätigung (≥ 1)
            tf             : Timeframe-String, z.B. "10m", "15m", "1h"

        Fügt hinzu:
            {prefix}_last_swing_high
            {prefix}_last_swing_low
        """
        out_high = f"{context_prefix}_last_swing_high"
        if out_high in lf.collect_schema().names():
            return lf

        return SwingDetector._join_swings(
            lf,
            high_col=f"{context_prefix}_h",
            low_col=f"{context_prefix}_l",
            left=left,
            right=right,
            tf=tf,
            out_high=out_high,
            out_low=f"{context_prefix}_last_swing_low",
        )

    @staticmethod
    def _join_swings(
        lf: pl.LazyFrame,
        *,
        high_col: str,
        low_col: str,
        left: int,
        right: int,
        tf: str,
        out_high: str,
        out_low: str,
    ) -> pl.LazyFrame:
        """
        Kernimplementierung: Resample → Swing-Berechnung → join_asof zurück.

        Timestamp-Shift (identisch zu MTFProcessor):
            Candle [14:00–15:00) erhält nach Shift Key 15:00.
            join_asof(backward) findet damit automatisch den letzten
            abgeschlossenen HTF-Candle ohne explizites forward_fill.
        """
        polars_tf = _to_pl_duration(tf)   # gibt Polars-Format-String zurück

        # 1. HTF-Aggregation: OHLC der relevanten Spalten auf tf resampeln
        htf = (
            lf.select(["t", high_col, low_col])
              .with_columns(pl.col("t").set_sorted())
              .group_by_dynamic("t", every=polars_tf, closed="left", label="left")
              .agg([
                  pl.col(high_col).max().alias("_h"),
                  pl.col(low_col).min().alias("_l"),
              ])
              .sort("t")
              .with_columns(pl.col("t").set_sorted())
        )

        # 2. Swing-Levels auf dem HTF-Frame berechnen
        htf = _swing_levels(
            htf,
            high_col="_h",
            low_col="_l",
            left=left,
            right=right,
            out_high=out_high,
            out_low=out_low,
        )

        # 3. Timestamp-Shift: abgeschlossener Candle erst NACH seinem Ende sichtbar
        htf = (
            htf.select(["t", out_high, out_low])
               .with_columns(pl.col("t").dt.offset_by(polars_tf).alias("t"))
               .with_columns(pl.col("t").set_sorted())
        )

        # 4. join_asof zurück auf 1-Min-Frame
        #    strategy="backward" → letzter HTF-Timestamp ≤ t_1min
        lf = (
            lf.with_columns(pl.col("t").set_sorted())
              .join_asof(htf, on="t", strategy="backward")
        )

        return lf
