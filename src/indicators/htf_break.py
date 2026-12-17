"""
HTF Break — Bärischer/Bullischer Break des letzten HTF-Candle-Extremums

Berechnet für einen beliebigen Timeframe (tf):

    ref_low_{tf}m   — Low der zuletzt abgeschlossenen bullischen HTF-Candle.
                      Bleibt nach bearish Break-Candle unverändert (= Reference Level).

    setup_{tf}m     — True auf dem ersten Basis-Bar nach Abschluss einer HTF-Candle die:
                        (a) bärisch ist (Close < Open)
                        (b) kein neues HTF-Hoch macht (High < vorheriges HTF-High)
                        (c) das ref_low_{tf}m bricht (Low < ref_low_{tf}m)

Verwendung in prepare_features():

    from src.indicators.mtf import MTFProcessor
    from src.indicators.htf_break import htf_bearish_break

    lf = MTFProcessor.resample(lf, "30")
    lf = htf_bearish_break(lf, "30")

Verwendung in entry_rules() — via AssetHTF (kein Polars auf L4):

    asset.tf("30").bearish_break_setup()  → Condition
    asset.tf("30").reference_low          → pl.Expr

Session-Filter (z.B. NY-Opening-Richtung) separat auf L4 ausdrücken:

    Session("ny").is_bullish() & asset.tf("30").bearish_break_setup()
"""
from __future__ import annotations


import polars as pl


def htf_bearish_break(
    lf: pl.LazyFrame,
    timeframe: str = "30",
) -> pl.LazyFrame:
    """
    Detectiert den bärischen Break des letzten bullischen HTF-Candle-Lows.

    Voraussetzung: MTFProcessor.resample(lf, timeframe) muss bereits aufgerufen
    worden sein (oder htf_{timeframe}_* Spalten müssen vorhanden sein).

    Column-Guard: überspringt die Berechnung wenn setup_{tf}m bereits existiert.

    Args:
        lf:        LazyFrame mit htf_{timeframe}_* Spalten (von MTFProcessor)
        timeframe: HTF-Timeframe als String, z.B. "30" für 30 Minuten
    """
    pfx         = f"htf_{timeframe}"
    ref_low_col = f"ref_low_{timeframe}m"
    setup_col   = f"setup_{timeframe}m"
    prev_h_tmp  = f"_htfb_{timeframe}_prev_h"

    if setup_col in lf.collect_schema().names():
        return lf

    # ── Transition: neue HTF-Candle abgeschlossen ─────────────────────────
    htf_changed = (
        pl.col(f"{pfx}_close") != pl.col(f"{pfx}_close").shift(1)
    ).fill_null(False)

    # ── Reference Low: letztes bullisches HTF-Candle-Low ─────────────────
    # Nur aktualisiert wenn die abgeschlossene Candle bullisch war.
    # Bei bearish Break-Candle bleibt das Level des letzten bullischen Low.
    lf = lf.with_columns(
        pl.when(pl.col(f"{pfx}_bull") & htf_changed)
          .then(pl.col(f"{pfx}_low"))
          .otherwise(None)
          .forward_fill()
          .alias(ref_low_col)
    )

    # ── Vorheriges HTF-High: bei Transition einfrieren ────────────────────
    # shift(1) an der Transition gibt das High des gerade abgelaufenen Periods.
    lf = lf.with_columns(
        pl.when(htf_changed)
          .then(pl.col(f"{pfx}_high").shift(1))
          .otherwise(None)
          .forward_fill()
          .alias(prev_h_tmp)
    )

    # ── Kern-Bedingung: bearish, kein neues Hoch, bricht Reference Low ────
    setup_expr = (
        htf_changed
        & (~pl.col(f"{pfx}_bull"))
        & pl.col(f"{pfx}_high").lt(pl.col(prev_h_tmp))
        & pl.col(f"{pfx}_low").lt(pl.col(ref_low_col))
    ).fill_null(False)

    lf = lf.with_columns(setup_expr.alias(setup_col))

    existing = lf.collect_schema().names()
    lf = lf.drop([c for c in [prev_h_tmp] if c in existing])

    return lf


def htf_bullish_break(
    lf: pl.LazyFrame,
    timeframe: str = "30",
) -> pl.LazyFrame:
    """
    Detectiert den bullischen Break des letzten bärischen HTF-Candle-Highs.

    Spiegel-Funktion zu htf_bearish_break():

        ref_high_{tf}m   — High der zuletzt abgeschlossenen bärischen HTF-Candle.
                           Bleibt nach bullish Break-Candle unverändert (= Reference Level).

        setup_{tf}m_bull — True auf dem ersten Basis-Bar nach Abschluss einer HTF-Candle die:
                             (a) bullisch ist (Close > Open)
                             (b) kein neues HTF-Tief macht (Low > vorheriges HTF-Low)
                             (c) das ref_high_{tf}m bricht (High > ref_high_{tf}m)

    Voraussetzung: MTFProcessor.resample(lf, timeframe) muss bereits aufgerufen worden sein.
    Column-Guard: überspringt die Berechnung wenn setup_{tf}m_bull bereits existiert.

    Args:
        lf:        LazyFrame mit htf_{timeframe}_* Spalten (von MTFProcessor)
        timeframe: HTF-Timeframe als String, z.B. "30" für 30 Minuten
    """
    pfx          = f"htf_{timeframe}"
    ref_high_col = f"ref_high_{timeframe}m"
    setup_col    = f"setup_{timeframe}m_bull"
    prev_l_tmp   = f"_htfb_{timeframe}_prev_l"

    if setup_col in lf.collect_schema().names():
        return lf

    # ── Transition: neue HTF-Candle abgeschlossen ─────────────────────────
    htf_changed = (
        pl.col(f"{pfx}_close") != pl.col(f"{pfx}_close").shift(1)
    ).fill_null(False)

    # ── Reference High: letztes bärisches HTF-Candle-High ─────────────────
    lf = lf.with_columns(
        pl.when(~pl.col(f"{pfx}_bull") & htf_changed)
          .then(pl.col(f"{pfx}_high"))
          .otherwise(None)
          .forward_fill()
          .alias(ref_high_col)
    )

    # ── Vorheriges HTF-Low: bei Transition einfrieren ─────────────────────
    lf = lf.with_columns(
        pl.when(htf_changed)
          .then(pl.col(f"{pfx}_low").shift(1))
          .otherwise(None)
          .forward_fill()
          .alias(prev_l_tmp)
    )

    # ── Kern-Bedingung: bullisch, kein neues Tief, bricht Reference High ──
    setup_expr = (
        htf_changed
        & pl.col(f"{pfx}_bull")
        & pl.col(f"{pfx}_low").gt(pl.col(prev_l_tmp))
        & pl.col(f"{pfx}_high").gt(pl.col(ref_high_col))
    ).fill_null(False)

    lf = lf.with_columns(setup_expr.alias(setup_col))

    existing = lf.collect_schema().names()
    lf = lf.drop([c for c in [prev_l_tmp] if c in existing])

    return lf
