from __future__ import annotations

import polars as pl

# Maximale Lebensdauer einer FVG-Zone in Kerzen (1-Min-Daten: 1440 = 24h).
# Kein Strategie-Parameter — nicht optimieren, um Overfitting zu vermeiden.
FVG_MAX_AGE = 1440


def fvg_zones(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Bereitet aktive FVG-Zonen auf — wiederverwendbar für alle Strategien.

    Ruft fvg_1min() automatisch auf wenn bull_fvg noch nicht vorhanden ist.
    Kann direkt ohne vorherigen fvg_1min()-Aufruf verwendet werden.

    Fügt hinzu:
        active_bull_fvg_top / _bottom  — aktive bullische FVG-Zone (oder None)
        active_bear_fvg_top / _bottom  — aktive bärische FVG-Zone (oder None)
        _bull_epoch / _bear_epoch      — Epochs für Erst-Entry-Filter in logic()

    Schritte:
        Pass 1 — Forward-fill + Epoch-Counter
        Pass 2 — Mitigation-Flag (cum_max) + Age-Counter (int_range) gleichzeitig
        Pass 3 — Null-out: beide Bedingungen (mitigated OR zu alt) in einem when/then

    Column-Guard: bereits vorhandene active_*-Spalten werden nicht überschrieben.
    """
    schema = lf.collect_schema().names()
    if "active_bull_fvg_top" in schema:
        return lf  # bereits berechnet (z.B. von anderer Strategie in diesem Lauf)

    if "bull_fvg" not in schema:
        lf = fvg_1min(lf)

    # ── Pass 1: Forward-fill + Epoch-Counter ─────────────────────────────────
    lf = lf.with_columns([
        pl.when(pl.col("bull_fvg")).then(pl.col("bull_fvg_top"))   .otherwise(None)
          .forward_fill().alias("active_bull_fvg_top"),
        pl.when(pl.col("bull_fvg")).then(pl.col("bull_fvg_bottom")).otherwise(None)
          .forward_fill().alias("active_bull_fvg_bottom"),
        pl.when(pl.col("bear_fvg")).then(pl.col("bear_fvg_top"))   .otherwise(None)
          .forward_fill().alias("active_bear_fvg_top"),
        pl.when(pl.col("bear_fvg")).then(pl.col("bear_fvg_bottom")).otherwise(None)
          .forward_fill().alias("active_bear_fvg_bottom"),
        pl.col("bull_fvg").cast(pl.Int32).cum_sum().alias("_bull_epoch"),
        pl.col("bear_fvg").cast(pl.Int32).cum_sum().alias("_bear_epoch"),
    ])

    # ── Pass 2: Kumulative Mitigation-Zähler + Row-Index (kein over()) ────────
    # Ersetzt over()-Partitionierung durch globale cum_sum + forward_fill.
    # Strategie: "hat Bedingung je True gewesen seit letztem FVG?" =
    #   current_csum > baseline_csum (Wert beim Epoche-Start, forward_gefüllt)
    lf = lf.with_columns([
        (pl.col("l") < pl.col("active_bull_fvg_bottom")).fill_null(False)
            .cast(pl.Int32).cum_sum().alias("_bull_csum"),
        (pl.col("h") > pl.col("active_bear_fvg_top")).fill_null(False)
            .cast(pl.Int32).cum_sum().alias("_bear_csum"),
        pl.int_range(0, pl.len()).alias("_row_nr"),
    ])

    # ── Pass 3: Null-out (Mitigation + Zeitverfall, kein over()) ─────────────
    # Baselines: cum_sum / Row-Index am Start der jeweiligen Epoche.
    # shift(1) an FVG-Rows gibt den Wert VOR dem FVG → korrekte Baseline.
    # forward_fill trägt die Baseline bis zum nächsten FVG weiter.
    bull_base  = pl.when(pl.col("bull_fvg")).then(pl.col("_bull_csum").shift(1).fill_null(0)).otherwise(None).forward_fill().fill_null(0)
    bear_base  = pl.when(pl.col("bear_fvg")).then(pl.col("_bear_csum").shift(1).fill_null(0)).otherwise(None).forward_fill().fill_null(0)
    bull_start = pl.when(pl.col("bull_fvg")).then(pl.col("_row_nr")).otherwise(None).forward_fill().fill_null(0)
    bear_start = pl.when(pl.col("bear_fvg")).then(pl.col("_row_nr")).otherwise(None).forward_fill().fill_null(0)

    bull_valid = (pl.col("_bull_csum") <= bull_base) & ((pl.col("_row_nr") - bull_start) <= FVG_MAX_AGE)
    bear_valid = (pl.col("_bear_csum") <= bear_base) & ((pl.col("_row_nr") - bear_start) <= FVG_MAX_AGE)

    lf = lf.with_columns([
        pl.when(bull_valid).then(pl.col("active_bull_fvg_top"))   .otherwise(None).alias("active_bull_fvg_top"),
        pl.when(bull_valid).then(pl.col("active_bull_fvg_bottom")).otherwise(None).alias("active_bull_fvg_bottom"),
        pl.when(bear_valid).then(pl.col("active_bear_fvg_top"))   .otherwise(None).alias("active_bear_fvg_top"),
        pl.when(bear_valid).then(pl.col("active_bear_fvg_bottom")).otherwise(None).alias("active_bear_fvg_bottom"),
    ]).drop("_bull_csum", "_bear_csum", "_row_nr")

    return lf


def fvg_1min(df: pl.LazyFrame) -> pl.LazyFrame:
    return df.with_columns([
        # Bullish FVG
        (pl.col("l") > pl.col("h").shift(2)).alias("bull_fvg"),
        pl.col("l").alias("bull_fvg_top"),
        pl.col("h").shift(2).alias("bull_fvg_bottom"),

        # Bearish FVG
        (pl.col("h") < pl.col("l").shift(2)).alias("bear_fvg"),
        pl.col("l").shift(2).alias("bear_fvg_top"),
        pl.col("h").alias("bear_fvg_bottom")
    ]).with_columns([
        # Nulls (durch shift) sauber zu False konvertieren
        pl.col("bull_fvg").fill_null(False),
        pl.col("bear_fvg").fill_null(False)
    ])