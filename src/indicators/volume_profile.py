"""
VolumeProfileProcessor — Tages-Volumenprofil (VAH / VAL / POC)
==============================================================

Berechnet das Volumenprofil des Vortages und macht es der aktuellen
Session als forward-gefüllte Spalten verfügbar.

Verwendung in prepare_features():
    from src.indicators.volume_profile import volume_profile_daily

    def prepare_features(self, lf):
        return volume_profile_daily(lf)

Ausgabe-Spalten (prev_day_*):
    prev_day_vah  — Value Area High des Vortages
    prev_day_val  — Value Area Low  des Vortages
    prev_day_poc  — Point of Control des Vortages

Algorithmus pro Tag:
    1. Preis-Range in `bins` gleich breite Buckets aufteilen
    2. Volumen jeder Kerze proportional zu ihrem Anteil an den Buckets verteilen
    3. POC   = Bucket mit dem meisten Volumen
    4. VA    = Buckets expandieren von POC aus bis value_area_pct erreicht
    5. VAL   = untere Kante der Value Area
    6. VAH   = obere Kante der Value Area

Hinweis:
    Column-Guard: bereits vorhandene prev_day_*-Spalten werden nicht neu berechnet.
    Braucht OHLCV-Spalten (o, h, l, c, v) — keine Tick-Daten nötig.
"""
from __future__ import annotations


import numpy as np
import polars as pl


def volume_profile_daily(
    lf: pl.LazyFrame,
    *,
    bins: int = 50,
    value_area_pct: float = 0.70,
) -> pl.LazyFrame:
    """
    Fügt prev_day_vah / prev_day_val / prev_day_poc zum LazyFrame hinzu.

    Das Profil des Vortages ist ab der ersten Kerze des aktuellen Tages
    bekannt und bleibt den ganzen Tag konstant (forward-fill).

    Parameters
    ----------
    lf             : Eingabe-LazyFrame mit o, h, l, c, v
    bins           : Anzahl Preis-Buckets pro Tag (Default 50)
    value_area_pct : Anteil des Volumens in der Value Area (Default 0.70 = 70 %)
    """
    if "prev_day_vah" in lf.collect_schema().names():
        return lf

    lf = lf.with_columns(pl.col("t").dt.date().alias("_date"))

    def _compute_day_for_group(day_df: pl.DataFrame) -> pl.DataFrame:
        poc, val, vah = _profile_for_day(
            day_df["h"].to_numpy().astype(float),
            day_df["l"].to_numpy().astype(float),
            day_df["v"].to_numpy().astype(float),
            bins,
            value_area_pct,
        )
        return pl.DataFrame({
            "_date": [day_df["_date"][0]],
            "_poc":  pl.Series([poc],  dtype=pl.Float32),
            "_val":  pl.Series([val],  dtype=pl.Float32),
            "_vah":  pl.Series([vah],  dtype=pl.Float32),
        })

    _profile_schema = {
        "_date": pl.Date,
        "_poc":  pl.Float32,
        "_val":  pl.Float32,
        "_vah":  pl.Float32,
    }

    profiles = (
        lf.select(["_date", "h", "l", "v"])
          .group_by("_date", maintain_order=True)
          .map_groups(_compute_day_for_group, schema=_profile_schema)
          .sort("_date")
          .with_columns([
              pl.col("_poc").shift(1).alias("prev_day_poc"),
              pl.col("_val").shift(1).alias("prev_day_val"),
              pl.col("_vah").shift(1).alias("prev_day_vah"),
          ])
          .select(["_date", "prev_day_poc", "prev_day_val", "prev_day_vah"])
    )

    return lf.join(profiles, on="_date", how="left").drop("_date")


# ── Interner Algorithmus ───────────────────────────────────────────────────────

def _profile_for_day(
    highs: np.ndarray,
    lows: np.ndarray,
    volumes: np.ndarray,
    bins: int,
    va_pct: float,
) -> tuple[float, float, float]:
    """
    Berechnet (poc, val, vah) für einen einzelnen Tag.

    Gibt (mid, mid, mid) zurück wenn die Range degeneriert ist (z.B. 1 Kerze).
    """
    if len(highs) == 0:
        return 0.0, 0.0, 0.0

    day_high = float(highs.max())
    day_low  = float(lows.min())

    if day_high <= day_low:
        mid = (day_high + day_low) / 2.0
        return mid, mid, mid

    edges = np.linspace(day_low, day_high, bins + 1)

    # Vollständig vektorisiert: (N_candles, bins) overlap-Matrix in einem Aufruf
    overlaps      = np.maximum(
        0.0,
        np.minimum(highs[:, None], edges[None, 1:]) -
        np.maximum(lows[:, None], edges[None, :-1]),
    )
    candle_ranges = np.maximum(highs - lows, 1e-10)[:, None]
    bin_vol       = (volumes[:, None] * overlaps / candle_ranges).sum(axis=0)

    poc_idx  = int(np.argmax(bin_vol))
    poc      = float((edges[poc_idx] + edges[poc_idx + 1]) / 2.0)

    total    = bin_vol.sum()
    if total == 0.0:
        return poc, float(day_low), float(day_high)

    target   = total * va_pct
    lo = hi  = poc_idx
    va_vol   = bin_vol[poc_idx]

    while va_vol < target:
        can_lo = lo > 0
        can_hi = hi < bins - 1
        if not can_lo and not can_hi:
            break
        next_lo = bin_vol[lo - 1] if can_lo else -1.0
        next_hi = bin_vol[hi + 1] if can_hi else -1.0
        if next_hi >= next_lo:
            hi    += 1
            va_vol += bin_vol[hi]
        else:
            lo    -= 1
            va_vol += bin_vol[lo]

    return poc, float(edges[lo]), float(edges[hi + 1])
