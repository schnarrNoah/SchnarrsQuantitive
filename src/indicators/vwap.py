"""
VWAPProcessor — Volume Weighted Average Price mit Tages-Reset
=============================================================

Berechnet das tägliche VWAP und die VWAP-Standardabweichung.

    VWAP     = Σ(typical × vol) / Σ(vol)          reset täglich um Mitternacht UTC
    VWAP_Std = sqrt(Σ(vol × typical²) / Σ(vol) − VWAP²)

    typical = (high + low + close) / 3

Close > VWAP   → Preis über fairem intraday Wert (Kaufdruck)
VWAP-Bänder   → Überausdehnung ±1σ / ±2σ / ±3σ

Verwendung in prepare_features():
    from src.indicators.vwap import vwap_daily

    def prepare_features(self, lf):
        return vwap_daily(lf)

Voraussetzung:
    v-Spalte (Volumen) muss vorhanden sein.
    Graceful: kein Eingriff wenn v-Spalte fehlt.

Ausgabe-Spalten:
    vwap      — Volume Weighted Average Price, täglich zurückgesetzt (Float32)
    vwap_std  — Volumen-gewichtete Standardabweichung vom VWAP (Float32)
"""
from __future__ import annotations


import polars as pl


def vwap_daily(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Fügt vwap und vwap_std Spalten (Daily-Reset) hinzu.

    Graceful: gibt lf unverändert zurück wenn v-Spalte fehlt.
    Column-Guard: bereits vorhandene vwap-Spalte wird nicht überschrieben.
    """
    schema = lf.collect_schema().names()

    if "v" not in schema:
        return lf

    if "vwap" in schema:
        return lf

    date_key    = pl.col("t").dt.date()
    typical     = (pl.col("h") + pl.col("l") + pl.col("c")) / 3.0
    vol         = pl.col("v")

    cum_vol     = vol.cum_sum().over(date_key).replace(0, None)
    cum_tp_vol  = (typical * vol).cum_sum().over(date_key)
    cum_tp2_vol = (typical * typical * vol).cum_sum().over(date_key)

    # VWAP = Σ(tp × v) / Σ(v)
    vwap_expr = (cum_tp_vol / cum_vol).cast(pl.Float32)

    # VWAP_Std = sqrt(E[tp²] − E[tp]²)  via Verschiebungssatz — kein Look-Ahead
    vwap_std_expr = (
        (cum_tp2_vol / cum_vol - (cum_tp_vol / cum_vol).pow(2))
        .clip(lower_bound=0)   # numerische Stabilität bei floating-point Fehlern
        .sqrt()
        .cast(pl.Float32)
    )

    return lf.with_columns([
        vwap_expr.alias("vwap"),
        vwap_std_expr.alias("vwap_std"),
    ])
