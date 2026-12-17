"""
obv.py — On-Balance-Volume

Laufende Summe des Volumens, vorzeichenbehaftet nach Preisrichtung:
    OBV_t = OBV_{t-1} + v_t   wenn c_t > c_{t-1}
    OBV_t = OBV_{t-1} - v_t   wenn c_t < c_{t-1}
    OBV_t = OBV_{t-1}         sonst

Keine Reset, keine Optionen — reine laufende Summe (Pine-Original: cum()).
"""
from __future__ import annotations

import polars as pl


def obv(close_col: str = "c", volume_col: str = "v") -> pl.Expr:
    """On-Balance-Volume als pl.Expr. Erste Zeile (diff=null) zählt als 0-Change."""
    diff = pl.col(close_col).diff()
    direction = pl.when(diff > 0).then(1).when(diff < 0).then(-1).otherwise(0)
    return (direction * pl.col(volume_col)).cum_sum().cast(pl.Float32)
