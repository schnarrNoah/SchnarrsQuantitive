"""
vwap_deviation.py — Rollierender volumen-gewichteter Mittelwert + Abweichungs-Bänder

Im Unterschied zu vwap_daily (Tages-Reset, kumulativ) läuft hier ein rollierendes
Fenster fester Länge — gedacht für HTF-Bänder (z.B. 5m/15m-Kerzen), nicht an
Kalendertage gebunden.

    vwmean = Σ(c·v) / Σ(v)                über die letzten `length` Bars
    vwstd  = sqrt(Σ(v·c²)/Σv − vwmean²)   Verschiebungssatz, reine Rolling-Sums
    vwmad  = Σ(v·|c − vwmean|) / Σv       Numba — nicht als Rolling-Sum darstellbar
             (Mittelwert hängt vom selben Fenster ab, daher O(n·length)-Loop)
"""
from __future__ import annotations

import numpy as np
import polars as pl

try:
    from numba import njit
except ModuleNotFoundError:
    def njit(*args, **kwargs):
        return (lambda f: f) if args and callable(args[0]) else (lambda f: f)


def vwap_mean(length: int, close_col: str = "c", volume_col: str = "v") -> pl.Expr:
    """Rollierender volumen-gewichteter Mittelwert über `length` Bars."""
    c, v = pl.col(close_col), pl.col(volume_col)
    n = int(length)
    return ((c * v).rolling_sum(n) / v.rolling_sum(n)).cast(pl.Float32)


def vwap_stdev(length: int, close_col: str = "c", volume_col: str = "v") -> pl.Expr:
    """Rollierende volumen-gewichtete Standardabweichung (Verschiebungssatz, wie vwap_daily)."""
    c, v = pl.col(close_col), pl.col(volume_col)
    n = int(length)
    vsum    = v.rolling_sum(n)
    mean    = (c * v).rolling_sum(n) / vsum
    mean_sq = (c * c * v).rolling_sum(n) / vsum
    return (mean_sq - mean.pow(2)).clip(lower_bound=0).sqrt().cast(pl.Float32)


@njit(fastmath=True, cache=True)
def _vwap_mad_numba(close: np.ndarray, volume: np.ndarray, length: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float32)
    for i in range(length - 1, n):
        start = i - length + 1
        wsum = 0.0
        vsum = 0.0
        for j in range(start, i + 1):
            wsum += volume[j] * close[j]
            vsum += volume[j]
        if vsum <= 0.0:
            continue
        mean = wsum / vsum
        dsum = 0.0
        for j in range(start, i + 1):
            dsum += volume[j] * abs(close[j] - mean)
        out[i] = np.float32(dsum / vsum)
    return out


def vwap_mad(length: int, close_col: str = "c", volume_col: str = "v") -> pl.Expr:
    """Rollierende volumen-gewichtete Average Deviation (Numba, O(n·length))."""
    n = int(length)

    def compute(s: pl.Series) -> pl.Series:
        s = s.rechunk()
        df = s.struct.unnest()
        close  = df[close_col].to_numpy().astype(np.float64)
        volume = df[volume_col].to_numpy().astype(np.float64)
        result = _vwap_mad_numba(close, volume, n)
        return pl.Series(result, dtype=pl.Float32).fill_nan(None)

    return pl.struct([pl.col(close_col), pl.col(volume_col)]).map_batches(compute, return_dtype=pl.Float32)
