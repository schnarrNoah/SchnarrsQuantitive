"""
momentum.py — Technische Indikatoren

EMA, SMA, ATR, RSI, Hurst.
Alle Funktionen geben pl.Expr zurück — kein Look-Ahead.
"""
from __future__ import annotations


import numpy as np
import polars as pl
try:
    from numba import njit
except ModuleNotFoundError:
    def njit(*args, **kwargs):  # noqa: E306
        return (lambda f: f) if args and callable(args[0]) else (lambda f: f)

# Prozess-weiter Cache für Hurst-Berechnungen.
# Key: (n_rows, period, val_at_0, val_at_25%, val_at_50%, val_at_75%, val_at_end)
# Trifft bei wiederholten Aufrufen mit denselben Daten (z.B. Sensitivity-Trials).
# Zwischen unabhängigen Pipeline-Runs via clear_hurst_cache() leeren.
_HURST_CACHE: dict[tuple, np.ndarray] = {}
_HURST_CACHE_MAX = 32


def clear_hurst_cache() -> None:
    """
    Leert den prozess-weiten Hurst-Cache.

    Aufrufen am Start jedes Pipeline-Runs um zu verhindern dass Cache-Einträge
    aus früheren Runs (andere Daten, anderer Zeitraum) bis zu 32 × ~24 MB
    RAM belegen ohne je wieder genutzt zu werden.
    """
    _HURST_CACHE.clear()


@njit(fastmath=True, cache=True)
def _rs_single(log_arr: np.ndarray, start: int, period: int) -> np.float64:
    """R/S für ein Preisfenster. Gibt -1.0 zurück wenn S ≈ 0 (degeneriert)."""
    n = period - 1  # Anzahl Log-Renditen

    # Pass 1: Mittelwert der Log-Renditen
    mean = 0.0
    for j in range(n):
        mean += log_arr[start + j + 1] - log_arr[start + j]
    mean /= n

    # Pass 2: Kumulierte Abweichung (R) und Varianz (ddof=1)
    cum = 0.0
    cum_max = 0.0
    cum_min = 0.0
    var = 0.0
    for j in range(n):
        lr = log_arr[start + j + 1] - log_arr[start + j]
        d = lr - mean
        cum += d
        var += d * d
        if cum > cum_max:
            cum_max = cum
        if cum < cum_min:
            cum_min = cum

    R = cum_max - cum_min
    s = np.sqrt(var / (n - 1)) if n > 1 else 0.0
    return R / s if s > 1e-10 else -1.0


@njit(fastmath=True, cache=True)
def _hurst_numba(log_arr: np.ndarray, period: int) -> np.ndarray:
    """Hurst R/S für alle Fenster — float32-Output."""
    n = len(log_arr)
    out = np.full(n, np.nan, dtype=np.float32)
    log_denom = np.log(np.float64(period - 1))
    m = n - period + 1

    for i in range(m):
        rs = _rs_single(log_arr, i, period)
        if rs > 0.0:
            h = np.log(rs) / log_denom
            if h < 0.0:
                h = 0.0
            elif h > 1.0:
                h = 1.0
            out[i + period - 1] = np.float32(h)
        # rs <= 0 (degeneriert): bleibt nan

    return out


def ema(n: int, col: str = "c") -> pl.Expr:
    """
    Exponentieller Moving Average über N Perioden.
    Wilders Smoothing (adjust=False) — identisch mit TradingView.
    """
    return pl.col(col).ewm_mean(span=n, adjust=False).cast(pl.Float32)


def sma(n: int, col: str = "c") -> pl.Expr:
    """Simple Moving Average über N Perioden."""
    return pl.col(col).rolling_mean(n).cast(pl.Float32)


def atr(n: int = 14) -> pl.Expr:
    """
    Average True Range über N Perioden.
    TR = max(H−L, |H−PrevC|, |L−PrevC|)
    Ideal für dynamische SL-Platzierung.
    """
    prev_c = pl.col("c").shift(1)
    tr = pl.max_horizontal(
        pl.col("h") - pl.col("l"),
        (pl.col("h") - prev_c).abs(),
        (pl.col("l") - prev_c).abs(),
    )
    return tr.ewm_mean(span=n, adjust=False).cast(pl.Float32)


def rsi(n: int = 14, col: str = "c") -> pl.Expr:
    """
    Relative Strength Index über N Perioden.
    Wertebereich 0–100. Overbought > 70, Oversold < 30.
    """
    delta = pl.col(col).diff()
    gain  = delta.clip(lower_bound=0).ewm_mean(com=n - 1, adjust=False)
    loss  = (-delta).clip(lower_bound=0).ewm_mean(com=n - 1, adjust=False)
    rs    = gain / loss
    return (100 - (100 / (1 + rs))).cast(pl.Float32)


def hurst(period: int = 100, col: str = "c") -> pl.Expr:
    """
    Hurst Exponent (Rescaled Range) auf einem rollenden Fenster.

    Misst ob eine Preisreihe Gedächtnis hat:
        H < 0.5  — Mean-Reverting  (anti-persistent, dreht nach jedem Move um)
        H = 0.5  — Random Walk     (keine Struktur)
        H > 0.5  — Trending        (persistent, Bewegungen setzen sich fort)

    Implementierung: R/S-Analyse (Rescaled Range).
        1. Log-Renditen des Fensters
        2. Kumulierte Abweichung vom Mittelwert
        3. R = max(cum_dev) − min(cum_dev)
        4. S = std(log_renditen)
        5. H = log(R/S) / log(N−1)

    Ergebnis: pl.Expr mit Werten in [0.0, 1.0], dtype Float32.
    Erste (period−1) Werte sind null/NaN.

    Args:
        period: Fenstergröße (Default 100). Minimum ~50 für stabile Werte.
        col:    Quellspalte (Default "c" für Close)

    Referenzen:
        Hurst, H.E. (1951). Long-term storage capacity of reservoirs.
            Transactions of the American Society of Civil Engineers, 116, 770–799.
        Peters, E.E. (1994). Fractal Market Analysis. Wiley.
            (Anwendung der R/S-Analyse auf Finanzzeitreihen)
    """
    p = int(period)

    def _rs_vectorized(s: pl.Series) -> pl.Series:
        arr = s.to_numpy()
        if arr.dtype != np.float64:
            arr = arr.astype(np.float64)
        n = len(arr)

        if n < p:
            return pl.Series(np.full(n, np.nan, dtype=np.float32)).fill_nan(None)

        # Fingerprint-Cache: 7 Werte + Period identifizieren den Datensatz
        # praktisch eindeutig — kostet ~100ns statt mehrerer Sekunden bei Cache-Treffer.
        q = n // 4
        _key = (n, p,
                float(arr[0]), float(arr[q]), float(arr[2 * q]),
                float(arr[3 * q]), float(arr[-1]))
        if _key in _HURST_CACHE:
            return pl.Series(_HURST_CACHE[_key], dtype=pl.Float32).fill_nan(None)
        if len(_HURST_CACHE) >= _HURST_CACHE_MAX:
            _HURST_CACHE.pop(next(iter(_HURST_CACHE)))

        log_arr = np.log(np.maximum(arr, 1e-10))
        result  = _hurst_numba(log_arr, p)

        _HURST_CACHE[_key] = result
        return pl.Series(result, dtype=pl.Float32).fill_nan(None)

    return pl.col(col).map_batches(_rs_vectorized, return_dtype=pl.Float32)
