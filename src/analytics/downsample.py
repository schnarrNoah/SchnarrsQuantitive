"""
downsample.py — Effizientes Downsampling für Charts

Zwei Strategien:

  resample_ohlc(df, every)
    → Polars group_by_dynamic: 1-Min Kerzen → 5/15/60-Min Kerzen
      Aggregation: O=first, H=max, L=min, C=last
      Voll vektorisiert, kein Python-Loop.

  auto_resample_ohlc(df, target_candles)
    → Wählt automatisch das passende Intervall um ~target_candles
      Kerzen zu erzeugen. Zeigt damit immer den vollen Zeitraum.

  lttb(t, y, n_out)
    → Largest-Triangle-Three-Buckets: reduziert Linien-Zeitreihen
      (z.B. Equity-Kurven) auf n_out Punkte mit minimalem visuellen Verlust.
      Behält Extrempunkte (Spitzen, Tiefen) — besser als naive Subsampling.
"""
from __future__ import annotations


import numpy as np
import polars as pl


# ── OHLC Resampling ───────────────────────────────────────────────────────────

_INTERVALS = [
    ("1m",   1),
    ("2m",   2),
    ("5m",   5),
    ("15m",  15),
    ("30m",  30),
    ("1h",   60),
    ("2h",   120),
    ("4h",   240),
    ("1d",   1440),
]


def resample_ohlc(df: pl.DataFrame, every: str) -> pl.DataFrame:
    """
    Aggregiert OHLC-Daten auf ein gröberes Intervall.

    every : Polars-Intervall-String, z.B. "5m", "1h", "4h", "1d"

    Ergebnis hat dieselben Spalten wie der Input (o, h, l, c, t).
    Zusätzliche Spalten (pnl_*, t_int, ...) werden nicht übertragen —
    diese Funktion ist nur für den Chart gedacht.
    """
    return (
        df.sort("t")
        .group_by_dynamic("t", every=every)
        .agg([
            pl.col("o").first(),
            pl.col("h").max(),
            pl.col("l").min(),
            pl.col("c").last(),
        ])
        .sort("t")
        .drop_nulls()
    )


def auto_resample_ohlc(df: pl.DataFrame, target_candles: int = 6000) -> tuple[pl.DataFrame, str]:
    """
    Wählt automatisch das passende Intervall und gibt
    (resampled_df, intervall_string) zurück.

    Ziel: ~target_candles Kerzen im Output → voller Zeitraum, Plotly-freundlich.

    Beispiel bei 880k 1-Min Kerzen:
      target=6000 → ratio≈147 → wählt "4h" (240min) → ~3666 Kerzen
    """
    n = df.height
    if n <= target_candles:
        return df, "1m"

    minutes_per_output = n / target_candles  # wie viele 1-Min Kerzen pro Output-Kerze

    chosen = "1d"
    for label, mins in _INTERVALS:
        if mins >= minutes_per_output:
            chosen = label
            break

    return resample_ohlc(df, chosen), chosen


# ── LTTB für Linien-Zeitreihen (Equity-Kurven) ────────────────────────────────

def lttb(t: np.ndarray, y: np.ndarray, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Largest-Triangle-Three-Buckets Downsampling.

    Reduziert (t, y) auf n_out Punkte. Behält Extremwerte (Spitzen/Tiefen)
    — visuell deutlich besser als naive Subsampling mit gather_every().

    t : 1D Array (Zeitstempel als int/float — z.B. Unix-Sekunden)
    y : 1D Array (Equity-Werte)

    Rückgabe: (t_sampled, y_sampled) mit len == n_out
    """
    n = len(t)
    if n <= n_out:
        return t, y

    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    sampled_idx = np.empty(n_out, dtype=np.int64)
    sampled_idx[0]  = 0
    sampled_idx[-1] = n - 1

    bucket_size = (n - 2) / (n_out - 2)
    a = 0  # letzter ausgewählter Punkt

    for i in range(n_out - 2):
        # Nächster Bucket — Durchschnitt für Triangle-Berechnung
        avg_start = int((i + 1) * bucket_size) + 1
        avg_end   = min(int((i + 2) * bucket_size) + 1, n)
        avg_t     = np.mean(t[avg_start:avg_end])
        avg_y     = np.mean(y[avg_start:avg_end])

        # Aktueller Bucket — größtes Dreieck finden
        b_start = int(i * bucket_size) + 1
        b_end   = min(int((i + 1) * bucket_size) + 1, n)

        t_a, y_a = t[a], y[a]
        # Fläche = 0.5 * |det([[t_a,y_a,1],[t_j,y_j,1],[avg_t,avg_y,1]])|
        areas = np.abs(
            (t_a - avg_t) * (y[b_start:b_end] - y_a)
            - (t_a - t[b_start:b_end]) * (avg_y - y_a)
        )
        max_j    = np.argmax(areas) + b_start
        sampled_idx[i + 1] = max_j
        a = max_j

    return t[sampled_idx], y[sampled_idx]
