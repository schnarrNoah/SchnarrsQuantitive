"""
fixtures_drawings.py — Real BTC data loader for drawing tests.

load_btc_segment(n, seed) slices a random contiguous window of `n` 1-min
candles from data/btc_1m.parquet. All columns are already Float32.

The returned DataFrame contains only base OHLCV columns (t, o, h, l, c, v).
Each drawing-specific test adds the indicator columns it needs on top,
using helpers provided here (add_fvg_columns, add_swing_columns, …).

Usage:
    from tests.fixtures_drawings import load_btc_segment
    df = load_btc_segment(n=300, seed=42)
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import polars as pl

_DATA_PATH = Path(__file__).parent.parent / "data" / "btc_1m.parquet"
_MIN_BARS  = 100


def load_btc_segment(n: int = 300, seed: int | None = None) -> pl.DataFrame:
    """
    Returns a random contiguous slice of `n` 1-min BTC candles.
    Columns: t (Datetime[us]), o, h, l, c, v  (all Float32).
    """
    if n < _MIN_BARS:
        raise ValueError(f"n must be >= {_MIN_BARS}, got {n}")

    full = pl.read_parquet(_DATA_PATH, columns=["t", "o", "h", "l", "c", "v"])
    total = full.height

    rng   = random.Random(seed)
    start = rng.randint(0, total - n)
    return full.slice(start, n)


# ── Indicator column helpers ───────────────────────────────────────────────────
# Each helper appends the relevant indicator columns to df and returns it.
# Values are computed directly from OHLCV — no engine, no pipeline.
# All outputs are Float32.

def add_fvg_columns(df: pl.DataFrame) -> pl.DataFrame:
    """
    Adds active_bull_fvg_top/bottom and active_bear_fvg_top/bottom.
    Uses the real fvg_zones() indicator — same output as the live pipeline.
    """
    from src.indicators.fvg import fvg_zones
    result = fvg_zones(df.lazy()).collect()
    return result.drop(
        [c for c in result.columns if c.startswith("_")]
    )


def add_swing_columns(df: pl.DataFrame, left: int = 3, right: int = 3) -> pl.DataFrame:
    """
    Adds last_swing_high and last_swing_low (forward-filled after confirmation).
    Pivot confirmed at i+right when h[i] = max(h[i-left .. i+right]).
    """
    n     = df.height
    h_arr = df["h"].to_numpy().astype(np.float64)
    l_arr = df["l"].to_numpy().astype(np.float64)

    sh = np.full(n, np.nan)
    sl = np.full(n, np.nan)
    last_sh = np.nan
    last_sl = np.nan

    for i in range(left, n - right):
        window_h = h_arr[i - left : i + right + 1]
        window_l = l_arr[i - left : i + right + 1]
        confirm  = i + right

        if h_arr[i] == np.max(window_h):
            last_sh = h_arr[i]
        if l_arr[i] == np.min(window_l):
            last_sl = l_arr[i]

        sh[confirm] = last_sh
        sl[confirm] = last_sl

    # Forward-fill from last confirmed value
    for i in range(1, n):
        if np.isnan(sh[i]) and not np.isnan(sh[i - 1]):
            sh[i] = sh[i - 1]
        if np.isnan(sl[i]) and not np.isnan(sl[i - 1]):
            sl[i] = sl[i - 1]

    return df.with_columns([
        pl.Series("last_swing_high", sh.astype(np.float32)),
        pl.Series("last_swing_low",  sl.astype(np.float32)),
    ])


def add_session_columns(df: pl.DataFrame) -> pl.DataFrame:
    """
    Adds lo/ny/as/sy _high/_low via the real SessionProcessor.extrema() indicator.
    Identical output to the live pipeline.
    """
    from src.indicators.session_extrema import SessionProcessor
    # t_int: seconds since midnight UTC — cast via Int64 to avoid Int16 overflow
    df_with_tint = df.with_columns(
        (pl.col("t").cast(pl.Datetime("us")).cast(pl.Int64) // 1_000_000 % 86400)
        .cast(pl.Int32)
        .alias("t_int")
    )
    result = SessionProcessor.extrema(df_with_tint, ["lo", "ny", "as", "sy"]).collect()
    return result.drop("t_int")


def add_volume_profile_columns(df: pl.DataFrame, n_bins: int = 50) -> pl.DataFrame:
    """
    Adds prev_day_vah, prev_day_val, prev_day_poc.
    Calculated per calendar day, shifted by 1 day.
    """
    t_us  = df["t"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    h_arr = df["h"].to_numpy().astype(np.float64)
    l_arr = df["l"].to_numpy().astype(np.float64)
    v_arr = df["v"].to_numpy().astype(np.float64)
    n     = df.height

    days: dict[int, list[int]] = {}
    for i in range(n):
        day = int(t_us[i] // 1_000_000 // 86400)
        days.setdefault(day, []).append(i)

    sorted_days = sorted(days)
    day_vp: dict[int, tuple[float, float, float]] = {}

    for day in sorted_days:
        idxs = days[day]
        lo_d = np.min(l_arr[idxs])
        hi_d = np.max(h_arr[idxs])
        bins = np.linspace(lo_d, hi_d, n_bins + 1)
        vol  = np.zeros(n_bins)
        for idx in idxs:
            mid = (h_arr[idx] + l_arr[idx]) / 2
            b   = int(np.clip(np.searchsorted(bins, mid) - 1, 0, n_bins - 1))
            vol[b] += v_arr[idx]
        poc_bin = int(np.argmax(vol))
        poc     = (bins[poc_bin] + bins[poc_bin + 1]) / 2
        cum     = np.cumsum(vol)
        total   = cum[-1]
        target  = total * 0.70
        center  = poc_bin
        lo_idx  = center
        hi_idx  = center
        while True:
            expand_lo = lo_idx > 0 and (hi_idx == n_bins - 1 or vol[lo_idx - 1] >= vol[hi_idx + 1])
            if expand_lo:
                lo_idx -= 1
            elif hi_idx < n_bins - 1:
                hi_idx += 1
            else:
                break
            if cum[hi_idx] - (cum[lo_idx - 1] if lo_idx > 0 else 0) >= target:
                break
        day_vp[day] = (bins[hi_idx + 1], bins[lo_idx], poc)

    vah_arr = np.full(n, np.nan)
    val_arr = np.full(n, np.nan)
    poc_arr = np.full(n, np.nan)

    for i in range(n):
        day = int(t_us[i] // 1_000_000 // 86400)
        prev_day = day - 1
        if prev_day in day_vp:
            vah_arr[i], val_arr[i], poc_arr[i] = day_vp[prev_day]

    return df.with_columns([
        pl.Series("prev_day_vah", vah_arr.astype(np.float32)),
        pl.Series("prev_day_val", val_arr.astype(np.float32)),
        pl.Series("prev_day_poc", poc_arr.astype(np.float32)),
    ])


def add_htf_columns(df: pl.DataFrame, timeframe: str = "1h") -> pl.DataFrame:
    """
    Adds htf_{tf}_high/low/high_ts/low_ts via the real MTFProcessor.resample().
    Identical output to the live pipeline — causal, no lookahead.
    _ts columns are Int64 µs timestamps of the exact 1-min bar where HTF H/L occurred.
    """
    from src.indicators.mtf import MTFProcessor
    return MTFProcessor.resample(df.lazy(), timeframe).collect()


def build_full_df(n: int = 300, seed: int | None = None) -> pl.DataFrame:
    """Convenience: load BTC segment and add all indicator columns."""
    df = load_btc_segment(n=n, seed=seed)
    df = add_fvg_columns(df)
    df = add_swing_columns(df)
    df = add_session_columns(df)
    df = add_volume_profile_columns(df)
    df = add_htf_columns(df)
    return df
