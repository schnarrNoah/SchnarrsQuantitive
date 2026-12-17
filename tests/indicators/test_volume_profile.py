from __future__ import annotations

from datetime import datetime

import polars as pl
import pytest

from src.indicators.volume_profile import volume_profile_daily


def _two_day_ohlcv() -> pl.DataFrame:
    """Day 1: tight range around 100. Day 2: tight range around 200.
    Day 2's prev_day_* columns should reflect day 1's profile."""
    day1 = [
        {"t": datetime(2024, 1, 1, h, 0), "o": 100.0, "h": 101.0, "l": 99.0, "c": 100.0, "v": 10.0}
        for h in range(24)
    ]
    day2 = [
        {"t": datetime(2024, 1, 2, h, 0), "o": 200.0, "h": 201.0, "l": 199.0, "c": 200.0, "v": 10.0}
        for h in range(24)
    ]
    return pl.DataFrame(day1 + day2).with_columns(pl.col("t").cast(pl.Datetime("ms")))


def test_volume_profile_ignores_unrelated_wide_columns():
    """A frame with many extra feature columns (as real L2/L3 frames have)
    must produce identical prev_day_* output to a narrow frame with just
    o/h/l/c/v/t — the slimming optimization must not change results."""
    base = _two_day_ohlcv()
    wide = base.with_columns([
        pl.lit(i).alias(f"extra_col_{i}") for i in range(20)
    ])

    narrow_result = volume_profile_daily(base.lazy()).collect()
    wide_result   = volume_profile_daily(wide.lazy()).collect()

    for col in ("prev_day_poc", "prev_day_val", "prev_day_vah"):
        assert narrow_result[col].to_list() == wide_result[col].to_list()


def test_volume_profile_day2_reflects_day1_range():
    df = _two_day_ohlcv()
    result = volume_profile_daily(df.lazy()).collect()

    day1_rows = result.filter(pl.col("t").dt.date() == datetime(2024, 1, 1).date())
    day2_rows = result.filter(pl.col("t").dt.date() == datetime(2024, 1, 2).date())

    # Day 1 has no prior day -> nulls (shift(1) with nothing before it)
    assert day1_rows["prev_day_poc"].is_null().all()
    # Day 2's prev-day POC must fall within day 1's 99-101 range
    poc = day2_rows["prev_day_poc"][0]
    assert 99.0 <= poc <= 101.0
