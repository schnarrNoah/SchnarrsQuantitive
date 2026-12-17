from __future__ import annotations

import polars as pl

from src.indicators.obv import obv


def test_first_row_is_zero_not_null():
    df = pl.DataFrame({"c": [100.0], "v": [10.0]})
    result = df.with_columns(obv().alias("obv"))
    assert result["obv"][0] == 0.0


def test_cumulative_sum_matches_hand_calc():
    # +20 (105>100), -30 (102<105), 0 (102==102), +50 (110>102)
    df = pl.DataFrame({
        "c": [100.0, 105.0, 102.0, 102.0, 110.0],
        "v": [10.0,  20.0,  30.0,  40.0,  50.0],
    })
    result = df.with_columns(obv().alias("obv"))["obv"].to_list()
    assert result == [0.0, 20.0, -10.0, -10.0, 40.0]


def test_flat_price_contributes_zero():
    df = pl.DataFrame({"c": [100.0, 100.0, 100.0], "v": [10.0, 20.0, 30.0]})
    result = df.with_columns(obv().alias("obv"))["obv"].to_list()
    assert result == [0.0, 0.0, 0.0]


def test_output_is_float32():
    df = pl.DataFrame({"c": [100.0, 105.0], "v": [10.0, 20.0]})
    result = df.with_columns(obv().alias("obv"))
    assert result["obv"].dtype == pl.Float32


def test_custom_column_names():
    df = pl.DataFrame({"close": [100.0, 110.0], "vol": [10.0, 20.0]})
    result = df.with_columns(obv(close_col="close", volume_col="vol").alias("obv"))["obv"].to_list()
    assert result == [0.0, 20.0]
